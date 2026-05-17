"""
Rule-based data cleaning with optional Claude-enriched explanations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from services import claude_client
from services.data_profiler import (
    _missing_mask,
    _uniquify_column_names,
    infer_column_type,
    load_dataframe,
    profile_dataframe,
)

SESSIONS_DIR = Path(__file__).resolve().parent.parent / "storage" / "sessions"


def resolve_session_upload(session_id: str) -> tuple[Path, str]:
    """Return upload file path and extension (without dot)."""
    base = SESSIONS_DIR / session_id
    if not base.is_dir():
        raise FileNotFoundError("Session not found.")
    for ext in ("csv", "xlsx", "xls"):
        candidate = base / f"upload.{ext}"
        if candidate.exists():
            return candidate, ext
    raise FileNotFoundError("Uploaded file not found for this session.")


def cells_changed(old: pd.Series, new: pd.Series) -> int:
    a = old.reset_index(drop=True)
    b = new.reset_index(drop=True)
    both_na = a.isna() & b.isna()
    equal = (a == b) | both_na
    return int((~equal).sum())


def issue_cell_count(df: pd.DataFrame) -> int:
    """Count cells flagged with quality issues before cleaning."""
    n, m = df.shape
    if n == 0 or m == 0:
        return 0
    issues = np.zeros((n, m), dtype=bool)
    for j, col in enumerate(df.columns):
        s = df[col]
        dtype = infer_column_type(s)
        issues[:, j] |= _missing_mask(s).to_numpy()

        s_num = pd.to_numeric(s, errors="coerce")
        if dtype == "numeric" or pd.api.types.is_numeric_dtype(s):
            valid = s_num.dropna()
            if len(valid) >= 4:
                q1 = float(valid.quantile(0.25))
                q3 = float(valid.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    outside = (s_num < low) | (s_num > high)
                    issues[:, j] |= outside.fillna(False).to_numpy()

        if dtype in ("text", "boolean") or s.dtype == object or str(s.dtype).startswith("string"):
            str_s = s.astype("string")
            trimmed = str_s.str.strip()
            issues[:, j] |= (str_s.notna() & (trimmed != str_s)).fillna(False).to_numpy()

    dup = df.duplicated().to_numpy()
    issues[dup, :] = True
    return int(issues.sum())


def data_quality_score_percent(df: pd.DataFrame) -> float:
    total_cells = int(df.shape[0] * df.shape[1])
    if total_cells == 0:
        return 100.0
    bad = issue_cell_count(df)
    score = 100.0 * (1.0 - (bad / total_cells))
    return float(max(0.0, min(100.0, round(score, 2))))


def build_profile_payload(df: pd.DataFrame, column_info: list[dict[str, Any]]) -> dict[str, Any]:
    dup_rows = int(df.duplicated().sum())
    sample = df.head(5).replace({np.nan: None})
    sample_records = json.loads(sample.to_json(orient="records", date_format="iso"))
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": dup_rows,
        "column_info": column_info,
        "sample_rows": sample_records,
    }


def _normalize_claude_row(row: dict[str, Any]) -> dict[str, str]:
    def pick(*keys: str) -> str:
        for k in keys:
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""

    return {
        "column": pick("column", "Column", "COLUMN"),
        "issue": pick("issue", "Issue"),
        "action": pick("action", "Action"),
        "reason": pick("reason", "Reason"),
        "beginner_explanation": pick(
            "beginner_explanation",
            "beginnerExplanation",
            "Beginner explanation",
        ),
    }


def merge_claude_copy(
    executed_steps: list[dict[str, Any]],
    claude_steps: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if not claude_steps:
        return executed_steps
    lookup: dict[str, dict[str, str]] = {}
    for raw in claude_steps:
        norm = _normalize_claude_row(raw)
        col = norm["column"].lower()
        if col:
            lookup[col] = norm

    merged: list[dict[str, Any]] = []
    for step in executed_steps:
        col_key = str(step.get("column", "")).lower()
        if col_key == "(all columns)":
            extra = lookup.get("(all columns)")
        else:
            extra = lookup.get(col_key)
        enriched = dict(step)
        if extra:
            if extra.get("issue"):
                enriched["issue"] = extra["issue"]
            if extra.get("action"):
                enriched["action"] = extra["action"]
            if extra.get("reason"):
                enriched["reason"] = extra["reason"]
            if extra.get("beginner_explanation"):
                enriched["beginner_explanation"] = extra["beginner_explanation"]
        merged.append(enriched)
    return merged


def rule_based_claude_fallback(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate descriptive steps when Claude is unavailable."""
    steps: list[dict[str, Any]] = []
    dup = int(profile.get("duplicate_rows", 0))
    if dup > 0:
        steps.append(
            {
                "column": "(all columns)",
                "issue": f"{dup} fully duplicated row(s)",
                "action": "Remove duplicate rows (keep first occurrence)",
                "reason": "Duplicate rows add noise and inflate counts.",
                "beginner_explanation": "Some rows were exact copies of another row. We kept one and removed the extras.",
            }
        )
    for col in profile.get("column_info", []):
        if not isinstance(col, dict):
            continue
        name = str(col.get("name", ""))
        missing = int(col.get("missing_count", 0) or 0)
        dtype = str(col.get("detected_type", "text"))
        if missing > 0:
            if dtype == "numeric":
                action = "Fill missing values with the column median"
                expl = "Numbers were missing; we filled them with a typical middle value so charts still work."
            elif dtype == "date":
                action = "Leave missing dates as empty after parsing attempts"
                expl = "Some dates were missing; those cells stay empty after we parse valid dates."
            else:
                action = "Fill missing text/categories with the mode or 'Unknown'"
                expl = "Blank labels were filled with the most common value, or 'Unknown' if nothing repeats."
            steps.append(
                {
                    "column": name,
                    "issue": f"{missing} missing or blank value(s)",
                    "action": action,
                    "reason": "Missing data breaks averages and charts.",
                    "beginner_explanation": expl,
                }
            )
        if dtype == "numeric":
            steps.append(
                {
                    "column": name,
                    "issue": "Possible extreme outliers (IQR rule)",
                    "action": "Cap extreme numeric values using IQR fences",
                    "reason": "Very large or small values can skew averages.",
                    "beginner_explanation": "We gently pulled extreme numbers closer to the pack so averages are fair.",
                }
            )
        if dtype in ("text", "boolean"):
            steps.append(
                {
                    "column": name,
                    "issue": "Inconsistent spacing or letter casing",
                    "action": "Strip spaces and standardize casing for categories",
                    "reason": "Values like 'yes' and 'YES' should match.",
                    "beginner_explanation": "We trimmed extra spaces and made similar words look the same.",
                }
            )
        if dtype == "date":
            steps.append(
                {
                    "column": name,
                    "issue": "Dates stored as text",
                    "action": "Parse values into real dates where possible",
                    "reason": "Real dates allow time-based charts.",
                    "beginner_explanation": "We converted text that looks like dates into a proper calendar format.",
                }
            )
    return steps


def standardize_text_series(series: pd.Series) -> tuple[pd.Series, int]:
    if pd.api.types.is_bool_dtype(series):
        return series, 0
    if not (
        series.dtype == object
        or str(series.dtype).startswith("string")
    ):
        return series, 0

    old = series.copy()
    str_s = series.astype("string")
    stripped = str_s.str.strip()
    non_null = stripped.dropna()
    n_unique = int(non_null.nunique()) if len(non_null) else 0
    if n_unique and n_unique <= 20:
        normalized = stripped.str.lower()
    else:
        lengths = non_null.map(len) if len(non_null) else pd.Series(dtype=int)
        maxlen = int(lengths.max()) if len(lengths) else 0
        if maxlen > 0 and maxlen < 40:
            normalized = stripped.str.title()
        else:
            normalized = stripped
    changed = cells_changed(old, normalized)
    return normalized, changed


def cap_numeric_outliers(series: pd.Series) -> tuple[pd.Series, int]:
    s_num = pd.to_numeric(series, errors="coerce")
    valid = s_num.dropna()
    if len(valid) < 4:
        return series, 0
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return series, 0
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    capped = s_num.clip(lower=low, upper=high)
    changed = int((s_num != capped).fillna(False).sum())
    return capped, changed


def run_cleaning(session_id: str, download_url: str) -> dict[str, Any]:
    path, ext = resolve_session_upload(session_id)
    df = load_dataframe(path, ext)
    df = df.copy()
    df.columns = _uniquify_column_names([str(c) for c in df.columns])

    original_rows = int(len(df))

    profile = profile_dataframe(df)
    column_info = profile["column_info"]
    payload = build_profile_payload(df, column_info)

    profile_json = json.dumps(payload, default=str)
    claude_steps = claude_client.fetch_cleaning_plan_from_profile(profile_json)
    planner_steps = (
        claude_steps if claude_steps is not None else rule_based_claude_fallback(payload)
    )

    df_work = df.copy()
    executed_steps: list[dict[str, Any]] = []
    columns_touched: set[str] = set()

    # 1) Text standardization
    for col in df_work.columns:
        s = df_work[col]
        if infer_column_type(s) in ("text", "boolean"):
            new_s, changed = standardize_text_series(s)
            if changed > 0:
                df_work[col] = new_s
                columns_touched.add(col)
                executed_steps.append(
                    {
                        "column": col,
                        "issue": "Extra spaces or inconsistent text casing",
                        "action": "Strip whitespace and standardize casing",
                        "reason": "Makes categories consistent for counting.",
                        "beginner_explanation": "We cleaned up text so similar answers match each other.",
                        "rows_affected": changed,
                    }
                )

    # 2) Dates
    for col in df_work.columns:
        if infer_column_type(df_work[col]) == "date":
            old = df_work[col]
            parsed = pd.to_datetime(old, errors="coerce", utc=True)
            changed = cells_changed(old, parsed)
            if changed > 0:
                df_work[col] = parsed
                columns_touched.add(col)
                executed_steps.append(
                    {
                        "column": col,
                        "issue": "Dates stored as text or mixed formats",
                        "action": "Parsed values to datetime (invalid → empty)",
                        "reason": "Proper dates unlock time-based analysis.",
                        "beginner_explanation": "We turned text dates into a calendar-friendly format.",
                        "rows_affected": changed,
                    }
                )

    # 3) Duplicates
    dup_count = int(df_work.duplicated().sum())
    if dup_count > 0:
        columns_touched.update(list(df_work.columns))
        df_work = df_work.drop_duplicates()
        executed_steps.append(
            {
                "column": "(all columns)",
                "issue": f"{dup_count} duplicate row(s)",
                "action": "Removed duplicate rows (kept first occurrence)",
                "reason": "Duplicates double-count the same information.",
                "beginner_explanation": "Exact copies of a row were removed so each case is counted once.",
                "rows_affected": dup_count,
            }
        )

    # 4) IQR caps for numeric columns
    for col in df_work.columns:
        s = df_work[col]
        if infer_column_type(s) == "numeric" or pd.api.types.is_numeric_dtype(s):
            capped, changed = cap_numeric_outliers(s)
            if changed > 0:
                df_work[col] = capped
                columns_touched.add(col)
                executed_steps.append(
                    {
                        "column": col,
                        "issue": "Extreme numeric outliers",
                        "action": "Capped values using IQR fences (1.5×IQR)",
                        "reason": "Prevents rare spikes from skewing averages.",
                        "beginner_explanation": "Very large or tiny numbers were pulled closer to the middle pack.",
                        "rows_affected": changed,
                    }
                )

    # 5) Fill numeric missing with median
    for col in df_work.columns:
        s = df_work[col]
        if infer_column_type(s) == "numeric" or pd.api.types.is_numeric_dtype(s):
            s_num = pd.to_numeric(s, errors="coerce")
            na_count = int(s_num.isna().sum())
            if na_count == 0:
                continue
            med = s_num.median()
            if pd.isna(med):
                med = 0.0
            filled = s_num.fillna(med)
            df_work[col] = filled
            columns_touched.add(col)
            executed_steps.append(
                {
                    "column": col,
                    "issue": f"{na_count} missing numeric value(s)",
                    "action": "Filled with column median",
                    "reason": "Median is robust when outliers exist.",
                    "beginner_explanation": "Empty numbers were filled with a typical middle value for that column.",
                    "rows_affected": na_count,
                }
            )

    # 6) Fill categorical / text / bool missing with mode or Unknown
    for col in df_work.columns:
        s = df_work[col]
        dtype = infer_column_type(s)
        if dtype == "numeric":
            continue
        mask = _missing_mask(s)
        na_count = int(mask.sum())
        if na_count == 0:
            continue

        if dtype == "date":
            parsed = pd.to_datetime(s, errors="coerce", utc=True)
            med = parsed.median()
            fill_val = med if pd.notna(med) else pd.NaT
            df_work.loc[mask, col] = fill_val
            columns_touched.add(col)
            executed_steps.append(
                {
                    "column": col,
                    "issue": f"{na_count} missing date value(s)",
                    "action": "Filled with median timestamp where available",
                    "reason": "Keeps time series charts continuous when possible.",
                    "beginner_explanation": "Missing dates were filled with the middle date of the column when we could calculate it.",
                    "rows_affected": na_count,
                }
            )
            continue

        mode_vals = s.loc[~mask].mode()
        fill_val: Any
        if len(mode_vals) > 0:
            fill_val = mode_vals.iloc[0]
        else:
            fill_val = "Unknown"
        df_work.loc[mask, col] = fill_val
        columns_touched.add(col)
        executed_steps.append(
            {
                "column": col,
                "issue": f"{na_count} missing categorical/text value(s)",
                "action": "Filled with most common value or 'Unknown'",
                "reason": "Downstream charts need a label instead of blanks.",
                "beginner_explanation": "We filled blanks using the most popular answer, or 'Unknown' if none stood out.",
                "rows_affected": na_count,
            }
        )

    merged_steps = merge_claude_copy(executed_steps, planner_steps)
    score = data_quality_score_percent(df)

    cleaned_path = SESSIONS_DIR / session_id / "cleaned.csv"
    df_work.to_csv(cleaned_path, index=False)

    return {
        "session_id": session_id,
        "cleaning_steps": merged_steps,
        "data_quality_score": score,
        "original_rows": original_rows,
        "cleaned_rows": int(len(df_work)),
        "columns_cleaned": int(len(columns_touched)),
        "download_url": download_url,
    }
