"""
Load tabular files and produce row/column stats, inferred types, and preview rows.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pandas.errors as pd_errors

DetectedType = Literal["numeric", "text", "date", "boolean"]

BOOLEAN_TRUTHY = {
    "true",
    "false",
    "yes",
    "no",
    "1",
    "0",
    "t",
    "f",
    "y",
    "n",
}


def _json_safe_value(val: Any) -> Any:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    if isinstance(val, (np.floating, np.integer)):
        if isinstance(val, np.integer):
            return int(val)
        x = float(val)
        return None if math.isnan(x) or math.isinf(x) else x
    if isinstance(val, np.bool_):
        return bool(val)
    if hasattr(val, "isoformat"):
        try:
            return val.isoformat()
        except (TypeError, ValueError):
            return str(val)
    if pd.isna(val):
        return None
    return val


def _missing_mask(series: pd.Series) -> pd.Series:
    na = series.isna()
    if series.dtype == object or str(series.dtype).startswith("string"):
        str_series = series.astype("string")
        empty = str_series.notna() & (str_series.str.strip() == "")
        return na | empty
    return na


def missing_count(series: pd.Series) -> int:
    return int(_missing_mask(series).sum())


def infer_column_type(series: pd.Series) -> DetectedType:
    if series.empty:
        return "text"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"

    non_null = series.dropna()
    if len(non_null) == 0:
        return "text"

    # Object / string columns: try boolean, date, numeric heuristics
    if series.dtype == object or str(series.dtype).startswith("string"):
        sample = non_null.head(min(2000, len(non_null)))
        lowered = {str(v).strip().lower() for v in sample.unique()}
        if lowered and lowered <= BOOLEAN_TRUTHY and len(lowered) <= 6:
            return "boolean"

        parsed_dt = pd.to_datetime(series, errors="coerce", utc=True)
        total_non_null = int(series.notna().sum())
        if total_non_null > 0:
            ok_dt = int(parsed_dt.notna().sum())
            if ok_dt / total_non_null >= 0.8:
                return "date"

        num = pd.to_numeric(series, errors="coerce")
        ok_num = int(num.notna().sum())
        if ok_num / total_non_null >= 0.8:
            return "numeric"

    return "text"


def _uniquify_column_names(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for raw in columns:
        name = str(raw)
        if name not in seen:
            seen[name] = 0
            out.append(name)
            continue
        seen[name] += 1
        out.append(f"{name}_{seen[name]}")
    return out


def load_dataframe(path: Path, ext: str) -> pd.DataFrame:
    ext = ext.lower().lstrip(".")
    if ext == "csv":
        last_err: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError as e:
                last_err = e
                continue
            except pd_errors.EmptyDataError as e:
                raise ValueError("The CSV file is empty or has no readable rows.") from e
        if last_err:
            raise ValueError("Could not decode CSV with supported encodings.") from last_err
        raise ValueError("Could not read CSV.")

    if ext == "xlsx":
        try:
            return pd.read_excel(path, engine="openpyxl")
        except pd_errors.EmptyDataError as e:
            raise ValueError("The Excel file is empty or has no readable rows.") from e

    if ext == "xls":
        try:
            return pd.read_excel(path, engine="xlrd")
        except pd_errors.EmptyDataError as e:
            raise ValueError("The Excel file is empty or has no readable rows.") from e

    raise ValueError(f"Unsupported extension: {ext}")


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """
    Profile an in-memory dataframe (column stats + preview).

    Raises ValueError for empty datasets.
    Caller should ensure column names are already normalized (e.g. uniquified).
    """
    if df.shape[1] == 0:
        raise ValueError("The file has no columns.")

    if df.shape[0] == 0:
        raise ValueError("The file is empty (no data rows).")

    df = df.copy()

    column_info: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        column_info.append(
            {
                "name": col,
                "detected_type": infer_column_type(series),
                "missing_count": missing_count(series),
            }
        )

    preview_df = df.head(10)
    preview_rows: list[dict[str, Any]] = []
    for _, row in preview_df.iterrows():
        preview_rows.append({col: _json_safe_value(row[col]) for col in df.columns})

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_info": column_info,
        "preview_rows": preview_rows,
    }


def profile_file(path: Path, ext: str) -> dict[str, Any]:
    """
    Load file from disk and return profiling payload for API response.

    Raises ValueError for empty datasets or unreadable files.
    """
    df = load_dataframe(path, ext)
    df = df.copy()
    df.columns = _uniquify_column_names([str(c) for c in df.columns])
    return profile_dataframe(df)
