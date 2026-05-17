"""
Insight generation engine using pandas statistics and optional Gemini AI enrichment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from services import claude_client
from services.data_profiler import infer_column_type, load_dataframe

SESSIONS_DIR = Path(__file__).resolve().parent.parent / "storage" / "sessions"


def resolve_session_file(session_id: str) -> Path:
    """Return path to cleaned.csv if exists, else original uploaded file."""
    base = SESSIONS_DIR / session_id
    if not base.is_dir():
        raise FileNotFoundError("Session not found.")
    
    # Prefer cleaned.csv if available
    cleaned = base / "cleaned.csv"
    if cleaned.exists():
        return cleaned
    
    # Fall back to original upload
    for ext in ("csv", "xlsx", "xls"):
        candidate = base / f"upload.{ext}"
        if candidate.exists():
            return candidate
    
    raise FileNotFoundError("No data file found for this session.")


def compute_numeric_stats(series: pd.Series) -> dict[str, Any]:
    """Compute statistics for numeric column."""
    numeric_data = pd.to_numeric(series, errors="coerce")
    valid = numeric_data.dropna()
    
    if len(valid) == 0:
        return {
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "std_dev": None,
            "count": 0,
        }
    
    return {
        "mean": float(valid.mean()),
        "median": float(valid.median()),
        "min": float(valid.min()),
        "max": float(valid.max()),
        "std_dev": float(valid.std()),
        "count": int(len(valid)),
    }


def compute_categorical_stats(series: pd.Series, top_n: int = 5) -> dict[str, Any]:
    """Compute statistics for categorical column."""
    value_counts = series.value_counts()
    top_values = value_counts.head(top_n).to_dict()
    top_5_pairs = [(str(k), int(v)) for k, v in top_values.items()]
    
    return {
        "unique_count": int(series.nunique()),
        "top_5_values": top_5_pairs,
    }


def compute_correlation_matrix(df: pd.DataFrame) -> dict[str, Any]:
    """Compute correlation matrix for numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    
    if len(numeric_df.columns) < 2:
        return {"correlations": []}
    
    corr_matrix = numeric_df.corr()
    correlations = []
    
    # Find all correlations above 0.75 threshold (excluding self-correlations)
    for i, col1 in enumerate(corr_matrix.columns):
        for col2 in corr_matrix.columns[i + 1:]:
            corr_value = float(corr_matrix.loc[col1, col2])
            if abs(corr_value) > 0.75:
                correlations.append({
                    "column1": str(col1),
                    "column2": str(col2),
                    "correlation": round(corr_value, 4),
                })
    
    return {"correlations": correlations}


def generate_rule_based_insights(df: pd.DataFrame, stats: dict[str, Any]) -> dict[str, Any]:
    """
    Generate insights using rule-based heuristics (fallback when Gemini unavailable).
    """
    insights = []
    questions = []
    
    # Basic summary
    rows, cols = df.shape
    summary = f"This dataset contains {rows:,} rows and {cols} columns."
    
    # Numeric insights
    numeric_cols = [s for s in stats["statistics"] if s["column_type"] == "numeric"]
    for col_stat in numeric_cols:
        col_name = col_stat["column"]
        ns = col_stat["numeric_stats"]
        if ns and ns["count"] > 0:
            mean_val = ns["mean"]
            std_val = ns["std_dev"]
            if mean_val is not None and std_val is not None:
                insights.append(f"The average {col_name} is {mean_val:.2f} (±{std_val:.2f}).")
                questions.append(f"What causes variation in {col_name}?")
    
    # Categorical insights
    categorical_cols = [s for s in stats["statistics"] if s["column_type"] == "categorical"]
    for col_stat in categorical_cols:
        col_name = col_stat["column"]
        cs = col_stat["categorical_stats"]
        if cs and cs["top_5_values"]:
            top_val, top_count = cs["top_5_values"][0]
            insights.append(f"'{top_val}' is the most common value in {col_name} ({top_count} occurrences).")
    
    # Correlation insights
    if stats["correlations"]:
        corr = stats["correlations"][0]
        insights.append(
            f"{corr['column1']} and {corr['column2']} show strong correlation ({corr['correlation']:.2f})."
        )
        questions.append(f"Is there a causal relationship between {corr['column1']} and {corr['column2']}?")
    
    # Pad questions if needed
    while len(questions) < 3:
        questions.append("What patterns would you like to explore further?")
    
    return {
        "dataset_summary": summary,
        "insights": insights[:8],
        "suggested_questions": questions[:5],
    }


def generate_ai_insights(df: pd.DataFrame, stats: dict[str, Any]) -> dict[str, Any]:
    """
    Use Gemini API to generate rich insights from the data profile.
    Falls back to rule-based if Gemini fails.
    """
    try:
        # Build a concise profile for Gemini
        profile = {
            "shape": f"{df.shape[0]:,} rows, {df.shape[1]} columns",
            "statistics": stats["statistics"],
            "correlations": stats["correlations"],
        }
        
        prompt = f"""You are a data analyst. Analyze this dataset profile and provide insights in JSON format.

Dataset Profile:
{json.dumps(profile, indent=2, default=str)}

Respond ONLY with valid JSON (no markdown, no extra text) in this exact format:
{{
  "dataset_summary": "A 1-2 sentence summary of what this dataset is about.",
  "insights": [
    "First key insight in simple English.",
    "Second key insight.",
    ...
    "5-8 key insights total."
  ],
  "suggested_questions": [
    "Question 1 they might ask about the data.",
    "Question 2.",
    "Question 3.",
    "Question 4.",
    "Question 5."
  ]
}}

Make insights specific to the actual data. Use plain language. Avoid jargon."""
        
        response_text = claude_client.send_message(
            prompt,
            system="You are a helpful data analyst. Respond ONLY with valid JSON.",
            temperature=0.3,
        )
        
        # Parse JSON response
        result = json.loads(response_text)
        
        return {
            "dataset_summary": result.get("dataset_summary", ""),
            "insights": result.get("insights", [])[:8],
            "suggested_questions": result.get("suggested_questions", [])[:5],
        }
    except Exception as e:
        print(f"Gemini API failed: {e}. Using rule-based insights instead.")
        return generate_rule_based_insights(df, stats)


def compute_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute comprehensive statistics for all columns:
    - Numeric: mean, median, min, max, std
    - Categorical: top 5 values, unique count
    """
    statistics = []
    
    for col in df.columns:
        col_name = str(col)
        col_type = infer_column_type(df[col])
        
        if col_type == "numeric":
            stats = compute_numeric_stats(df[col])
            statistics.append({
                "column": col_name,
                "column_type": "numeric",
                "numeric_stats": stats,
                "categorical_stats": None,
            })
        else:
            # Treat as categorical (text, date, boolean)
            stats = compute_categorical_stats(df[col])
            statistics.append({
                "column": col_name,
                "column_type": "categorical",
                "numeric_stats": None,
                "categorical_stats": stats,
            })
    
    # Compute correlations
    corr_data = compute_correlation_matrix(df)
    
    return {
        "statistics": statistics,
        "correlations": corr_data["correlations"],
    }


def generate_insights(session_id: str) -> dict[str, Any]:
    """
    Main function: Load data, compute statistics, generate insights via Gemini (or rule-based).
    Returns dict with dataset_summary, insights, suggested_questions, statistics, correlations.
    """
    # Load the data file
    file_path = resolve_session_file(session_id)
    ext = file_path.suffix.lstrip(".")
    df = load_dataframe(file_path, ext)
    
    # Compute all statistics
    stats = compute_statistics(df)
    
    # Generate insights (Gemini-powered with rule-based fallback)
    ai_insights = generate_ai_insights(df, stats)
    
    return {
        "session_id": session_id,
        "dataset_summary": ai_insights["dataset_summary"],
        "insights": ai_insights["insights"],
        "suggested_questions": ai_insights["suggested_questions"],
        "statistics": stats["statistics"],
        "correlations": stats["correlations"],
    }
