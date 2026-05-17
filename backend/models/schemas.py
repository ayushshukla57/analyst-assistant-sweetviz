"""Shared Pydantic schemas."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    name: str
    detected_type: Literal["numeric", "text", "date", "boolean"]
    missing_count: int = Field(ge=0)


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)
    column_info: list[ColumnInfo]
    preview_rows: list[dict[str, Any]]


class CleanRequest(BaseModel):
    session_id: str


class CleaningStepResult(BaseModel):
    column: str
    issue: str
    action: str
    reason: str = ""
    beginner_explanation: str = ""
    rows_affected: int = Field(ge=0)


class CleanResponse(BaseModel):
    session_id: str
    cleaning_steps: list[CleaningStepResult]
    data_quality_score: float = Field(ge=0, le=100)
    original_rows: int = Field(ge=0)
    cleaned_rows: int = Field(ge=0)
    columns_cleaned: int = Field(ge=0)
    download_url: str


class InsightRequest(BaseModel):
    session_id: str


class NumericStats(BaseModel):
    mean: float | None = None
    median: float | None = None
    min: float | None = None
    max: float | None = None
    std_dev: float | None = None
    count: int = Field(ge=0)


class CategoricalStats(BaseModel):
    unique_count: int = Field(ge=0)
    top_5_values: list[tuple[str, int]]  # (value, frequency) pairs


class ColumnStatistics(BaseModel):
    column: str
    column_type: Literal["numeric", "categorical"]
    numeric_stats: NumericStats | None = None
    categorical_stats: CategoricalStats | None = None


class CorrelationPair(BaseModel):
    column1: str
    column2: str
    correlation: float = Field(ge=-1, le=1)


class InsightResponse(BaseModel):
    session_id: str
    dataset_summary: str
    insights: list[str]
    suggested_questions: list[str]
    statistics: list[ColumnStatistics]
    correlations: list[CorrelationPair]


class DashboardRequest(BaseModel):
    session_id: str


class KPI(BaseModel):
    label: str
    value: str | int | float
    unit: str = ""
    context: str = ""  # Additional info (e.g., "+5% from last month")


class ChartData(BaseModel):
    """Data for a single chart point/series."""
    x: list[str | int | float]
    y: list[int | float]
    label: str = ""


class Chart(BaseModel):
    """Single chart configuration."""
    chart_type: Literal["bar", "line", "pie", "scatter", "histogram"]
    title: str
    insight: str  # One-line summary
    x_column: str | None = None
    y_column: str | None = None
    data: list[ChartData] | dict[str, Any]  # Can be array of ChartData or raw dict


class DashboardResponse(BaseModel):
    session_id: str
    total_rows: int = Field(ge=0)
    total_columns: int = Field(ge=0)
    kpis: list[KPI]
    charts: list[Chart]
