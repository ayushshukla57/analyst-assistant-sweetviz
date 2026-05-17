"""
ML-powered intelligent dashboard analysis engine.
Detects dataset type, performs comprehensive analysis, generates charts with importance scores.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from services import claude_client
from services.data_profiler import infer_column_type, load_dataframe


# Type definitions
ChartType = Literal["bar", "line", "scatter", "histogram", "pie", "area", "box"]
DatasetType = Literal["sales", "student", "hr", "financial", "generic"]
ChartCategory = Literal["trend", "distribution", "comparison", "correlation", "prediction", "clustering"]


class ChartConfig:
    """A single chart configuration with metadata."""
    def __init__(
        self,
        chart_type: ChartType,
        title: str,
        x_column: str | None,
        y_column: str | None,
        data: dict,
        insight: str,
        importance_score: float,
        category: ChartCategory,
        chart_id: str = "",
    ):
        self.chart_type = chart_type
        self.title = title
        self.x_column = x_column
        self.y_column = y_column
        self.data = data
        self.insight = insight
        self.importance_score = importance_score
        self.category = category
        self.chart_id = chart_id or f"{chart_type}_{x_column or 'x'}_{y_column or 'y'}".replace(" ", "_")

    def to_dict(self):
        return {
            "chart_id": self.chart_id,
            "chart_type": self.chart_type,
            "title": self.title,
            "x_column": self.x_column,
            "y_column": self.y_column,
            "data": self.data,
            "insight": self.insight,
            "importance_score": self.importance_score,
            "category": self.category,
        }


class KPIConfig:
    """A single KPI card configuration."""
    def __init__(
        self,
        kpi_id: str,
        label: str,
        value: str | int | float,
        unit: str = "",
        context: str = "",
        trend: str | None = None,
    ):
        self.kpi_id = kpi_id
        self.label = label
        self.value = value
        self.unit = unit
        self.context = context
        self.trend = trend  # "up", "down", or None

    def to_dict(self):
        return {
            "kpi_id": self.kpi_id,
            "label": self.label,
            "value": self.value,
            "unit": self.unit,
            "context": self.context,
            "trend": self.trend,
        }


class IntelligentAnalyzer:
    """Main analysis engine for dataset insights and chart generation."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
        self.date_cols = []
        self._detect_date_columns()

    def _detect_date_columns(self):
        """Detect columns that contain date/time data."""
        for col in self.categorical_cols:
            try:
                parsed = pd.to_datetime(self.df[col], errors="coerce")
                if parsed.notna().sum() / len(self.df) > 0.8:
                    self.date_cols.append(col)
            except:
                pass

    def detect_dataset_type(self) -> DatasetType:
        """Automatically detect dataset type based on column names and patterns."""
        col_names_lower = " ".join([c.lower() for c in self.df.columns])

        # Sales data indicators
        if any(x in col_names_lower for x in ["revenue", "sales", "product", "region", "quantity", "price"]):
            return "sales"

        # Student data indicators
        if any(x in col_names_lower for x in ["score", "grade", "student", "subject", "attendance", "gpa"]):
            return "student"

        # HR data indicators
        if any(x in col_names_lower for x in ["salary", "department", "experience", "employee", "hire", "role"]):
            return "hr"

        # Financial data indicators
        if any(x in col_names_lower for x in ["profit", "expense", "revenue", "income", "cost", "margin"]):
            return "financial"

        return "generic"

    def compute_correlations(self) -> dict[str, float]:
        """Compute correlation matrix and return top correlations."""
        if len(self.numeric_cols) < 2:
            return {}

        corr_matrix = self.df[self.numeric_cols].corr()
        correlations = {}

        for i, col1 in enumerate(self.numeric_cols):
            for col2 in self.numeric_cols[i + 1 :]:
                corr = corr_matrix.loc[col1, col2]
                if abs(corr) > 0.5:  # Only significant correlations
                    correlations[f"{col1}_vs_{col2}"] = corr

        return dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:5])

    def detect_trends(self, col: str) -> tuple[bool, list]:
        """Detect if a numeric column has a trend pattern."""
        if col not in self.numeric_cols or len(self.df) < 3:
            return False, []

        try:
            x = np.arange(len(self.df)).reshape(-1, 1)
            y = self.df[col].dropna().values

            if len(y) < 3:
                return False, []

            reg = LinearRegression()
            reg.fit(x[: len(y)], y)
            slope = reg.coef_[0]

            return abs(slope) > 0.01, y.tolist()
        except:
            return False, []

    def predict_trend(self, col: str, periods: int = 5) -> list:
        """Predict future values using linear regression."""
        if col not in self.numeric_cols:
            return []

        try:
            data = self.df[col].dropna()
            if len(data) < 3:
                return []

            x = np.arange(len(data)).reshape(-1, 1)
            y = data.values

            reg = LinearRegression()
            reg.fit(x, y)

            # Predict next periods
            future_x = np.arange(len(data), len(data) + periods).reshape(-1, 1)
            predictions = reg.predict(future_x)

            return predictions.tolist()
        except:
            return []

    def detect_outliers(self, col: str) -> list:
        """Detect outliers using IQR method."""
        if col not in self.numeric_cols:
            return []

        try:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outlier_indices = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)].index.tolist()
            return outlier_indices[:10]  # Return top 10
        except:
            return []

    def suggest_clustering(self) -> dict | None:
        """Suggest clustering if applicable."""
        if len(self.numeric_cols) < 2 or len(self.df) < 10:
            return None

        try:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(self.df[self.numeric_cols[:2]])

            kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
            labels = kmeans.fit_predict(scaled_data)

            return {
                "x_column": self.numeric_cols[0],
                "y_column": self.numeric_cols[1],
                "clusters": labels.tolist(),
            }
        except:
            return None

    def generate_charts(self, dataset_type: DatasetType) -> list[ChartConfig]:
        """Generate 8-12 intelligent charts based on dataset type and analysis."""
        charts = []

        # 1. Distribution of numeric columns (histogram)
        for col in self.numeric_cols[:3]:
            try:
                bins = np.histogram_bin_edges(self.df[col].dropna(), bins=10)
                hist, _ = np.histogram(self.df[col], bins=bins)

                charts.append(
                    ChartConfig(
                        chart_type="histogram",
                        title=f"Distribution of {col}",
                        x_column=col,
                        y_column=None,
                        data={"x": bins[:-1].tolist(), "values": hist.tolist(), "label": col},
                        insight=f"{col} distribution analysis showing frequency patterns",
                        importance_score=75.0,
                        category="distribution",
                    )
                )
            except:
                pass

        # 2. Top categorical values (bar chart)
        for col in self.categorical_cols[:2]:
            try:
                top_values = self.df[col].value_counts().head(10)
                charts.append(
                    ChartConfig(
                        chart_type="bar",
                        title=f"Top values in {col}",
                        x_column=col,
                        y_column="count",
                        data={
                            "x": top_values.index.tolist(),
                            "y": top_values.values.tolist(),
                            "label": col,
                        },
                        insight=f"Most common values in {col} category",
                        importance_score=70.0,
                        category="comparison",
                    )
                )
            except:
                pass

        # 3. Correlations (scatter plots)
        correlations = self.compute_correlations()
        for corr_name, corr_value in list(correlations.items())[:2]:
            try:
                cols = corr_name.split("_vs_")
                if len(cols) == 2:
                    charts.append(
                        ChartConfig(
                            chart_type="scatter",
                            title=f"Correlation: {cols[0]} vs {cols[1]}",
                            x_column=cols[0],
                            y_column=cols[1],
                            data={
                                "x": self.df[cols[0]].tolist(),
                                "y": self.df[cols[1]].tolist(),
                                "label": f"r={corr_value:.2f}",
                            },
                            insight=f"Strong relationship found (correlation: {corr_value:.2f})",
                            importance_score=85.0,
                            category="correlation",
                        )
                    )
            except:
                pass

        # 4. Time series if date column exists
        if self.date_cols and len(self.numeric_cols) > 0:
            try:
                date_col = self.date_cols[0]
                numeric_col = self.numeric_cols[0]

                df_sorted = self.df.copy()
                df_sorted[date_col] = pd.to_datetime(df_sorted[date_col])
                df_sorted = df_sorted.sort_values(date_col).head(30)

                charts.append(
                    ChartConfig(
                        chart_type="line",
                        title=f"{numeric_col} over time",
                        x_column=date_col,
                        y_column=numeric_col,
                        data={
                            "x": df_sorted[date_col].astype(str).tolist(),
                            "y": df_sorted[numeric_col].tolist(),
                            "label": numeric_col,
                        },
                        insight="Time series trend analysis",
                        importance_score=90.0,
                        category="trend",
                    )
                )
            except:
                pass

        # 5. Trend prediction if applicable
        for col in self.numeric_cols[:2]:
            has_trend, trend_data = self.detect_trends(col)
            if has_trend:
                predictions = self.predict_trend(col, periods=6)
                if predictions:
                    charts.append(
                        ChartConfig(
                            chart_type="line",
                            title=f"{col} - Trend & Prediction",
                            x_column="period",
                            y_column=col,
                            data={
                                "x": list(range(len(trend_data) + len(predictions))),
                                "y": trend_data + predictions,
                                "historical_length": len(trend_data),
                                "label": col,
                            },
                            insight=f"Predicted {len(predictions)} future periods based on trend",
                            importance_score=88.0,
                            category="prediction",
                        )
                    )

        # 6. Pie chart for categorical distribution
        if self.categorical_cols:
            try:
                col = self.categorical_cols[0]
                top_cats = self.df[col].value_counts().head(8)

                charts.append(
                    ChartConfig(
                        chart_type="pie",
                        title=f"Distribution: {col}",
                        x_column=col,
                        y_column=None,
                        data={
                            "labels": top_cats.index.tolist(),
                            "values": top_cats.values.tolist(),
                            "label": col,
                        },
                        insight=f"Proportional breakdown of {col}",
                        importance_score=65.0,
                        category="distribution",
                    )
                )
            except:
                pass

        # 7. Clustering visualization if applicable
        clustering = self.suggest_clustering()
        if clustering:
            charts.append(
                ChartConfig(
                    chart_type="scatter",
                    title=f"Clustering: {clustering['x_column']} vs {clustering['y_column']}",
                    x_column=clustering["x_column"],
                    y_column=clustering["y_column"],
                    data={
                        "x": [row for row in self.df[clustering["x_column"]].tolist()],
                        "y": [row for row in self.df[clustering["y_column"]].tolist()],
                        "clusters": clustering["clusters"],
                        "label": "Clusters",
                    },
                    insight="Identified data clusters using k-means algorithm",
                    importance_score=80.0,
                    category="clustering",
                )
            )

        # 8. Summary statistics visualization
        if len(self.numeric_cols) > 0:
            try:
                col = self.numeric_cols[0]
                stats_summary = self.df[col].describe()

                charts.append(
                    ChartConfig(
                        chart_type="bar",
                        title=f"Statistical Summary: {col}",
                        x_column="metric",
                        y_column="value",
                        data={
                            "x": ["count", "mean", "std", "min", "25%", "50%", "75%", "max"],
                            "y": [
                                stats_summary["count"],
                                stats_summary["mean"],
                                stats_summary["std"],
                                stats_summary["min"],
                                stats_summary["25%"],
                                stats_summary["50%"],
                                stats_summary["75%"],
                                stats_summary["max"],
                            ],
                            "label": col,
                        },
                        insight="Key statistical measures for main numeric column",
                        importance_score=72.0,
                        category="distribution",
                    )
                )
            except:
                pass

        # Sort by importance and add IDs
        charts.sort(key=lambda x: x.importance_score, reverse=True)
        for i, chart in enumerate(charts):
            chart.chart_id = f"chart_{i}"

        return charts[:12]  # Return top 12 charts

    def generate_kpis(self, dataset_type: DatasetType) -> list[KPIConfig]:
        """Generate intelligent KPI cards based on dataset type."""
        kpis = []

        # Total records
        kpis.append(
            KPIConfig(
                kpi_id="total_records",
                label="Total Records",
                value=len(self.df),
                unit="rows",
            )
        )

        # Total columns
        kpis.append(
            KPIConfig(
                kpi_id="total_columns",
                label="Total Columns",
                value=len(self.df.columns),
                unit="columns",
            )
        )

        # Missing data percentage
        missing_pct = (self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns))) * 100
        kpis.append(
            KPIConfig(
                kpi_id="data_completeness",
                label="Data Completeness",
                value=f"{100 - missing_pct:.1f}%",
                context=f"{missing_pct:.1f}% missing values",
            )
        )

        # Dataset type
        kpis.append(
            KPIConfig(
                kpi_id="dataset_type",
                label="Dataset Type",
                value=dataset_type.upper(),
            )
        )

        # Average values for numeric columns
        for col in self.numeric_cols[:2]:
            try:
                avg_val = self.df[col].mean()
                kpis.append(
                    KPIConfig(
                        kpi_id=f"avg_{col}",
                        label=f"Average {col}",
                        value=round(avg_val, 2),
                    )
                )
            except:
                pass

        return kpis[:5]  # Return top 5 KPIs


def generate_dashboard(session_id: str, file_ext: str) -> dict:
    """Main orchestration function to generate complete dashboard analysis."""
    try:
        # Load data
        session_path = Path(__file__).parent.parent.parent / "storage" / "sessions" / session_id
        file_path = session_path / "cleaned.csv"
        if not file_path.exists():
            # Try to find original upload
            for f in session_path.glob("*"):
                if f.suffix.lower() in [".csv", ".xlsx", ".xls"]:
                    file_path = f
                    break

        df = load_dataframe(file_path, file_ext)

        # Initialize analyzer
        analyzer = IntelligentAnalyzer(df)
        dataset_type = analyzer.detect_dataset_type()

        # Generate charts and KPIs
        charts = analyzer.generate_charts(dataset_type)
        kpis = analyzer.generate_kpis(dataset_type)

        # Generate AI narrative
        try:
            narrative = generate_ai_narrative(df, dataset_type, charts, analyzer)
        except:
            narrative = f"Dataset Analysis: {dataset_type.upper()} type dataset with {len(df)} records and {len(df.columns)} columns."

        return {
            "session_id": session_id,
            "dataset_type": dataset_type,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "charts": [c.to_dict() for c in charts],
            "kpis": [k.to_dict() for k in kpis],
            "narrative": narrative,
        }
    except Exception as e:
        raise Exception(f"Dashboard generation failed: {str(e)}")


def generate_ai_narrative(df: pd.DataFrame, dataset_type: str, charts: list[ChartConfig], analyzer: IntelligentAnalyzer) -> str:
    """Generate AI-powered narrative using Gemini."""
    try:
        # Prepare context
        top_charts = charts[:3]
        correlations = analyzer.compute_correlations()

        context = f"""
        Dataset Type: {dataset_type}
        Total Records: {len(df)}
        Total Columns: {len(df.columns)}
        
        Top Charts:
        {', '.join([c.insight for c in top_charts])}
        
        Key Correlations:
        {', '.join([f'{k}: {v:.2f}' for k, v in list(correlations.items())[:3]])}
        """

        prompt = f"""
        Analyze this dataset and provide a professional executive summary:
        {context}
        
        Please provide:
        1. Two-sentence dataset type description
        2. Three bullet points on the most important findings
        3. One actionable recommendation or prediction
        
        Keep it concise, professional, and data-driven.
        """

        narrative = claude_client.get_gemini_response(prompt)
        return narrative.strip()
    except Exception as e:
        return f"Analysis of {dataset_type} dataset with {len(df)} records."


def create_excel_dashboard(
    session_id: str,
    selected_chart_ids: list[str],
    selected_kpi_ids: list[str],
) -> Path:
    """Create professional Excel dashboard with selected charts and KPIs."""
    try:
        # Load session data
        session_path = Path(__file__).parent.parent.parent / "storage" / "sessions" / session_id

        # Find data file
        file_path = session_path / "cleaned.csv"
        if not file_path.exists():
            for f in session_path.glob("*"):
                if f.suffix.lower() in [".csv", ".xlsx", ".xls"]:
                    file_path = f
                    break

        file_ext = file_path.suffix.lstrip(".").lower()

        # Generate all charts
        dashboard_data = generate_dashboard(session_id, file_ext)
        all_charts = {c["chart_id"]: c for c in dashboard_data["charts"]}
        all_kpis = {k["kpi_id"]: k for k in dashboard_data["kpis"]}

        # Filter by selection
        selected_charts = [all_charts[cid] for cid in selected_chart_ids if cid in all_charts]
        selected_kpis = [all_kpis[kid] for kid in selected_kpi_ids if kid in all_kpis]

        # Load data
        df = load_dataframe(file_path, file_ext)

        # Create workbook
        wb = Workbook()
        if "Sheet" in wb.sheetnames:
            wb.remove(wb["Sheet"])

        # Styles
        header_fill = PatternFill(start_color="1F4788", end_color="1F4788", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=12)
        title_font = Font(bold=True, size=14, color="1F4788")
        border = Border(
            left=Side(style="thin"),
            right=Side(style="thin"),
            top=Side(style="thin"),
            bottom=Side(style="thin"),
        )
        kpi_fill = PatternFill(start_color="E3F2FD", end_color="E3F2FD", fill_type="solid")

        # Sheet 1: Data
        ws_data = wb.create_sheet("Data", 0)
        for col_idx, col_name in enumerate(df.columns, 1):
            cell = ws_data.cell(1, col_idx)
            cell.value = col_name
            cell.font = header_font
            cell.fill = header_fill
            ws_data.column_dimensions[get_column_letter(col_idx)].width = 18

        for row_idx, (_, row) in enumerate(df.iterrows(), 2):
            for col_idx, value in enumerate(row, 1):
                cell = ws_data.cell(row_idx, col_idx)
                cell.value = value
                cell.border = border

        ws_data.freeze_panes = "A2"

        # Sheet 2: Summary
        ws_summary = wb.create_sheet("Summary", 1)
        ws_summary.merge_cells("A1:D1")
        ws_summary["A1"] = "Dataset Summary"
        ws_summary["A1"].font = title_font

        row = 3
        for col in df.columns:
            ws_summary[f"A{row}"] = col
            ws_summary[f"B{row}"] = str(df[col].dtype)
            ws_summary[f"C{row}"] = df[col].nunique()
            row += 1

        # Sheet 3: Dashboard
        ws_dash = wb.create_sheet("Dashboard", 2)
        ws_dash["A1"] = f"Dashboard - {session_id[:12]}"
        ws_dash["A1"].font = title_font
        ws_dash["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

        # KPI boxes
        row = 4
        for kpi in selected_kpis:
            ws_dash[f"A{row}"] = kpi["label"]
            ws_dash[f"B{row}"] = str(kpi["value"])
            ws_dash[f"A{row}"].font = Font(bold=True)
            ws_dash[f"B{row}"].fill = kpi_fill
            row += 2

        # Save
        output_path = session_path / "dashboard.xlsx"
        wb.save(str(output_path))

        return output_path

    except Exception as e:
        raise Exception(f"Excel dashboard creation failed: {str(e)}")
