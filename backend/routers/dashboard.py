"""POST /api/dashboard — dashboard configuration with charts and KPIs."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from models.schemas import Chart, ChartData, DashboardRequest, DashboardResponse, KPI
from services.chart_builder import create_excel_dashboard, generate_dashboard
from services.insight_engine import resolve_session_file
from services.data_profiler import load_dataframe

router = APIRouter()


@router.post("/dashboard", response_model=DashboardResponse)
def get_dashboard(body: DashboardRequest) -> DashboardResponse:
    """
    Generate dashboard with KPIs and charts for a dataset session.
    Loads cleaned.csv if available, else original upload.
    Uses Gemini API for chart recommendations with rule-based fallback.
    """
    try:
        file_path = resolve_session_file(body.session_id)
        ext = file_path.suffix.lstrip(".")
        df = load_dataframe(file_path, ext)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load dataset: {e}",
        ) from e

    try:
        payload = generate_dashboard(df)
        # Also create Excel dashboard for download
        try:
            create_excel_dashboard(df, body.session_id)
        except Exception as e:
            print(f"Warning: Excel dashboard creation failed: {e}")
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Dashboard generation failed: {e}",
        ) from e

    # Convert KPIs to KPI model
    kpis = [
        KPI(
            label=kpi["label"],
            value=kpi["value"],
            unit=kpi.get("unit", ""),
            context=kpi.get("context", ""),
        )
        for kpi in payload.get("kpis", [])
    ]

    # Convert charts to Chart model
    charts = []
    for chart_data in payload.get("charts", []):
        data = chart_data.get("data", {})
        
        # Keep data as dict if it's already in the right format
        if isinstance(data, dict):
            chart_data_obj = data
        else:
            chart_data_obj = {}
        
        charts.append(
            Chart(
                chart_type=chart_data["chart_type"],
                title=chart_data.get("title", "Chart"),
                insight=chart_data.get("insight", ""),
                x_column=chart_data.get("x_column"),
                y_column=chart_data.get("y_column"),
                data=chart_data_obj,
            )
        )

    return DashboardResponse(
        session_id=body.session_id,
        total_rows=payload["total_rows"],
        total_columns=payload["total_columns"],
        kpis=kpis,
        charts=charts,
    )
