"""POST /api/insights — insights generation with AI enrichment."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from models.schemas import (
    CategoricalStats,
    ColumnStatistics,
    CorrelationPair,
    InsightRequest,
    InsightResponse,
    NumericStats,
)
from services.insight_engine import generate_insights

router = APIRouter()


@router.post("/insights", response_model=InsightResponse)
def get_insights(body: InsightRequest) -> InsightResponse:
    """
    Generate insights for a dataset session.
    Loads cleaned.csv if available, else original upload.
    Computes statistics and uses Gemini API for AI-powered insights.
    """
    try:
        payload = generate_insights(body.session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Insights generation failed: {e}",
        ) from e

    # Convert statistics to ColumnStatistics model
    statistics = []
    for stat in payload.get("statistics", []):
        numeric_stats = None
        categorical_stats = None
        
        if stat["column_type"] == "numeric" and stat["numeric_stats"]:
            ns = stat["numeric_stats"]
            numeric_stats = NumericStats(
                mean=ns.get("mean"),
                median=ns.get("median"),
                min=ns.get("min"),
                max=ns.get("max"),
                std_dev=ns.get("std_dev"),
                count=ns.get("count", 0),
            )
        elif stat["column_type"] == "categorical" and stat["categorical_stats"]:
            cs = stat["categorical_stats"]
            categorical_stats = CategoricalStats(
                unique_count=cs.get("unique_count", 0),
                top_5_values=cs.get("top_5_values", []),
            )
        
        statistics.append(
            ColumnStatistics(
                column=stat["column"],
                column_type=stat["column_type"],
                numeric_stats=numeric_stats,
                categorical_stats=categorical_stats,
            )
        )

    # Convert correlations to CorrelationPair model
    correlations = [
        CorrelationPair(
            column1=corr["column1"],
            column2=corr["column2"],
            correlation=corr["correlation"],
        )
        for corr in payload.get("correlations", [])
    ]

    return InsightResponse(
        session_id=payload["session_id"],
        dataset_summary=payload.get("dataset_summary", ""),
        insights=payload.get("insights", []),
        suggested_questions=payload.get("suggested_questions", []),
        statistics=statistics,
        correlations=correlations,
    )
