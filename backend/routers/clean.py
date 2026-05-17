"""POST /api/clean — run cleaning pipeline for a session."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from models.schemas import CleanRequest, CleanResponse, CleaningStepResult
from services.data_cleaner import run_cleaning

router = APIRouter()


@router.post("/clean", response_model=CleanResponse)
def clean_dataset(request: Request, body: CleanRequest) -> CleanResponse:
    base = str(request.base_url).rstrip("/")
    download_url = f"{base}/api/download/{body.session_id}/cleaned_csv"

    try:
        payload = run_cleaning(body.session_id, download_url=download_url)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Cleaning failed: {e}",
        ) from e

    steps: list[CleaningStepResult] = []
    for row in payload["cleaning_steps"]:
        steps.append(
            CleaningStepResult(
                column=str(row.get("column", "")),
                issue=str(row.get("issue", "")),
                action=str(row.get("action", "")),
                reason=str(row.get("reason", "") or ""),
                beginner_explanation=str(row.get("beginner_explanation", "") or ""),
                rows_affected=int(row.get("rows_affected", 0) or 0),
            )
        )
    return CleanResponse(
        session_id=payload["session_id"],
        cleaning_steps=steps,
        data_quality_score=payload["data_quality_score"],
        original_rows=payload["original_rows"],
        cleaned_rows=payload["cleaned_rows"],
        columns_cleaned=payload["columns_cleaned"],
        download_url=payload["download_url"],
    )
