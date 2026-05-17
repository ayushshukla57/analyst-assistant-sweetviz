"""GET /api/download/{session_id}/{file_type} — download generated files."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter()

SESSIONS_DIR = Path(__file__).resolve().parent.parent / "storage" / "sessions"


@router.get("/download/{session_id}/{file_type}")
def download_file(session_id: str, file_type: str) -> FileResponse:
    session_path = SESSIONS_DIR / session_id
    if not session_path.is_dir():
        raise HTTPException(status_code=404, detail="Session not found.")

    if file_type == "cleaned_csv":
        path = session_path / "cleaned.csv"
        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Cleaned CSV not found. Run cleaning for this session first.",
            )
        return FileResponse(
            path,
            media_type="text/csv",
            filename="cleaned.csv",
        )

    if file_type == "excel_dashboard":
        path = session_path / "dashboard.xlsx"
        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Dashboard Excel not found. Generate dashboard for this session first.",
            )
        return FileResponse(
            path,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename="dashboard.xlsx",
        )

    raise HTTPException(status_code=400, detail="Unsupported download type.")
