"""POST /api/upload — multipart file upload and profiling."""

from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from models.schemas import ColumnInfo, UploadResponse
from services.data_profiler import profile_file

router = APIRouter()

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
SESSIONS_DIR = Path(__file__).resolve().parent.parent / "storage" / "sessions"


def _safe_filename(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^\w.\-]", "_", base, flags=re.UNICODE)
    if not base or base in {".", ".."}:
        return "upload"
    return base[:200]


def _extension(filename: str) -> str:
    return Path(filename).suffix.lower()


@router.post("/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)) -> UploadResponse:
    client_filename = file.filename or ""
    if not client_filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    ext = _extension(client_filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Upload a CSV (.csv) or Excel (.xlsx, .xls) file.",
        )

    session_id = str(uuid.uuid4())
    session_path = SESSIONS_DIR / session_id
    session_path.mkdir(parents=True, exist_ok=True)

    stored_name = f"upload{ext}"
    dest_path = session_path / stored_name

    try:
        size = 0
        with dest_path.open("wb") as buffer:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                buffer.write(chunk)
    except OSError as e:
        shutil.rmtree(session_path, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Could not save file: {e}") from e
    finally:
        await file.close()

    if size == 0:
        shutil.rmtree(session_path, ignore_errors=True)
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        profile = profile_file(dest_path, ext)
    except ValueError as e:
        shutil.rmtree(session_path, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        shutil.rmtree(session_path, ignore_errors=True)
        raise HTTPException(
            status_code=422,
            detail="The file could not be read. It may be corrupted or not a valid table.",
        ) from e

    column_models = [ColumnInfo(**c) for c in profile["column_info"]]

    return UploadResponse(
        session_id=session_id,
        filename=_safe_filename(client_filename),
        rows=profile["rows"],
        columns=profile["columns"],
        column_info=column_models,
        preview_rows=profile["preview_rows"],
    )
