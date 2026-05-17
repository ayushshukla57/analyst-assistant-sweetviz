"""
Analyst Assistant — FastAPI application entry point.
Routers and services are wired here; feature logic is implemented in later steps.
"""

from pathlib import Path

from dotenv import load_dotenv

# Load backend/.env before any code reads os.environ (e.g. Anthropic client).
load_dotenv(Path(__file__).resolve().parent / ".env")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers import chat, clean, dashboard, download, insights, report, upload

app = FastAPI(
    title="Analyst Assistant API",
    description="Backend for dataset upload, cleaning, insights, dashboards, and reports.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://localhost:3002", "http://localhost:3003"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router, prefix="/api", tags=["upload"])
app.include_router(clean.router, prefix="/api", tags=["clean"])
app.include_router(insights.router, prefix="/api", tags=["insights"])
app.include_router(dashboard.router, prefix="/api", tags=["dashboard"])
app.include_router(report.router, prefix="/api", tags=["report"])
app.include_router(chat.router, prefix="/api", tags=["chat"])
app.include_router(download.router, prefix="/api", tags=["download"])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
