# Analyst Assistant

Monorepo skeleton: **Next.js 14** (`frontend`) + **FastAPI** (`backend`). Feature logic is added in later steps.

## Prerequisites

- Node.js 18+
- Python 3.11+

## Setup

1. Copy `backend/.env.example` to `backend/.env` and set `GEMINI_API_KEY` for Gemini (used by the backend).
2. Backend:

   ```bash
   cd backend
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn main:app --reload
   ```

3. Frontend (new terminal):

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

4. Open [http://localhost:3000](http://localhost:3000). API: [http://localhost:8000/docs](http://localhost:8000/docs).
