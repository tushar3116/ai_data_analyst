"""FastAPI application setup, CORS configuration, and API endpoints."""

from __future__ import annotations

import io
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    UploadResponse,
)
from backend.app.state import append_chat_turn, get_active_session, set_active_dataframe
from modal.services.analyst_agent import ask_dataframe_question
from modal.services.csv_auditor import audit_dataframe
from modal.services.llm_provider import is_api_key_configured

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

frontend_url = os.getenv("FRONTEND_URL", "http://localhost:5173").strip().rstrip("/")
allowed_origins = list(
    {
        frontend_url,
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    }
)

app = FastAPI(
    title="AI Data Analyst API",
    description="CSV Auditor (RAG + Gemini) and Conversational Pandas DataFrame Analyst",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_cell(value: Any) -> Any:
    """Convert Pandas/NumPy scalar values into JSON-serializable primitives."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _build_preview_rows(df: pd.DataFrame, limit: int = 20) -> list[dict[str, Any]]:
    """Return the first `limit` rows formatted safely for JSON responses."""
    head_df = df.head(limit)
    rows: list[dict[str, Any]] = []
    for record in head_df.to_dict(orient="records"):
        rows.append({str(k): _sanitize_cell(v) for k, v in record.items()})
    return rows


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes with UTF-8 / Latin-1 encoding fallback."""
    if not raw_bytes.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            if df.empty and len(df.columns) == 0:
                raise HTTPException(status_code=400, detail="CSV file contains no columns or data.")
            return df
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise HTTPException(status_code=400, detail="CSV file contains no parseable data.") from exc
        except pd.errors.ParserError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

    raise HTTPException(status_code=400, detail="Could not decode CSV file encoding.")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health and active dataset status."""
    session = get_active_session()
    return HealthResponse(
        status="ok",
        has_active_dataset=session is not None,
        active_filename=session.filename if session else None,
        api_key_configured=is_api_key_configured(),
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_csv(file: UploadFile = File(...)) -> UploadResponse:
    """Upload a CSV file, store it in session state, and run the CSV audit."""
    filename = file.filename or "dataset.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    df = _read_csv_bytes(raw_bytes)
    set_active_dataframe(df, filename=filename)

    audit_result = audit_dataframe(df)
    preview = _build_preview_rows(df, limit=20)
    audit_stats = audit_result["audit_stats"]

    return UploadResponse(
        filename=filename,
        row_count=audit_stats["row_count"],
        column_count=audit_stats["column_count"],
        columns=audit_stats["columns"],
        dtypes=audit_stats["dtypes"],
        preview=preview,
        audit_stats=audit_stats,
        retrieved_rules=audit_result["retrieved_rules"],
        retrieval_mode=audit_result["retrieval_mode"],
        ai_mode=audit_result["ai_mode"],
        warning=audit_result["warning"],
        summary=audit_result["summary"],
        issues=audit_result["issues"],
        full_cleaning_script=audit_result["full_cleaning_script"],
        report_markdown=audit_result["report_markdown"],
    )


@app.post("/chat", response_model=ChatResponse)
def chat_with_dataset(payload: ChatRequest) -> ChatResponse:
    """Answer natural-language questions about the active uploaded CSV dataset."""
    session = get_active_session()
    if session is None:
        raise HTTPException(
            status_code=400,
            detail="No CSV dataset is currently loaded. Please upload a CSV file first.",
        )

    history = (
        [item.model_dump() for item in payload.history]
        if payload.history is not None
        else session.chat_history
    )

    try:
        result = ask_dataframe_question(
            df=session.df,
            question=payload.question,
            history=history,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to analyze dataset: {exc}",
        ) from exc

    append_chat_turn(payload.question, result["answer"])

    return ChatResponse(
        answer=result["answer"],
        executed_code=result["executed_code"],
        filename=session.filename,
    )
