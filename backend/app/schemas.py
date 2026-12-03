"""Pydantic request and response schemas for the FastAPI layer."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AuditIssue(BaseModel):
    """Single detected CSV finding, explanation, and corresponding Pandas fix."""

    title: str
    severity: str = "medium"
    category: str = "data_error"
    column: Optional[str] = None
    affected_count: Optional[int] = None
    missing_percentage: Optional[float] = None
    why_detected: str = ""
    description: str
    rule_applied: str = ""
    pandas_command: str = ""


class RetrievedRule(BaseModel):
    """Cleaning rule retrieved via ChromaDB RAG or keyword fallback."""

    rule_id: str
    title: str
    content: str


class UploadResponse(BaseModel):
    """Response payload returned after uploading and auditing a CSV file."""

    filename: str
    row_count: int
    column_count: int
    columns: list[str]
    dtypes: dict[str, str]
    preview: list[dict[str, Any]]
    audit_stats: dict[str, Any]
    retrieved_rules: list[RetrievedRule]
    retrieval_mode: str
    ai_mode: str
    warning: Optional[str] = None
    summary: str
    issues: list[AuditIssue]
    full_cleaning_script: str
    report_markdown: str


class ChatMessageItem(BaseModel):
    """Single historical chat turn for follow-up question context."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Request payload for asking a question about the active dataset."""

    question: str = Field(..., min_length=1, description="Natural-language data question")
    history: Optional[list[ChatMessageItem]] = Field(
        default=None,
        description="Optional recent chat turns for follow-up context",
    )


class ChatResponse(BaseModel):
    """Response payload returned by the conversational Pandas analyst."""

    answer: str
    executed_code: list[str] = Field(default_factory=list)
    filename: str


class HealthResponse(BaseModel):
    """Service health and dataset readiness status."""

    status: str
    has_active_dataset: bool
    active_filename: Optional[str] = None
    api_key_configured: bool
