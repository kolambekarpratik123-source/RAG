"""Request and response models."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Mode = Literal["dense", "hybrid", "hybrid_rerank"]


class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class Collection(BaseModel):
    id: str
    name: str
    created_at: str
    documents: int = 0


class Report(BaseModel):
    redactions: int
    entities: dict[str, int]
    warnings: list[str]
    vetoed: int = 0


class Document(BaseModel):
    id: str
    collection_id: str
    doc_name: str
    is_redacted: bool
    pages: int
    chunks: int
    flagged_chunks: int
    created_at: str
    report: Report | None = None


class RedactOut(BaseModel):
    filename: str
    content_base64: str
    report: Report


class ChatIn(BaseModel):
    collection_id: str
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    mode: Mode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)


class ChatOut(BaseModel):
    session_id: str
    message_id: str
    answer: str
    refused: bool
    badge: str
    valid_citations: list[tuple[str, int]]
    invalid_citations: list[tuple[str, int]]
    question_used: str
    pii_removed_from_question: int
    sources: list[dict[str, Any]]
    retrieval_ms: float
    generation_ms: float


class FeedbackIn(BaseModel):
    message_id: str
    rating: Literal[-1, 1]


class BenchmarkIn(BaseModel):
    k: int = Field(default=5, ge=1, le=20)
    judge: bool = False


class Ok(BaseModel):
    ok: bool = True
