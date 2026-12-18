"""Pydantic v2 API schemas for FastAPI /api/v1 endpoints."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    labels: list[str] | None = None
    include_scores: bool = False
    include_ontology: bool = False
    scrub_phi: bool = False


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=5)
    mode: Literal["extractive", "ollama"] = "extractive"
    history: list[dict[str, Any]] = Field(default_factory=list)


class ReviewSaveRequest(BaseModel):
    proposal: list[dict[str, Any]]
    note: str = Field(default="", max_length=2000)
    expected_revision: str | None = None
    mark_reviewed: bool = True


class ActiveLearningExportRequest(BaseModel):
    output_path: str = "outputs/active_learning_train.json"
    exclude_paths: list[str] = Field(default_factory=lambda: ["data/CMeEE_dev.json"])
