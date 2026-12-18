"""Glue for NER entity extraction and local hybrid RAG."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from hashlib import sha256
from typing import Any

from src.rag import answer_stream, answer_with_context, load_index
from src.safety import scrub_phi
from src.user_state import read_guarded

from .common import infer


def _knowledge_digest(index: dict[str, Any]) -> str:
    return sha256(
        json.dumps([(d["id"], d["sha256"], d["version"]) for d in index["documents"]], ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()[:16]


def _extract_entities_safe(question: str) -> list[dict[str, Any]]:
    try:
        return infer(question)["entities"]
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        return []


@read_guarded
def ask(
    question: str,
    top_k: int = 3,
    mode: str = "extractive",
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    index = load_index(
        os.environ.get("RAG_INDEX", "outputs/rag_index.joblib"),
        os.environ.get("KNOWLEDGE_DIR", "knowledge"),
    )
    query_text = scrub_phi(question)["text"] if os.environ.get("SCRUB_PHI", "1") == "1" else question
    entities = _extract_entities_safe(query_text)
    result = answer_with_context(
        query_text,
        index,
        history=history,
        top_k=top_k,
        mode=mode,
        entities=entities,
    )
    result["recognized_entities"] = entities
    result["knowledge_version"] = _knowledge_digest(index)
    return result


@read_guarded
def ask_stream(
    question: str,
    top_k: int = 3,
    mode: str = "extractive",
    history: list[dict[str, Any]] | None = None,
) -> Iterator[dict[str, Any]]:
    index = load_index(
        os.environ.get("RAG_INDEX", "outputs/rag_index.joblib"),
        os.environ.get("KNOWLEDGE_DIR", "knowledge"),
    )
    query_text = scrub_phi(question)["text"] if os.environ.get("SCRUB_PHI", "1") == "1" else question
    entities = _extract_entities_safe(query_text)
    kv = _knowledge_digest(index)
    for event in answer_stream(query_text, index, history=history, top_k=top_k, mode=mode, entities=entities):
        if event["type"] == "final":
            event["payload"]["recognized_entities"] = entities
            event["payload"]["knowledge_version"] = kv
        yield event
