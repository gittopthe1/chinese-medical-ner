"""Chat orchestration with synchronous & streaming modes plus retryable persistence."""
from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

from src.safety import scrub_phi
from src.user_state import guarded

from .history import get_conversation, save_turn
from .rag_service import ask, ask_stream

STORAGE_ERRORS = (sqlite3.Error, OSError, ValueError)


@guarded
def persist_pending(entries: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], str]:
    remaining = list(entries or [])
    while remaining:
        entry = remaining[0]
        try:
            save_turn(
                entry["question"],
                entry["result"],
                conversation_id=entry["conversation_id"],
                create_if_missing=True,
                request_id=entry["request_id"],
                mode_requested=entry["mode"],
                top_k=entry["top_k"],
                knowledge_version=entry["result"].get("knowledge_version", ""),
            )
        except STORAGE_ERRORS as exc:
            return remaining, f"有 {len(remaining)} 轮尚未写入本机，请保留页面并点“重试保存”。原因：{exc}"
        remaining.pop(0)
    return [], "所有问答已保存在本机。"


def _load_visible_messages(conversation_id: str | None, messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    visible = list(messages or [])
    if not visible and conversation_id:
        try:
            record = get_conversation(conversation_id)
            if record:
                for t in record["turns"]:
                    visible += [
                        {"role": "user", "content": t["question"]},
                        {"role": "assistant", "content": t["answer"]},
                    ]
        except STORAGE_ERRORS:
            pass
    return visible


def _finalize_answer(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("warning"):
        result["answer"] += "\n\n" + result["warning"]
    if result.get("mode_used") == "ollama":
        result["answer"] += "\n\n本地模型草稿需对照证据人工核查。"
    return result


@guarded
def respond(
    question: str,
    mode: str,
    top_k: int,
    conversation_id: str | None,
    messages: list[dict[str, Any]] | None = None,
    pending: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    visible = _load_visible_messages(conversation_id, messages)
    queued = list(pending or [])
    if not isinstance(question, str) or not question.strip() or len(question) > 1000:
        return {
            "question": question,
            "messages": visible,
            "pending": queued,
            "conversation_id": conversation_id,
            "sources": [],
            "notice": "请输入 1–1000 字的问题。",
        }

    stored_question = scrub_phi(question)["text"] if os.environ.get("SCRUB_PHI", "1") == "1" else question
    cid = conversation_id or str(uuid4())
    try:
        result = _finalize_answer(ask(question, int(top_k), mode, history=visible[-12:]))
    except Exception as exc:
        result = {"answer": f"问答失败：{exc}", "status": "error", "mode_used": "none", "sources": []}

    visible += [{"role": "user", "content": stored_question}, {"role": "assistant", "content": result["answer"]}]
    queued.append(
        {
            "question": stored_question,
            "result": result,
            "conversation_id": cid,
            "request_id": str(uuid4()),
            "mode": mode,
            "top_k": int(top_k),
        }
    )
    queued, notice = persist_pending(queued)
    if result.get("context_used"):
        notice += f" 本轮按“{result['retrieval_question']}”重新检索。"
    return {
        "question": "",
        "messages": visible,
        "pending": queued,
        "conversation_id": cid,
        "sources": result.get("sources", []),
        "notice": notice,
    }


def respond_stream(
    question: str,
    mode: str,
    top_k: int,
    conversation_id: str | None,
    messages: list[dict[str, Any]] | None = None,
    pending: list[dict[str, Any]] | None = None,
) -> Iterator[dict[str, Any]]:
    """Streaming variant for Gradio UI: yields intermediate assistant tokens, then persists atomically."""
    visible = _load_visible_messages(conversation_id, messages)
    queued = list(pending or [])
    if not isinstance(question, str) or not question.strip() or len(question) > 1000:
        yield {
            "question": question,
            "messages": visible,
            "pending": queued,
            "conversation_id": conversation_id,
            "sources": [],
            "notice": "请输入 1–1000 字的问题。",
        }
        return

    stored_question = scrub_phi(question)["text"] if os.environ.get("SCRUB_PHI", "1") == "1" else question
    cid = conversation_id or str(uuid4())
    partial = ""
    final_result: dict[str, Any] | None = None

    try:
        for event in ask_stream(question, int(top_k), mode, history=visible[-12:]):
            if event["type"] == "delta":
                partial += event["delta"]
                yield {
                    "question": "",
                    "messages": visible
                    + [{"role": "user", "content": stored_question}, {"role": "assistant", "content": partial}],
                    "pending": queued,
                    "conversation_id": cid,
                    "sources": [],
                    "notice": "正在生成回答…",
                }
            elif event["type"] == "final":
                final_result = _finalize_answer(event["payload"])
    except Exception as exc:
        final_result = {"answer": f"问答失败：{exc}", "status": "error", "mode_used": "none", "sources": []}

    assert final_result is not None
    visible += [{"role": "user", "content": stored_question}, {"role": "assistant", "content": final_result["answer"]}]
    queued.append(
        {
            "question": stored_question,
            "result": final_result,
            "conversation_id": cid,
            "request_id": str(uuid4()),
            "mode": mode,
            "top_k": int(top_k),
        }
    )
    queued, notice = persist_pending(queued)
    if final_result.get("context_used"):
        notice += f" 本轮按“{final_result['retrieval_question']}”重新检索。"
    yield {
        "question": "",
        "messages": visible,
        "pending": queued,
        "conversation_id": cid,
        "sources": final_result.get("sources", []),
        "notice": notice,
    }
