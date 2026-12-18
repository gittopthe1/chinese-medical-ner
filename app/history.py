"""Persistent, single-user local RAG conversations (SQLite WAL + read/write locking)."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import UUID, uuid4

from src.user_state import guarded, read_guarded

INIT_LOCK = RLock()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    with INIT_LOCK:
        return _open_connection(db_path)


def _open_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or os.environ.get("CHAT_HISTORY_DB", "outputs/chat_history.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        if connection.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
            connection.execute("PRAGMA journal_mode = WAL")
        if connection.execute("PRAGMA user_version").fetchone()[0] < 2:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    status TEXT NOT NULL,
                    mode_requested TEXT NOT NULL,
                    mode_used TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    sources_json TEXT NOT NULL,
                    knowledge_version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            columns = {r[1] for r in connection.execute("PRAGMA table_info(conversations)")}
            if "favorite" not in columns:
                connection.execute("ALTER TABLE conversations ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0")
            columns = {r[1] for r in connection.execute("PRAGMA table_info(turns)")}
            additions = {
                "request_id": "TEXT",
                "feedback": "INTEGER NOT NULL DEFAULT 0",
                "feedback_comment": "TEXT NOT NULL DEFAULT ''",
                "retrieval_question": "TEXT NOT NULL DEFAULT ''",
                "context_used": "INTEGER NOT NULL DEFAULT 0",
            }
            for name, sql_type in additions.items():
                if name not in columns:
                    connection.execute(f"ALTER TABLE turns ADD COLUMN {name} {sql_type}")
            connection.execute("CREATE INDEX IF NOT EXISTS turns_conversation ON turns(conversation_id, id)")
            connection.execute("CREATE INDEX IF NOT EXISTS conversations_updated ON conversations(updated_at DESC)")
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS turns_request ON turns(request_id) WHERE request_id IS NOT NULL"
            )
            connection.execute("PRAGMA user_version = 2")
            connection.commit()
    except Exception:
        connection.close()
        raise
    return connection


def _valid_id(value: Any) -> bool:
    try:
        return str(UUID(value)) == value
    except (ValueError, AttributeError, TypeError):
        return False


@guarded
def save_turn(
    question: str,
    result: dict[str, Any],
    *,
    conversation_id: str | None = None,
    mode_requested: str = "extractive",
    top_k: int = 3,
    knowledge_version: str = "",
    request_id: str | None = None,
    create_if_missing: bool = False,
    db_path: str | Path | None = None,
) -> str:
    """Save the answer and its evidence atomically; create a conversation if needed."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空")
    if conversation_id and not _valid_id(conversation_id):
        raise ValueError("会话编号无效")
    stamp = _now()
    with closing(_connection(db_path)) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if request_id:
                existing = conn.execute(
                    "SELECT conversation_id, question FROM turns WHERE request_id=?", (request_id,)
                ).fetchone()
                if existing:
                    if existing["question"] != question:
                        raise ValueError("重复保存编号对应的问题不一致")
                    return existing["conversation_id"]
            if conversation_id:
                found = conn.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone()
                if not found and not create_if_missing:
                    conversation_id = None
            if (
                not conversation_id
                or not conn.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone()
            ):
                conversation_id = conversation_id or str(uuid4())
                title = question.strip().replace("\n", " ")[:64]
                conn.execute(
                    "INSERT INTO conversations (id,title,created_at,updated_at) VALUES (?, ?, ?, ?)",
                    (conversation_id, title, stamp, stamp),
                )
            conn.execute(
                """INSERT INTO turns
                (conversation_id, question, answer, status, mode_requested, mode_used,
                 top_k, sources_json, knowledge_version, created_at, request_id, retrieval_question, context_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    conversation_id,
                    question,
                    result["answer"],
                    result["status"],
                    mode_requested,
                    result["mode_used"],
                    int(top_k),
                    json.dumps(result.get("sources", []), ensure_ascii=False),
                    knowledge_version,
                    stamp,
                    request_id,
                    result.get("retrieval_question", question),
                    int(result.get("context_used", False)),
                ),
            )
            conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (stamp, conversation_id))
    return conversation_id


@read_guarded
def list_conversations(
    search: str = "",
    limit: int = 50,
    db_path: str | Path | None = None,
    offset: int = 0,
    favorites_only: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(search, str):
        raise ValueError("搜索词必须是文本")
    term = "%" + search.strip()[:100].replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    with closing(_connection(db_path)) as conn:
        rows = conn.execute(
            """SELECT c.id, c.title, c.created_at, c.updated_at, c.favorite,
            (SELECT COUNT(*) FROM turns t WHERE t.conversation_id=c.id) AS turn_count
            FROM conversations c
            WHERE (? = '%' OR c.title LIKE ? ESCAPE '\\' OR EXISTS (
                SELECT 1 FROM turns t WHERE t.conversation_id=c.id
                AND (t.question LIKE ? ESCAPE '\\' OR t.answer LIKE ? ESCAPE '\\')))
            AND (? = 0 OR c.favorite = 1)
            ORDER BY c.favorite DESC, c.updated_at DESC, c.rowid DESC LIMIT ? OFFSET ?""",
            (term, term, term, term, int(favorites_only), max(1, min(int(limit), 200)), max(0, int(offset))),
        ).fetchall()
    return [dict(row) for row in rows]


@read_guarded
def get_conversation(conversation_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    if not _valid_id(conversation_id):
        return None
    with closing(_connection(db_path)) as conn:
        row = conn.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if not row:
            return None
        turns = conn.execute("SELECT * FROM turns WHERE conversation_id=? ORDER BY id", (conversation_id,)).fetchall()
    record = dict(row)
    record["turns"] = []
    for turn in turns:
        item = dict(turn)
        item.pop("sources_json")
        item["sources"] = json.loads(turn["sources_json"])
        record["turns"].append(item)
    return record


@guarded
def delete_conversation(conversation_id: str, db_path: str | Path | None = None) -> bool:
    if not _valid_id(conversation_id):
        return False
    with closing(_connection(db_path)) as conn:
        with conn:
            deleted = conn.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)).rowcount
    return deleted == 1


@guarded
def rename_conversation(conversation_id: str, title: str, db_path: str | Path | None = None) -> bool:
    if not _valid_id(conversation_id) or not isinstance(title, str) or not title.strip() or len(title.strip()) > 64:
        raise ValueError("请选择会话，并输入 1–64 字的标题")
    with closing(_connection(db_path)) as conn:
        with conn:
            return conn.execute("UPDATE conversations SET title=? WHERE id=?", (title.strip(), conversation_id)).rowcount == 1


@guarded
def set_favorite(conversation_id: str, favorite: bool, db_path: str | Path | None = None) -> bool:
    if not _valid_id(conversation_id):
        raise ValueError("请选择会话")
    with closing(_connection(db_path)) as conn:
        with conn:
            return conn.execute("UPDATE conversations SET favorite=? WHERE id=?", (int(bool(favorite)), conversation_id)).rowcount == 1


@guarded
def set_feedback(turn_id: int, rating: int, comment: str = "", db_path: str | Path | None = None) -> bool:
    if rating not in (-1, 0, 1) or not isinstance(comment, str) or len(comment) > 1000:
        raise ValueError("反馈无效，说明最多 1000 字")
    with closing(_connection(db_path)) as conn:
        with conn:
            return (
                conn.execute(
                    "UPDATE turns SET feedback=?,feedback_comment=? WHERE id=?",
                    (rating, comment, int(turn_id)),
                ).rowcount
                == 1
            )
