"""Persistent, single-user local RAG conversations (no cloud service)."""
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from threading import RLock
from uuid import UUID, uuid4
from src.user_state import guarded

INIT_LOCK=RLock()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connection(db_path=None):
    # Serialize first-open migrations and WAL setup within the Gradio process.
    with INIT_LOCK:
        return _open_connection(db_path)


def _open_connection(db_path=None):
    path = Path(db_path or os.environ.get("CHAT_HISTORY_DB", "outputs/chat_history.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        if connection.execute("PRAGMA journal_mode").fetchone()[0].lower()!="wal":
            connection.execute("PRAGMA journal_mode = WAL")
        if connection.execute("PRAGMA user_version").fetchone()[0] < 2:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
            )""")
            connection.execute("""CREATE TABLE IF NOT EXISTS turns (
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
            )""")
            columns = {r[1] for r in connection.execute("PRAGMA table_info(conversations)")}
            if "favorite" not in columns:
                connection.execute("ALTER TABLE conversations ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0")
            columns = {r[1] for r in connection.execute("PRAGMA table_info(turns)")}
            additions = {"request_id": "TEXT", "feedback": "INTEGER NOT NULL DEFAULT 0",
                         "feedback_comment": "TEXT NOT NULL DEFAULT ''",
                         "retrieval_question": "TEXT NOT NULL DEFAULT ''",
                         "context_used": "INTEGER NOT NULL DEFAULT 0"}
            for name, sql_type in additions.items():
                if name not in columns:
                    connection.execute(f"ALTER TABLE turns ADD COLUMN {name} {sql_type}")
            connection.execute("CREATE INDEX IF NOT EXISTS turns_conversation ON turns(conversation_id, id)")
            connection.execute("CREATE INDEX IF NOT EXISTS conversations_updated ON conversations(updated_at DESC)")
            connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS turns_request ON turns(request_id) WHERE request_id IS NOT NULL")
            connection.execute("PRAGMA user_version = 2")
            connection.commit()
    except Exception:
        connection.close()
        raise
    return connection


def _valid_id(value):
    try:
        return str(UUID(value)) == value
    except (ValueError, AttributeError, TypeError):
        return False


@guarded
def save_turn(question, result, *, conversation_id=None, mode_requested="extractive",
              top_k=3, knowledge_version="", request_id=None, create_if_missing=False, db_path=None):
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
                existing = conn.execute("SELECT conversation_id, question FROM turns WHERE request_id=?", (request_id,)).fetchone()
                if existing:
                    if existing["question"] != question:
                        raise ValueError("重复保存编号对应的问题不一致")
                    return existing["conversation_id"]
            if conversation_id:
                found = conn.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone()
                if not found and not create_if_missing:
                    # A stale browser identifier (e.g., after deleting a conversation) starts anew.
                    conversation_id = None
            if not conversation_id or not conn.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone():
                conversation_id = conversation_id or str(uuid4())
                title = question.strip().replace("\n", " ")[:64]
                conn.execute("INSERT INTO conversations (id,title,created_at,updated_at) VALUES (?, ?, ?, ?)",
                             (conversation_id, title, stamp, stamp))
            conn.execute("""INSERT INTO turns
                (conversation_id, question, answer, status, mode_requested, mode_used,
                 top_k, sources_json, knowledge_version, created_at, request_id, retrieval_question, context_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (conversation_id, question, result["answer"], result["status"],
                 mode_requested, result["mode_used"], int(top_k),
                 json.dumps(result.get("sources", []), ensure_ascii=False), knowledge_version, stamp,
                 request_id, result.get("retrieval_question", question), int(result.get("context_used", False))))
            conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (stamp, conversation_id))
    return conversation_id


@guarded
def list_conversations(search="", limit=50, db_path=None, offset=0, favorites_only=False):
    if not isinstance(search, str):
        raise ValueError("搜索词必须是文本")
    # LIKE wildcards are escaped so searches match the literal phrase typed by the user.
    term = "%" + search.strip()[:100].replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    with closing(_connection(db_path)) as conn:
        rows = conn.execute("""SELECT c.id, c.title, c.created_at, c.updated_at, c.favorite,
            (SELECT COUNT(*) FROM turns t WHERE t.conversation_id=c.id) AS turn_count
            FROM conversations c
            WHERE (? = '%' OR c.title LIKE ? ESCAPE '\\' OR EXISTS (
                SELECT 1 FROM turns t WHERE t.conversation_id=c.id
                AND (t.question LIKE ? ESCAPE '\\' OR t.answer LIKE ? ESCAPE '\\')))
            AND (? = 0 OR c.favorite = 1)
            ORDER BY c.favorite DESC, c.updated_at DESC, c.rowid DESC LIMIT ? OFFSET ?""",
            (term, term, term, term, int(favorites_only), max(1, min(int(limit), 200)), max(0,int(offset)))).fetchall()
    return [dict(row) for row in rows]


@guarded
def get_conversation(conversation_id, db_path=None):
    if not _valid_id(conversation_id):
        return None
    with closing(_connection(db_path)) as conn:
        row = conn.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if not row:
            return None
        turns = conn.execute("SELECT * FROM turns WHERE conversation_id=? ORDER BY id",
                             (conversation_id,)).fetchall()
    record = dict(row)
    record["turns"] = []
    for turn in turns:
        item = dict(turn)
        item.pop("sources_json")
        item["sources"] = json.loads(turn["sources_json"])
        record["turns"].append(item)
    return record


@guarded
def delete_conversation(conversation_id, db_path=None):
    if not _valid_id(conversation_id):
        return False
    with closing(_connection(db_path)) as conn:
        with conn:
            deleted = conn.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)).rowcount
    return deleted == 1


@guarded
def rename_conversation(conversation_id, title, db_path=None):
    if not _valid_id(conversation_id) or not isinstance(title, str) or not title.strip() or len(title.strip()) > 64:
        raise ValueError("请选择会话，并输入 1–64 字的标题")
    with closing(_connection(db_path)) as conn:
        with conn:
            return conn.execute("UPDATE conversations SET title=? WHERE id=?", (title.strip(), conversation_id)).rowcount == 1


@guarded
def set_favorite(conversation_id, favorite, db_path=None):
    if not _valid_id(conversation_id):
        raise ValueError("请选择会话")
    with closing(_connection(db_path)) as conn:
        with conn:
            return conn.execute("UPDATE conversations SET favorite=? WHERE id=?", (int(bool(favorite)), conversation_id)).rowcount == 1


@guarded
def set_feedback(turn_id, rating, comment="", db_path=None):
    if rating not in (-1,0,1) or not isinstance(comment,str) or len(comment)>1000:
        raise ValueError("反馈无效，说明最多 1000 字")
    with closing(_connection(db_path)) as conn:
        with conn:
            return conn.execute("UPDATE turns SET feedback=?,feedback_comment=? WHERE id=?",
                                (rating, comment, int(turn_id))).rowcount == 1
