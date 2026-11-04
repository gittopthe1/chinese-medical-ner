from src.user_state import guarded
"""Chat orchestration keeps unsaved answers in the browser session for retry."""
import sqlite3
from uuid import uuid4

from .history import get_conversation, save_turn
from .rag_service import ask

STORAGE_ERRORS = (sqlite3.Error, OSError, ValueError)


@guarded
def persist_pending(entries):
    remaining = list(entries or [])
    while remaining:
        entry = remaining[0]
        try:
            save_turn(entry["question"],entry["result"],
                      conversation_id=entry["conversation_id"],create_if_missing=True,
                      request_id=entry["request_id"],mode_requested=entry["mode"],
                      top_k=entry["top_k"],knowledge_version=entry["result"].get("knowledge_version",""))
        except STORAGE_ERRORS as exc:
            return remaining, f"有 {len(remaining)} 轮尚未写入本机，请保留页面并点“重试保存”。原因：{exc}"
        remaining.pop(0)
    return [], "所有问答已保存在本机。"


@guarded
def respond(question, mode, top_k, conversation_id, messages=None, pending=None):
    visible = list(messages or [])
    queued = list(pending or [])
    if not isinstance(question,str) or not question.strip() or len(question)>1000:
        return {"question":question,"messages":visible,"pending":queued,"conversation_id":conversation_id,
                "sources":[],"notice":"请输入 1–1000 字的问题。"}
    cid = conversation_id or str(uuid4())
    if not visible and conversation_id:
        try:
            record = get_conversation(conversation_id)
            if record:
                for t in record["turns"]:
                    visible += [{"role":"user","content":t["question"]},
                                {"role":"assistant","content":t["answer"]}]
        except STORAGE_ERRORS:
            pass  # Retrieval and answering remain available without the archive.
    try:
        result = ask(question,int(top_k),mode,history=visible[-12:])
        if result.get("warning"):
            result["answer"] += "\n\n" + result["warning"]
        if result["mode_used"]=="ollama":
            result["answer"] += "\n\n本地模型草稿需对照证据人工核查。"
    except Exception as exc:
        result = {"answer":f"问答失败：{exc}","status":"error","mode_used":"none","sources":[]}
    visible += [{"role":"user","content":question},{"role":"assistant","content":result["answer"]}]
    queued.append({"question":question,"result":result,"conversation_id":cid,
                   "request_id":str(uuid4()),"mode":mode,"top_k":int(top_k)})
    queued, notice = persist_pending(queued)
    if result.get("context_used"):
        notice += f" 本轮按“{result['retrieval_question']}”重新检索。"
    return {"question":"","messages":visible,"pending":queued,"conversation_id":cid,
            "sources":result.get("sources",[]),"notice":notice}
