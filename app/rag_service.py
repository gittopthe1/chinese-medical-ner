from src.user_state import guarded
"""Glue for existing NER model and the independent local document index."""
import os
from hashlib import sha256
import json
from .common import infer
from src.rag import answer_with_context, load_index


@guarded
def ask(question, top_k=3, mode="extractive", history=None):
    index = load_index(os.environ.get("RAG_INDEX", "outputs/rag_index.joblib"),
                       os.environ.get("KNOWLEDGE_DIR", "knowledge"))
    try:
        entities = infer(question)["entities"]
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        entities = []
    result = answer_with_context(question, index, history=history, top_k=top_k, mode=mode, entities=entities)
    result["recognized_entities"] = entities
    result["knowledge_version"] = sha256(json.dumps(
        [(d["id"], d["sha256"], d["version"]) for d in index["documents"]],
        ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return result

