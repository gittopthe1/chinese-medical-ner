"""Build an auditable, zero-pickle hybrid RAG index (TF-IDF + BM25 + Dense + Entity Graph)."""
from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from .document_parser import ALLOWED_EXTENSIONS, TEXT_EXTENSIONS, chunk_document, parse_document
from .entity_graph import build_entity_graph
from .knowledge_state import knowledge_lock
from .vector_store import (
    SimpleBM25,
    build_bm25_tokens,
    load_safe_index,
    passage_fingerprint,
    save_safe_index,
    sync_lancedb_if_configured,
)


def chunks(text: str, size: int = 450, overlap: int = 80):
    """Yield (start, chunk_text) pairs while preserving parent-child compatibility."""
    for item in chunk_document(text, size=size, overlap=overlap):
        yield item["char_start"], item["text"]


def read_sources(source_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(source_dir).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("documents")
    if not isinstance(entries, list):
        raise ValueError("manifest.json 的 documents 必须是数组")

    overlay_path = root / "user_manifest.json"
    overlay = json.loads(overlay_path.read_text(encoding="utf-8")) if overlay_path.exists() else {}
    uploads = overlay.get("documents", [])
    disabled = overlay.get("disabled_builtin_ids", [])
    if not isinstance(uploads, list) or not isinstance(disabled, list) or any(not isinstance(x, str) for x in disabled):
        raise ValueError("用户清单格式无效")

    combined_entries = [dict(e, origin="builtin") for e in entries if e.get("id") not in disabled] + [
        dict(e, origin="uploaded") for e in uploads
    ]
    seen: set[str] = set()
    records: list[dict[str, Any]] = []

    for entry in combined_entries:
        doc_id = entry.get("id")
        relative = entry.get("file")
        if not isinstance(doc_id, str) or not doc_id or doc_id in seen:
            raise ValueError(f"无效或重复的文档 id: {doc_id}")
        seen.add(doc_id)
        if not isinstance(relative, str):
            raise ValueError("file 必须是相对路径")
        path = (root / relative).resolve()
        suffix = path.suffix.lower()
        if not path.is_relative_to(root) or suffix not in ALLOWED_EXTENSIONS:
            raise ValueError(f"只允许知识库内的 .txt、.md、.pdf 或 .docx 文档: {relative}")
        max_bytes = 2_000_000 if suffix in TEXT_EXTENSIONS else 20_000_000
        if path.stat().st_size > max_bytes:
            raise ValueError(f"文档超过大小限制: {relative}")
        content = parse_document(path)
        if not content:
            raise ValueError(f"文档为空: {relative}")
        if not isinstance(entry.get("title"), str) or not entry["title"].strip():
            raise ValueError(f"缺少文档标题: {relative}")
        records.append(
            {
                "id": doc_id,
                "origin": entry["origin"],
                "file": relative,
                "title": entry["title"],
                "source_url": entry.get("source_url") or "",
                "version": str(entry.get("version") or ""),
                "updated_at": str(entry.get("updated_at") or ""),
                "sha256": sha256(content.encode("utf-8")).hexdigest(),
                "content": content,
            }
        )
    return records


def build_index(
    source_dir: str | Path,
    output: str | Path,
    chunk_size: int = 450,
    overlap: int = 80,
    semantic_model: str | Path | None = None,
    extract_entities: bool = False,
) -> dict[str, Any]:
    with knowledge_lock(str(Path(output).resolve())):
        return _build_index(source_dir, output, chunk_size, overlap, semantic_model, extract_entities)


def _cached_dense_by_hash(output: str | Path, semantic_meta: dict[str, Any]) -> dict[str, np.ndarray]:
    target = Path(output)
    if not target.is_file():
        return {}
    try:
        old = load_safe_index(target)
    except Exception:
        return {}
    old_sem = old.get("semantic") or {}
    if (
        "dense_matrix" not in old
        or old_sem.get("revision") != semantic_meta.get("revision")
        or old_sem.get("pooling") != semantic_meta.get("pooling")
    ):
        return {}
    hashes = old.get("passage_hashes") or [passage_fingerprint(p) for p in old.get("passages", [])]
    dense = old["dense_matrix"]
    if len(hashes) != len(dense):
        return {}
    return {h: dense[i] for i, h in enumerate(hashes)}


def _build_index(
    source_dir: str | Path,
    output: str | Path,
    chunk_size: int,
    overlap: int,
    semantic_model: str | Path | None,
    extract_entities: bool = False,
) -> dict[str, Any]:
    docs = read_sources(source_dir)
    passages: list[dict[str, Any]] = []
    for doc in docs:
        for n, item in enumerate(chunk_document(doc["content"], size=chunk_size, overlap=overlap)):
            passages.append(
                {
                    "id": f"{doc['id']}:{n}",
                    "document_id": doc["id"],
                    "title": doc["title"],
                    "file": doc["file"],
                    "source_url": doc["source_url"],
                    "version": doc["version"],
                    "updated_at": doc["updated_at"],
                    "char_start": item["char_start"],
                    "char_end": item["char_end"],
                    "section_path": item["section_path"],
                    "page": item["page"],
                    "parent_start": item["parent_start"],
                    "parent_end": item["parent_end"],
                    "parent_text": item["parent_text"],
                    "text": item["text"],
                }
            )

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True, lowercase=True)
    search_texts = [p["title"] + "\n" + p["text"] for p in passages]
    if search_texts:
        matrix = vectorizer.fit_transform(search_texts)
    else:
        vectorizer = None
        matrix = csr_matrix((0, 0))

    bm25_tokens = build_bm25_tokens(passages) if passages else []
    bm25 = SimpleBM25(bm25_tokens) if passages else None

    ner_fn = None
    if extract_entities and passages:
        try:
            from app.common import infer

            ner_fn = infer
        except Exception:
            ner_fn = None
    entity_graph = build_entity_graph(passages, ner_fn=ner_fn)
    passage_hashes = [passage_fingerprint(p) for p in passages]

    artifact: dict[str, Any] = {
        "documents": [{k: v for k, v in doc.items() if k != "content"} for doc in docs],
        "passages": passages,
        "vectorizer": vectorizer,
        "matrix": matrix,
        "bm25_tokens": bm25_tokens,
        "bm25": bm25,
        "entity_graph": entity_graph,
        "passage_hashes": passage_hashes,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "schema_version": 3,
    }

    if semantic_model and search_texts:
        from .semantic import embed, metadata

        sem_meta = metadata(semantic_model)
        reusable = _cached_dense_by_hash(output, sem_meta)
        missing_indices = [i for i, h in enumerate(passage_hashes) if h not in reusable]
        if not missing_indices:
            dense = np.stack([reusable[h] for h in passage_hashes]).astype(np.float32)
        else:
            missing_texts = [search_texts[i] for i in missing_indices]
            computed = embed(missing_texts, semantic_model)
            dim = computed.shape[1]
            dense = np.empty((len(search_texts), dim), dtype=np.float32)
            for idx_pos, idx_global in enumerate(missing_indices):
                dense[idx_global] = computed[idx_pos]
            for i, h in enumerate(passage_hashes):
                if h in reusable:
                    dense[i] = reusable[h]
        artifact["dense_matrix"] = dense
        artifact["semantic"] = sem_meta

    save_safe_index(artifact, output)
    sync_lancedb_if_configured(artifact)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default="knowledge")
    parser.add_argument("--output", default="outputs/rag_index.joblib")
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--semantic-model", default=os.environ.get("RAG_EMBEDDING_DIR", "models/bge-small-zh-v1.5"))
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--extract-entities", action="store_true")
    args = parser.parse_args()
    semantic = None if args.lexical_only or not Path(args.semantic_model, "config.json").exists() else args.semantic_model
    result = build_index(
        args.source_dir,
        args.output,
        args.chunk_size,
        args.overlap,
        semantic_model=semantic,
        extract_entities=args.extract_entities,
    )
    print(f"已索引 {len(result['documents'])} 份文档、{len(result['passages'])} 个片段：{args.output}")


if __name__ == "__main__":
    main()
