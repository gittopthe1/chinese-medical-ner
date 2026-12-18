"""Safe, zero-pickle hybrid vector + BM25 + entity-graph RAG index storage (plus optional LanceDB)."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import tempfile
import warnings
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.sparse import load_npz, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from .ontology import expand_medical_terms

SCHEMA_VERSION = 3


@lru_cache(maxsize=1)
def _get_jieba():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import jieba

        jieba.setLogLevel(logging.WARNING)
        return jieba
    except ImportError:
        return None


def tokenize_zh_medical(text: str) -> list[str]:
    """Segment Chinese medical text with jieba when installed, falling back to bigrams/words."""
    clean = text.strip().lower()
    if not clean:
        return []
    jieba = _get_jieba()
    if jieba is not None:
        tokens = [
            tok.strip()
            for tok in jieba.cut(clean)
            if tok.strip() and not re.fullmatch(r"[\s，。！？、；：“”‘’（）()]+", tok)
        ]
        if tokens:
            return tokens
    return re.findall(r"[a-z0-9_.-]+|[\u4e00-\u9fff]", clean)


class SimpleBM25:
    """Dependency-light, deterministic BM25 scorer compatible with rank_bm25."""

    def __init__(self, tokenized_corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus_size = len(tokenized_corpus)
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[dict[str, int]] = []
        self.doc_len: list[int] = []
        df: dict[str, int] = {}
        for doc in tokenized_corpus:
            self.doc_len.append(len(doc))
            freqs: dict[str, int] = {}
            for tok in doc:
                freqs[tok] = freqs.get(tok, 0) + 1
            self.doc_freqs.append(freqs)
            for tok in freqs:
                df[tok] = df.get(tok, 0) + 1
        self.avgdl = sum(self.doc_len) / self.corpus_size if self.corpus_size else 1.0
        self.idf = {
            tok: float(np.log((self.corpus_size - count + 0.5) / (count + 0.5) + 1.0))
            for tok, count in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        if not self.corpus_size or not query_tokens:
            return scores
        for tok in query_tokens:
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for idx, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(tok, 0)
                if tf:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_len[idx] / self.avgdl))
                    scores[idx] += idf * (tf * (self.k1 + 1.0) / denom)
        return scores


def reconstruct_vectorizer(vocab_payload: dict[str, Any] | None) -> TfidfVectorizer | None:
    if not vocab_payload:
        return None
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=tuple(vocab_payload["ngram_range"]),
        sublinear_tf=bool(vocab_payload["sublinear_tf"]),
        lowercase=bool(vocab_payload["lowercase"]),
    )
    vectorizer.vocabulary_ = {k: int(v) for k, v in vocab_payload["vocabulary"].items()}
    vectorizer.idf_ = np.asarray(vocab_payload["idf"], dtype=np.float64)
    return vectorizer


def serialize_vectorizer(vectorizer: TfidfVectorizer | None) -> dict[str, Any] | None:
    if vectorizer is None:
        return None
    return {
        "ngram_range": list(vectorizer.ngram_range),
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "lowercase": bool(vectorizer.lowercase),
        "vocabulary": {str(k): int(v) for k, v in vectorizer.vocabulary_.items()},
        "idf": [float(x) for x in vectorizer.idf_],
    }


def passage_fingerprint(passage: dict[str, Any]) -> str:
    body = f"{passage.get('title', '')}\n{passage.get('text', '')}"
    return sha256(body.encode("utf-8")).hexdigest()


def save_safe_index(artifact: dict[str, Any], target: str | Path) -> None:
    """Persist index atomically as a zero-pickle ZIP archive (JSON + NPZ + NPY)."""
    dest = Path(target)
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "format": "cmeee-rag-safe-v3",
        "documents": artifact["documents"],
        "passages": artifact["passages"],
        "chunk_size": artifact["chunk_size"],
        "overlap": artifact["overlap"],
        "vectorizer": serialize_vectorizer(artifact.get("vectorizer")),
        "bm25_tokens": artifact.get("bm25_tokens", []),
        "entity_graph": artifact.get("entity_graph", {}),
        "semantic": artifact.get("semantic"),
        "passage_hashes": artifact.get("passage_hashes", []),
    }
    fd, tmp_path = tempfile.mkstemp(prefix=dest.name + ".", suffix=".tmp", dir=dest.parent)
    os.close(fd)
    try:
        with ZipFile(tmp_path, "w", compression=ZIP_DEFLATED, compresslevel=3) as zf:
            zf.writestr("meta.json", json.dumps(meta, ensure_ascii=False))
            sparse_buf = io.BytesIO()
            save_npz(sparse_buf, artifact["matrix"], compressed=False)
            zf.writestr("matrix.npz", sparse_buf.getvalue())
            if "dense_matrix" in artifact and artifact["dense_matrix"] is not None:
                dense_buf = io.BytesIO()
                np.save(dense_buf, np.asarray(artifact["dense_matrix"], dtype=np.float32), allow_pickle=False)
                zf.writestr("dense.npy", dense_buf.getvalue())
        os.replace(tmp_path, dest)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def load_safe_index(path: str | Path) -> dict[str, Any]:
    """Load safe ZIP index without pickle; falls back cleanly to legacy joblib only if explicitly needed."""
    target = Path(path)
    try:
        with ZipFile(target, "r") as zf:
            names = set(zf.namelist())
            if "meta.json" not in names or "matrix.npz" not in names:
                raise ValueError("索引归档缺少必要组件")
            meta = json.loads(zf.read("meta.json").decode("utf-8"))
            if meta.get("format") != "cmeee-rag-safe-v3":
                raise ValueError("不支持的索引格式")
            matrix = load_npz(io.BytesIO(zf.read("matrix.npz")))
            artifact: dict[str, Any] = {
                "documents": meta["documents"],
                "passages": meta["passages"],
                "vectorizer": reconstruct_vectorizer(meta.get("vectorizer")),
                "matrix": matrix,
                "chunk_size": meta["chunk_size"],
                "overlap": meta["overlap"],
                "schema_version": meta.get("schema_version", SCHEMA_VERSION),
                "bm25_tokens": meta.get("bm25_tokens") or [tokenize_zh_medical(p["title"] + "\n" + p["text"]) for p in meta["passages"]],
                "entity_graph": meta.get("entity_graph", {}),
                "passage_hashes": meta.get("passage_hashes", []),
            }
            artifact["bm25"] = SimpleBM25(artifact["bm25_tokens"]) if artifact["passages"] else None
            if "dense.npy" in names:
                artifact["dense_matrix"] = np.load(io.BytesIO(zf.read("dense.npy")), allow_pickle=False)
            if meta.get("semantic"):
                artifact["semantic"] = meta["semantic"]
            return artifact
    except Exception as zip_exc:
        # Check if file is a legacy joblib artifact from v1.x (only when safe zip fails with BadZipFile)
        from zipfile import BadZipFile

        if isinstance(zip_exc, BadZipFile):
            import joblib

            legacy = joblib.load(target)
            if isinstance(legacy, dict) and "passages" in legacy and "documents" in legacy:
                legacy.setdefault(
                    "bm25_tokens",
                    [tokenize_zh_medical(p["title"] + "\n" + p["text"]) for p in legacy["passages"]],
                )
                legacy["bm25"] = SimpleBM25(legacy["bm25_tokens"]) if legacy["passages"] else None
                return legacy
        raise zip_exc


def build_bm25_tokens(passages: list[dict[str, Any]]) -> list[list[str]]:
    tokens_list: list[list[str]] = []
    for p in passages:
        expanded = expand_medical_terms(p["text"])
        full = p["title"] + "\n" + p["text"] + (" " + " ".join(expanded) if expanded else "")
        tokens_list.append(tokenize_zh_medical(full))
    return tokens_list


def sync_lancedb_if_configured(artifact: dict[str, Any], lancedb_dir: str | Path | None = None) -> str | None:
    """Optional LanceDB sync when VECTOR_STORE=lancedb and lancedb is installed."""
    if os.environ.get("VECTOR_STORE", "").lower() != "lancedb":
        return None
    if "dense_matrix" not in artifact or not artifact["passages"]:
        return None
    try:
        import lancedb
    except ImportError:
        return None
    db_path = Path(lancedb_dir or os.environ.get("LANCEDB_DIR", "outputs/lancedb"))
    db_path.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(db_path))
    rows = []
    for p, vec in zip(artifact["passages"], artifact["dense_matrix"], strict=True):
        rows.append(
            {
                "id": p["id"],
                "document_id": p["document_id"],
                "title": p["title"],
                "text": p["text"],
                "section_path": p.get("section_path", ""),
                "vector": vec.tolist(),
            }
        )
    db.create_table("passages", data=rows, mode="overwrite")
    return str(db_path)
