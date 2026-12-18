"""Offline dense embeddings supporting BGE-small/large, BGE-M3, and Qwen3-Embedding."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
QWEN3_QUERY_PREFIX = "Instruct: Given a query, retrieve relevant passages that answer the query\nQuery: "
QUERY_PREFIX = BGE_ZH_QUERY_PREFIX  # Backward-compatible constant
ENCODER_LOCK = Lock()


def _detect_profile(model_dir: Path) -> dict[str, Any]:
    name = model_dir.name.lower()
    prov_path = model_dir / "provenance.json"
    repo = ""
    if prov_path.is_file():
        try:
            repo = str(json.loads(prov_path.read_text(encoding="utf-8")).get("repo", "")).lower()
        except (OSError, ValueError):
            repo = ""

    combined = f"{name} {repo}"
    if "qwen3-embedding" in combined or "qwen3" in combined:
        return {"family": "qwen3-embedding", "pooling": "last_token", "query_prefix": QWEN3_QUERY_PREFIX, "max_length": 4096}
    if "bge-m3" in combined:
        return {"family": "bge-m3", "pooling": "cls", "query_prefix": "", "max_length": 4096}
    return {"family": "bge-zh", "pooling": "cls", "query_prefix": BGE_ZH_QUERY_PREFIX, "max_length": 512}


@lru_cache(maxsize=2)
def encoder(model_dir: str | Path) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"语义模型不存在：{root}")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    model = AutoModel.from_pretrained(root, local_files_only=True).eval()
    device = "cuda" if torch.cuda.is_available() and os.environ.get("RAG_DEVICE", "cpu") == "cuda" else "cpu"
    model = model.to(device)
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    return tokenizer, model, _detect_profile(root)


def _pool(outputs: Any, attention_mask: Any, pooling: str) -> Any:
    import torch

    hidden = outputs.last_hidden_state
    if pooling == "last_token":
        seq_len = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[batch_idx, seq_len.clamp_min(0)]
    return hidden[:, 0]


@lru_cache(maxsize=512)
def _cached_vectors(model_dir: str, texts: tuple[str, ...], query: bool) -> np.ndarray:
    import torch

    tokenizer, model, profile = encoder(model_dir)
    device = next(model.parameters()).device
    vectors = []
    prefix = profile["query_prefix"] if query else ""
    max_len = min(int(profile["max_length"]), getattr(model.config, "max_position_embeddings", 512) or 512)

    with ENCODER_LOCK, torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch = [prefix + t for t in texts[start : start + 16]] if prefix else list(texts[start : start + 16])
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            outputs = model(**inputs)
            pooled = _pool(outputs, inputs["attention_mask"], profile["pooling"])
            normed = torch.nn.functional.normalize(pooled.float(), p=2, dim=1).cpu().numpy()
            vectors.append(normed)
    return np.concatenate(vectors).astype(np.float32)


def embed(texts: list[str] | tuple[str, ...], model_dir: str | Path, query: bool = False) -> np.ndarray:
    if not texts:
        return np.empty((0, 512), dtype=np.float32)
    return _cached_vectors(str(Path(model_dir).resolve()), tuple(texts), bool(query)).copy()


def metadata(model_dir: str | Path) -> dict[str, Any]:
    root = Path(model_dir)
    prov_path = root / "provenance.json"
    data = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {"revision": "local"}
    profile = _detect_profile(root)
    return {
        **data,
        "directory": str(root),
        "family": profile["family"],
        "pooling": f"{profile['pooling']} L2 normalized",
        "query_prefix": profile["query_prefix"],
    }


def retrieval_state(index: dict[str, Any]) -> dict[str, Any]:
    requested = os.environ.get("RAG_RETRIEVAL", "auto")
    if requested not in ("auto", "lexical", "hybrid"):
        raise ValueError("RAG_RETRIEVAL 必须为 auto、lexical 或 hybrid")
    model_dir = os.environ.get(
        "RAG_EMBEDDING_DIR",
        index.get("semantic", {}).get("directory", "models/bge-small-zh-v1.5"),
    )
    available = "dense_matrix" in index and Path(model_dir, "config.json").exists()
    if available and metadata(model_dir).get("revision") != index["semantic"].get("revision"):
        raise ValueError("语义模型版本与索引不一致，请重新建立索引")
    if requested == "hybrid" and not available:
        raise FileNotFoundError("混合检索需要本地语义模型和带向量的索引，请运行 python -m src.rag_index")
    return {
        "requested": requested,
        "used": "hybrid" if available and requested != "lexical" else "lexical",
        "model_dir": model_dir,
        "revision": index.get("semantic", {}).get("revision", ""),
    }
