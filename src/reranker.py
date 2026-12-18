"""Optional Stage-2 cross-encoder reranker (BGE-Reranker-v2-M3 / Qwen3-Reranker)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

RERANKER_LOCK = Lock()


@lru_cache(maxsize=2)
def _load_reranker(model_dir: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    root = Path(model_dir)
    if not root.is_dir() or not (root / "config.json").is_file():
        raise FileNotFoundError(f"重排模型不存在：{root}")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(root, local_files_only=True).eval().to("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return tokenizer, model


def reranker_available(model_dir: str | Path | None = None) -> Path | None:
    target = Path(model_dir or os.environ.get("RAG_RERANKER_DIR", "models/bge-reranker-v2-m3"))
    if (target / "config.json").is_file() and (
        (target / "model.safetensors").is_file() or (target / "pytorch_model.bin").is_file()
    ):
        return target
    return None


def rerank(
    query: str,
    passages: list[str],
    model_dir: str | Path | None = None,
    max_length: int = 512,
) -> list[float] | None:
    """Return sigmoid relevance probabilities in [0, 1] for each passage, or None if unavailable."""
    resolved = reranker_available(model_dir)
    if resolved is None or not passages:
        return None
    import torch

    tokenizer, model = _load_reranker(str(resolved.resolve()))
    scores: list[float] = []
    with RERANKER_LOCK, torch.inference_mode():
        for start in range(0, len(passages), 8):
            batch_texts = passages[start : start + 8]
            inputs = tokenizer(
                [query] * len(batch_texts),
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**inputs).logits.view(-1).float()
            probs = torch.sigmoid(logits).cpu().numpy()
            scores.extend(float(x) for x in np.atleast_1d(probs))
    return scores
