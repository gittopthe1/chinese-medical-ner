"""Model loading and thread-safe NER inference (PyTorch, ONNX INT8, Candidate, Hybrid, GLiNER)."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

import torch
from transformers import AutoTokenizer

from src.active_learning import record_uncertainty
from src.model import load_model
from src.ner_fusion import add_candidate_departments
from src.ontology import canonicalize
from src.pipeline import predict_text
from src.safety import scrub_phi

LOAD_LOCK = RLock()
INFERENCE_LOCK = LOAD_LOCK  # Backward-compatible export name

_VALID_BACKENDS = ("auto", "candidate", "neural", "hybrid_dep", "onnx", "gliner")


@lru_cache(maxsize=1)
def resources() -> tuple[Any, ...]:
    with LOAD_LOCK:
        backend = os.environ.get("MODEL_BACKEND", "auto")
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"MODEL_BACKEND 必须是 {', '.join(_VALID_BACKENDS)} 之一")

        candidate_path = os.environ.get("CANDIDATE_MODEL", "outputs/candidate_baseline.joblib")
        if backend in ("auto", "candidate") and Path(candidate_path).exists():
            import joblib

            return ("candidate", joblib.load(candidate_path))
        if backend == "candidate":
            raise FileNotFoundError("未找到候选分类模型，请运行 python -m src.candidate_baseline")

        if backend == "gliner":
            from src.gliner_backend import load_gliner_model

            return ("gliner", load_gliner_model())

        path = Path(os.environ.get("MODEL_DIR", "outputs/best"))
        run_meta = {}
        if (path / "run.json").is_file():
            try:
                run_meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                run_meta = {}

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        onnx_int8 = path / "model.int8.onnx"
        onnx_fp32 = path / "model.onnx"
        use_onnx = backend == "onnx" or (
            backend == "auto" and (onnx_int8.is_file() or onnx_fp32.is_file())
        ) or (backend == "neural" and os.environ.get("USE_ONNX", "0") == "1" and (onnx_int8.is_file() or onnx_fp32.is_file()))

        if use_onnx:
            from src.export_onnx import OnnxSpanWrapper

            onnx_file = onnx_int8 if onnx_int8.is_file() else onnx_fp32
            if not onnx_file.is_file():
                raise FileNotFoundError(f"未找到 ONNX 模型文件：{onnx_file}")
            wrapper = OnnxSpanWrapper(onnx_file, num_threads=min(4, os.cpu_count() or 1))
            return ("onnx", wrapper, tokenizer, "cpu", run_meta)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        neural = ("neural", load_model(path, device), tokenizer, device, run_meta)
        if backend == "hybrid_dep":
            if not Path(candidate_path).exists():
                raise FileNotFoundError("实验性科室融合需要候选模型文件")
            import joblib

            return ("hybrid_dep", neural[1], tokenizer, device, run_meta, joblib.load(candidate_path))
        return neural


def model_status() -> dict[str, Any]:
    with LOAD_LOCK:
        loaded = resources()
    kind = loaded[0]
    run_meta = loaded[4] if kind in ("neural", "hybrid_dep", "onnx") and len(loaded) > 4 else {}
    return {
        "backend_requested": os.environ.get("MODEL_BACKEND", "auto"),
        "backend_loaded": kind,
        "device": str(loaded[3]) if kind in ("neural", "hybrid_dep", "onnx") else "cpu",
        "experimental": kind == "hybrid_dep",
        "threshold_file": os.environ.get("NER_THRESHOLDS", ""),
        "architecture": run_meta.get("architecture", "legacy_gp" if kind in ("neural", "hybrid_dep") else kind),
        "tokenization_mode": run_meta.get("tokenization_mode", "char"),
    }


def _candidate_infer(saved: dict[str, Any], text: str, include_scores: bool = False) -> dict[str, Any]:
    import numpy as np

    from src.candidate_baseline import feature
    from src.dictionary_baseline import predict

    candidates = predict(saved["trie"], text)
    if not candidates:
        return {"text": text, "entities": []}
    features = [feature(text, candidate, saved["counts"]) for candidate in candidates]
    matrix = saved["vectorizer"].transform(features)
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    probabilities = saved["classifier"].predict_proba(matrix)[:, 1]
    entities = []
    for (kind, a, b), p in zip(candidates, probabilities, strict=True):
        if p >= 0.5:
            item: dict[str, Any] = {"text": text[a : b + 1], "type": kind, "start": a, "end": b}
            if include_scores:
                item["confidence"] = round(float(p), 4)
            entities.append(item)
    return {"text": text, "entities": entities}


def _read_thresholds() -> float | dict[str, float]:
    if not os.environ.get("NER_THRESHOLDS"):
        return 0.0
    path = Path(os.environ["NER_THRESHOLDS"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("units") != "logit" or not isinstance(payload.get("thresholds"), dict):
        raise ValueError("阈值配置须包含 logit 单位和 thresholds 字典")
    return payload["thresholds"]


def infer(text: str) -> dict[str, Any]:
    return _infer(text, include_scores=False, include_ontology=False)


def infer_detailed(
    text: str,
    labels: list[str] | None = None,
    include_scores: bool = True,
    include_ontology: bool = True,
    redact_phi: bool = False,
) -> dict[str, Any]:
    result = _infer(
        text,
        labels=labels,
        include_scores=include_scores,
        include_ontology=include_ontology,
        redact_phi=redact_phi,
    )
    result["uncertainty"] = record_uncertainty(result["entities"])
    return result


def _infer(
    text: str,
    labels: list[str] | None = None,
    include_scores: bool = False,
    include_ontology: bool = False,
    redact_phi: bool = False,
) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入非空文本")
    if len(text) > 10000:
        raise ValueError("最多输入 10000 个字符")

    phi_info = None
    working_text = text
    if redact_phi:
        phi_info = scrub_phi(text)
        working_text = phi_info["text"]

    loaded = resources()
    kind = loaded[0]

    if kind == "gliner":
        from src.gliner_backend import predict_gliner

        result = predict_gliner(loaded[1], working_text, labels=labels)
    elif kind in ("neural", "hybrid_dep", "onnx"):
        _, model, tokenizer, device, run_meta, *extra = loaded
        thresholds = _read_thresholds()
        max_len = int(run_meta.get("max_length", 256))
        win_size = int(run_meta.get("window_size", 180))
        overlap = int(run_meta.get("overlap", 112))
        tok_mode = run_meta.get("tokenization_mode", "char")
        result = predict_text(
            model,
            tokenizer,
            working_text,
            device,
            max_length=max_len,
            size=win_size,
            overlap=overlap,
            threshold=thresholds,
            tokenization_mode=tok_mode,
            return_scores=include_scores,
        )
        if extra:
            result = add_candidate_departments(result, _candidate_infer(extra[0], working_text, include_scores=include_scores))
    else:
        result = _candidate_infer(loaded[1], working_text, include_scores=include_scores)

    if include_ontology:
        for ent in result["entities"]:
            canonical, mapped_kind = canonicalize(ent["text"])
            if mapped_kind or canonical != ent["text"]:
                ent["canonical"] = canonical
    if phi_info is not None:
        result["phi_redactions"] = phi_info["redactions"]
    return result
