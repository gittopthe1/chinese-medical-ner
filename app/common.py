import os
from threading import RLock
from functools import lru_cache
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer
from src.model import load_model
from src.ner_fusion import add_candidate_departments
from src.pipeline import predict_text


INFERENCE_LOCK=RLock()

@lru_cache(maxsize=1)
def resources():
    backend = os.environ.get("MODEL_BACKEND", "auto")
    if backend not in ("auto", "candidate", "neural", "hybrid_dep"):
        raise ValueError("MODEL_BACKEND 必须是 auto、candidate、neural 或 hybrid_dep")
    candidate_path = os.environ.get("CANDIDATE_MODEL", "outputs/candidate_baseline.joblib")
    if backend in ("auto", "candidate") and Path(candidate_path).exists():
        import joblib
        return ("candidate", joblib.load(candidate_path))
    if backend == "candidate":
        raise FileNotFoundError("未找到候选分类模型，请运行 python -m src.candidate_baseline")
    path = os.environ.get("MODEL_DIR", "outputs/best")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    neural = ("neural", load_model(path, device), tokenizer, device)
    if backend == "hybrid_dep":
        if not Path(candidate_path).exists():
            raise FileNotFoundError("实验性科室融合需要候选模型文件")
        import joblib
        return ("hybrid_dep", neural[1], tokenizer, device, joblib.load(candidate_path))
    return neural


def model_status():
    with INFERENCE_LOCK:
        loaded = resources()
    return {
        "backend_requested": os.environ.get("MODEL_BACKEND", "auto"),
        "backend_loaded": loaded[0],
        "device": str(loaded[3]) if loaded[0] in ("neural", "hybrid_dep") else "cpu",
        "experimental": loaded[0] == "hybrid_dep",
        "threshold_file":os.environ.get("NER_THRESHOLDS", ""),
    }


def _candidate_infer(saved, text):
    from src.candidate_baseline import feature
    from src.dictionary_baseline import predict
    candidates = predict(saved["trie"], text)
    if not candidates:
        return {"text": text, "entities": []}
    features = [feature(text, candidate, saved["counts"]) for candidate in candidates]
    matrix = saved["vectorizer"].transform(features)
    import numpy as np
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    probabilities = saved["classifier"].predict_proba(matrix)[:, 1]
    return {"text": text, "entities": [
        {"text": text[a:b+1], "type": kind, "start": a, "end": b}
        for (kind, a, b), p in zip(candidates, probabilities) if p >= 0.5
    ]}


def infer(text):
    with INFERENCE_LOCK:
        return _infer(text)

def _infer(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入非空文本")
    if len(text) > 10000:
        raise ValueError("最多输入 10000 个字符")
    loaded = resources()
    if loaded[0] in ("neural", "hybrid_dep"):
        _, model, tokenizer, device, *extra = loaded
        thresholds=0.
        if os.environ.get("NER_THRESHOLDS"):
            path=Path(os.environ["NER_THRESHOLDS"])
            payload=json.loads(path.read_text(encoding="utf-8"))
            if payload.get("units")!="logit" or not isinstance(payload.get("thresholds"),dict):
                raise ValueError("阈值配置须包含 logit 单位和 thresholds 字典")
            thresholds=payload["thresholds"]
        neural = predict_text(model, tokenizer, text, device,threshold=thresholds)
        if extra:
            return add_candidate_departments(neural, _candidate_infer(extra[0], text))
        return neural
    return _candidate_infer(loaded[1], text)

