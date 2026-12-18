"""Repeatable single-request NER latency check with synthetic inputs.

Run at the project root after placing the trained checkpoint in outputs/best:
    python -m src.benchmark_inference --device cpu --cpu-threads 4
"""

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer

from .data import windows
from .model import load_model
from .pipeline import predict_text

SYNTHETIC_SENTENCE = "患者出现持续咳嗽和发热，随后接受胸部X线检查。"


def percentile(values, fraction):
    ordered = sorted(values)
    location = fraction * (len(ordered) - 1)
    lower = math.floor(location)
    upper = math.ceil(location)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (location - lower)


def verify_prediction(result, text):
    if result["text"] != text:
        raise ValueError("推理返回的原文与输入不一致")
    seen = set()
    for entity in result["entities"]:
        start, end = entity["start"], entity["end"]
        if not 0 <= start <= end < len(text) or entity["text"] != text[start:end + 1]:
            raise ValueError("预测实体的位置无法从原文复原")
        key = (entity["type"], start, end)
        if key in seen:
            raise ValueError("同类同位置的预测实体重复")
        seen.add(key)


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def peak_rss_mb():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(value / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except ImportError:
        return None


def main():
    parser = argparse.ArgumentParser(description="固定环境重复测量模型加载和单条文本推理时间")
    parser.add_argument("--model-dir", default="outputs/best")
    parser.add_argument("--output", default="reports/neural_inference_benchmark.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.warmup < 1 or args.repeats < 5:
        parser.error("cpu-threads、warmup 至少为 1，repeats 至少为 5")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    config = json.loads((Path(args.model_dir) / "run.json").read_text(encoding="utf-8"))
    params = (config["max_length"], config["window_size"], config["overlap"])
    tokenization_mode = config.get("tokenization_mode", "char")

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    model = load_model(args.model_dir, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started

    cases = {"short": SYNTHETIC_SENTENCE, "long": SYNTHETIC_SENTENCE * 16}

    def infer(text):
        return predict_text(model, tokenizer, text, device, *params, tokenization_mode=tokenization_mode)

    baseline = {}
    for label, sentence in cases.items():
        for _ in range(args.warmup):
            result = infer(sentence)
            verify_prediction(result, sentence)
        baseline[label] = result

    elapsed_ms = {label: [] for label in cases}
    for i in range(args.repeats):
        for label, sentence in cases.items():
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            result = infer(sentence)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms[label].append(round((time.perf_counter() - started) * 1000, 3))
            verify_prediction(result, sentence)
            if result != baseline[label]:
                raise ValueError(f"{label} 第 {i + 1} 次推理结果与预热结果不同")

    try:
        infer("患" * 10001)
    except ValueError as exc:
        if "10000" not in str(exc):
            raise
        over_limit_rejected = True
    else:
        raise ValueError("超过 10000 字符的输入未被拒绝")

    cases_summary = {}
    for label, sentence in cases.items():
        values = elapsed_ms[label]
        cases_summary[label] = {
            "characters": len(sentence),
            "windows": sum(1 for _ in windows(sentence, params[1], params[2])),
            "predicted_entities": len(baseline[label]["entities"]),
            "mean_ms": round(statistics.mean(values), 3),
            "p50_ms": round(percentile(values, .50), 3),
            "p95_ms": round(percentile(values, .95), 3),
            "min_ms": min(values), "max_ms": max(values),
            "samples_ms": values,
            "all_results_identical": True,
            "all_offsets_valid": True,
        }

    report = {
        "scope": "synthetic single-request local model pipeline; excludes HTTP, UI and batch throughput",
        "environment": {
            "system": platform.system(), "architecture": platform.machine(),
            "cpu": cpu_name(), "logical_cpus": os.cpu_count(),
            "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "device": str(device), "cpu_threads": torch.get_num_threads(),
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "checkpoint": str(args.model_dir), "best_epoch": config["best_epoch"],
        "max_length": params[0], "window_size": params[1], "overlap": params[2],
        "model_and_tokenizer_load_seconds": round(load_seconds, 3),
        "warmup_per_case": args.warmup, "repeats_per_case": args.repeats,
        "cases": cases_summary, "over_10000_characters_rejected": over_limit_rejected,
        "process_peak_rss_mb": peak_rss_mb(),
        "interpretation": "one environment and one timed run; repeat on the target computer before quoting deployment latency",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"模型加载 {load_seconds:.2f}s；结果保存于 {output}")
    for label, item in cases_summary.items():
        print(f"{label}: {item['characters']} 字符、{item['windows']} 窗口，p50 {item['p50_ms']}ms，p95 {item['p95_ms']}ms ({args.repeats} 次)")


if __name__ == "__main__":
    main()
