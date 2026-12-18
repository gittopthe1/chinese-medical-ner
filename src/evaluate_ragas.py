"""RAGAS-inspired offline + local-LLM evaluation suite for retrieval and grounding."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from .rag import answer_with_context, load_index, retrieve
from .rag_index import read_sources
from .response_style import grounded_answer


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def _token_overlap_faithfulness(answer_text: str, evidence_blob: str) -> float:
    tokens = [t for t in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9.]+", answer_text) if len(t) >= 2]
    if not tokens:
        return 0.0
    hits = sum(1 for tok in tokens if tok.lower() in evidence_blob.lower())
    return hits / len(tokens)


def evaluate_suite(
    index: dict[str, Any],
    source_dir: str | Path,
    questions: list[dict[str, Any]],
    top_k: int = 3,
    mode: str = "extractive",
) -> dict[str, Any]:
    contents = {doc["id"]: doc["content"] for doc in read_sources(source_dir)}
    latencies_ms: list[float] = []
    context_precisions: list[float] = []
    context_recalls: list[float] = []
    faithfulness_scores: list[float] = []
    refusal_hits = 0
    negatives = 0
    rows: list[dict[str, Any]] = []

    for item in questions:
        q = item["question"]
        started = time.perf_counter()
        result = answer_with_context(q, index, item.get("history"), top_k=top_k, mode=mode)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(elapsed_ms)

        if item.get("should_refuse") or item.get("expect_status") in ("clarify", "insufficient_evidence"):
            negatives += 1
            refused = result["status"] != "answered" and not result["sources"]
            refusal_hits += int(refused)
            rows.append({"question": q, "should_refuse": True, "passed": refused, "latency_ms": round(elapsed_ms, 2)})
            continue

        expected_docs = set(item.get("expected_document_ids") or ([item["expected_document_id"]] if item.get("expected_document_id") else []))
        retrieval_q = result.get("retrieval_question") or q
        retrieved = retrieve(index, retrieval_q, top_k=top_k)
        retrieved_docs = [s["document_id"] for s in retrieved]
        relevant_ranks = [rank for rank, doc_id in enumerate(retrieved_docs, 1) if doc_id in expected_docs]
        ctx_recall = 1.0 if relevant_ranks else 0.0
        ctx_precision = (
            sum((i + 1) / rank for i, rank in enumerate(relevant_ranks)) / len(relevant_ranks)
            if relevant_ranks
            else 0.0
        )
        context_recalls.append(ctx_recall)
        context_precisions.append(ctx_precision)

        evidence_blob = " ".join(s.get("excerpt", "") for s in result.get("sources", []))
        faithfulness = (
            1.0
            if grounded_answer(result, contents)
            else _token_overlap_faithfulness(result.get("answer", ""), evidence_blob)
        )
        faithfulness_scores.append(faithfulness)

        expected_phrases = item.get("expected_all") or ([item["expected_text"]] if item.get("expected_text") else [])
        expected_any = item.get("expected_any") or []
        passed = (
            result["status"] == "answered"
            and bool(result["sources"])
            and (not expected_docs or result["sources"][0]["document_id"] in expected_docs)
            and all(p in result["answer"] for p in expected_phrases)
            and (not expected_any or any(p in result["answer"] for p in expected_any))
        )
        rows.append(
            {
                "question": q,
                "should_refuse": False,
                "passed": bool(passed),
                "context_precision": round(ctx_precision, 4),
                "context_recall": round(ctx_recall, 4),
                "faithfulness": round(faithfulness, 4),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    return {
        "questions": len(questions),
        "context_precision": round(sum(context_precisions) / len(context_precisions), 4) if context_precisions else None,
        "context_recall": round(sum(context_recalls) / len(context_recalls), 4) if context_recalls else None,
        "faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores), 4) if faithfulness_scores else None,
        "refusal_accuracy": round(refusal_hits / negatives, 4) if negatives else None,
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 4) if rows else 0.0,
        "latency_p50_ms": round(sorted(latencies_ms)[len(latencies_ms) // 2], 2) if latencies_ms else 0.0,
        "latency_p95_ms": round(_p95(latencies_ms), 2),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS-style retrieval & grounding evaluation")
    parser.add_argument("--index", default="outputs/rag_index.joblib")
    parser.add_argument("--source-dir", default="knowledge")
    parser.add_argument("--questions", default="evaluation/holdout_v1.json")
    parser.add_argument("--output", default="reports/ragas_eval.json")
    parser.add_argument("--mode", choices=("extractive", "ollama"), default="extractive")
    args = parser.parse_args()

    index = load_index(args.index, args.source_dir)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    report = evaluate_suite(index, args.source_dir, questions, mode=args.mode)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"RAGAS evaluation complete -> {target}: pass_rate={report['pass_rate']}, faithfulness={report['faithfulness']}")


if __name__ == "__main__":
    main()
