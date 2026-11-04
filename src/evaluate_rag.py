"""Small, labelled check of retrieval, excerpts, citations and refusals.

The bundled questions concern project documents; this is not a medical QA
benchmark. An extractive quote in a source does not guarantee a complete answer.
"""
import argparse
import json
from pathlib import Path
import re

from .rag import answer, load_index
from .rag_index import read_sources
from .response_style import grounded_answer


def evaluate(index, source_dir, checks, top_k=3):
    contents = {doc["id"]: doc["content"] for doc in read_sources(source_dir)}
    positive = sum(not item.get("should_refuse") for item in checks)
    negative = len(checks) - positive
    hits = correct_answers = refusals = citations = grounded = 0
    reciprocal = 0.0
    rows = []
    for item in checks:
        result = answer(item["question"], index, top_k=top_k)
        sources = result["sources"]
        is_refusal = result["status"] != "answered" and not sources
        if item.get("should_refuse"):
            refusals += is_refusal
            ok = is_refusal
        else:
            expected = item["expected_document_id"]
            rank = next((s["rank"] for s in sources if s["document_id"] == expected), None)
            hits += rank is not None
            reciprocal += 1 / rank if rank else 0
            # Exact phrase prevents a topically similar but wrong numeric answer
            # from passing this small fixture.
            right = (result["status"] == "answered" and rank == 1 and
                     item["expected_text"] in result["answer"])
            correct_answers += right
            ok = right
        citation_valid = False
        quote_grounded = False
        if result["status"] == "answered" and sources:
            top = sources[0]
            markers = re.findall(r"\[(\d+)\]", result["answer"])
            citation_valid = bool(markers) and set(markers) == {str(top["rank"])}
            start, end = top.get("evidence_char_start"), top.get("evidence_char_end")
            doc = contents.get(top["document_id"], "")
            quote_grounded = grounded_answer(result, contents)
            citations += citation_valid
            grounded += quote_grounded
        rows.append({
            "category": item.get("category", "原项目功能题"),
            "question": item["question"], "status": result["status"],
            "top_document": sources[0]["document_id"] if sources else None,
            "expected_document": item.get("expected_document_id"),
            "citation_valid": bool(citation_valid) if not is_refusal else True,
            "quote_grounded": bool(quote_grounded) if not is_refusal else True,
            "passed": bool(ok and (is_refusal or (citation_valid and quote_grounded))),
        })
    answered = sum(row["status"] == "answered" for row in rows)
    categories = {}
    for row in rows:
        group = categories.setdefault(row["category"], {"passed": 0, "total": 0})
        group["total"] += 1
        group["passed"] += row["passed"]
    return {
        "scope": "small manually written project/CBLUE facts development check; not independent or medical QA accuracy",
        "questions": len(checks), "positive": positive, "negative": negative,
        "categories": categories,
        "retrieval_recall_at_k": hits / positive if positive else None,
        "answer_exact_phrase_rate": correct_answers / positive if positive else None,
        "mrr": reciprocal / positive if positive else None,
        "refusal_accuracy": refusals / negative if negative else None,
        "citation_format_accuracy": citations / answered if answered else None,
        "exact_quote_grounding_rate": grounded / answered if answered else None,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="outputs/rag_index.joblib")
    parser.add_argument("--source-dir", default="knowledge")
    parser.add_argument("--questions", default="knowledge/eval_questions.json")
    parser.add_argument("--output", default="reports/rag_smoke.json")
    args = parser.parse_args()
    index = load_index(args.index, args.source_dir)
    checks = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    summary = evaluate(index, args.source_dir, checks)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"项目文档功能检查 {sum(r['passed'] for r in summary['rows'])}/{len(checks)} 通过：{target}")


if __name__ == "__main__":
    main()
