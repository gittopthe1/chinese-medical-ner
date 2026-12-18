"""Closed-loop active learning: uncertainty ranking, review export, and incremental training prep."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from hashlib import sha256
from pathlib import Path
from typing import Any

from .data import load_records, validate_record


def _normalized(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def record_uncertainty(entities_with_scores: list[dict[str, Any]]) -> float:
    """Compute scalar uncertainty in [0, 1] where higher means closer to the span decision boundary."""
    if not entities_with_scores:
        return 0.5
    margins = [abs(float(e.get("logit", 0.0))) for e in entities_with_scores if "logit" in e]
    if not margins:
        confs = [float(e.get("confidence", 0.8)) for e in entities_with_scores]
        return max(0.0, min(1.0, 1.0 - min(confs)))
    min_margin = min(margins)
    return round(1.0 / (1.0 + min_margin), 4)


def rank_by_uncertainty(records: list[dict[str, Any]], limit: int = 100) -> list[dict[str, Any]]:
    scored = sorted(
        records,
        key=lambda r: (-record_uncertainty(r.get("entities", r.get("prediction", []))), str(r.get("text", ""))),
    )
    return scored[:limit]


def export_reviewed_to_cmeee(
    review_db: str | Path | None = None,
    output_path: str | Path = "outputs/active_learning_train.json",
    forbidden_paths: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Export human-reviewed proposals to validated CMeEE training format with leakage guards."""
    from app.review_service import ReviewStore

    blocked: set[str] = set()
    for path in forbidden_paths or []:
        if Path(path).is_file():
            for row in load_records(path):
                blocked.add(_normalized(row["text"]))

    store = ReviewStore(review_db)
    reviewed_rows = store.list(status="reviewed", limit=100000)

    exported: list[dict[str, Any]] = []
    skipped_leakage = 0
    seen_texts: set[str] = set()

    for item in reviewed_rows:
        text = item["text"]
        norm = _normalized(text)
        if norm in blocked or norm in seen_texts:
            skipped_leakage += int(norm in blocked)
            continue
        seen_texts.add(norm)
        entities = [
            {
                "entity": e["text"],
                "type": e["type"],
                "start_idx": int(e["start"]),
                "end_idx": int(e["end"]),
            }
            for e in item["proposal"]
        ]
        record = {"text": text, "entities": entities}
        validate_record(record)
        exported.append(record)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = json.dumps(exported, ensure_ascii=False, indent=2).encode("utf-8")
    dest.write_bytes(payload_bytes)
    return {
        "format": "cmeee-active-learning-train-v1",
        "eligible_for_independent_test": False,
        "output": str(dest),
        "exported_records": len(exported),
        "skipped_forbidden_overlap": skipped_leakage,
        "sha256": sha256(payload_bytes).hexdigest(),
    }


def merge_for_finetune(
    base_train: str | Path,
    reviewed_train: str | Path,
    output_path: str | Path = "outputs/merged_active_train.json",
    repeat_reviewed: int = 3,
) -> dict[str, Any]:
    base = load_records(base_train)
    reviewed = load_records(reviewed_train)
    reviewed_norms = {_normalized(r["text"]): r for r in reviewed}

    merged = [r for r in base if _normalized(r["text"]) not in reviewed_norms]
    for _ in range(max(1, repeat_reviewed)):
        merged.extend(reviewed)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    return {
        "base_kept": len(base) - (len(base) - len([r for r in base if _normalized(r["text"]) not in reviewed_norms])),
        "reviewed_count": len(reviewed),
        "repeat_reviewed": max(1, repeat_reviewed),
        "total_merged": len(merged),
        "output": str(dest),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Active learning export and incremental merge tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    exp = sub.add_parser("export")
    exp.add_argument("--review-db", default=None)
    exp.add_argument("--output", default="outputs/active_learning_train.json")
    exp.add_argument("--exclude", nargs="*", default=["data/CMeEE_dev.json"])

    mrg = sub.add_parser("prepare-merge")
    mrg.add_argument("--base-train", default="data/processed/CMeEE_train.json")
    mrg.add_argument("--reviewed", default="outputs/active_learning_train.json")
    mrg.add_argument("--output", default="outputs/merged_active_train.json")
    mrg.add_argument("--repeat", type=int, default=3)

    args = parser.parse_args()
    if args.cmd == "export":
        print(json.dumps(export_reviewed_to_cmeee(args.review_db, args.output, args.exclude), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(merge_for_finetune(args.base_train, args.reviewed, args.output, args.repeat), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
