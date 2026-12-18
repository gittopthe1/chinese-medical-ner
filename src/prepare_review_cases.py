"""Select real validation disagreements or uncertain items for human review; never a new test set."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from app.batch_service import validate_entities
from app.review_service import errors

from .active_learning import record_uncertainty
from .data import load_records, validate_record


def prepare(
    data: str | Path,
    predictions: str | Path,
    output: str | Path,
    summary: str | Path,
    limit: int = 100,
    seed: int = 20261103,
    by_uncertainty: bool = False,
):
    if not 1 <= limit <= 500:
        raise ValueError("数量须为 1–500")
    gold = load_records(data)
    pred = load_records(predictions)
    if len(gold) != len(pred):
        raise ValueError("参考与预测数量不一致")

    pools: dict[str, list[int]] = {kind: [] for kind in ("sym", "ite", "dep")}
    prepared: dict[int, dict] = {}
    uncertainties: dict[int, float] = {}

    for i, (g, p) in enumerate(zip(gold, pred, strict=True)):
        if g["text"] != p["text"]:
            raise ValueError("参考与预测文本顺序不一致")
        validate_record(g)
        raw = p.get("entities", p.get("prediction"))
        if raw and isinstance(raw[0], list | tuple):
            raw = [{"type": k, "start": a, "end": b, "text": g["text"][a : b + 1]} for k, a, b in raw]
        pe = validate_entities(g["text"], raw)
        ref = validate_entities(g["text"], g["entities"])
        err = errors(pe, ref)
        uncertainties[i] = record_uncertainty(raw or [])
        prepared[i] = {
            "text": g["text"],
            "prediction": pe,
            "reference": ref,
            "source": {"split": "used_validation", "row_index": i, "seed": seed, "uncertainty": uncertainties[i]},
        }
        for kind in pools:
            if any(e["type"] == kind and e["code"] != "匹配" for e in err):
                pools[kind].append(i)

    rng = random.Random(seed)
    for pool in pools.values():
        if by_uncertainty:
            pool.sort(key=lambda idx: uncertainties[idx])
        else:
            rng.shuffle(pool)

    picked = []
    seen = set()
    while len(picked) < limit and any(pools.values()):
        for pool in pools.values():
            while pool and pool[-1] in seen:
                pool.pop()
            if pool and len(picked) < limit:
                i = pool.pop()
                seen.add(i)
                picked.append(prepared[i])

    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"format": "cmeee-review-v1", "eligible_for_independent_test": False, "records": picked}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    counts = Counter()
    for row in picked:
        counts.update({e["code"] for e in errors(row["prediction"], row["reference"])})
    info = {
        "selected": len(picked),
        "manually_reviewed": 0,
        "source": "already used validation predictions",
        "eligible_for_independent_test": False,
        "seed": seed,
        "by_uncertainty": by_uncertainty,
        "record_error_counts": dict(counts),
    }
    Path(summary).parent.mkdir(parents=True, exist_ok=True)
    Path(summary).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/CMeEE_dev.json")
    p.add_argument("--predictions", default="outputs/best/dev_predictions.json")
    p.add_argument("--output", default="outputs/review_candidates.json")
    p.add_argument("--summary", default="reports/review_queue_summary.json")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--by-uncertainty", action="store_true")
    a = p.parse_args()
    print(prepare(a.data, a.predictions, a.output, a.summary, a.limit, by_uncertainty=a.by_uncertainty))


if __name__ == "__main__":
    main()
