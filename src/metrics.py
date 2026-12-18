"""Exact match: category and inclusive character boundaries must all match."""
from collections import Counter

from .data import TYPES


def score(gold_batches, predicted_batches):
    if len(gold_batches) != len(predicted_batches):
        raise ValueError("真实与预测样本数不一致")
    tp, gold_n, pred_n = Counter(), Counter(), Counter()
    for gold, pred in zip(gold_batches, predicted_batches, strict=True):
        gs, ps = set(gold), set(pred)
        for label, _, _ in gs:
            gold_n[label] += 1
        for label, _, _ in ps:
            pred_n[label] += 1
        for label, _, _ in gs & ps:
            tp[label] += 1

    def row(labels):
        t = sum(tp[k] for k in labels)
        g = sum(gold_n[k] for k in labels)
        p = sum(pred_n[k] for k in labels)
        precision = t / p if p else 0.0
        recall = t / g if g else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"tp": t, "gold": g, "pred": p, "precision": precision, "recall": recall, "f1": f1}

    return {"micro": row(TYPES), "per_type": {kind: row([kind]) for kind in TYPES}}

