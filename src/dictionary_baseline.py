"""Fast, transparent full-data baseline. No pretrained weights or GPU required."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .data import load_records, validate_record
from .metrics import score


def build_lexicon(records, min_count=2):
    counts = defaultdict(Counter)
    for record in records:
        for kind, a, b in validate_record(record):
            surface = record["text"][a:b + 1]
            if len(surface) >= 2:
                counts[surface][kind] += 1
    trie = {}
    for surface, labels in counts.items():
        best = max(labels.values())
        if best < min_count:
            continue
        node = trie
        for char in surface:
            node = node.setdefault(char, {})
        node.setdefault("_labels", set()).update(
            label for label, count in labels.items() if count == best
        )
    return trie, len(counts)


def predict(trie, text):
    result = set()
    for start in range(len(text)):
        node = trie
        for end in range(start, len(text)):
            node = node.get(text[end])
            if node is None:
                break
            for label in node.get("_labels", ()):
                result.add((label, start, end))
    return sorted(result, key=lambda v: (v[1], v[2], v[0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/processed/CMeEE_train.json")
    parser.add_argument("--dev", default="data/CMeEE_dev.json")
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--output", default="reports/dictionary_baseline.json")
    args = parser.parse_args()
    train = load_records(args.train)
    dev = load_records(args.dev)
    trie, unique = build_lexicon(train, args.min_count)
    gold = [validate_record(r) for r in dev]
    predicted = [predict(trie, r["text"]) for r in dev]
    train_texts = {r["text"] for r in train}
    result = {
        "method": "training-set exact-match entity dictionary",
        "train_count": len(train), "dev_count": len(dev),
        "exact_train_dev_text_duplicates": sum(r["text"] in train_texts for r in dev),
        "unique_train_surfaces_before_filter": unique, "min_count": args.min_count,
        "metrics": score(gold, predicted),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完整验证集 Micro P/R/F1: "
          f"{result['metrics']['micro']['precision']:.4f}/"
          f"{result['metrics']['micro']['recall']:.4f}/"
          f"{result['metrics']['micro']['f1']:.4f}")
    print(f"报告: {path}")


if __name__ == "__main__":
    main()
