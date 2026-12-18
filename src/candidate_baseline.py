"""Full-data candidate filtering baseline with sparse contextual features."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import SGDClassifier

from .data import load_records, validate_record
from .dictionary_baseline import build_lexicon, predict
from .metrics import score


def frequencies(records):
    counts = Counter()
    for record in records:
        for kind, a, b in validate_record(record):
            counts[(kind, record["text"][a:b + 1])] += 1
    return counts


def feature(text, candidate, counts):
    kind, a, b = candidate
    surface = text[a:b + 1]
    return {
        "type": kind,
        "surface": surface,
        "length": len(surface),
        "log_train_frequency": math.log1p(counts[(kind, surface)]),
        "left1": text[a - 1] if a else "<START>",
        "left2": text[a - 2:a] if a >= 2 else "<START>",
        "right1": text[b + 1] if b + 1 < len(text) else "<END>",
        "right2": text[b + 1:b + 3] if b + 1 < len(text) else "<END>",
        "begins_ascii": surface[0].isascii(),
        "ends_ascii": surface[-1].isascii(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/processed/CMeEE_train.json")
    parser.add_argument("--dev", default="data/CMeEE_dev.json")
    parser.add_argument("--output", default="reports/candidate_baseline.json")
    parser.add_argument("--model-output", default="outputs/candidate_baseline.joblib")
    args = parser.parse_args()
    train, dev = load_records(args.train), load_records(args.dev)
    trie, _ = build_lexicon(train, min_count=1)
    counts = frequencies(train)
    train_features, train_targets = [], []
    for record in train:
        gold = set(validate_record(record))
        for candidate in predict(trie, record["text"]):
            train_features.append(feature(record["text"], candidate, counts))
            train_targets.append(int(candidate in gold))
    vectorizer = DictVectorizer()
    x_train = vectorizer.fit_transform(train_features)
    x_train.indices = x_train.indices.astype(np.int32)
    x_train.indptr = x_train.indptr.astype(np.int32)
    clf = SGDClassifier(loss="log_loss", alpha=1e-5, class_weight="balanced",
                        max_iter=30, random_state=42, tol=1e-3)
    clf.fit(x_train, train_targets)
    del x_train, train_features
    dev_candidates = [predict(trie, r["text"]) for r in dev]
    dev_features = [
        feature(record["text"], candidate, counts)
        for record, candidates in zip(dev, dev_candidates, strict=True)
        for candidate in candidates
    ]
    x_dev = vectorizer.transform(dev_features)
    x_dev.indices = x_dev.indices.astype(np.int32)
    x_dev.indptr = x_dev.indptr.astype(np.int32)
    probabilities = clf.predict_proba(x_dev)[:, 1]
    offset = 0
    predicted = []
    for candidates in dev_candidates:
        selected = [candidate for candidate, probability in
                    zip(candidates, probabilities[offset:offset + len(candidates)], strict=True)
                    if probability >= 0.5]
        predicted.append(selected)
        offset += len(candidates)
    gold = [validate_record(r) for r in dev]
    result = {
        "method": "exact-match candidate lexicon plus contextual SGD logistic classifier",
        "train_count": len(train), "dev_count": len(dev),
        "train_candidate_count": len(train_targets),
        "train_positive_fraction": sum(train_targets) / len(train_targets),
        "dev_candidate_count": len(dev_features),
        "decision_threshold": 0.5,
        "max_recall_of_candidate_generation": score(
            gold, dev_candidates)["micro"]["recall"],
        "metrics": score(gold, predicted),
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"trie": trie, "counts": counts, "vectorizer": vectorizer,
                 "classifier": clf}, model_path, compress=3)
    print("候选数", len(train_targets), "验证候选数", len(dev_features))
    print("完整验证集 Micro P/R/F1:",
          *(f"{result['metrics']['micro'][name]:.4f}"
            for name in ("precision", "recall", "f1")))
    print("报告:", target, "模型:", model_path)


if __name__ == "__main__":
    main()
