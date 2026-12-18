"""Paired validation study from the saved best neural predictions and candidate model.

Run at project root after placing the original dev data and separate best model
archive at the paths in README. No neural forward pass or training is required.
Outputs aggregate statistics only: no source text or individual predictions.
"""

import argparse
import hashlib
import json
import re
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn

from .candidate_baseline import feature
from .data import TYPES, load_records, validate_record
from .dictionary_baseline import predict
from .metrics import score


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _counts(gold, predictions):
    """Return [TP, prediction count, gold count] per document and per type."""
    all_rows = np.zeros((len(gold), 3), dtype=np.int64)
    typed_rows = np.zeros((len(gold), len(TYPES), 3), dtype=np.int64)
    type_index = {kind: i for i, kind in enumerate(TYPES)}
    for row, (g, p) in enumerate(zip(gold, predictions, strict=True)):
        matched = g & p
        all_rows[row] = (len(matched), len(p), len(g))
        for label, col in ((matched, 0), (p, 1), (g, 2)):
            for kind, _, _ in label:
                typed_rows[row, type_index[kind], col] += 1
    return all_rows, typed_rows


def _f1(counts):
    """Entity-level micro F1 from aggregated [TP, pred, gold] counts."""
    tp, pred, gold = counts[..., 0], counts[..., 1], counts[..., 2]
    return np.divide(2.0 * tp, pred + gold,
                     out=np.zeros_like(tp, dtype=float), where=(pred + gold) != 0)


def _paired_bootstrap(candidate, neural, candidate_types, neural_types, repeats, seed):
    rng = np.random.default_rng(seed)
    differences = np.empty(repeats, dtype=float)
    type_differences = np.empty((repeats, len(TYPES)), dtype=float)
    count = len(candidate)
    for i in range(repeats):
        indices = rng.integers(0, count, size=count)
        differences[i] = float(_f1(neural[indices].sum(axis=0)) -
                               _f1(candidate[indices].sum(axis=0)))
        type_differences[i] = (_f1(neural_types[indices].sum(axis=0)) -
                               _f1(candidate_types[indices].sum(axis=0)))

    def interval(values):
        lo, hi = np.quantile(values, [0.025, 0.975])
        return {"lower_2_5_percentile": float(lo), "upper_97_5_percentile": float(hi),
                "fraction_at_or_below_zero": float(np.mean(values <= 0))}

    return {"micro": interval(differences),
            "per_type": {kind: interval(type_differences[:, j])
                         for j, kind in enumerate(TYPES)}}


def _candidate_predictions(records, model_path):
    # A joblib file can execute code when deserialized; only use this project's
    # own saved candidate model from a trusted copy of the source archive.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = joblib.load(model_path)
    counts, vectorizer, classifier, trie = (
        saved["counts"], saved["vectorizer"], saved["classifier"], saved["trie"]
    )
    candidates = [predict(trie, record["text"]) for record in records]
    features = [feature(record["text"], entity, counts)
                for record, row in zip(records, candidates, strict=True) for entity in row]
    matrix = vectorizer.transform(features)
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    probabilities = classifier.predict_proba(matrix)[:, 1]
    results, offset = [], 0
    for row in candidates:
        results.append(set(entity for entity, probability in
                           zip(row, probabilities[offset:offset + len(row)], strict=True)
                           if probability >= 0.5))
        offset += len(row)
    if offset != len(features):
        raise AssertionError("候选数量与概率数量不一致")
    return results, len(features), [str(item.message) for item in caught]


def _neural_predictions(records, path):
    saved = load_records(path)
    if len(saved) != len(records):
        raise ValueError("神经验证预测条数与原始验证集不一致")
    results = []
    for row, (source, prediction) in enumerate(zip(records, saved, strict=True)):
        if source["text"] != prediction.get("text"):
            raise ValueError(f"神经预测第 {row} 条原文或顺序不一致")
        results.append(set(validate_record(prediction)))
    return results


def _groups(records, gold, candidate, neural, train):
    """Gold-entity recall by seen surface and overlap, plus length-bin F1."""
    known = set()
    for record in train:
        for entity in record["entities"]:
            kind, a, b = entity.get("type"), entity.get("start_idx"), entity.get("end_idx")
            if (kind in TYPES and isinstance(a, int) and isinstance(b, int)
                    and 0 <= a <= b < len(record["text"])
                    and record["text"][a:b + 1] == entity.get("entity")):
                known.add((kind, entity["entity"]))
    counters = {name: {"gold": 0, "candidate_tp": 0, "neural_tp": 0}
                for name in ("seen_surface", "unseen_surface", "overlap_gold", "nonoverlap_gold")}
    for record, g, c, n in zip(records, gold, candidate, neural, strict=True):
        for kind, a, b in g:
            is_seen = (kind, record["text"][a:b + 1]) in known
            is_overlap = any(a <= end and start <= b for other, start, end in g
                             if (other, start, end) != (kind, a, b))
            for name in (("seen_surface" if is_seen else "unseen_surface"),
                         ("overlap_gold" if is_overlap else "nonoverlap_gold")):
                counters[name]["gold"] += 1
                counters[name]["candidate_tp"] += (kind, a, b) in c
                counters[name]["neural_tp"] += (kind, a, b) in n
    for row in counters.values():
        row["candidate_recall"] = row["candidate_tp"] / row["gold"] if row["gold"] else 0.0
        row["neural_recall"] = row["neural_tp"] / row["gold"] if row["gold"] else 0.0

    bins = {"1_to_64": [], "65_to_180": [], "over_180": []}
    for i, record in enumerate(records):
        length = len(record["text"])
        bins["1_to_64" if length <= 64 else "65_to_180" if length <= 180 else "over_180"].append(i)
    length_results = {}
    for name, indices in bins.items():
        length_results[name] = {
            "records": len(indices),
            "candidate": score([gold[i] for i in indices], [candidate[i] for i in indices])["micro"],
            "neural": score([gold[i] for i in indices], [neural[i] for i in indices])["micro"],
        }
    return counters, length_results


def _gold_outcomes(gold, candidate, neural):
    """On each gold entity, count exclusive wins and shared successes/failures."""
    labels = {kind: {key: 0 for key in ("both_correct", "candidate_only",
                                            "neural_only", "neither_correct")}
              for kind in TYPES}
    total = {key: 0 for key in ("both_correct", "candidate_only",
                                "neural_only", "neither_correct")}
    for row_gold, row_candidate, row_neural in zip(gold, candidate, neural, strict=True):
        for entity in row_gold:
            a, b = entity in row_candidate, entity in row_neural
            key = "both_correct" if a and b else "candidate_only" if a else (
                "neural_only" if b else "neither_correct")
            total[key] += 1
            labels[entity[0]][key] += 1
    return {"all": total, "per_type": labels}


def _same_counts(actual, expected, label):
    for key in ("tp", "pred", "gold"):
        if actual[key] != expected[key]:
            raise ValueError(f"{label} 无法复现保存的 {key}: {actual[key]} != {expected[key]}")


def _markdown(result):
    c, n, b = result["metrics"]["candidate"], result["metrics"]["neural"], result["bootstrap"]
    rows = [
        "# 已保存验证预测的配对重采样与分组误差实验", "",
        "## 设计和输入", "",
        "对完整的 5000 条 CMeEE 验证记录使用**同一批原文与金标**：候选分类器从已保存的可信模型重新生成预测，神经模型读取第 2 轮最优权重保存的 `dev_predictions.json`。不重新训练、没有新的神经推理；类别及闭区间位置同时一致才算 TP。输出不包含验证原文。", "",
        f"对验证记录做有放回的**配对行重采样** {result['repeats']} 次（种子 {result['seed']}），每次用同一组抽样行同时计算两个模型的 Micro F1，再计算 `神经 − 候选` 差值；区间是重采样差值的 2.5% 与 97.5% 分位数。重采样单位是记录，不是实体。", "",
        "## 整体结果", "",
        "| 模型 | TP | 预测实体 | 金标实体 | Precision | Recall | Micro F1 |", "|---|---:|---:|---:|---:|---:|---:|",
        f"| 候选分类 | {c['tp']} | {c['pred']} | {c['gold']} | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} |",
        f"| 神经跨度 | {n['tp']} | {n['pred']} | {n['gold']} | {n['precision']:.4f} | {n['recall']:.4f} | {n['f1']:.4f} |", "",
        f"全量验证集差值 **{(n['f1']-c['f1']):.4f}**（{100*(n['f1']-c['f1']):.2f} 个百分点）。配对重采样 95% 分位区间 **[{b['micro']['lower_2_5_percentile']:.4f}, {b['micro']['upper_97_5_percentile']:.4f}]**；差值不大于零的重采样占比 **{b['micro']['fraction_at_or_below_zero']:.3%}**。这是对当前验证数据波动的描述，并非官方测试成绩或独立的泛化保证。", "",
        "## 按类别的差值", "",
        "| 类型 | 候选 F1 | 神经 F1 | 差值 | 配对重采样 95% 分位区间 |", "|---|---:|---:|---:|---:|",
    ]
    for kind in TYPES:
        x = result["metrics"]["candidate_per_type"][kind]["f1"]
        y = result["metrics"]["neural_per_type"][kind]["f1"]
        ci = b["per_type"][kind]
        rows.append(f"| `{kind}` | {x:.4f} | {y:.4f} | {y-x:+.4f} | [{ci['lower_2_5_percentile']:+.4f}, {ci['upper_97_5_percentile']:+.4f}] |")
    rows += ["", "分类型结果是探索性分析：每类样本量不同，区间宽度也不同；这里没有做多重比较校正，不能据此把类别差异解释为因果。`dep`（科室）与整体趋势相反，应单独复核其漏检和类别混淆。", "",
             "## 同一金标实体上的配对结局", "",
             "| 两模型都正确 | 仅候选正确 | 仅神经正确 | 两模型都漏检 |", "|---:|---:|---:|---:|",
             f"| {result['gold_outcomes']['all']['both_correct']} | {result['gold_outcomes']['all']['candidate_only']} | {result['gold_outcomes']['all']['neural_only']} | {result['gold_outcomes']['all']['neither_correct']} |", "",
             "这里比较的是**金标实体是否被正确识别**；误报另由上面的预测实体数和 Precision 反映。两模型各自的正确数应等于相关列之和。", "",
             "## 金标实体分组召回", "",
             "| 分组 | 金标数 | 候选命中 / 召回 | 神经命中 / 召回 |", "|---|---:|---:|---:|"]
    names = {"seen_surface":"训练集中已见同类词面", "unseen_surface":"训练集中未见同类词面",
             "overlap_gold":"与另一金标重叠", "nonoverlap_gold":"不与另一金标重叠"}
    for key, name in names.items():
        x = result["gold_groups"][key]
        rows.append(f"| {name} | {x['gold']} | {x['candidate_tp']} / {x['candidate_recall']:.2%} | {x['neural_tp']} / {x['neural_recall']:.2%} |")
    rows += ["", "以上是**金标实体召回**，不是各分组的 Precision 或 F1。两个维度（词面是否已见、是否重叠）会交叉，行数不可直接相加。词典候选模型对未见同类词面的召回受候选生成结构限制。", "",
             "## 文本长度分组（同一验证集）", "",
             "| 原文字符数 | 记录数 | 候选 Micro F1 | 神经 Micro F1 |", "|---|---:|---:|---:|"]
    for key, name in (("1_to_64","1–64"),("65_to_180","65–180"),("over_180",">180")):
        x=result["length_groups"][key]
        rows.append(f"| {name} | {x['records']} | {x['candidate']['f1']:.4f} | {x['neural']['f1']:.4f} |")
    rows += ["", "长度 >180 字的分组仅有 61 条记录，其 F1 仅作探索性描述。", "",
             "## 复核与局限", "",
             "- 两种方法的全量 TP、预测数、金标数均与原有保存报告逐项一致；原始文件 SHA-256 和精确统计见同名 JSON。",
             f"- 本次重载的候选模型来自 scikit-learn {result['candidate_model_sklearn_version']}，当前环境为 {result['runtime_sklearn_version']}；跨版本反序列化可能改变行为，因此用原报告的整数计数做了强制复核。模型文件只应从可信来源加载。",
             "- 神经权重的第 2 轮已用**这同一个完整验证集**挑选。因此配对重采样区间只描述当前固定模型与验证数据的行抽样稳定性，不能视为从未参与模型选择的测试集置信区间。",
             "- 本实验没有重新推理不同阈值，也没有解释第 3 轮回落的具体原因；阈值对照需要 PyTorch 环境和保存的权重重新前向。",
             "- 按类别、长短文本与重叠状态的分组属于探索性切片，金标重叠和长度分组可能共同影响结果；正式因果归因需要控制变量实验。", ""]
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description="同一 CMeEE 验证集上的候选/神经模型配对比较")
    parser.add_argument("--dev", default="data/CMeEE_dev.json")
    parser.add_argument("--train", default="data/CMeEE_train.json")
    parser.add_argument("--neural-predictions", default="outputs/best/dev_predictions.json")
    parser.add_argument("--neural-run", default="outputs/best/run.json")
    parser.add_argument("--candidate-model", default="outputs/candidate_baseline.joblib")
    parser.add_argument("--candidate-report", default="reports/candidate_baseline.json")
    parser.add_argument("--output", default="reports/neural_paired_bootstrap.json")
    parser.add_argument("--markdown", default="reports/neural_paired_bootstrap.md")
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()
    if args.repeats < 100:
        parser.error("重采样次数至少为 100")

    started = time.monotonic()
    dev, train = load_records(args.dev), load_records(args.train)
    gold = [set(validate_record(record)) for record in dev]
    candidate, count, version_warnings = _candidate_predictions(dev, args.candidate_model)
    neural = _neural_predictions(dev, args.neural_predictions)
    c_metrics = score(gold, candidate)
    n_metrics = score(gold, neural)
    expected_c = json.loads(Path(args.candidate_report).read_text(encoding="utf-8"))["metrics"]["micro"]
    expected_n = json.loads(Path(args.neural_run).read_text(encoding="utf-8"))["metrics"]["micro"]
    _same_counts(c_metrics["micro"], expected_c, "候选模型")
    _same_counts(n_metrics["micro"], expected_n, "神经模型")
    c_rows, c_types = _counts(gold, candidate)
    n_rows, n_types = _counts(gold, neural)
    boot = _paired_bootstrap(c_rows, n_rows, c_types, n_types, args.repeats, args.seed)
    groups, length_results = _groups(dev, gold, candidate, neural, train)
    outcomes = _gold_outcomes(gold, candidate, neural)
    if (sum(outcomes["all"].values()) != c_metrics["micro"]["gold"]
            or outcomes["all"]["both_correct"] + outcomes["all"]["candidate_only"] != c_metrics["micro"]["tp"]
            or outcomes["all"]["both_correct"] + outcomes["all"]["neural_only"] != n_metrics["micro"]["tp"]):
        raise AssertionError("配对金标结局与整体 TP 不一致")
    source_versions = [re.search(r"version ([0-9.]+)", warning)
                       for warning in version_warnings]
    source_version = next((match.group(1) for match in source_versions if match),
                          sklearn.__version__)
    result = {
        "method": "paired document bootstrap on saved full-dev predictions; no retraining",
        "dev_records": len(dev), "train_records": len(train), "candidate_count": count,
        "repeats": args.repeats, "seed": args.seed,
        "hashes": {name: _sha256(path) for name, path in {
            "dev": args.dev, "train": args.train, "neural_predictions": args.neural_predictions,
            "neural_run": args.neural_run, "candidate_model": args.candidate_model}.items()},
        "candidate_model_sklearn_version": source_version,
        "runtime_sklearn_version": sklearn.__version__, "model_load_warnings": version_warnings,
        "metrics": {"candidate": c_metrics["micro"], "neural": n_metrics["micro"],
                    "candidate_per_type": c_metrics["per_type"],
                    "neural_per_type": n_metrics["per_type"]},
        "bootstrap": boot, "gold_groups": groups, "length_groups": length_results,
        "gold_outcomes": outcomes,
        "elapsed_seconds": time.monotonic()-started,
        "limitations": ["same dev set was previously used to select best neural epoch",
                        "bootstrap is over validation rows; no official test score",
                        "category and length analyses are exploratory, not causal"],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    Path(args.markdown).write_text(_markdown(result), encoding="utf-8")
    print(f"验证 {len(dev)} 条、候选 {count} 个，重采样 {args.repeats} 次；"
          f"F1 差值 {n_metrics['micro']['f1']-c_metrics['micro']['f1']:.4f}；"
          f"报告 {args.markdown}，耗时 {result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
