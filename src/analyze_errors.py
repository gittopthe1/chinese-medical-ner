"""Analyze saved CMeEE validation predictions without rerunning the model.

Run from the project root:
    python -m src.analyze_errors

The aggregate report omits validation text. The separate private review file
contains selected original examples and must not be added to the source ZIP.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .data import TYPES, load_records, validate_record
from .metrics import score

LABELS = {
    "exact_span_wrong_type": "边界相同、类别不同",
    "same_type_boundary": "类别相同、边界有交集",
    "different_type_overlap": "类别和边界均不同、位置有交集",
    "no_overlap": "无交集预测",
}


def overlap(first, second):
    return first[1] <= second[2] and second[1] <= first[2]


def classify(span, other_spans):
    kind, start, end = span
    if any(a == start and b == end and k != kind for k, a, b in other_spans):
        return "exact_span_wrong_type"
    if any(other[0] == kind and overlap(span, other) for other in other_spans):
        return "same_type_boundary"
    if any(overlap(span, other) for other in other_spans):
        return "different_type_overlap"
    return "no_overlap"


def percent(numerator, denominator):
    return f"{numerator / denominator:.2%}" if denominator else "—"


def describe(spans, text):
    return ", ".join(f"{kind} [{a},{b}] {text[a:b + 1]!r}"
                     for kind, a, b in sorted(spans)) or "无"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default="data/CMeEE_dev.json")
    parser.add_argument("--pred", default="outputs/best/dev_predictions.json")
    parser.add_argument("--train", default="data/processed/CMeEE_train.json")
    parser.add_argument("--run", default="outputs/best/run.json")
    parser.add_argument("--output", default="reports/neural_error_analysis.md")
    parser.add_argument("--private-cases", default="reports/neural_error_cases_private.md")
    args = parser.parse_args()

    actual = load_records(args.gold)
    predicted = load_records(args.pred)
    train = load_records(args.train)
    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    if len(actual) != len(predicted):
        raise ValueError("预测和标准记录数量不同")
    if any(a["text"] != p["text"] for a, p in zip(actual, predicted, strict=True)):
        raise ValueError("预测和标准文本顺序不同")
    gold = [set(validate_record(item)) for item in actual]
    pred = [set(validate_record(item)) for item in predicted]
    metrics = score(gold, pred)
    if any(metrics["micro"][key] != run["metrics"]["micro"][key]
           for key in ("tp", "gold", "pred")):
        raise ValueError("重新计算的指标与训练记录不一致")

    lexicon = defaultdict(set)
    for record in train:
        for kind, start, end in validate_record(record):
            lexicon[kind].add(record["text"][start:end + 1])
    fn_reason = Counter()
    fp_reason = Counter()
    fn_per_type = defaultdict(Counter)
    seen = defaultdict(Counter)
    groups = defaultdict(Counter)
    examples = defaultdict(list)
    flagged_rows = set()

    for row, (record, gs, ps) in enumerate(zip(actual, gold, pred, strict=True)):
        true_positive = gs & ps
        remaining_gold = gs - ps
        remaining_pred = ps - gs
        if remaining_gold or remaining_pred:
            flagged_rows.add(row)
        for span in gs:
            kind, start, end = span
            status = "seen" if record["text"][start:end + 1] in lexicon[kind] else "unseen"
            seen[status]["gold"] += 1
            seen[status]["tp"] += span in true_positive
            context = "overlapping" if any(other != span and overlap(span, other) for other in gs) else "isolated"
            groups[context]["gold"] += 1
            groups[context]["tp"] += span in true_positive
            length_group = "long_text" if len(record["text"]) > 180 else "short_text"
            groups[length_group]["gold"] += 1
            groups[length_group]["tp"] += span in true_positive
        for span in remaining_gold:
            reason = classify(span, remaining_pred)
            fn_reason[reason] += 1
            fn_per_type[span[0]][reason] += 1
            examples[f"fn_{span[0]}"].append((row, reason))
            examples[reason].append((row, reason))
        for span in remaining_pred:
            fp_reason[classify(span, remaining_gold)] += 1

    micro = metrics["micro"]
    assert sum(fn_reason.values()) == micro["gold"] - micro["tp"]
    assert sum(fp_reason.values()) == micro["pred"] - micro["tp"]
    lines = [
        "# 神经模型验证集错误分析（自动统计）", "",
        "数据：最优第 2 轮保存的 5,000 条验证预测，与原始验证标注逐条对齐。",
        "分析依据是字符闭区间、实体类别和字符串；分类为启发式统计，不能替代人工判断。",
        "本报告不包含验证集原文，带原文的 20 条复核案例单独保存在本地。", "",
        "## 整体结果", "",
        f"TP **{micro['tp']}**，FN **{micro['gold'] - micro['tp']}**，"
        f"FP **{micro['pred'] - micro['tp']}**；Precision **{micro['precision']:.4f}**，"
        f"Recall **{micro['recall']:.4f}**，Micro F1 **{micro['f1']:.4f}**。"
        f"出现任一种错误的记录数为 **{len(flagged_rows)} / {len(actual)}**。", "",
        "| 类别 | 标注 | 预测 | 正确 | Precision | Recall | F1 | 漏检 | 多检 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in TYPES:
        row = metrics["per_type"][kind]
        lines.append(f"| {kind} | {row['gold']} | {row['pred']} | {row['tp']} | "
                     f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
                     f"{row['gold'] - row['tp']} | {row['pred'] - row['tp']} |")
    lines += ["", "## 未完全匹配实体的自动归类", "",
              "同一错误实体只归入一类，按表中顺序优先匹配。相近预测可同时关联多个标注，"
              "所以这些数字不等于人工确认的独立错误原因。", "",
              "| 自动归类 | 漏检（按标注） | 多检（按预测） |",
              "|---|---:|---:|"]
    for reason, label in LABELS.items():
        lines.append(f"| {label} | {fn_reason[reason]} | {fp_reason[reason]} |")
    lines += ["", "## 分组召回（诊断线索）", "",
              "| 分组 | 标注实体 | 正确实体 | 召回 |", "|---|---:|---:|---:|"]
    for key, label in [("seen", "训练词典中见过的同类别词面"),
                       ("unseen", "训练词典中未见的同类别词面")]:
        row = seen[key]
        lines.append(f"| {label} | {row['gold']} | {row['tp']} | {percent(row['tp'], row['gold'])} |")
    for key, label in [("overlapping", "与其他金标实体位置重叠"),
                       ("isolated", "与其他金标实体位置不重叠"),
                       ("long_text", "原文长度超过 180 字"),
                       ("short_text", "原文长度不超过 180 字")]:
        row = groups[key]
        lines.append(f"| {label} | {row['gold']} | {row['tp']} | {percent(row['tp'], row['gold'])} |")
    lines += ["", "## 低召回类别的漏检归类", "",
              "| 类别 | 标注数 | 漏检 | 类别不同 | 边界不同 | 类别与边界不同 | 无交集预测 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for kind in ("sym", "ite", "dep"):
        row = metrics["per_type"][kind]
        c = fn_per_type[kind]
        lines.append(f"| {kind} | {row['gold']} | {row['gold'] - row['tp']} | "
                     f"{c['exact_span_wrong_type']} | {c['same_type_boundary']} | "
                     f"{c['different_type_overlap']} | {c['no_overlap']} |")

    selector = [("fn_sym", 4), ("fn_ite", 4), ("fn_dep", 4),
                ("exact_span_wrong_type", 4), ("same_type_boundary", 4)]
    rng = random.Random(42)
    selected = []
    chosen = set()
    for group, maximum in selector:
        pool = examples[group][:]
        rng.shuffle(pool)
        for row, reason in pool:
            if row not in chosen:
                selected.append((row, group, reason))
                chosen.add(row)
                if sum(1 for _, g, _ in selected if g == group) == maximum:
                    break
    selected.sort()
    lines += ["", "## 人工复核索引", "",
              "按固定种子 42 从症状、检验、科室漏检及两类局部错误中抽取不重复记录；"
              "详见本地私有复核文件。索引仅用于查找，不代表随机总体误差率。", "",
              "自动初判针对抽样焦点实体；同一记录可能含多种错误。", "",
              "| 验证记录索引（从 0 开始） | 抽样组 | 自动初判 |",
              "|---:|---|---|"]
    for row, group, reason in selected:
        lines.append(f"| {row} | {group} | {LABELS[reason]} |")
    lines += ["", "## 下一步", "",
              "1. 对上述案例结合标注指南复核边界、类别和语境，不将自动归类当成错误原因。",
              "2. 按类别比较阈值调整对 Precision 与 Recall 的影响，并使用固定验证划分记录全部设置。",
              "3. 后续独立测试集只用于最终评估，不对其反复调参。", ""]

    private_lines = ["# 20 条验证错误人工复核工作单（仅供本地使用）", "",
                     "记录文本来自验证集，不纳入源码压缩包。自动初判不代表人工结论。", ""]
    for row, group, reason in selected:
        text = actual[row]["text"]
        gs, ps = gold[row], pred[row]
        private_lines += [f"## 验证记录 {row}（{group}；{LABELS[reason]}）", "",
                          f"原文：{text}", "",
                          f"漏检：{describe(gs - ps, text)}", "",
                          f"多检：{describe(ps - gs, text)}", "",
                          "人工结论：待复核。", ""]

    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    private_target = Path(args.private_cases)
    private_target.parent.mkdir(parents=True, exist_ok=True)
    private_target.write_text("\n".join(private_lines), encoding="utf-8")
    print(f"分析完成：{target}；本地私有复核案例：{private_target}（{len(selected)} 条）")


if __name__ == "__main__":
    main()
