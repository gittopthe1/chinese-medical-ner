"""Exploratory department-class routing on the saved CMeEE validation split.

No neural forward pass. The same dev split selected the neural epoch, so this
experiment cannot justify a new independent test or deployment claim.
"""
import argparse
import json
from pathlib import Path

from .data import load_records, validate_record
from .metrics import score
from .paired_bootstrap import _candidate_predictions, _neural_predictions, _same_counts


def evaluate(dev, candidate, neural):
    if not len(dev) == len(candidate) == len(neural):
        raise ValueError("三组验证记录数量不同")
    gold = [set(validate_record(row)) for row in dev]
    replacement = [
        {span for span in n if span[0] != "dep"} | {span for span in c if span[0] == "dep"}
        for c, n in zip(candidate, neural, strict=True)
    ]
    union = [
        n | {span for span in c if span[0] == "dep"}
        for c, n in zip(candidate, neural, strict=True)
    ]
    symptom_union = [
        n | {span for span in c if span[0] == "sym"}
        for c, n in zip(candidate, neural, strict=True)
    ]
    return {
        key: score(gold, rows)
        for key, rows in (
            ("candidate", candidate), ("neural", neural),
            ("candidate_dep_replaces_neural_dep", replacement),
            ("candidate_dep_added_to_neural", union),
            ("candidate_sym_added_to_neural", symptom_union),
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", default="data/CMeEE_dev.json")
    parser.add_argument("--candidate-model", default="outputs/candidate_baseline.joblib")
    parser.add_argument("--candidate-report", default="reports/candidate_baseline.json")
    parser.add_argument("--neural-predictions", default="outputs/best/dev_predictions.json")
    parser.add_argument("--neural-run", default="outputs/best/run.json")
    parser.add_argument("--output", default="reports/ner_dep_routing.json")
    parser.add_argument("--markdown", default="reports/ner_dep_routing.md")
    args = parser.parse_args()
    dev = load_records(args.dev)
    candidate, _, warnings = _candidate_predictions(dev, args.candidate_model)
    neural = _neural_predictions(dev, args.neural_predictions)
    results = evaluate(dev, candidate, neural)
    baseline = json.loads(Path(args.candidate_report).read_text(encoding="utf-8"))
    run = json.loads(Path(args.neural_run).read_text(encoding="utf-8"))
    _same_counts(results["candidate"]["micro"], baseline["metrics"]["micro"], "候选模型")
    _same_counts(results["neural"]["micro"], run["metrics"]["micro"], "神经模型")
    report = {
        "scope": "exploratory routing on same 5000-record dev set; no new training",
        "records": len(dev),
        "metrics": {name: {"micro": metrics["micro"],
                           "dep": metrics["per_type"]["dep"],
                           "sym": metrics["per_type"]["sym"]}
                    for name, metrics in results.items()},
        "model_load_warnings": warnings,
        "limitations": [
            "the same dev split selected the best neural epoch",
            "routing alternatives were compared on this same dev split",
            "no independent test score and no deployment performance guarantee",
        ],
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 科室类候选模型路由实验（探索性）", "",
        "复用 5000 条验证集的已保存神经预测，并在同一原文重新运行候选模型；",
        "先核对两种原模型的 TP、预测数、金标数与原始报告完全一致，再比较科室路由及症状并入。",
        "没有重新训练神经模型，没有改变默认推理行为。", "",
        "| 规则 | 整体 TP | 整体预测 | Micro F1 | 科室 F1 | 症状 F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "candidate": "原候选模型",
        "neural": "原神经模型",
        "candidate_dep_replaces_neural_dep": "仅科室改用候选模型",
        "candidate_dep_added_to_neural": "将候选科室预测并入神经模型",
        "candidate_sym_added_to_neural": "将候选症状预测并入神经模型",
    }
    for key, title in names.items():
        m = report["metrics"][key]["micro"]
        d = report["metrics"][key]["dep"]
        s = report["metrics"][key]["sym"]
        lines.append(f"| {title} | {m['tp']} | {m['pred']} | {m['f1']:.6f} | "
                     f"{d['f1']:.6f} | {s['f1']:.6f} |")
    lines += ["", "## 结论与限制", "",
              "这是在**同一个验证集**上对科室类路由的事后探索。神经模型最优轮次也曾由该验证集选择；",
              "即使某一规则在表内略高，也不能将其作为独立测试成绩，更不能据此声称改善了九类识别。",
              "默认演示继续使用原神经模型；要考虑上线需另设未用于调参的评估数据。",
              "症状候选并入虽提高了症状 F1，但明显增加误报并降低整体 Micro F1，因此未加入运行模式。",
              "候选模型从可信源码包载入；跨版本 scikit-learn 警告和整数指标核对记录见同名 JSON。", ""]
    md = Path(args.markdown)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"科室路由分析完成：{target}、{md}")


if __name__ == "__main__":
    main()
