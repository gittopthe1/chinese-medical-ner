"""Generate factual validation report from an actual completed training run."""
import argparse
import json
from pathlib import Path

from .data import TYPES, load_records, validate_record
from .metrics import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="outputs/best")
    parser.add_argument("--dev", default="data/CMeEE_dev.json")
    parser.add_argument("--output", default="reports/evaluation.md")
    args = parser.parse_args()
    model_dir = Path(args.model_dir)
    run = json.loads((model_dir / "run.json").read_text(encoding="utf-8"))
    actual = load_records(args.dev)
    predicted = load_records(model_dir / "dev_predictions.json")
    if len(actual) != len(predicted):
        raise ValueError("预测结果与验证集长度不一致")
    if any(a["text"] != p["text"] for a, p in zip(actual, predicted, strict=True)):
        raise ValueError("预测文本与验证集顺序不一致")
    gold = [validate_record(x) for x in actual]
    pred = [validate_record(x) for x in predicted]
    metrics = score(gold, pred)
    if abs(metrics["micro"]["f1"] - run["metrics"]["micro"]["f1"]) > 1e-8:
        raise ValueError("指标与训练时记录不一致")
    lines = [
        "# 中文医疗文本实体识别验证报告", "",
        f"- 验证样本数：{len(actual)}",
        f"- 最优轮次：{run['best_epoch']}",
        f"- 训练设备：{run['device']}",
        f"- 训练耗时：{run['duration_seconds']:.1f} 秒",
        "- 匹配规则：实体类型和闭区间字符位置均完全相同。", "",
        "| 类别 | Precision | Recall | F1 | 正确数 | 标注数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in ["micro", *TYPES]:
        v = metrics["micro"] if label == "micro" else metrics["per_type"][label]
        lines.append(f"| {label} | {v['precision']:.4f} | {v['recall']:.4f} | "
                     f"{v['f1']:.4f} | {v['tp']} | {v['gold']} |")
    lines += ["", "## 待人工复核的错误案例", "",
              "以下为程序抽样的错误记录；分类和原因需要人工检查。", ""]
    count = 0
    for index, (record, gs, ps) in enumerate(zip(actual, gold, pred, strict=True)):
        if set(gs) == set(ps):
            continue
        lines += [
            f"### 案例 {count + 1}  验证集第 {index} 条", "",
            f"原文：{record['text']}", "",
            f"标注：{sorted(gs)}", "",
            f"预测：{sorted(ps)}", "",
            "原因分析：待人工填写。", "",
        ]
        count += 1
        if count == 20:
            break
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告已生成：{target}；待复核案例 {count} 条")


if __name__ == "__main__":
    main()
