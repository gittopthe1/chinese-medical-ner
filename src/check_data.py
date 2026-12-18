import argparse
import json
from pathlib import Path

from .data import inspect, load_records, window_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--output", default="reports/data_check.json")
    parser.add_argument("--window-size", type=int, default=180)
    parser.add_argument("--overlap", type=int, default=112)
    args = parser.parse_args()
    report = {}
    for file in args.files:
        records = load_records(file)
        summary = inspect(records)
        if not summary["errors"]:
            summary["training_windows"] = len(window_records(records, args.window_size, args.overlap))
        report[Path(file).name] = summary
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"数据检查完成：{target}")
    for name, summary in report.items():
        print(name, "样本:", summary["samples"], "错误:", len(summary["errors"]),
              "重叠实体对:", summary["overlapping_pairs"])
    if any(item["errors"] for item in report.values()):
        raise SystemExit("发现不合法标注；请查看报告后再训练")


if __name__ == "__main__":
    main()
