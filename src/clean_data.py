"""Remove only demonstrably empty invalid entities; preserve every other annotation."""
import argparse
import json
from pathlib import Path

from .data import load_records, validate_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--log", default="reports/cleaning.json")
    args = parser.parse_args()
    records = load_records(args.source)
    removed = []
    for i, record in enumerate(records):
        kept = []
        for entity in record.get("entities", []):
            if entity.get("entity") == "" and entity.get("start_idx") == entity.get("end_idx", 0) + 1:
                removed.append({"row": i, "entity": entity})
            else:
                kept.append(entity)
        record["entities"] = kept
        validate_record(record)
    target = Path(args.destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"source": args.source, "destination": args.destination,
                               "removed": removed, "records": len(records)}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"保留 {len(records)} 条记录，仅移除 {len(removed)} 个空实体；清洗记录：{log}")


if __name__ == "__main__":
    main()
