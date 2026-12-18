"""Generate and check an unlabeled CMeEE test prediction file.

Run from the project root:
    python -m src.predict_test --test data/CMeEE_test.json
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .data import TYPES, load_records, windows
from .model import load_model
from .pipeline import encode_records, merge_predictions


def validate_unlabeled(records):
    if not records:
        raise ValueError("测试文件没有记录")
    for row, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("text"), str) or not record["text"].strip():
            raise ValueError(f"第 {row} 条缺少非空 text")
        if record.get("entities", []) != []:
            raise ValueError(f"第 {row} 条包含标注；此命令仅用于无标签测试集")


def build_submission(records, predictions):
    if len(records) != len(predictions):
        raise ValueError("预测条数与测试条数不一致")
    return [
        {"text": record["text"], "entities": [
            {"start_idx": start, "end_idx": end, "type": kind}
            for kind, start, end in spans
        ]}
        for record, spans in zip(records, predictions, strict=True)
    ]


def validate_submission(records, submission):
    """Validate fields, offsets and each row, including repeated texts.

The official checker checks required fields/types and text membership. This
    also checks original order and inclusive offsets to catch silent mistakes.
    """
    if len(records) != len(submission):
        raise ValueError(f"记录数不一致：测试 {len(records)}，预测 {len(submission)}")
    for row, (source, prediction) in enumerate(zip(records, submission, strict=True)):
        if not isinstance(prediction, dict) or prediction.get("text") != source["text"]:
            raise ValueError(f"第 {row} 条原文或顺序不一致")
        entities = prediction.get("entities")
        if not isinstance(entities, list):
            raise ValueError(f"第 {row} 条 entities 不是数组")
        seen = set()
        for entity in entities:
            if not isinstance(entity, dict) or not {"start_idx", "end_idx", "type"} <= entity.keys():
                raise ValueError(f"第 {row} 条实体缺少必填字段")
            start, end, kind = entity["start_idx"], entity["end_idx"], entity["type"]
            if type(start) is not int or type(end) is not int or kind not in TYPES:
                raise ValueError(f"第 {row} 条实体位置或类别无效：{entity}")
            if not 0 <= start <= end < len(source["text"]):
                raise ValueError(f"第 {row} 条实体位置越界：{entity}")
            key = (kind, start, end)
            if key in seen:
                raise ValueError(f"第 {row} 条存在重复实体：{entity}")
            seen.add(key)


def predict_chunk(model, tokenizer, records, batch_size, device, max_length, size, overlap,
                  dynamic_padding=True, tokenization_mode="char"):
    """Group by padded token length while restoring the input row order."""
    from .pipeline import pretokenize_medical_text

    groups = {}
    for index, record in enumerate(records):
        if dynamic_padding:
            needed = max(
                len(
                    tokenizer(
                        pretokenize_medical_text(chunk, mode=tokenization_mode)[0],
                        is_split_into_words=True,
                        add_special_tokens=True,
                        truncation=False,
                    )["input_ids"]
                )
                for _, chunk in windows(record["text"], size, overlap)
            )
            if needed > max_length:
                raise ValueError(f"第 {index} 条超过训练时最大长度 {max_length}，请缩小窗口")
            length = min(max_length, ((needed + 15) // 16) * 16)
        else:
            length = max_length
        groups.setdefault(length, []).append((index, record))
    predictions = [None] * len(records)
    for length, group in sorted(groups.items()):
        model_inputs = [{"text": item["text"], "entities": []} for _, item in group]
        prepared = encode_records(
            model_inputs,
            tokenizer,
            length,
            size,
            overlap,
            tokenization_mode=tokenization_mode,
        )
        spans = merge_predictions(model, prepared, model_inputs, batch_size, device)
        for (index, _), result in zip(group, spans, strict=True):
            predictions[index] = result
    return predictions


def main():
    parser = argparse.ArgumentParser(description="用已训练的最优模型生成 CMeEE 无标签测试集预测")
    parser.add_argument("--test", default="data/CMeEE_test.json")
    parser.add_argument("--model-dir", default="outputs/best")
    parser.add_argument("--output", default="outputs/submission/CMeEE_test.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--fixed-padding", action="store_true", help="按训练时的最大长度填充；更慢，用于对照")
    args = parser.parse_args()
    if args.batch_size < 1 or args.chunk_size < 1 or args.cpu_threads < 1:
        parser.error("batch-size、chunk-size、cpu-threads 必须大于零")
    out = Path(args.output)
    if out.name != "CMeEE_test.json":
        parser.error("官方提交文件必须命名为 CMeEE_test.json")
    source = Path(args.test).resolve()
    if out.resolve() == source:
        parser.error("输出路径不能覆盖原始测试集")

    records = load_records(source)
    validate_unlabeled(records)
    model_dir = Path(args.model_dir)
    config = json.loads((model_dir / "run.json").read_text(encoding="utf-8"))
    max_length = config["max_length"]
    size = config["window_size"]
    overlap = config["overlap"]
    tokenization_mode = config.get("tokenization_mode", "char")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请使用 --device cpu")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("模型 tokenizer 必须支持 fast 分词与字符位置对齐")
    model = load_model(model_dir, device)
    predictions = []
    started = time.monotonic()
    for base in range(0, len(records), args.chunk_size):
        batch = records[base:base + args.chunk_size]
        # Empty labels construct input windows only; no test F1 is calculated.
        predictions.extend(predict_chunk(model, tokenizer, batch, args.batch_size, device,
                                         max_length, size, overlap, not args.fixed_padding,
                                         tokenization_mode=tokenization_mode))
        print(f"测试预测 {min(base + len(batch), len(records))}/{len(records)}，耗时 {time.monotonic()-started:.1f}s", flush=True)

    submission = build_submission(records, predictions)
    validate_submission(records, submission)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(submission, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Also read back from disk to ensure that the exact submitted file passes.
    validate_submission(records, json.loads(out.read_text(encoding="utf-8")))
    print(f"完成：{out}，{len(submission)} 条、{sum(len(x['entities']) for x in submission)} 个预测实体。测试集无标签，不计算 F1。")


if __name__ == "__main__":
    main()
