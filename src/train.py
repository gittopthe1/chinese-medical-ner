"""Run from repo root: python -m src.train --train ... --dev ..."""
import argparse
import json
import random
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from .data import load_records, validate_record, TYPES
from .metrics import score
from .model import SpanModel, span_loss
from .pipeline import encode_records, collate, merge_predictions


def evaluate(model, prepared, records, batch_size, device):
    predicted = merge_predictions(model, prepared, records, batch_size, device)
    gold = [validate_record(r) for r in records]
    return score(gold, predicted), predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/CMeEE_train.json")
    parser.add_argument("--dev", default="data/CMeEE_dev.json")
    parser.add_argument("--model", default="hfl/chinese-macbert-base")
    parser.add_argument("--output", default="outputs/best")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--window-size", type=int, default=180)
    parser.add_argument("--overlap", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = load_records(args.train)
    dev = load_records(args.dev)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("必须使用支持 offset_mapping 的 fast tokenizer")
    train_data = encode_records(train, tokenizer, args.max_length, args.window_size, args.overlap)
    dev_data = encode_records(dev, tokenizer, args.max_length, args.window_size, args.overlap)
    model = SpanModel(model_name=args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                           batch["offsets"].to(device))
            loss = span_loss(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        metrics, predictions = evaluate(model, dev_data, dev, args.batch_size, device)
        f1 = metrics["micro"]["f1"]
        print(f"epoch={epoch} loss={sum(losses)/len(losses):.4f} dev_micro_f1={f1:.4f}")
        if f1 > best:
            best = f1
            torch.save(model.cpu().state_dict(), out / "model.pt")
            model.encoder.config.save_pretrained(out)
            tokenizer.save_pretrained(out)
            (out / "run.json").write_text(
                json.dumps({**vars(args), "best_epoch": epoch, "duration_seconds": time.time()-started,
                            "metrics": metrics, "device": str(device)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (out / "dev_predictions.json").write_text(
                json.dumps([{"text": r["text"], "entities": [
                    {"type": k, "start_idx": a, "end_idx": b, "entity": r["text"][a:b+1]}
                    for k, a, b in spans]} for r, spans in zip(dev, predictions)],
                    ensure_ascii=False, indent=2), encoding="utf-8",
            )
            model.to(device)
    print(f"最优验证集 Micro F1={best:.4f}，模型保存于 {out}")


if __name__ == "__main__":
    main()
