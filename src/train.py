"""Train SpanModel with RoPE Efficient GlobalPointer, cosine warmup, AMP, FGM, R-Drop, and EMA.

Run from repo root:
    python -m src.train --train data/processed/CMeEE_train.json --dev data/CMeEE_dev.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .data import TYPES, load_records, validate_record
from .metrics import score
from .model import SpanModel, rdrop_loss, span_loss
from .pipeline import collate, encode_records, merge_predictions


class EMA:
    """Exponential Moving Average of model parameters for stabler validation generalization."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.backup: dict[str, torch.Tensor] = {}

    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def apply(self, model: torch.nn.Module) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].data)

    def restore(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name].data)
        self.backup = {}


class FGM:
    """Fast Gradient Method adversarial perturbation on token embeddings."""

    def __init__(self, model: torch.nn.Module, eps: float = 0.5) -> None:
        self.model = model
        self.eps = eps
        self.backup: dict[str, torch.Tensor] = {}

    def attack(self, emb_name: str = "word_embeddings") -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name and param.grad is not None:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm > 0 and not torch.isnan(norm):
                    param.data.add_(self.eps * param.grad / norm)

    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}


def compute_class_weights(records: list[dict[str, Any]], power: float = 0.35) -> torch.Tensor:
    counts = Counter()
    for record in records:
        for kind, _, _ in validate_record(record):
            counts[kind] += 1
    max_count = max(counts.values()) if counts else 1
    weights = []
    for kind in TYPES:
        freq = max(1, counts.get(kind, 1))
        weights.append((max_count / freq) ** power)
    tensor = torch.tensor(weights, dtype=torch.float32)
    return tensor / tensor.mean()


def evaluate(
    model: torch.nn.Module,
    prepared: list[dict[str, Any]],
    records: list[dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], list[list[tuple[str, int, int]]]]:
    predicted = merge_predictions(model, prepared, records, batch_size, device)
    gold = [validate_record(r) for r in records]
    return score(gold, predicted), predicted


def _amp_context(device: torch.device, amp_mode: str):
    if device.type != "cuda" or amp_mode == "off":
        return nullcontext(), None
    if amp_mode == "bf16" or (amp_mode == "auto" and torch.cuda.is_bf16_supported()):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16), None
    return torch.amp.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Chinese Medical NER SpanModel (2026 recipe)")
    parser.add_argument("--train", default="data/processed/CMeEE_train.json")
    parser.add_argument("--dev", default="data/CMeEE_dev.json")
    parser.add_argument("--model", default="hfl/chinese-roberta-wwm-ext")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--output", default="outputs/best")
    parser.add_argument("--architecture", choices=("efficient_gp", "legacy_gp"), default="efficient_gp")
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--inner-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--tokenization-mode", choices=("medical_hybrid", "char"), default="medical_hybrid")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--window-size", type=int, default=384)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto")
    parser.add_argument("--fgm-eps", type=float, default=0.5)
    parser.add_argument("--rdrop-alpha", type=float, default=0.3)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--class-balance", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_records = load_records(args.train)
    dev_records = load_records(args.dev)
    tokenizer_source = args.init_checkpoint or args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("必须使用支持 offset_mapping 的 fast tokenizer")

    train_data = encode_records(
        train_records,
        tokenizer,
        max_length=args.max_length,
        size=args.window_size,
        overlap=args.overlap,
        tokenization_mode=args.tokenization_mode,
    )
    dev_data = encode_records(
        dev_records,
        tokenizer,
        max_length=args.max_length,
        size=args.window_size,
        overlap=args.overlap,
        tokenization_mode=args.tokenization_mode,
    )

    if args.init_checkpoint:
        from .model import load_model

        model = load_model(args.init_checkpoint, device)
    else:
        model = SpanModel(
            model_name=args.model,
            architecture=args.architecture,
            use_rope=not args.no_rope,
            inner_dim=args.inner_dim,
            dropout=args.dropout,
        ).to(device)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    encoder_params = [
        {
            "params": [
                p
                for n, p in model.encoder.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "lr": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.encoder.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "lr": args.learning_rate,
            "weight_decay": 0.0,
        },
    ]
    head_params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not n.startswith("encoder.") and p.requires_grad
            ],
            "lr": args.head_lr,
            "weight_decay": args.weight_decay,
        }
    ]
    optimizer = torch.optim.AdamW(encoder_params + head_params)
    loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, pad_to_batch=True),
    )
    steps_per_epoch = max(1, math.ceil(len(loader) / max(1, args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    class_weights = compute_class_weights(train_records).to(device) if args.class_balance else None
    ema = EMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    fgm = FGM(model, eps=args.fgm_eps) if args.fgm_eps > 0 else None
    autocast_ctx, scaler = _amp_context(device, args.amp)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(loader, 1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            offsets = batch["offsets"].to(device)
            labels = batch["labels"].to(device)

            with autocast_ctx:
                logits = model(ids, mask, offsets)
                loss = span_loss(logits, labels, class_weights=class_weights)
                if args.rdrop_alpha > 0:
                    logits2 = model(ids, mask, offsets)
                    loss2 = span_loss(logits2, labels, class_weights=class_weights)
                    valid_tok = (offsets[..., 1] > offsets[..., 0]) & mask.bool()
                    valid_span = (
                        valid_tok[:, None, :, None]
                        & valid_tok[:, None, None, :]
                        & torch.ones(ids.shape[1], ids.shape[1], device=device, dtype=torch.bool).triu()[None, None]
                    )
                    loss = 0.5 * (loss + loss2) + args.rdrop_alpha * rdrop_loss(logits, logits2, valid_span)
                scaled_loss = loss / max(1, args.grad_accum)

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if fgm is not None:
                fgm.attack()
                with autocast_ctx:
                    adv_logits = model(ids, mask, offsets)
                    adv_loss = span_loss(adv_logits, labels, class_weights=class_weights) / max(1, args.grad_accum)
                if scaler is not None:
                    scaler.scale(adv_loss).backward()
                else:
                    adv_loss.backward()
                fgm.restore()

            losses.append(float(loss.item()))
            if step_idx % max(1, args.grad_accum) == 0 or step_idx == len(loader):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

        if ema is not None:
            ema.apply(model)
        metrics, predictions = evaluate(model, dev_data, dev_records, max(args.batch_size, 8), device)
        f1 = metrics["micro"]["f1"]
        print(f"epoch={epoch} loss={sum(losses)/len(losses):.4f} dev_micro_f1={f1:.4f}")
        if f1 > best:
            best = f1
            state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(state_cpu, out / "model.pt")
            model.encoder.config.save_pretrained(out)
            tokenizer.save_pretrained(out)
            run_payload = {
                **vars(args),
                "use_rope": not args.no_rope,
                "best_epoch": epoch,
                "duration_seconds": time.time() - started,
                "metrics": metrics,
                "device": str(device),
            }
            (out / "run.json").write_text(json.dumps(run_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            (out / "dev_predictions.json").write_text(
                json.dumps(
                    [
                        {
                            "text": r["text"],
                            "entities": [
                                {"type": k, "start_idx": a, "end_idx": b, "entity": r["text"][a : b + 1]}
                                for k, a, b in spans
                            ],
                        }
                        for r, spans in zip(dev_records, predictions, strict=True)
                    ],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        if ema is not None:
            ema.restore(model)

    print(f"最优验证集 Micro F1={best:.4f}，模型保存于 {out}")
    if args.export_onnx:
        from .export_onnx import export_model

        export_model(out, quantize=True)


if __name__ == "__main__":
    main()
