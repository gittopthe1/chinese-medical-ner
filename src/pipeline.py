"""Token/character alignment, medical-aware pre-tokenization, and logit-pooled window merging."""
from __future__ import annotations

import math
import re
from typing import Any, Literal

import torch

from .data import TYPES, align, window_records

TokenizationMode = Literal["medical_hybrid", "char"]

_ASCII_RUN = re.compile(r"[A-Za-z0-9]+(?:[._+/-][A-Za-z0-9]+)*|[A-Za-z0-9]+")


def pretokenize_medical_text(
    text: str,
    mode: TokenizationMode = "medical_hybrid",
    split_boundaries: set[int] | None = None,
) -> tuple[list[str], list[tuple[int, int]]]:
    """Split CJK chars 1-by-1 while preserving intact medical ASCII tokens (CT, HbA1c, 100mg).

    If `split_boundaries` contains a gold character index inside an ASCII run, that run is split
    at the exact gold boundary so training alignment never fails.
    """
    if mode == "char":
        return list(text), [(i, i + 1) for i in range(len(text))]

    units: list[str] = []
    unit_spans: list[tuple[int, int]] = []
    pos = 0
    length = len(text)
    boundaries = split_boundaries or set()

    while pos < length:
        match = _ASCII_RUN.match(text, pos)
        if match and match.end() > match.start() + 1:
            start, end = match.start(), match.end()
            cuts = sorted({start, end, *(b for b in boundaries if start < b < end)})
            for a, b in zip(cuts, cuts[1:], strict=False):
                units.append(text[a:b])
                unit_spans.append((a, b))
            pos = end
        else:
            units.append(text[pos])
            unit_spans.append((pos, pos + 1))
            pos += 1
    return units, unit_spans


def _gold_split_boundaries(record: dict[str, Any]) -> set[int]:
    splits: set[int] = set()
    for entity in record.get("entities") or []:
        start = entity.get("start_idx")
        end = entity.get("end_idx")
        if isinstance(start, int) and isinstance(end, int):
            splits.add(start)
            splits.add(end + 1)
    return splits


def encode_records(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = 256,
    size: int = 180,
    overlap: int = 112,
    tokenization_mode: TokenizationMode = "char",
    dynamic_pad: bool = False,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for item in window_records(records, size, overlap):
        splits = _gold_split_boundaries(item)
        units, unit_spans = pretokenize_medical_text(item["text"], mode=tokenization_mode, split_boundaries=splits)
        uncut = tokenizer(units, is_split_into_words=True, add_special_tokens=True, truncation=False)
        token_count = len(uncut["input_ids"])
        if token_count > max_length:
            raise ValueError("窗口被 tokenizer 截断，请减小 --window-size")

        target_len = (
            min(max_length, max(8, ((token_count + 15) // 16) * 16))
            if dynamic_pad
            else max_length
        )
        encoding = tokenizer(
            units,
            is_split_into_words=True,
            return_offsets_mapping=True,
            truncation=True,
            max_length=target_len,
            padding="max_length",
        )
        # Keep only the head subword of each pre-tokenized unit as a valid boundary candidate
        # so multi-subword ASCII tokens (e.g. HbA1c) cannot emit duplicate spans.
        word_ids = encoding.word_ids()
        seen_words: set[int] = set()
        offsets: list[tuple[int, int]] = []
        for word_id in word_ids:
            if word_id is not None and word_id not in seen_words:
                seen_words.add(word_id)
                offsets.append(unit_spans[word_id])
            else:
                offsets.append((0, 0))

        spans = align(item, offsets)
        prepared.append(
            {
                "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
                "offsets": torch.tensor(offsets, dtype=torch.long),
                "spans": spans,
                "source_row": item["source_row"],
                "base": item["base"],
            }
        )
    return prepared


def collate(batch: list[dict[str, Any]], pad_to_batch: bool = False) -> dict[str, Any]:
    seq_len = len(batch[0]["input_ids"])
    if pad_to_batch:
        actual = max(int(x["attention_mask"].sum().item()) for x in batch)
        seq_len = min(seq_len, max(8, ((actual + 15) // 16) * 16))

    labels = torch.zeros(len(batch), len(TYPES), seq_len, seq_len)
    for b, item in enumerate(batch):
        for kind, start, end in item["spans"]:
            if start < seq_len and end < seq_len:
                labels[b, kind, start, end] = 1

    return {
        "input_ids": torch.stack([x["input_ids"][:seq_len] for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"][:seq_len] for x in batch]),
        "offsets": torch.stack([x["offsets"][:seq_len] for x in batch]),
        "labels": labels,
        "source_row": [x["source_row"] for x in batch],
        "base": [x["base"] for x in batch],
    }


def _cutoffs_tensor(threshold: float | dict[str, float], device: torch.device) -> torch.Tensor | float:
    if isinstance(threshold, dict):
        return torch.tensor([float(threshold.get(t, 0.0)) for t in TYPES], device=device)[None, :, None, None]
    return float(threshold)


def _cutoff_for_type(threshold: float | dict[str, float], kind_name: str) -> float:
    return float(threshold.get(kind_name, 0.0)) if isinstance(threshold, dict) else float(threshold)


def merge_predictions(
    model: Any,
    prepared: list[dict[str, Any]],
    originals: list[dict[str, Any]],
    batch_size: int,
    device: str | torch.device,
    threshold: float | dict[str, float] = 0.0,
    window_pool: Literal["max", "mean"] = "max",
    return_scores: bool = False,
) -> list[list[tuple[Any, ...]]]:
    from torch.utils.data import DataLoader

    model.eval()
    if not prepared:
        return [[] for _ in originals]

    pooled_logits: list[dict[tuple[str, int, int], list[float]]] = [{} for _ in originals]
    doc_windows: list[list[tuple[int, int]]] = [[] for _ in originals]
    # Collect candidate logits above threshold (or below threshold when pooling window means / scoring)
    min_cutoff = (
        min([float(threshold.get(t, 0.0)) for t in TYPES] + [0.0])
        if isinstance(threshold, dict)
        else float(threshold)
    )
    if window_pool == "mean":
        probe_cutoff = min_cutoff - 10.0
    elif return_scores:
        probe_cutoff = min_cutoff - 1.0
    else:
        probe_cutoff = min_cutoff

    with torch.inference_mode():
        for batch in DataLoader(prepared, batch_size=batch_size, collate_fn=lambda b: collate(b, pad_to_batch=True)):
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["offsets"].to(device),
            )
            cutoff_filter = (
                probe_cutoff
                if return_scores or window_pool == "mean"
                else _cutoffs_tensor(threshold, logits.device)
            )
            if window_pool == "mean":
                for b_idx in range(batch["input_ids"].shape[0]):
                    row = int(batch["source_row"][b_idx])
                    base = int(batch["base"][b_idx])
                    offs = batch["offsets"][b_idx]
                    valid_ends = offs[:, 1] > offs[:, 0]
                    if bool(valid_ends.any()):
                        valid_offs = offs[valid_ends]
                        ws = base + int(valid_offs[:, 0].min())
                        we = base + int(valid_offs[:, 1].max()) - 1
                        doc_windows[row].append((ws, we))

            candidates = (logits > cutoff_filter).nonzero(as_tuple=False).tolist()
            for b, kind, start, end in candidates:
                offsets = batch["offsets"][b]
                char_start = batch["base"][b] + int(offsets[start, 0])
                char_end = batch["base"][b] + int(offsets[end, 1]) - 1
                row = batch["source_row"][b]
                if 0 <= char_start <= char_end < len(originals[row]["text"]):
                    key = (TYPES[kind], char_start, char_end)
                    val = float(logits[b, kind, start, end])
                    pooled_logits[row].setdefault(key, []).append(val)

    output: list[list[tuple[Any, ...]]] = []
    for row_idx, row_scores in enumerate(pooled_logits):
        accepted: list[tuple[Any, ...]] = []
        windows = doc_windows[row_idx]
        for (kind_name, char_start, char_end), vals in row_scores.items():
            cutoff = _cutoff_for_type(threshold, kind_name)
            if window_pool == "mean":
                covering = sum(1 for ws, we in windows if ws <= char_start and char_end <= we)
                denom = max(len(vals), covering)
                missing = max(0, denom - len(vals))
                agg = (sum(vals) + missing * probe_cutoff) / denom
            else:
                agg = max(vals)
            if agg > cutoff:
                if return_scores:
                    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, agg - cutoff))))
                    accepted.append((kind_name, char_start, char_end, agg, prob))
                else:
                    accepted.append((kind_name, char_start, char_end))
        accepted.sort(key=lambda e: (e[1], e[2], e[0]))
        output.append(accepted)
    return output


def predict_text(
    model: Any,
    tokenizer: Any,
    text: str,
    device: str | torch.device,
    max_length: int = 256,
    size: int = 180,
    overlap: int = 112,
    threshold: float | dict[str, float] = 0.0,
    tokenization_mode: TokenizationMode = "char",
    return_scores: bool = False,
) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入非空文本")
    if len(text) > 10000:
        raise ValueError("最多输入 10000 个字符")
    record = {"text": text, "entities": []}
    prepared = encode_records(
        [record],
        tokenizer,
        max_length=max_length,
        size=size,
        overlap=overlap,
        tokenization_mode=tokenization_mode,
        dynamic_pad=True,
    )
    spans = merge_predictions(
        model,
        prepared,
        [record],
        batch_size=4,
        device=device,
        threshold=threshold,
        return_scores=return_scores,
    )[0]
    entities = []
    for item in spans:
        if return_scores:
            kind, a, b, score_val, conf = item
            entities.append(
                {
                    "text": text[a : b + 1],
                    "type": kind,
                    "start": a,
                    "end": b,
                    "logit": round(score_val, 4),
                    "confidence": round(conf, 4),
                }
            )
        else:
            kind, a, b = item
            entities.append({"text": text[a : b + 1], "type": kind, "start": a, "end": b})
    return {"text": text, "entities": entities}
