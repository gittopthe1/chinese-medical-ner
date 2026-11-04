"""Token/character alignment and merged window prediction."""
import torch
from .data import TYPES, align, window_records


def encode_records(records, tokenizer, max_length=256, size=180, overlap=112):
    prepared = []
    for item in window_records(records, size, overlap):
        chars = list(item["text"])
        uncut = tokenizer(chars, is_split_into_words=True, add_special_tokens=True, truncation=False)
        if len(uncut["input_ids"]) > max_length:
            raise ValueError("窗口被 tokenizer 截断，请减小 --window-size")
        encoding = tokenizer(
            chars, is_split_into_words=True, return_offsets_mapping=True, truncation=True,
            max_length=max_length, padding="max_length",
        )
        # A full string can become one [UNK] token spanning multiple characters.
        # Pre-tokenizing by character keeps CMeEE's exact character boundaries.
        offsets = [(i, i + 1) if i is not None else (0, 0) for i in encoding.word_ids()]
        spans = align(item, offsets)
        prepared.append({
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "offsets": torch.tensor(offsets, dtype=torch.long),
            "spans": spans, "source_row": item["source_row"], "base": item["base"],
        })
    return prepared


def collate(batch):
    seq_len = len(batch[0]["input_ids"])
    labels = torch.zeros(len(batch), len(TYPES), seq_len, seq_len)
    for b, item in enumerate(batch):
        for kind, start, end in item["spans"]:
            labels[b, kind, start, end] = 1
    return {
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
        "offsets": torch.stack([x["offsets"] for x in batch]),
        "labels": labels,
        "source_row": [x["source_row"] for x in batch],
        "base": [x["base"] for x in batch],
    }


def merge_predictions(model, prepared, originals, batch_size, device, threshold=0.0):
    from torch.utils.data import DataLoader
    model.eval()
    results = [set() for _ in originals]
    with torch.inference_mode():
        for batch in DataLoader(prepared, batch_size=batch_size, collate_fn=collate):
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["offsets"].to(device),
            )
            cutoff=(torch.tensor([float(threshold.get(t,0.)) for t in TYPES],device=logits.device)[None,:,None,None]
                    if isinstance(threshold,dict) else float(threshold))
            for b, kind, start, end in (logits > cutoff).nonzero(as_tuple=False).tolist():
                offsets = batch["offsets"][b]
                char_start = batch["base"][b] + int(offsets[start, 0])
                char_end = batch["base"][b] + int(offsets[end, 1]) - 1
                row = batch["source_row"][b]
                if 0 <= char_start <= char_end < len(originals[row]["text"]):
                    results[row].add((TYPES[kind], char_start, char_end))
    return [sorted(x, key=lambda e: (e[1], e[2], e[0])) for x in results]


def predict_text(model, tokenizer, text, device, max_length=256, size=180, overlap=112,
                 threshold=0.0):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入非空文本")
    if len(text) > 10000:
        raise ValueError("最多输入 10000 个字符")
    record = {"text": text, "entities": []}
    prepared = encode_records([record], tokenizer, max_length, size, overlap)
    spans = merge_predictions(model, prepared, [record], 4, device, threshold)[0]
    return {
        "text": text,
        "entities": [
            {"text": text[a:b + 1], "type": kind, "start": a, "end": b}
            for kind, a, b in spans
        ],
    }

