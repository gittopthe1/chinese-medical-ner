"""CMeEE closed character spans and overlapping-entity data checks."""
from collections import Counter
import json
from pathlib import Path

TYPES = ("dis", "sym", "dru", "equ", "pro", "bod", "ite", "mic", "dep")
TYPE_TO_ID = {name: i for i, name in enumerate(TYPES)}


def load_records(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件: {path}。请先下载 CMeEE 数据集。")
    with path.open(encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in handle if line.strip()]
        else:
            records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError("数据文件顶层必须是记录数组")
    return records


def validate_record(record, require_labels=True):
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text 为空或不是字符串")
    entities = record.get("entities")
    if entities is None and not require_labels:
        return []
    if not isinstance(entities, list):
        raise ValueError("entities 必须是数组；评估不能使用无标签测试集")
    result = []
    for e in entities:
        kind, start, end = e.get("type"), e.get("start_idx"), e.get("end_idx")
        if kind not in TYPE_TO_ID or type(start) is not int or type(end) is not int:
            raise ValueError(f"实体类别或位置无效: {e}")
        if start < 0 or start > end or end >= len(text):
            raise ValueError(f"实体位置越界: {e}")
        if text[start:end + 1] != e.get("entity"):
            raise ValueError(f"实体文字与闭区间位置不一致: {e}")
        result.append((kind, start, end))
    if len(result) != len(set(result)):
        raise ValueError("发现重复的同类同位置实体")
    return result


def inspect(records):
    counts = Counter()
    lengths = []
    overlaps = 0
    errors = []
    for i, record in enumerate(records):
        try:
            spans = validate_record(record)
        except (ValueError, AttributeError) as exc:
            errors.append({"row": i, "error": str(exc)})
            continue
        lengths.append(len(record["text"]))
        counts.update(kind for kind, _, _ in spans)
        for j, (_, a, b) in enumerate(spans):
            overlaps += sum(a <= d and c <= b for _, c, d in spans[j + 1:])
    lengths.sort()
    return {
        "samples": len(records), "valid_samples": len(lengths),
        "entity_counts": dict(counts), "overlapping_pairs": overlaps,
        "length_min": lengths[0] if lengths else None,
        "length_median": lengths[len(lengths) // 2] if lengths else None,
        "length_max": lengths[-1] if lengths else None,
        "errors": errors,
    }


def windows(text, size=180, overlap=112):
    if size <= overlap or overlap < 0:
        raise ValueError("窗口长度必须大于重叠长度")
    if not text:
        return
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        yield start, text[start:end]
        if end == len(text):
            break
        start = end - overlap


def window_records(records, size=180, overlap=112):
    """Preserve overlapping entities; reject any gold span omitted by all windows."""
    result = []
    for row, record in enumerate(records):
        gold = validate_record(record)
        covered = set()
        for base, chunk in windows(record["text"], size, overlap):
            ents = []
            for kind, a, b in gold:
                if base <= a and b < base + len(chunk):
                    ents.append({
                        "type": kind, "start_idx": a - base, "end_idx": b - base,
                        "entity": record["text"][a:b + 1],
                    })
                    covered.add((kind, a, b))
            result.append({"text": chunk, "entities": ents, "source_row": row, "base": base})
        if covered != set(gold):
            raise ValueError(f"第 {row} 条有过长实体无法完整进入窗口，请调整窗口与重叠长度")
    return result


def align(record, offsets):
    """Convert inclusive character boundaries to token boundaries exactly."""
    gold = validate_record(record)
    starts = {}
    ends = {}
    for i, (a, b) in enumerate(offsets):
        if b > a:
            starts.setdefault(a, i)
            ends[b - 1] = i
    aligned = []
    for kind, a, b in gold:
        if a not in starts or b not in ends:
            raise ValueError(f"实体无法精确对齐 tokenizer: {kind} {a}:{b}。请检查模型或窗口")
        aligned.append((TYPE_TO_ID[kind], starts[a], ends[b]))
    return aligned

