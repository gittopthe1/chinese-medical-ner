"""Optional GLiNER / GLiNER2 zero-shot & schema-flexible Chinese medical NER backend."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

DEFAULT_SCHEMA_LABELS: dict[str, str] = {
    "dis": "疾病",
    "sym": "临床表现",
    "dru": "药物",
    "equ": "医疗设备",
    "pro": "医疗程序",
    "bod": "身体部位",
    "ite": "医学检验项目",
    "mic": "微生物",
    "dep": "医院科室",
}
_ZH_TO_CODE = {v: k for k, v in DEFAULT_SCHEMA_LABELS.items()}


def load_gliner_model(model_path_or_id: str | None = None) -> Any:
    try:
        from gliner import GLiNER
    except ImportError as exc:
        raise ImportError(
            "使用零样本 GLiNER 模式需要安装可选依赖：pip install 'gliner>=0.2.15'"
        ) from exc

    target = model_path_or_id or os.environ.get("GLINER_MODEL_DIR", "models/gliner-medical")
    local_only = Path(target).exists()
    return GLiNER.from_pretrained(target, local_files_only=local_only)


def predict_gliner(
    model: Any,
    text: str,
    labels: list[str] | None = None,
    threshold: float = 0.35,
) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入非空文本")
    if len(text) > 10000:
        raise ValueError("最多输入 10000 个字符")

    query_labels = labels or list(DEFAULT_SCHEMA_LABELS.values())
    raw = model.predict_entities(text, query_labels, threshold=threshold, flat_ner=False)
    entities: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for item in raw:
        start = int(item["start"])
        end = int(item["end"]) - 1  # GLiNER returns half-open [start, end)
        if not 0 <= start <= end < len(text):
            continue
        label = str(item["label"])
        code = _ZH_TO_CODE.get(label, label)
        key = (code, start, end)
        if key in seen:
            continue
        seen.add(key)
        entities.append(
            {
                "text": text[start : end + 1],
                "type": code,
                "start": start,
                "end": end,
                "confidence": round(float(item.get("score", 1.0)), 4),
            }
        )
    entities.sort(key=lambda e: (e["start"], e["end"], e["type"]))
    return {"text": text, "entities": entities}
