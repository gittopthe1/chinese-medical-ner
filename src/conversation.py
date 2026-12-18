"""Bounded referent resolution across model topics and medical entities."""
from __future__ import annotations

import re
from typing import Any

from .ontology import extract_ontology_entities

MODELS = {
    "神经模型": r"神经|MacBERT|RoBERTa|GlobalPointer|跨度模型",
    "候选分类模型": r"候选|上下文分类",
    "词典匹配基线": r"词典|字典匹配",
}

_FOLLOWUP_RE = re.compile(
    r"它|这个模型|那个模型|该模型|上述模型|这个疾病|这种病|该病|这种药|该药|该检查"
    r"|那.{0,4}(?:F1|召回|查全|查准|Precision|Recall|症状|表现|治疗|检查|用药)"
    r"|^那|^还有",
    re.I,
)


def resolve_question(question: str, history: list[dict[str, Any]] | None = None) -> tuple[str, bool, str | None]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空")

    explicit = [name for name, pattern in MODELS.items() if re.search(pattern, question, re.I)]
    if explicit:
        return question, False, None

    # If the follow-up explicitly mentions a medical ontology entity, no rewrite is needed.
    if extract_ontology_entities(question):
        return question, False, None

    if not _FOLLOWUP_RE.search(question):
        return question, False, None

    users = [
        m.get("content", "")
        for m in (history or [])[-12:]
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    for earlier in reversed(users):
        found = [name for name, pattern in MODELS.items() if re.search(pattern, earlier, re.I)]
        if len(found) > 1:
            return question, False, "上轮提到了多个模型，请明确是神经模型、候选分类模型还是词典基线。"
        if len(found) == 1:
            return f"{found[0]}：{question}", True, None
        if re.search(r"CMeEE|CBLUE", earlier, re.I):
            return f"CMeEE 任务：{question}", True, None
        med_ents = extract_ontology_entities(earlier)
        if len(med_ents) == 1:
            return f"{med_ents[0]['canonical']}：{question}", True, None
        if len(med_ents) > 1:
            names = "、".join(dict.fromkeys(e["text"] for e in med_ents[:3]))
            return question, False, f"上轮提到了多个医学概念（{names}），请明确你想追问哪一个。"

    return question, False, "请明确问题中的指代对象，例如写出模型名称、任务名称或医学实体。"
