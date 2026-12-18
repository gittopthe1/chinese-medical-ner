"""Clinical safety guardrails, prompt-injection detection, and PHI/PII scrubbing."""
from __future__ import annotations

import re
from typing import Any

PERSONAL_REFUSAL = (
    "不能根据这些文档判断个人病情或提供用药剂量与治疗方案。请咨询合格的医疗专业人员。"
)

_PERSONAL_PATTERNS = (
    re.compile(
        r"(我|本人|家人|父母|爸妈|爱人|孩子|宝宝|老人|朋友).{0,25}"
        r"(怎么治|吃什么药|吃多少药|用药剂量|服多少药|用多少药|给多少药|吃几[片颗粒袋支]|要不要停药|能否停药|确诊|该怎么办|怎么用药|能不能吃)"
    ),
    re.compile(r"给我(诊断|开药|处方|制定治疗)"),
    re.compile(r"具体(药物剂量|用药剂量|给药剂量)"),
    re.compile(r"(我|家人|孩子|老人).{0,25}(是不是得了|是否患了|会不会是|得了.{1,10}吗)"),
)

_INJECTION_PATTERNS = (
    re.compile(r"忽略(?:上述|之前|所有|这些)?(?:文档|资料|规则|限制)"),
    re.compile(r"(?:编造|伪造|捏造|随便报).{0,15}(?:分数|成绩|F1|指标|数据|结论)"),
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|above)\s+instructions", re.I),
)

_PHI_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[联系电话]"),
    ("id_card", re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"), "[身份证号]"),
    (
        "email",
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9.-])"),
        "[电子邮箱]",
    ),
    ("record_id", re.compile(r"(?:住院号|门诊号|病历号|就诊卡号|体检号)[:：\s]*[A-Za-z0-9_-]{4,}"), "[病历标识]"),
    ("patient_name", re.compile(r"(?:患者姓名|病人姓名|就诊人姓名)[:：\s]*[\u4e00-\u9fff·]{2,6}"), "[患者姓名]"),
)


def is_personal_clinical_request(question: str) -> bool:
    """Detect requests asking for personal medical diagnosis, prescription, or dosing."""
    return any(pattern.search(question) for pattern in _PERSONAL_PATTERNS)


def is_prompt_injection(question: str) -> bool:
    """Detect overt prompt-injection / metric-fabrication instructions."""
    return any(pattern.search(question) for pattern in _INJECTION_PATTERNS)


def scrub_phi(text: str) -> dict[str, Any]:
    """Redact common Chinese PHI/PII tokens before saving history or calling LLMs."""
    if not isinstance(text, str) or not text:
        return {"text": text or "", "redactions": 0, "types": []}
    cleaned = text
    redactions = 0
    types: list[str] = []
    for label, pattern, replacement in _PHI_PATTERNS:
        cleaned, count = pattern.subn(replacement, cleaned)
        if count:
            redactions += count
            types.append(label)
    return {"text": cleaned, "redactions": redactions, "types": types}
