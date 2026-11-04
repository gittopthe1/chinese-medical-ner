"""Bounded referent resolution. History supplies a topic, never factual evidence."""
import re

MODELS = {
    "神经模型": r"神经|MacBERT|跨度模型",
    "候选分类模型": r"候选|上下文分类",
    "词典匹配基线": r"词典|字典匹配",
}


def resolve_question(question, history=None):
    if not isinstance(question,str) or not question.strip():
        raise ValueError("问题不能为空")
    explicit = [name for name,pattern in MODELS.items() if re.search(pattern,question,re.I)]
    if explicit:
        return question, False, None
    follow = bool(re.search(r"它|这个模型|那个模型|该模型|上述模型|那.{0,4}(F1|召回|查全|查准|Precision|Recall)|^那|^还有",question,re.I))
    if not follow:
        return question, False, None
    users = [m.get("content","") for m in (history or [])[-12:]
             if isinstance(m,dict) and m.get("role")=="user" and isinstance(m.get("content"),str)]
    for earlier in reversed(users):
        found = [name for name,pattern in MODELS.items() if re.search(pattern,earlier,re.I)]
        if len(found)>1:
            return question, False, "上轮提到了多个模型，请明确是神经模型、候选分类模型还是词典基线。"
        if len(found)==1:
            return f"{found[0]}：{question}", True, None
        if re.search(r"CMeEE|CBLUE",earlier,re.I):
            return f"CMeEE 任务：{question}", True, None
    return question, False, "请明确问题中的指代对象，例如写出模型名称或任务名称。"
