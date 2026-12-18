"""Corpus-driven evidence selection, scope gating, and strict span-level grounding."""
from __future__ import annotations

import re
from typing import Any

from .action_intent import operation_intent
from .ontology import expand_medical_terms
from .reranker import rerank, reranker_available
from .response_style import PATTERNS

ALIASES = (
    (r"另存|保存成|输出格式", "导出 文件 格式"),
    (r"验证资料|验证数据", "验证集"),
    (r"开发资料|开发数据", "开发集 验证集"),
    (r"查全率|查得全|召回率", "Recall 召回"),
    (r"找全|找出了多少", "Recall 召回率"),
    (r"查准率|精确率", "Precision 精确率"),
    (r"准确率|Accuracy", "Accuracy 准确率"),
    (r"开发集|dev集", "验证集"),
    (r"微平均|micro[ -]?f\s*1", "Micro F1"),
    (r"评测指标|评价指标|衡量标准", "Micro F1 指标"),
    (r"样本量|多少个样本|多少条数据", "记录 条"),
    (r"schema|标签|实体类型|几种医学实体", "九类 类别 医学实体"),
    (r"最佳|最好|第几轮", "最优 轮"),
    (r"神经网络|MacBERT", "神经 跨度模型"),
    (r"诊断", "疾病诊断系统"),
    (r"同一位置|两个实体", "重叠实体"),
    (r"epoch|训练.{0,4}(?:几|多少)", "训练 轮"),
    (r"重启|刷新", "重启服务 问答历史 保存"),
)

_SCOPE_TERMS = ("外部", "医院", "临床试验", "线上", "生产环境", "云端", "云上", "远程")
_NEGATIVE_TITLE_GUARD = re.compile(r"没有|尚无|未有|不是|并非")


def expand_query(question: str, entities: list[dict[str, Any]] | None = None) -> str:
    extra = [replacement for pattern, replacement in ALIASES if re.search(pattern, question, re.I)]
    intent = operation_intent(question)
    if intent and not intent.ambiguous:
        extra.append(intent.query_terms())
    medical_terms = expand_medical_terms(question, entities)
    if medical_terms:
        extra.append(" ".join(medical_terms[:8]))
    return question + (" " + " ".join(extra) if extra else "")


def unsupported_corpus_constraints(question: str, index: dict[str, Any]) -> bool:
    """Reject queries whose explicit year, domain modality, or scope has zero corpus backing."""
    passages = index.get("passages") or []
    documents = index.get("documents") or []
    if not passages:
        return True

    corpus_text = "\n".join(p["text"] for p in passages)

    # 1. Explicit 4-digit years mentioned in question must appear in the indexed corpus.
    for year in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question):
        if year not in corpus_text:
            return True

    # 2. Specific clinical/engineering domain capabilities requested must exist in corpus.
    for marker_pattern in (
        r"临床试验|医院试用",
        r"真实患者|患者数据|个人资料",
        r"影像|图像|分割",
        r"显存",
    ):
        if re.search(marker_pattern, question) and not re.search(marker_pattern, corpus_text):
            return True

    # 3. Listing clinical guidelines requires an actual guideline document rather than a disclaimer.
    if re.search(r"有哪些.{0,5}指南", question) and not any(
        "指南" in doc.get("title", "") and "任务" not in doc.get("title", "") for doc in documents
    ):
        return True

    return False


def _query_profile(question: str) -> dict[str, Any]:
    expanded = expand_query(question)
    intent = operation_intent(question)
    wants_definition = bool(
        re.search(r"区别|同一|定义|分母|分子|含义|计算|怎样结合|是什么|指什么|解释|除以|当作|相当于", question)
    )
    wants_score = not wants_definition and bool(
        re.search(r"F\s*1|召回|Recall|查全|找全|Precision|查准|精确率|准确率|Accuracy|得分|成绩", question, re.I)
    )
    wants_test_score = wants_score and "测试" in question
    wants_entity_list = not intent and bool(
        re.search(r"九类|哪[些几种]|几类|schema|标签", question, re.I)
        and re.search(r"实体|类别|schema|标签", question, re.I)
    )
    wants_best_epoch = bool(re.search(r"最优|最佳|最好|第几轮", question) and "轮" in expanded)
    wants_training_rounds = bool(re.search(r"训练(?!集)", question) and re.search(r"轮|epoch", question, re.I))
    wants_dataset = not (wants_score or wants_best_epoch or wants_training_rounds) and bool(
        re.search(r"训练集|开发集|验证集|测试集|样本量|多少.{0,3}样本", expanded)
        or ("数据" in question and re.search(r"多少|规模|三部分", question))
    )
    metric = (
        "f1"
        if re.search(r"F\s*1|得分|成绩", question, re.I)
        else "recall"
        if re.search(r"召回|Recall|查全|找全", question, re.I)
        else "accuracy"
        if re.search(r"准确率|Accuracy", question, re.I)
        else "precision"
    )
    topic = (
        "neural"
        if re.search(r"神经|MacBERT|跨度", question, re.I)
        else "candidate"
        if "候选" in question
        else "dictionary"
        if "词典" in question
        else ""
    )
    return {
        "expanded": expanded,
        "intent": intent,
        "wants_definition": wants_definition,
        "wants_score": wants_score,
        "wants_test_score": wants_test_score,
        "wants_entity_list": wants_entity_list,
        "wants_best_epoch": wants_best_epoch,
        "wants_training_rounds": wants_training_rounds,
        "wants_dataset": wants_dataset,
        "metric": metric,
        "topic": topic,
    }


def _sentence_acceptable(sentence: str, paragraph: str, question: str, profile: dict[str, Any]) -> bool:
    intent = profile["intent"]
    if intent and not intent.accepts(sentence, paragraph):
        return False

    scopes = [term for term in _SCOPE_TERMS if term in question]
    if any(term not in sentence for term in scopes):
        return False

    if re.search(r"参数量|参数数量|参数个数|总参数", question) and not (
        re.search(r"参数量|参数数量|参数个数|总参数", sentence) and re.search(r"\d", sentence)
    ):
        return False

    if profile["wants_definition"] and re.search(r"除以|分母|公式|计算", question):
        if not re.search(r"TP|FP|FN|分母|公式|比例|调和", sentence):
            return False

    if profile["wants_definition"] and re.search(r"除以|分母", question):
        requested = [k for k in ("Precision", "Recall") if re.search(PATTERNS[k], question, re.I)]
        if any(
            not re.search(
                r"(?:" + PATTERNS[k] + r")\s*(?:[（(][^）)]*[）)])?\s*(?:=|＝|为|是)\s*TP\s*/",
                sentence,
                re.I,
            )
            for k in requested
        ):
            return False

    if profile["wants_score"]:
        marker = (
            r"F\s*1"
            if profile["metric"] == "f1"
            else r"召回|Recall"
            if profile["metric"] == "recall"
            else r"Accuracy|准确率"
            if profile["metric"] == "accuracy"
            else r"Precision|精确率|查准率"
        )
        if not re.search(marker, sentence, re.I):
            return False
        if not re.search(r"(?<![\d.])0\.\d{2,}(?!\d)|\d+(?:\.\d+)?%", sentence):
            return False
        if re.search(r"差值|比.{0,12}高|高\s*0\.", sentence) or ("上限" in sentence and "上限" not in question):
            return False
        if profile["wants_test_score"] and not (
            "测试集" in sentence
            and re.search(r"(?<![\d.])0\.\d{3,}(?!\d)", sentence)
            and not re.search(r"没有|尚无|未有|不是|不能|并非|不能改写", sentence)
        ):
            return False

    if profile["wants_entity_list"] and not (
        ("九类" in sentence or "九个类别" in sentence) and "疾病 dis" in sentence and "科室 dep" in sentence
    ):
        return False
    if profile["wants_best_epoch"] and not ("最优" in sentence and "轮" in sentence):
        return False
    if profile["wants_training_rounds"] and not re.search(r"训练\s*\d+\s*轮", sentence):
        return False
    if profile["wants_dataset"] and not (
        re.search(r"(?<![\d.])\d+(?:\.\d+)?\s*(?:条|个|份|例|万|亿)", sentence)
        and re.search(r"训练集|开发集|验证集|测试集|样本|记录|文本", sentence)
    ):
        return False
    if re.search(r"有哪些.{0,5}指南", question) and _NEGATIVE_TITLE_GUARD.search(sentence):
        return False
    return True


def select_supporting_evidence(
    question: str,
    source: dict[str, Any],
    vectorizer: Any,
    index: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Select one exact, auditable source span inside `source` without inventing facts."""
    profile = _query_profile(question)
    keep_semicolon = bool(
        profile["wants_definition"]
        or profile["intent"]
        or re.search(r"重启|刷新", question)
    )
    pattern = r"[^\n。！？]+[。！？]?" if keep_semicolon else r"[^\n。！？；]+[。！？；]?"

    candidates: list[tuple[str, int, str]] = []
    source_text = source["text"]
    for match in re.finditer(pattern, source_text):
        raw = match.group()
        sentence = raw.strip()
        if not sentence or sentence.startswith("#") or sentence.startswith("<!--"):
            continue
        prev_break = source_text.rfind("\n\n", 0, match.start())
        next_break = source_text.find("\n\n", match.end())
        paragraph = source_text[
            prev_break + 2 if prev_break >= 0 else 0 : next_break if next_break >= 0 else len(source_text)
        ]
        if not _sentence_acceptable(sentence, paragraph, question, profile):
            continue
        start = match.start() + (len(raw) - len(raw.lstrip()))
        candidates.append((sentence, start, paragraph))

    if not candidates or vectorizer is None:
        return None

    expanded_q = profile["expanded"]
    query_vec = vectorizer.transform([expanded_q])
    scores = (vectorizer.transform([text for text, _, _ in candidates]) @ query_vec.T).toarray().ravel()
    lexical_scores = scores.copy()

    dense_scores = None
    if index is not None and source.get("retrieval_strategy") == "hybrid":
        from .semantic import embed, retrieval_state

        model_dir = retrieval_state(index)["model_dir"]
        dense_scores = embed([text for text, _, _ in candidates], model_dir) @ embed([question], model_dir, query=True)[0]
        scores = scores + 0.18 * dense_scores

    rerank_scores = None
    if reranker_available() is not None and len(candidates) > 1:
        rerank_scores = rerank(question, [text for text, _, _ in candidates])
        if rerank_scores is not None:
            for i, rr in enumerate(rerank_scores):
                scores[i] += 0.25 * rr

    # General entity / ontology overlap bonus
    med_terms = expand_medical_terms(question)
    for i, (sentence, _, paragraph) in enumerate(candidates):
        if med_terms:
            hits = sum(1 for term in med_terms if term.lower() in sentence.lower())
            scores[i] += min(0.15, 0.05 * hits)
        if profile["intent"]:
            scores[i] += 0.18
        if profile["topic"]:
            topic_pat = {"neural": r"神经|MacBERT|跨度", "candidate": r"候选", "dictionary": r"词典"}[profile["topic"]]
            scores[i] += (
                0.25
                if re.search(topic_pat, sentence, re.I)
                else 0.16
                if re.search(topic_pat, paragraph, re.I)
                else -0.20
            )
        if profile["wants_score"] and re.search(r"(?<![\d.])0\.\d{3,}(?!\d)", sentence):
            scores[i] += 0.09
        if profile["wants_score"] and profile["topic"] == "neural" and "最优" in sentence:
            scores[i] += 0.10
        if profile["wants_entity_list"] and "疾病 dis" in sentence:
            scores[i] += 0.12
        if profile["wants_dataset"]:
            requested = next((x for x in ("开发集", "训练集", "测试集", "验证集") if x in expanded_q), "")
            if requested and (requested in sentence or (requested == "开发集" and "验证集" in sentence)):
                scores[i] += 0.12
        if profile["wants_best_epoch"] and "最优" in sentence:
            scores[i] += 0.12
        if "官方" in question and "CBLUE" in paragraph:
            scores[i] += 0.05
        if re.search(r"关系抽取还是实体识别|任务是.{0,8}实体识别", question) and "命名实体识别任务" in sentence:
            scores[i] += 0.25

    best = int(scores.argmax())
    structured_match = bool(
        profile["intent"]
        or profile["wants_score"]
        or profile["wants_entity_list"]
        or profile["wants_dataset"]
        or profile["wants_best_epoch"]
        or profile["wants_training_rounds"]
    )
    if not structured_match:
        best_dense = float(dense_scores[best]) if dense_scores is not None else 0.0
        best_rerank = float(rerank_scores[best]) if rerank_scores is not None else 0.0
        has_med_hit = bool(med_terms and any(t.lower() in candidates[best][0].lower() for t in med_terms))
        if lexical_scores[best] < 0.10 and best_dense < 0.72 and best_rerank < 0.55 and not has_med_hit:
            return None
    if scores[best] < (
        0.12
        if not (
            profile["wants_score"]
            or profile["wants_entity_list"]
            or profile["wants_dataset"]
            or profile["wants_best_epoch"]
        )
        else 0.06
    ):
        return None

    sentence, start, _ = candidates[best]
    return {
        "text": sentence,
        "char_start": source["char_start"] + start,
        "char_end": source["char_start"] + start + len(sentence) - 1,
        "similarity": float(scores[best]),
    }
