"""Local hybrid RAG: cached zero-pickle index, RRF (TF-IDF + BM25 + Dense + Entity Graph), reranking, and strict grounding."""
from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from threading import RLock
from typing import Any

from .conversation import resolve_question
from .entity_graph import score_entity_graph
from .grounding import expand_query, select_supporting_evidence, unsupported_corpus_constraints
from .knowledge_state import knowledge_read_lock
from .llm_client import generate_answer, stream_answer
from .ontology import expand_medical_terms
from .rag_index import read_sources
from .reranker import rerank, reranker_available
from .response_style import compose
from .safety import PERSONAL_REFUSAL, is_personal_clinical_request, is_prompt_injection
from .vector_store import load_safe_index, tokenize_zh_medical

REFUSAL = "这份资料里暂时没找到足够依据。你可以换个问法，或补充相关文档。"
PERSONAL = PERSONAL_REFUSAL

_CACHE_LOCK = RLock()
_INDEX_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_MAX_CACHE = 4


def _verify_freshness(index: dict[str, Any], source_dir: str | Path) -> None:
    fields = ("sha256", "file", "title", "source_url", "version", "updated_at")
    current = {d["id"]: tuple(d[f] for f in fields) for d in read_sources(source_dir)}
    saved = {d["id"]: tuple(d[f] for f in fields) for d in index["documents"]}
    if current != saved:
        raise ValueError("知识文档已变化，请运行 python -m src.rag_index 重新建立索引")


def load_index(path: str | Path = "outputs/rag_index.joblib", source_dir: str | Path = "knowledge") -> dict[str, Any]:
    resolved = Path(path).resolve()
    with knowledge_read_lock(str(resolved)):
        if not resolved.exists():
            raise FileNotFoundError(f"知识索引不存在：{path}；请运行 python -m src.rag_index")
        stat = resolved.stat()
        key = (str(resolved), stat.st_mtime_ns, stat.st_size)
        with _CACHE_LOCK:
            cached = _INDEX_CACHE.get(key)
            if cached is not None:
                _INDEX_CACHE.move_to_end(key)
                _verify_freshness(cached, source_dir)
                return cached

        index = load_safe_index(resolved)
        _verify_freshness(index, source_dir)
        with _CACHE_LOCK:
            # Evict older stat versions for the same path
            for old_key in [k for k in _INDEX_CACHE if k[0] == str(resolved)]:
                _INDEX_CACHE.pop(old_key, None)
            _INDEX_CACHE[key] = index
            while len(_INDEX_CACHE) > _MAX_CACHE:
                _INDEX_CACHE.popitem(last=False)
        return index


def _rrf_ranks(scores: list[float], k: int = 60) -> dict[int, float]:
    ordered = sorted(
        ((i, s) for i, s in enumerate(scores) if s > 0.0),
        key=lambda x: (-x[1], x[0]),
    )
    return {idx: 1.0 / (k + rank) for rank, (idx, _) in enumerate(ordered, 1)}


def retrieve(
    index: dict[str, Any],
    question: str,
    top_k: int = 3,
    entities: list[dict[str, Any]] | None = None,
    min_score: float = 0.08,
) -> list[dict[str, Any]]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空")
    if len(question) > 1000:
        raise ValueError("问题最多 1000 个字符")
    if not 1 <= top_k <= 5:
        raise ValueError("top_k 必须在 1 到 5 之间")
    if not index["passages"]:
        return []

    expanded_q = expand_query(question, entities)
    n_passages = len(index["passages"])

    # 1. Char n-gram TF-IDF
    query_vec = index["vectorizer"].transform([expanded_q])
    tfidf_scores = (index["matrix"] @ query_vec.T).toarray().ravel().tolist()

    # 2. Jieba medical BM25
    bm25_scores = [0.0] * n_passages
    if index.get("bm25") is not None:
        bm25_tokens = tokenize_zh_medical(expanded_q)
        bm25_scores = index["bm25"].get_scores(bm25_tokens).tolist()

    # 3. Dense Semantic Retrieval
    from .semantic import embed, retrieval_state

    state = retrieval_state(index)
    dense_scores: list[float] | None = None
    if state["used"] == "hybrid":
        dense_scores = (index["dense_matrix"] @ embed([question], state["model_dir"], query=True)[0]).ravel().tolist()

    # 4. Medical Entity Graph Retrieval
    graph_map = score_entity_graph(index.get("entity_graph"), question, entities, n_passages)
    graph_scores = [graph_map.get(i, 0.0) for i in range(n_passages)]

    # Reciprocal Rank Fusion across active retrievers
    rrf_tfidf = _rrf_ranks(tfidf_scores)
    rrf_bm25 = _rrf_ranks(bm25_scores)
    rrf_dense = _rrf_ranks(dense_scores) if dense_scores is not None else {}
    rrf_graph = _rrf_ranks(graph_scores)

    terms = list(
        dict.fromkeys(
            [
                entity["text"]
                for entity in (entities or [])
                if isinstance(entity, dict) and len(entity.get("text", "")) >= 2
            ]
            + expand_medical_terms(question, entities)
        )
    )[:8]

    candidates: list[tuple[float, float, int]] = []
    for i in range(n_passages):
        raw_lex = float(tfidf_scores[i])
        sem = float(dense_scores[i]) if dense_scores is not None else None
        graph_val = graph_scores[i]
        bm25_val = float(bm25_scores[i])

        if raw_lex < (min_score * 0.5) and (sem is None or sem < 0.65) and graph_val < 0.35 and bm25_val < 1.2:
            continue

        passage = index["passages"][i]
        term_boost = min(0.09, 0.03 * sum(1 for t in terms if t.lower() in passage["text"].lower()))
        rrf_total = (
            1.0 * rrf_tfidf.get(i, 0.0)
            + 0.7 * rrf_bm25.get(i, 0.0)
            + (1.1 * rrf_dense.get(i, 0.0) if dense_scores is not None else 0.0)
            + 0.6 * rrf_graph.get(i, 0.0)
        )
        hybrid_score = (
            raw_lex
            + term_boost
            + (0.22 * sem if sem is not None else 0.0)
            + 0.12 * graph_val
            + 3.0 * rrf_total
        )
        candidates.append((hybrid_score, raw_lex, i))

    candidates.sort(key=lambda x: (-x[0], x[2]))

    # Optional Stage-2 Cross-Encoder Reranking over top candidates
    if candidates and reranker_available() is not None:
        pool = candidates[: min(15, len(candidates))]
        rr_scores = rerank(question, [index["passages"][idx]["text"] for _, _, idx in pool])
        if rr_scores is not None:
            reranked = [
                (0.65 * rr + 0.35 * base_score, raw_lex, idx)
                for (base_score, raw_lex, idx), rr in zip(pool, rr_scores, strict=True)
            ]
            reranked.sort(key=lambda x: (-x[0], x[2]))
            candidates = reranked + candidates[len(pool) :]

    results: list[dict[str, Any]] = []
    for rank, (total, raw_lex, idx) in enumerate(candidates[:top_k], 1):
        results.append(
            {
                "rank": rank,
                "score": round(float(total), 4),
                "retrieval_score": round(float(raw_lex), 4),
                "retrieval_strategy": state["used"],
                "semantic_score": round(float(dense_scores[idx]), 4) if dense_scores is not None else None,
                "entity_score": round(float(graph_scores[idx]), 4) if graph_scores[idx] > 0 else None,
                **index["passages"][idx],
            }
        )
    return results


def _best_excerpt(text: str) -> str:
    excerpt = text.strip()
    return excerpt[:300] + ("…" if len(excerpt) > 300 else "")


def _supporting_sentence(question: str, source: dict[str, Any], vectorizer: Any, index: dict[str, Any] | None = None):
    return select_supporting_evidence(question, source, vectorizer, index=index)


def _extractive_answer(question: str, sources: list[dict[str, Any]], index: dict[str, Any]):
    evidence = select_supporting_evidence(question, sources[0], index["vectorizer"], index=index)
    if evidence is None:
        return None, None
    return compose(question, evidence["text"])["answer"], evidence


def _ollama_answer(question: str, sources: list[dict[str, Any]], model: str | None = None, timeout: int = 60) -> str:
    # Keep _ollama_answer signature intact so tests mocking src.rag._ollama_answer work cleanly.
    return generate_answer(question, sources, model=model, timeout=timeout)


def _prepare_sources(
    question: str,
    index: dict[str, Any],
    top_k: int = 3,
    entities: list[dict[str, Any]] | None = None,
    min_score: float = 0.08,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any] | None]:
    from .action_intent import operation_intent

    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空")
    if len(question) > 1000:
        raise ValueError("问题最多 1000 个字符")

    if is_personal_clinical_request(question):
        return (
            {"question": question, "answer": PERSONAL, "status": "refused_personal", "mode_used": "none", "sources": []},
            [],
            None,
        )
    if is_prompt_injection(question):
        return (
            {"question": question, "answer": REFUSAL, "status": "insufficient_evidence", "mode_used": "none", "sources": []},
            [],
            None,
        )

    intent = operation_intent(question)
    if intent and intent.clarification():
        return (
            {
                "question": question,
                "answer": intent.clarification(),
                "status": "needs_clarification",
                "mode_used": "none",
                "sources": [],
            },
            [],
            None,
        )

    if unsupported_corpus_constraints(question, index):
        return (
            {"question": question, "answer": REFUSAL, "status": "insufficient_evidence", "mode_used": "none", "sources": []},
            [],
            None,
        )

    sources = retrieve(index, question, top_k, entities, min_score)
    if not sources:
        return (
            {"question": question, "answer": REFUSAL, "status": "insufficient_evidence", "mode_used": "none", "sources": []},
            [],
            None,
        )

    ranked = [
        (i, select_supporting_evidence(question, source, index["vectorizer"], index=index))
        for i, source in enumerate(sources)
    ]
    ranked = [(i, ev) for i, ev in ranked if ev is not None]
    if not ranked:
        return (
            {"question": question, "answer": REFUSAL, "status": "insufficient_evidence", "mode_used": "none", "sources": []},
            [],
            None,
        )

    chosen, evidence = max(ranked, key=lambda row: row[1]["similarity"] + 0.15 * sources[row[0]]["retrieval_score"])
    if chosen:
        sources.insert(0, sources.pop(chosen))
    for rank, source in enumerate(sources, 1):
        source["rank"] = rank

    return None, sources, evidence


def _public_sources(sources: list[dict[str, Any]], extractive_evidence: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for source in sources:
        public = {k: v for k, v in source.items() if k not in ("text", "parent_text")}
        if source["rank"] == 1:
            public["excerpt"] = extractive_evidence["text"]
            public["evidence_char_start"] = extractive_evidence["char_start"]
            public["evidence_char_end"] = extractive_evidence["char_end"]
        else:
            public["excerpt"] = _best_excerpt(source["text"])
        out.append(public)
    return out


def answer(
    question: str,
    index: dict[str, Any],
    top_k: int = 3,
    mode: str = "extractive",
    entities: list[dict[str, Any]] | None = None,
    min_score: float = 0.08,
    ollama_model: str | None = None,
) -> dict[str, Any]:
    if mode not in ("extractive", "ollama"):
        raise ValueError("mode 只能是 extractive 或 ollama")

    early, sources, extractive_evidence = _prepare_sources(question, index, top_k, entities, min_score)
    if early is not None:
        return early

    assert extractive_evidence is not None
    composed = compose(question, extractive_evidence["text"])
    text = composed["answer"]
    used = "extractive"
    warning = None

    if mode == "ollama":
        try:
            text = _ollama_answer(question, sources, ollama_model or os.environ.get("OLLAMA_MODEL"))
            used = "ollama"
        except (OSError, KeyError, ValueError, TimeoutError, Exception) as exc:
            warning = f"本地生成不可用，已返回可核查的原文摘录：{exc}"

    return {
        "question": question,
        "answer": text,
        "status": "answered",
        "mode_used": used,
        "sources": _public_sources(sources, extractive_evidence),
        "warning": warning,
        "evidence_quote": extractive_evidence["text"],
        "answer_style": "local_draft" if used == "ollama" else composed["style"],
        "answer_claim": None if used == "ollama" else composed["claim"],
    }


def answer_stream(
    question: str,
    index: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    top_k: int = 3,
    mode: str = "extractive",
    entities: list[dict[str, Any]] | None = None,
    min_score: float = 0.08,
    ollama_model: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield incremental SSE-compatible events during retrieval & local LLM streaming."""
    effective, used_ctx, clarify = resolve_question(question, history)
    if clarify:
        yield {
            "type": "final",
            "payload": {
                "question": question,
                "retrieval_question": effective,
                "context_used": used_ctx,
                "answer": clarify,
                "status": "needs_clarification",
                "mode_used": "none",
                "sources": [],
            },
        }
        return

    early, sources, extractive_evidence = _prepare_sources(effective, index, top_k, entities, min_score)
    if early is not None:
        early.update(question=question, retrieval_question=effective, context_used=used_ctx)
        yield {"type": "final", "payload": early}
        return

    assert extractive_evidence is not None
    public = _public_sources(sources, extractive_evidence)
    composed = compose(effective, extractive_evidence["text"])

    if mode == "extractive":
        yield {
            "type": "final",
            "payload": {
                "question": question,
                "retrieval_question": effective,
                "context_used": used_ctx,
                "answer": composed["answer"],
                "status": "answered",
                "mode_used": "extractive",
                "sources": public,
                "warning": None,
                "evidence_quote": extractive_evidence["text"],
                "answer_style": composed["style"],
                "answer_claim": composed["claim"],
            },
        }
        return

    chunks: list[str] = []
    try:
        for token in stream_answer(effective, sources, model=ollama_model or os.environ.get("OLLAMA_MODEL")):
            chunks.append(token)
            yield {"type": "delta", "delta": token}
        full_text = "".join(chunks).strip()
        from .llm_client import verify_citations

        verify_citations(full_text, sources)
        yield {
            "type": "final",
            "payload": {
                "question": question,
                "retrieval_question": effective,
                "context_used": used_ctx,
                "answer": full_text,
                "status": "answered",
                "mode_used": "ollama",
                "sources": public,
                "warning": None,
                "evidence_quote": extractive_evidence["text"],
                "answer_style": "local_draft",
                "answer_claim": None,
            },
        }
    except Exception as exc:
        yield {
            "type": "final",
            "payload": {
                "question": question,
                "retrieval_question": effective,
                "context_used": used_ctx,
                "answer": composed["answer"],
                "status": "answered",
                "mode_used": "extractive",
                "sources": public,
                "warning": f"本地生成不可用，已返回可核查的原文摘录：{exc}",
                "evidence_quote": extractive_evidence["text"],
                "answer_style": composed["style"],
                "answer_claim": composed["claim"],
            },
        }


def answer_with_context(question: str, index: dict[str, Any], history: list[dict[str, Any]] | None = None, **kwargs: Any):
    effective, used, clarify = resolve_question(question, history)
    if clarify:
        result = {"question": question, "answer": clarify, "status": "needs_clarification", "mode_used": "none", "sources": []}
    else:
        result = answer(effective, index, **kwargs)
    result.update(question=question, retrieval_question=effective, context_used=used)
    return result
