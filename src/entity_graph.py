"""LightRAG-style medical entity-chunk graph built from ontology + optional NER."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from .ontology import canonicalize, extract_ontology_entities


def build_entity_graph(
    passages: list[dict[str, Any]],
    ner_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Index canonical medical entities per passage and build 1-hop co-occurrence edges."""
    entity_to_passages: dict[str, list[int]] = defaultdict(list)
    passage_entities: list[list[dict[str, str]]] = []
    cooccurrence: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for idx, passage in enumerate(passages):
        text = passage.get("text", "")
        found = extract_ontology_entities(text)
        if ner_fn is not None and text.strip():
            try:
                for ent in ner_fn(text[:2000]).get("entities", []):
                    canonical, mapped_kind = canonicalize(ent.get("text", ""))
                    found.append(
                        {
                            "text": ent["text"],
                            "canonical": canonical,
                            "type": mapped_kind or ent.get("type", ""),
                        }
                    )
            except Exception:
                pass

        unique_canonicals: list[dict[str, str]] = []
        seen_canon: set[str] = set()
        for ent in found:
            canon = ent.get("canonical") or ent.get("text", "")
            key = canon.lower()
            if not key or key in seen_canon:
                continue
            seen_canon.add(key)
            unique_canonicals.append({"canonical": canon, "type": ent.get("type", ""), "surface": ent.get("text", "")})
            entity_to_passages[key].append(idx)

        passage_entities.append(unique_canonicals)
        keys = [item["canonical"].lower() for item in unique_canonicals]
        for i, left in enumerate(keys):
            for right in keys[i + 1 :]:
                cooccurrence[left][right] += 1
                cooccurrence[right][left] += 1

    return {
        "entity_to_passages": {k: sorted(set(v)) for k, v in entity_to_passages.items()},
        "passage_entities": passage_entities,
        "cooccurrence": {k: dict(v) for k, v in cooccurrence.items()},
    }


def score_entity_graph(
    graph: dict[str, Any] | None,
    question: str,
    ner_entities: list[dict[str, Any]] | None = None,
    num_passages: int = 0,
) -> dict[int, float]:
    """Score passages by direct entity hits plus 1-hop co-occurring medical entities."""
    if not graph or num_passages <= 0:
        return {}
    e2p = graph.get("entity_to_passages") or {}
    cooc = graph.get("cooccurrence") or {}

    query_entities = list(ner_entities or []) + extract_ontology_entities(question)
    seeds: list[str] = []
    seen: set[str] = set()
    for ent in query_entities:
        text = str(ent.get("text", "")).strip()
        if len(text) < 2:
            continue
        canonical, _ = canonicalize(text)
        for cand in (canonical.lower(), text.lower()):
            if cand not in seen:
                seen.add(cand)
                seeds.append(cand)

    if not seeds:
        return {}

    scores: dict[int, float] = defaultdict(float)
    for seed in seeds:
        for pid in e2p.get(seed, ()):
            scores[pid] += 1.0
        neighbors = sorted(cooc.get(seed, {}).items(), key=lambda x: -x[1])[:4]
        for neighbor, weight in neighbors:
            hop_boost = min(0.45, 0.15 * weight)
            for pid in e2p.get(neighbor, ()):
                scores[pid] += hop_boost

    if not scores:
        return {}
    max_score = max(scores.values())
    return {pid: val / max_score for pid, val in scores.items()} if max_score > 0 else {}
