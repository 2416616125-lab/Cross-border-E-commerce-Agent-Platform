"""模型仅接收脱敏副本。按本次调用的候选表还原授权证据。"""

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TypeVar

from jun_commerce.domain.service_compliance import (
    RerankerPort,
    SearchHit,
    SearchQuery,
)
from jun_commerce.domain.service_compliance.privacy import analyze_privacy


def clean(value: str) -> str:
    decision = analyze_privacy(value)
    return decision.redacted_text if decision.sanitized_export_allowed else "[private_number]"


_Vector = TypeVar("_Vector")


def embed_safe(embed: Callable[[str], _Vector], text: str) -> _Vector:
    try:
        return embed(clean(text))
    except Exception:
        pass
    raise ValueError("向量调用失败")


def sanitize_search_query(query: SearchQuery) -> SearchQuery:
    return replace(
        query,
        raw_query=clean(query.raw_query),
        semantic_query=clean(query.semantic_query),
        exact_identifiers=tuple(clean(value) for value in query.exact_identifiers),
        region=clean(query.region) if query.region is not None else None,
        category=clean(query.category) if query.category is not None else None,
    )


def _project(hit: SearchHit, rule_id: str) -> SearchHit:
    r = hit.rule
    rule = replace(
        r,
        rule_id=rule_id,
        source=clean(r.source),
        section=clean(r.section),
        title=clean(r.title),
        text=clean(r.text),
        version=clean(r.version),
        region=clean(r.region),
        category=clean(r.category),
        sha256=clean(r.sha256),
        parent_section=clean(r.parent_section),
        date_expression_note=clean(r.date_expression_note),
        constraints=tuple(
            replace(
                c,
                action=clean(c.action),
                constraint_type=clean(c.constraint_type),
                unit=clean(c.unit),
                evidence_quote=clean(c.evidence_quote),
            )
            for c in r.constraints
        ),
    )
    return replace(hit, rule=rule, score_note=clean(hit.score_note))


def rerank_safe(
    port: RerankerPort, query: SearchQuery, hits: Sequence[SearchHit], *, top_k: int
) -> tuple[SearchHit, ...]:
    reserved = {h.rule.rule_id for h in hits}
    if len(reserved) != len(hits):
        raise ValueError("重复候选")
    originals: dict[str, SearchHit] = {}
    projected = []
    index = 0
    for hit in hits:
        key = hit.rule.rule_id
        if clean(key) != key:
            while (key := f"candidate-{index}") in reserved:
                index += 1
            reserved.add(key)
        originals[key] = hit
        projected.append(_project(hit, key))

    safe_query = sanitize_search_query(query)
    ranked: tuple[SearchHit, ...] | None
    try:
        ranked = tuple(port.rerank(safe_query, tuple(projected), top_k=top_k))
    except Exception:
        ranked = None
    if ranked is None:
        raise ValueError("重排调用失败")
    output = []
    for result in ranked:
        key = result.rule.rule_id
        original = originals.pop(key, None)
        if original is None or _project(original, key) != replace(
            result, rerank_score=original.rerank_score
        ):
            raise ValueError("重排结果超出授权候选范围")
        output.append(replace(original, rerank_score=result.rerank_score))
    return tuple(output[:top_k])
