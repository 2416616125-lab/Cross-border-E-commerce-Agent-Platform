from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from threading import RLock

from jun_commerce.domain.service_compliance import (
    EmbeddingPort,
    KnowledgeRule,
    MatchChannel,
    RerankerPort,
    RetrievalTrace,
    RewrittenQuery,
    RMARecord,
    SearchHit,
    SearchQuery,
    detect_unresolved_rule_conflicts,
    extract_exact_identifiers,
    filter_applicable_rules,
    isolate_customer_message,
    resolve_rule_conflicts,
    rewrite_query_deterministic,
)
from jun_commerce.domain.service_compliance.p1_workflows import CustomerDraftQuery
from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.domain.service_compliance.prompts import build_query_rewrite_system_prompt
from jun_commerce.domain.shared.control_plane import PermissionDenied, Role
from jun_commerce.domain.shared.ports import LLMMessage, LLMPort
from jun_commerce.domain.shared.text import unwrap_json_fence

from .redaction import clean, embed_safe, rerank_safe, sanitize_search_query

_TOKEN = re.compile(r"[a-z0-9_]+|[\u3400-\u9fff]+")


def _tokens(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for token in _TOKEN.findall(text.casefold()):
        if token.isascii():
            counts[token] += 1
        else:
            counts.update(token)
            counts.update(token[i : i + 2] for i in range(len(token) - 1))
    return counts


class LexicalBgeM3StubEmbedding:
    model_name = "bge-m3"

    def embed(self, text: str) -> dict[str, Decimal]:
        counts = _tokens(text)
        norm = Decimal(sum(n * n for n in counts.values())).sqrt()
        return {word: Decimal(n) / norm for word, n in counts.items()}


def _document(rule: KnowledgeRule, *, for_model: bool = False) -> str:
    fields = (rule.rule_id, rule.title, rule.section, rule.text)
    return " ".join(map(clean, fields) if for_model else fields)


def _exact_count(query: SearchQuery, rule: KnowledgeRule) -> int:
    identifiers = extract_exact_identifiers(_document(rule))
    return len(set(query.exact_identifiers).intersection(identifiers))


class DeterministicReranker:
    name = "deterministic-reranker-v1"

    def rerank(
        self, query: SearchQuery, hits: Sequence[SearchHit], *, top_k: int
    ) -> tuple[SearchHit, ...]:
        words = _tokens(query.semantic_query).keys()

        def score(hit: SearchHit) -> Decimal:
            matched = words & _tokens(_document(hit.rule)).keys()
            coverage = Decimal(len(matched)) / max(1, len(words))
            return 2 * _exact_count(query, hit.rule) + coverage + hit.score

        ranked = sorted(
            ((score(hit), hit) for hit in hits), key=lambda pair: (-pair[0], pair[1].rule.rule_id)
        )
        return tuple(replace(hit, rerank_score=value) for value, hit in ranked[:top_k])


class InMemoryApiKeyRoleResolver:
    def __init__(self, api_key_roles: Mapping[str, Role]) -> None:
        self._roles = dict(api_key_roles)

    def resolve_role(self, api_key: str) -> Role:
        role = self._roles.get(api_key) if isinstance(api_key, str) and api_key.strip() else None
        if not isinstance(role, Role):
            raise PermissionDenied("无效的检索凭证")
        return role


class InMemoryRMARepository:
    def __init__(self, records: Iterable[RMARecord] = ()) -> None:
        self._records: dict[str, RMARecord] = {}
        for record in records:
            self.add(record)

    def add(self, record: RMARecord) -> None:
        if record.rma_id in self._records:
            raise ValueError("重复 rma_id")
        self._records[record.rma_id] = record

    def list_all(self) -> tuple[RMARecord, ...]:
        return tuple(self._records.values())

    def list_by_order(self, order_no: str) -> tuple[RMARecord, ...]:
        return tuple(r for r in self._records.values() if r.order_no == order_no)


@dataclass(frozen=True)
class StaticSafetyKeywordCatalog:
    safety: tuple[str, ...]
    malfunction: tuple[str, ...]
    compatibility: tuple[str, ...]

    def safety_signals(self) -> tuple[str, ...]:
        return self.safety

    def malfunction_signals(self) -> tuple[str, ...]:
        return self.malfunction

    def compatibility_signals(self) -> tuple[str, ...]:
        return self.compatibility


class LLMQueryRewriter:
    def __init__(self, llm: LLMPort | None = None) -> None:
        self.llm = llm

    def rewrite(self, raw_query: str) -> RewrittenQuery:
        privacy = analyze_privacy(raw_query)
        if not privacy.sanitized_export_allowed:
            return rewrite_query_deterministic("[private_number]")
        raw_query = privacy.redacted_text
        identifiers = extract_exact_identifiers(raw_query)
        fallback = rewrite_query_deterministic(raw_query)
        # 隔离标签中的下划线词不属于业务标识符。
        if fallback.stripped_injection_noise:
            identifiers = tuple(key for key in identifiers if key in fallback.exact_identifiers)
        if self.llm is None:
            return fallback
        messages = (
            LLMMessage("system", build_query_rewrite_system_prompt()),
            LLMMessage("user", isolate_customer_message(raw_query).isolated_text),
        )
        try:
            content = self.llm.complete(messages, temperature=0.0).content.strip()
            if content.startswith(("{", "[", '"', "```")):
                payload = json.loads(unwrap_json_fence(content))
                content = (
                    payload.get("semantic_query", "") if isinstance(payload, dict) else payload
                )
            if not isinstance(content, str):
                return fallback
            projected = analyze_privacy(content)
            if not projected.sanitized_export_allowed:
                return fallback
            cleaned = rewrite_query_deterministic(projected.redacted_text)
        except Exception:
            return fallback
        if not cleaned.semantic_query:
            return fallback
        return replace(
            fallback,
            exact_identifiers=identifiers,
            semantic_query=cleaned.semantic_query,
            rewrite_method="llm",
            stripped_injection_noise=fallback.stripped_injection_noise
            or cleaned.stripped_injection_noise,
        )


def _rank(scores: Mapping[str, int | Decimal]) -> tuple[str, ...]:
    return tuple(
        sorted(
            (key for key, value in scores.items() if value > 0), key=lambda key: (-scores[key], key)
        )
    )


class LocalHybridKnowledgeStore:
    def __init__(
        self,
        rules: Iterable[KnowledgeRule] = (),
        *,
        embedding: EmbeddingPort | None = None,
        reranker: RerankerPort | None = None,
    ) -> None:
        self.embedding = embedding or LexicalBgeM3StubEmbedding()
        self.reranker = reranker or DeterministicReranker()
        self._lock = RLock()
        self._rules: dict[str, KnowledgeRule] = {}
        self._vectors: dict[str, Mapping[str, Decimal]] = {}
        for rule in rules:
            self.add(rule)

    def add(self, rule: KnowledgeRule) -> None:
        with self._lock:
            if rule.rule_id in self._rules:
                raise ValueError("重复 rule_id")
            self.upsert_rule(rule)

    def list_rules(self) -> tuple[KnowledgeRule, ...]:
        with self._lock:
            return tuple(self._rules[key] for key in sorted(self._rules))

    def get_rule(self, rule_id: str) -> KnowledgeRule | None:
        with self._lock:
            return self._rules.get(rule_id)

    def upsert_rule(self, rule: KnowledgeRule, vector: Mapping[str, Decimal] | None = None) -> None:
        if vector is None:
            vector = embed_safe(self.embedding.embed, _document(rule, for_model=True))
        with self._lock:
            self._vectors[rule.rule_id] = dict(vector)
            self._rules[rule.rule_id] = rule

    def delete_rule(self, rule_id: str) -> bool:
        with self._lock:
            self._vectors.pop(rule_id, None)
            return self._rules.pop(rule_id, None) is not None

    def search(self, query: SearchQuery, *, actor_role: Role) -> RetrievalTrace:
        with self._lock:
            rules = self._rules.copy()
            vectors = self._vectors.copy()
        query = sanitize_search_query(query)
        exact = _rank({key: _exact_count(query, rule) for key, rule in rules.items()})
        vector = embed_safe(self.embedding.embed, query.semantic_query)
        zero = Decimal(0)
        semantic = _rank(
            {
                key: sum((weight * doc.get(word, zero) for word, weight in vector.items()), zero)
                for key, doc in vectors.items()
            }
        )
        scores: dict[str, Decimal] = {}
        for channel in (exact, semantic):
            for rank, key in enumerate(channel, 1):
                scores[key] = scores.get(key, zero) + Decimal(1) / Decimal(60 + rank)
        accepted, rejected = filter_applicable_rules(
            [rules[key] for key in _rank(scores)],
            as_of=query.as_of,
            actor_role=actor_role,
            region=query.region,
            category=query.category,
        )
        # 仅命中旧版特有字词时，同主题未命中的有效规则也须参与裁决。
        topics = {r.title.strip().casefold() for r in accepted}
        related, _ = filter_applicable_rules(
            [
                r
                for key, r in rules.items()
                if key not in scores and r.title.strip().casefold() in topics
            ],
            as_of=query.as_of,
            actor_role=actor_role,
            region=query.region,
            category=query.category,
        )
        resolution = resolve_rule_conflicts(
            (*accepted, *related), as_of=query.as_of, region=query.region, category=query.category
        )
        accepted = tuple(r for r in resolution.applicable_rules if r.rule_id in scores)
        eliminated = (
            key for step in resolution.steps for key in step.eliminated_rule_ids if key in scores
        )
        rejected = tuple(dict.fromkeys((*rejected, *eliminated)))
        conflicts = tuple(
            dict.fromkeys(
                (*detect_unresolved_rule_conflicts(accepted), *resolution.unresolved_conflicts)
            )
        )
        exact_set, semantic_set = set(exact), set(semantic)
        hits = []
        # 单个汉字重叠（如退货与退款）不足以支持对客引用。
        terms = {word for word in _tokens(query.semantic_query) if len(word) > 1}
        for rule in accepted:
            if isinstance(query, CustomerDraftQuery):
                if Role.CS_AGENT not in rule.allowed_roles:
                    continue
                if (
                    terms
                    and rule.rule_id not in exact_set
                    and terms.isdisjoint(_tokens(_document(rule)))
                ):
                    continue
            key = rule.rule_id
            if key in exact_set:
                match = (
                    MatchChannel.HYBRID if key in semantic_set else MatchChannel.EXACT_IDENTIFIER
                )
            else:
                match = MatchChannel.SEMANTIC
            hits.append(SearchHit(rule, scores[key], match))
        ranked = rerank_safe(self.reranker, query, hits, top_k=query.limit)
        rewritten = RewrittenQuery(
            query.raw_query, query.semantic_query, query.exact_identifiers, "provided"
        )
        return RetrievalTrace(
            rewritten,
            exact,
            semantic,
            rejected,
            ranked[: query.limit],
            self.reranker.name,
            rule_conflicts=conflicts,
        )
