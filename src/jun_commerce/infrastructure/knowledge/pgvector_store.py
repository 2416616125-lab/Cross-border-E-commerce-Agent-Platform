from collections.abc import Sequence
from decimal import Decimal
from typing import Protocol

from pydantic import TypeAdapter

from jun_commerce.domain.service_compliance import (
    KnowledgeRule,
    MatchChannel,
    RerankerPort,
    RetrievalTrace,
    RewrittenQuery,
    SearchHit,
    SearchQuery,
    detect_unresolved_rule_conflicts,
    extract_exact_identifiers,
    filter_applicable_rules,
    resolve_rule_conflicts,
)
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.repositories.postgres_store import SqlConnection

from .local_hybrid_store import (
    DeterministicReranker,
    _document,
    _exact_count,
    _rank,
)
from .redaction import embed_safe, rerank_safe, sanitize_search_query


class DenseEmbeddingPort(Protocol):
    def embed_dense(self, text: str) -> tuple[Decimal, ...]: ...


def _literal(vector: Sequence[Decimal]) -> str:
    if len(vector) != 1024 or not all(isinstance(v, Decimal) and v.is_finite() for v in vector):
        raise ValueError("Expected 1024 finite Decimal coordinates")
    if not any(vector):
        raise ValueError("Cosine distance requires a nonzero vector")
    return "[" + ",".join(map(str, vector)) + "]"


_RULE: TypeAdapter[KnowledgeRule] = TypeAdapter(KnowledgeRule)

# Both channels read the same snapshot. A NULL query vector disables semantic recall.
_RECALL = """
WITH exact AS (
    SELECT rule_id FROM knowledge_rules WHERE exact_identifiers && %s
), semantic AS (
    SELECT rule_id, embedding <=> %s::vector AS distance FROM knowledge_rules
), candidates AS (
    SELECT rule_id, TRUE AS exact_match, NULL::float8 AS distance FROM exact
    UNION ALL
    SELECT rule_id, FALSE, distance FROM semantic WHERE distance < 1
)
SELECT to_jsonb(r) - 'embedding' - 'exact_identifiers', c.exact_match, c.distance
FROM knowledge_rules r LEFT JOIN candidates c USING (rule_id)
WHERE c.rule_id IS NOT NULL OR lower(btrim(r.title)) IN (
    SELECT lower(btrim(k.title)) FROM knowledge_rules k JOIN candidates USING (rule_id)
)
"""


class PgVectorHybridKnowledgeStore:
    def __init__(
        self,
        connection: SqlConnection,
        embedding: DenseEmbeddingPort | None = None,
        reranker: RerankerPort | None = None,
    ) -> None:
        self.connection = connection
        self.embedding = embedding
        self.reranker: RerankerPort = reranker or DeterministicReranker()

    def list_rules(self) -> tuple[KnowledgeRule, ...]:
        rows = self.connection.execute(
            "SELECT to_jsonb(r) - 'embedding' - 'exact_identifiers' "
            "FROM knowledge_rules r ORDER BY rule_id",
            (),
        ).fetchall()
        return tuple(_RULE.validate_python(row[0]) for row in rows)

    def get_rule(self, rule_id: str) -> KnowledgeRule | None:
        row = self.connection.execute(
            "SELECT to_jsonb(r) - 'embedding' - 'exact_identifiers' "
            "FROM knowledge_rules r WHERE rule_id=%s",
            (rule_id,),
        ).fetchone()
        return _RULE.validate_python(row[0]) if row else None

    def delete_rule(self, rule_id: str) -> bool:
        return (
            self.connection.execute(
                "DELETE FROM knowledge_rules WHERE rule_id=%s RETURNING rule_id", (rule_id,)
            ).fetchone()
            is not None
        )

    def upsert_rule(self, rule: KnowledgeRule, vector: Sequence[Decimal] | None = None) -> None:
        if vector is None:
            if self.embedding is None:
                raise ValueError("Knowledge embedding required")
            vector = embed_safe(self.embedding.embed_dense, _document(rule, for_model=True))
        self.connection.execute(
            """INSERT INTO knowledge_rules
            (rule_id,source,section,title,text,version,status,effective_from,effective_to,
             region,category,allowed_roles,sha256,parent_section,chunk_index,needs_review,
             date_expression_note,exact_identifiers,embedding)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)
            ON CONFLICT (rule_id) DO UPDATE SET
            source=excluded.source,section=excluded.section,title=excluded.title,
            text=excluded.text,version=excluded.version,status=excluded.status,
            effective_from=excluded.effective_from,effective_to=excluded.effective_to,
            region=excluded.region,category=excluded.category,allowed_roles=excluded.allowed_roles,
            sha256=excluded.sha256,parent_section=excluded.parent_section,
            chunk_index=excluded.chunk_index,needs_review=excluded.needs_review,
            date_expression_note=excluded.date_expression_note,
            exact_identifiers=excluded.exact_identifiers,embedding=excluded.embedding""",
            (
                rule.rule_id,
                rule.source,
                rule.section,
                rule.title,
                rule.text,
                rule.version,
                rule.status.value if rule.status else None,
                rule.effective_from,
                rule.effective_to,
                rule.region,
                rule.category,
                sorted(role.value for role in rule.allowed_roles),
                rule.sha256,
                rule.parent_section,
                rule.chunk_index,
                rule.needs_review,
                rule.date_expression_note,
                list(extract_exact_identifiers(_document(rule))),
                _literal(vector),
            ),
        )

    def search(self, query: SearchQuery, *, actor_role: Role) -> RetrievalTrace:
        query = sanitize_search_query(query)
        vector = (
            _literal(embed_safe(self.embedding.embed_dense, query.semantic_query))
            if self.embedding is not None
            else None
        )
        rows = self.connection.execute(_RECALL, (list(query.exact_identifiers), vector)).fetchall()
        rules: dict[str, KnowledgeRule] = {}
        counts: dict[str, int] = {}
        similarities: dict[str, Decimal] = {}
        for payload, exact_match, distance in rows:
            rule = _RULE.validate_python(payload)
            key = rule.rule_id
            rules[key] = rule
            if exact_match:
                counts[key] = _exact_count(query, rule)
            elif vector is not None and distance is not None:
                similarities[key] = Decimal(1) - Decimal(str(distance))
        exact, semantic = _rank(counts), _rank(similarities)
        scores: dict[str, Decimal] = {}
        for channel in (exact, semantic):
            for rank, key in enumerate(channel, 1):
                scores[key] = scores.get(key, Decimal(0)) + Decimal(1) / Decimal(60 + rank)
        accepted, rejected = filter_applicable_rules(
            [rules[k] for k in _rank(scores)],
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
        exact_ids, semantic_ids = set(exact), set(semantic)
        hits = []
        for rule in accepted:
            key = rule.rule_id
            match = MatchChannel.SEMANTIC
            if key in exact_ids:
                match = (
                    MatchChannel.HYBRID if key in semantic_ids else MatchChannel.EXACT_IDENTIFIER
                )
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
