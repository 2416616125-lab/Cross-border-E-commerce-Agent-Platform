from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Protocol

from jun_commerce.domain.shared.control_plane import Role

from .models import RetrievalTrace, RewrittenQuery, RMARecord, SearchHit, SearchQuery
from .refund_evidence import RefundEvidence


class RefundEvidencePort(Protocol):
    """Lookup uses authenticated role and a server-configured store scope."""

    def lookup(
        self, *, order_no: str, return_no: str, actor_role: Role
    ) -> RefundEvidence | None: ...


class RMARepository(Protocol):
    def list_by_order(self, order_no: str) -> tuple[RMARecord, ...]: ...


class EmbeddingPort(Protocol):
    model_name: str

    def embed(self, text: str) -> Mapping[str, Decimal]: ...


class KnowledgeSearchPort(Protocol):
    def search(self, query: SearchQuery, *, actor_role: Role) -> RetrievalTrace: ...


class RerankerPort(Protocol):
    name: str

    def rerank(
        self, query: SearchQuery, hits: Sequence[SearchHit], *, top_k: int
    ) -> tuple[SearchHit, ...]: ...


class QueryRewriterPort(Protocol):
    def rewrite(self, raw_query: str) -> RewrittenQuery: ...


class ApiKeyRoleResolverPort(Protocol):
    def resolve_role(self, api_key: str) -> Role: ...


class SafetyKeywordCatalogPort(Protocol):
    def safety_signals(self) -> tuple[str, ...]: ...
    def malfunction_signals(self) -> tuple[str, ...]: ...
    def compatibility_signals(self) -> tuple[str, ...]: ...
