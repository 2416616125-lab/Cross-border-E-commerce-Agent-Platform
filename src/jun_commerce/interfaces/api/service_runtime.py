"""Opt-in service composition. Other modules keep their offline dependencies."""

from dataclasses import dataclass, replace
from datetime import date

from pydantic import SecretStr

from jun_commerce.config import Settings
from jun_commerce.domain.service_compliance import (
    KnowledgeSearchPort,
    RerankerPort,
    RetrievalTrace,
    SearchQuery,
)
from jun_commerce.domain.service_compliance.ports import RefundEvidencePort
from jun_commerce.domain.shared.control_plane import PermissionDenied, Role
from jun_commerce.infrastructure.erp import JunCommerceERPAdapter, build_erp_adapter
from jun_commerce.infrastructure.erp.refund_evidence import ERPRefundEvidenceAdapter
from jun_commerce.infrastructure.knowledge import (
    DenseEmbeddingPort,
    DeterministicReranker,
    HttpEmbeddingAdapter,
    HttpRerankerAdapter,
    InMemoryApiKeyRoleResolver,
    InMemoryRMARepository,
    LLMQueryRewriter,
    LocalHybridKnowledgeStore,
    PgVectorHybridKnowledgeStore,
    load_golden_knowledge_rules,
)
from jun_commerce.infrastructure.llm.openai_compatible import build_llm_adapter
from jun_commerce.infrastructure.repositories.postgres_store import open_postgres_connection

from .deps import AppContainer, build_default_container


@dataclass(frozen=True)
class _ReadOnlySearch:
    database_url: SecretStr
    embedding: DenseEmbeddingPort
    reranker: RerankerPort

    def search(self, query: SearchQuery, *, actor_role: Role) -> RetrievalTrace:
        try:
            with open_postgres_connection(self.database_url.get_secret_value()) as connection:
                connection.set_read_only(True)
                store = PgVectorHybridKnowledgeStore(connection, self.embedding, self.reranker)
                return store.search(query, actor_role=actor_role)
        except Exception:
            # Never substitute demo rules or expose SQL values for a failed live query.
            pass
        raise ValueError("Knowledge search unavailable")


def _knowledge(settings: Settings) -> KnowledgeSearchPort:
    reranker: RerankerPort = DeterministicReranker()
    if settings.reranker_api_base_url:
        reranker = HttpRerankerAdapter(
            settings.reranker_api_base_url,
            settings.reranker_api_key,
            model=settings.reranker_model,
            fallback=reranker,
        )
    embedding = (
        HttpEmbeddingAdapter(
            settings.embedding_api_base_url,
            settings.embedding_api_key,
            model=settings.embedding_model,
        )
        if settings.embedding_api_base_url
        else None
    )
    if settings.service_knowledge_mode == "pgvector":
        if (
            not settings.database_url
            or not settings.database_url.get_secret_value().strip()
            or embedding is None
        ):
            raise ValueError("pgvector requires DATABASE_URL and EMBEDDING_API_BASE_URL")
        return _ReadOnlySearch(settings.database_url, embedding, reranker)
    return LocalHybridKnowledgeStore(
        load_golden_knowledge_rules(), embedding=embedding, reranker=reranker
    )


def _refunds(settings: Settings) -> RefundEvidencePort | None:
    if settings.erp_mode == "stub":
        return None
    if not settings.service_store_name:
        raise ValueError("SERVICE_STORE_NAME required for refund lookup")
    # No purchase repositories, write permissions or shared application ERP client.
    client = build_erp_adapter(settings)
    if not isinstance(client, JunCommerceERPAdapter):
        raise ValueError("Refund ERP reader unavailable")
    return ERPRefundEvidenceAdapter(client, store_name=settings.service_store_name)


def build_configured_service_container(settings: Settings) -> AppContainer:
    base = build_default_container()
    key = settings.service_api_key.get_secret_value() if settings.service_api_key else ""
    if not key or key != key.strip() or not key.isascii() or not key.isprintable():
        raise ValueError("SERVICE_API_KEY required")
    try:
        base.api_key_resolver.resolve_role(key)
    except PermissionDenied:
        pass
    else:
        raise ValueError("Demo credentials are disabled")
    resolver = InMemoryApiKeyRoleResolver({key: Role.CS_AGENT})
    llm = base.llm if settings.llm_provider == "stub" else build_llm_adapter(settings)
    service = replace(
        base.service_compliance_service,
        api_key_resolver=resolver,
        rma_repo=InMemoryRMARepository(),
        llm=llm,
        query_rewriter=LLMQueryRewriter(llm),
        refund_evidence=_refunds(settings),
        knowledge_store=_knowledge(settings),
    )
    return replace(
        base,
        settings=settings,
        api_key_resolver=resolver,
        service_compliance_service=service,
        knowledge_date=date.today(),
    )
