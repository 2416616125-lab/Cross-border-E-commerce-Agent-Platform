"""Opt-in service composition. Other modules keep their offline dependencies."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date

from pydantic import SecretStr

from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.config import Settings
from jun_commerce.domain.service_compliance import (
    KnowledgeRule,
    KnowledgeSearchPort,
    RerankerPort,
    RetrievalTrace,
    SearchQuery,
)
from jun_commerce.domain.service_compliance.p1_workflows import (
    ReturnDetailRecord,
    ReturnSliceDimension,
)
from jun_commerce.domain.service_compliance.privacy import analyze_privacy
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


@dataclass(frozen=True)
class _RuleSession:
    _store: LocalHybridKnowledgeStore | PgVectorHybridKnowledgeStore
    role: Role
    writable: bool

    def _visible(self, rule: KnowledgeRule) -> bool:
        return self.role is not Role.CS_AGENT or self.role in rule.allowed_roles

    def list_rules(self) -> tuple[KnowledgeRule, ...]:
        return tuple(rule for rule in self._store.list_rules() if self._visible(rule))

    def get_rule(self, rule_id: str) -> KnowledgeRule | None:
        rule = self._store.get_rule(rule_id)
        return rule if rule is not None and self._visible(rule) else None

    def upsert_rule(self, rule: KnowledgeRule) -> None:
        if not self.writable:
            raise PermissionDenied("knowledge")
        self._store.upsert_rule(rule)

    def delete_rule(self, rule_id: str) -> bool:
        if not self.writable:
            raise PermissionDenied("knowledge")
        return self._store.delete_rule(rule_id)


@contextmanager
def knowledge_rules(
    store: KnowledgeSearchPort, *, role: Role, write: bool = False
) -> Iterator[_RuleSession]:
    if (
        role is not Role.ADMIN
        and role is not Role.SAFETY_OFFICER
        and (write or role is not Role.CS_AGENT)
    ):
        raise PermissionDenied("knowledge")
    if isinstance(store, (LocalHybridKnowledgeStore, PgVectorHybridKnowledgeStore)):
        yield _RuleSession(store, role, write)
        return
    if isinstance(store, _ReadOnlySearch):
        try:
            with open_postgres_connection(store.database_url.get_secret_value()) as connection:
                if not write:
                    connection.set_read_only(True)
                backend = PgVectorHybridKnowledgeStore(connection, store.embedding, store.reranker)
                yield _RuleSession(backend, role, write)
            return
        except PermissionDenied:
            raise
        except Exception:
            pass
    raise ValueError("Knowledge management unavailable")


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


class _OrderEvidence(ERPRefundEvidenceAdapter):
    def __init__(self, client: JunCommerceERPAdapter, store_name: str) -> None:
        super().__init__(client, store_name=store_name)
        self._orders = client.list_sales_orders
        self._report = client.get_sales_report

    def read_fulfillment(
        self,
        role: Role,
        window: str,
        dimension: ReturnSliceDimension,
        records: tuple[ReturnDetailRecord, ...],
    ) -> dict[str, int]:
        if role is not Role.ADMIN and role is not Role.CS_AGENT:
            return {}
        # Only consume explicit fulfillment aggregates. Sales, returns and
        # inventory movement cannot establish the denominator.
        try:
            summary = self._report().get("summary")
        except Exception:
            return {}
        if not isinstance(summary, dict) or summary.get("store_name") != self._store:
            return {}
        skus = summary.get("skus")
        if (
            summary.get("window_label") != window
            or not isinstance(skus, list)
            or not all(isinstance(sku, str) for sku in skus)
            or set(skus) != {record.sku for record in records}
        ):
            return {}
        dimensions = summary.get("fulfilled_by_dimension")
        counts = dimensions.get(dimension.value) if isinstance(dimensions, dict) else None
        if not isinstance(counts, dict):
            return {}
        return {
            key: qty
            for key, qty in counts.items()
            if isinstance(key, str) and type(qty) is int and qty >= 0
        }

    def read_order(
        self, order_no: str, role: Role, return_no: str | None = None
    ) -> tuple[str, bool] | None:
        if role is not Role.ADMIN and role is not Role.CS_AGENT:
            return None
        unavailable = ("", False) if return_no is not None else None
        try:
            if not order_no.strip() or not analyze_privacy(order_no).original_export_allowed:
                return unavailable
            page = self._orders(q=order_no, offset=0, limit=100)
            rows = page.get("items")
            if (
                not isinstance(rows, list)
                or len(rows) != 1
                or page.get("total") != 1
                or page.get("offset") != 0
            ):
                return unavailable
            row = rows[0]
            if (
                row.get("order_sn") != order_no
                or row.get("store_name") != self._store
                or row.get("local_only") is not False
            ):
                return unavailable
            status = row.get("state")
            if (
                not isinstance(status, str)
                or not status.strip()
                or not analyze_privacy(status).original_export_allowed
            ):
                return unavailable
            number = row.get("return_no")
            if return_no is not None and (not return_no or number != return_no):
                return "", False
            if not number:
                return status, False
            receipt = self.lookup(order_no=order_no, return_no=number, actor_role=role)
            if (
                receipt
                and receipt.matches(order_no=order_no, return_no=number)
                and (return_no is None or receipt.execution_confirmed)
            ):
                return status, receipt.execution_confirmed
        except Exception:
            pass
        return unavailable


def with_order_reader(service: ServiceComplianceService) -> ServiceComplianceService:
    evidence = service.refund_evidence
    if service.order_reader is not None or not isinstance(evidence, ERPRefundEvidenceAdapter):
        return service
    # Workbench and dedicated service both use the store-scoped refund client.
    client = evidence._client
    if not isinstance(client, JunCommerceERPAdapter):
        return service
    reader = _OrderEvidence(client, store_name=evidence._store)
    return replace(
        service,
        order_reader=reader.read_order,
        fulfillment_reader=service.fulfillment_reader or reader.read_fulfillment,
    )


def _refunds(settings: Settings) -> _OrderEvidence | None:
    if settings.erp_mode == "stub":
        return None
    if not settings.service_store_name:
        raise ValueError("SERVICE_STORE_NAME required for refund lookup")
    # No purchase repositories, write permissions or shared application ERP client.
    client = build_erp_adapter(settings)
    if not isinstance(client, JunCommerceERPAdapter):
        raise ValueError("Refund ERP reader unavailable")
    return _OrderEvidence(client, store_name=settings.service_store_name)


def build_configured_service_container(settings: Settings) -> AppContainer:
    base = build_default_container()

    def validate_key(secret: SecretStr | None, name: str) -> str:
        key = secret.get_secret_value() if secret is not None else ""
        if not key or key != key.strip() or not key.isascii() or not key.isprintable():
            raise ValueError(f"{name} required")
        try:
            base.api_key_resolver.resolve_role(key)
        except PermissionDenied:
            return key
        raise ValueError("Demo credentials are disabled")

    agent = validate_key(settings.service_api_key, "SERVICE_API_KEY")
    roles = {agent: Role.CS_AGENT}
    if settings.service_admin_api_key is not None:
        admin = validate_key(settings.service_admin_api_key, "SERVICE_ADMIN_API_KEY")
        if admin == agent:
            raise ValueError("Service credentials must be distinct")
        roles[admin] = Role.ADMIN
    resolver = InMemoryApiKeyRoleResolver(roles)
    llm = base.llm if settings.llm_provider == "stub" else build_llm_adapter(settings)
    refunds = _refunds(settings)
    service = replace(
        base.service_compliance_service,
        api_key_resolver=resolver,
        rma_repo=InMemoryRMARepository(),
        llm=llm,
        query_rewriter=LLMQueryRewriter(llm),
        refund_evidence=refunds,
        order_reader=refunds.read_order if refunds else None,
        fulfillment_reader=refunds.read_fulfillment if refunds else None,
        knowledge_store=_knowledge(settings),
    )
    return replace(
        base,
        settings=settings,
        api_key_resolver=resolver,
        service_compliance_service=service,
        knowledge_date=date.today(),
    )
