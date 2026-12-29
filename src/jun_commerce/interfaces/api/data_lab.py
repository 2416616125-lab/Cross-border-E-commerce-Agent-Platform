"""Role-scoped, read-only business data."""

import hmac
import re
from collections.abc import Callable, Iterable
from hashlib import sha256
from typing import Any, LiteralString

from fastapi import FastAPI, HTTPException, Request, Response

from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.domain.service_compliance import KnowledgeRule, RuleStatus
from jun_commerce.domain.service_compliance.models import RMAStage
from jun_commerce.domain.shared.control_plane import ActionType, PolicyOutcome, Role
from jun_commerce.domain.supply_chain.purchase_order import PurchaseOrderStatus
from jun_commerce.infrastructure.knowledge import (
    InMemoryRMARepository,
    load_golden_knowledge_rules,
    load_golden_service_cases,
)
from jun_commerce.infrastructure.repositories.operations import (
    OperationsStore,
    PostgresOperationsJournal,
)
from jun_commerce.infrastructure.repositories.postgres_store import open_postgres_connection
from jun_commerce.infrastructure.repositories.supply_chain_memory import (
    InMemoryDraftRepository,
    InMemoryPurchaseOrderRepository,
)
from jun_commerce.logging import redact_pii

from .deps import AppContainer
from .service_runtime import knowledge_rules

BASE = "/data-lab/"
POLICIES = {
    ("GET", BASE + path): "data_lab"
    for path in ("knowledge/status", "documents", "documents/{name}", "warehouse/tables")
}
Row = dict[str, Any]


def _rules(svc: ServiceComplianceService, role: Role) -> tuple[KnowledgeRule, ...]:
    with knowledge_rules(svc.knowledge_store, role=role) as store:
        return store.list_rules()


def _documents(rules: tuple[KnowledgeRule, ...]) -> dict[str, tuple[Row, bytes]]:
    groups: dict[str, list[KnowledgeRule]] = {}
    for rule in rules:
        stem = (
            "after-sales-manual"
            if rule.source == "售后手册"
            else "kb-" + sha256(rule.source.encode()).hexdigest()[:10]
        )
        if Role.CS_AGENT not in rule.allowed_roles:
            stem += "-restricted"
        groups.setdefault(stem + ".md", []).append(rule)
    result: dict[str, tuple[Row, bytes]] = {}
    for name, group in sorted(groups.items()):
        source = redact_pii(group[0].source)
        title = source + ("（受限）" if name.endswith("-restricted.md") else "")
        lines = ["# " + title]
        for rule in sorted(group, key=lambda r: (r.section, r.chunk_index, r.rule_id)):
            lines.extend(
                [
                    "## " + redact_pii(rule.title),
                    redact_pii(f"{rule.section} · {rule.rule_id} · {rule.version}"),
                    redact_pii(rule.text),
                ]
            )
        content = ("\n\n".join(lines) + "\n").encode()
        result[name] = (
            dict(
                name=name,
                title=title,
                source=source,
                chunks_count=len(group),
                sha256=sha256(content).hexdigest(),
                size_bytes=len(content),
                content_type="text/markdown",
            ),
            content,
        )
    return result


_TABLES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "knowledge_rules": (
        "silver",
        "可见知识条目",
        ("rule_hash", "status", "region", "category", "chunk_index"),
    ),
    "rma_records": ("silver", "退货处理进度", ("sku", "stage")),
    "service_conversation_turns": (
        "bronze",
        "脱敏客服对话",
        ("turn_index", "handoff_reason", "redacted_user_text"),
    ),
    "supply_chain_drafts": ("silver", "补货草案", ("sku_key", "recommended_qty")),
    "purchase_orders": ("gold", "采购订单", ("po_id", "status")),
    "control_plane_ledger": ("gold", "操作决策", ("action_type", "decision")),
}
_SQL: dict[str, LiteralString] = {
    "rma_records": "SELECT count(*) OVER(),sku,stage FROM rma_records ORDER BY rma_id LIMIT 3",
    "service_conversation_turns": """SELECT count(*) OVER(),turn_index,
 CASE WHEN handoff_reason IS NULL THEN 'none' ELSE 'handoff' END, '[REDACTED_TEXT]'
 FROM service_conversation_turns ORDER BY session_id,turn_index LIMIT 3""",
    "supply_chain_drafts": """SELECT count(*) OVER(),sku_key,recommended_qty
 FROM supply_chain_drafts ORDER BY sku_key LIMIT 3""",
    "purchase_orders": """SELECT count(*) OVER(),po_id,status
 FROM purchase_orders ORDER BY po_id LIMIT 3""",
    "control_plane_ledger": """SELECT count(*) OVER(),action_type,decision
 FROM control_plane_ledger ORDER BY entry_id LIMIT 3""",
}
_DENIED = (
    "password_hash",
    "token_hash",
    "username_digest",
    "api_key",
    "secret",
    "email",
    "phone",
    "address",
)


_NUMERIC = {"turn_index", "recommended_qty", "chunk_index"}
_CODES = {
    "stage": {v.value for v in RMAStage},
    "action_type": {v.value for v in ActionType},
    "decision": {v.value for v in PolicyOutcome},
    "handoff_reason": {"none", "handoff"},
}
_STATUS = {
    "knowledge_rules": {v.value for v in RuleStatus},
    "purchase_orders": {v.value for v in PurchaseOrderStatus},
}


def _sample_value(table: str, column: str, value: Any) -> str | int:
    if column in _NUMERIC:
        return int(value)
    if column in {"sku", "sku_key", "po_id", "rule_hash"}:
        return sha256(str(value).encode("utf-8")).hexdigest()[:12]
    if column == "redacted_user_text":
        return "[REDACTED_TEXT]"
    if column == "region":
        code = str(value).upper()
        return code if re.fullmatch(r"[A-Z0-9_-]{1,16}", code) else "OTHER"
    if column == "category":
        category = str(value).lower()
        return category if re.fullmatch(r"[a-z0-9_-]{1,32}", category) else "other"
    allowed = _STATUS[table] if column == "status" else _CODES[column]
    return str(value) if value in allowed else "unknown"


def _table(name: str, rows: list[tuple[Any, ...]], count: int | None = None) -> Row:
    layer, description, columns = _TABLES[name]
    if any(token in col for token in _DENIED for col in columns):
        raise ValueError("Unsafe columns")
    return dict(
        layer=layer,
        table_name=name,
        description=description,
        row_count=len(rows) if count is None else count,
        columns=[dict(name=k, type="bigint" if k in _NUMERIC else "text") for k in columns],
        sample_rows=[
            {k: _sample_value(name, k, v) for k, v in zip(columns, row, strict=True)}
            for row in rows[:3]
        ],
    )


def _knowledge_table(rules: Iterable[KnowledgeRule]) -> Row:
    return _table(
        "knowledge_rules",
        [
            (
                r.rule_id,
                r.status.value if r.status is not None else "unknown",
                r.region,
                r.category,
                r.chunk_index,
            )
            for r in rules
        ],
    )


def _demo_warehouse(role: Role) -> list[Row]:
    cases = load_golden_service_cases()
    rules = (
        r
        for r in load_golden_knowledge_rules()
        if role is not Role.CS_AGENT or role in r.allowed_roles
    )
    tables = [
        _knowledge_table(rules),
        _table("rma_records", [(r.sku, r.stage.value) for r in cases.rma_records]),
        _table(
            "service_conversation_turns",
            [(1, "none", "[REDACTED_TEXT]")] * len(cases.inquiry_cases),
        ),
    ]
    if role is not Role.CS_AGENT:
        tables.extend(
            _table(name, [])
            for name in ("supply_chain_drafts", "purchase_orders", "control_plane_ledger")
        )
    return tables


def _memory(c: AppContainer, svc: ServiceComplianceService, role: Role) -> list[Row]:
    repo = svc.rma_repo
    records = repo.list_all() if isinstance(repo, InMemoryRMARepository) else ()
    tables = [
        _table("rma_records", [(r.sku, r.stage.value) for r in records]),
        _table(
            "service_conversation_turns",
            [(1, "none", "[REDACTED_TEXT]")] * len(load_golden_service_cases().inquiry_cases),
        ),
    ]
    if role is not Role.CS_AGENT:
        drafts = c.supply_chain_service.draft_repo
        orders = c.supply_chain_service.po_repo
        draft_rows: list[tuple[Any, ...]] = []
        order_rows: list[tuple[Any, ...]] = []
        if isinstance(drafts, InMemoryDraftRepository):
            with drafts._lock:
                draft_rows = [(d.sku_key, d.suggested_qty) for d in drafts._data.values()]
        if isinstance(orders, InMemoryPurchaseOrderRepository):
            with orders._lock:
                order_rows = [(o.po_id, o.status.value) for o in orders._orders.values()]
        tables.extend(
            [
                _table("supply_chain_drafts", draft_rows),
                _table("purchase_orders", order_rows),
                _table(
                    "control_plane_ledger",
                    [
                        (a.action_type.value, a.outcome.value)
                        for a in c.control_plane.ledger.query()
                    ],
                ),
            ]
        )
    return tables


def provisioned_role(c: AppContainer, credential: str | None) -> Role | None:
    agent, admin = c.settings.service_api_key, c.settings.service_admin_api_key
    if not (agent or admin) or not isinstance(credential, str) or not credential:
        return None
    if (
        not credential.isascii()
        or not credential.isprintable()
        or credential != credential.strip()
        or credential in load_golden_service_cases().api_keys
    ):
        return None
    matches = [
        role
        for secret, role in ((agent, Role.CS_AGENT), (admin, Role.ADMIN))
        if secret and hmac.compare_digest(credential.encode(), secret.get_secret_value().encode())
    ]
    return matches[0] if len(matches) == 1 else None


def _is_provisioned_service_credential(c: AppContainer, credential: str | None) -> bool:
    return provisioned_role(c, credential) is not None


def _warehouse(
    c: AppContainer,
    svc: ServiceComplianceService,
    role: Role,
    operations: OperationsStore,
    *,
    credential: str | None = None,
) -> Row:
    if not _is_provisioned_service_credential(c, credential):
        return dict(role=role.value, backend="memory", tables=_demo_warehouse(role))
    url = None
    if c.settings.database_url:
        url = c.settings.database_url.get_secret_value()
    elif isinstance(operations, PostgresOperationsJournal):
        url = operations._url
    tables = [_knowledge_table(_rules(svc, role))]
    if not url:
        return dict(role=role.value, backend="memory", tables=tables + _memory(c, svc, role))
    with open_postgres_connection(url) as db:
        db.set_read_only(True)
        for name, query in _SQL.items():
            if role is Role.CS_AGENT and name not in {"rma_records", "service_conversation_turns"}:
                continue
            rows = db.execute(query).fetchall()
            tables.append(_table(name, [r[1:] for r in rows], rows[0][0] if rows else 0))
    return dict(role=role.value, backend="postgres", tables=tables)


def bind_data_lab(
    api: FastAPI,
    current: Callable[[], AppContainer],
    active: Callable[[], ServiceComplianceService],
    database: Callable[[], OperationsStore],
) -> None:
    @api.get(BASE + "knowledge/status")
    def status(request: Request) -> Row:
        with current().knowledge_limiter.acquire_slot():
            role: Role = request.state.data_lab_role
            settings = current().settings
            rules = _rules(active(), role)
            sources = sorted({r.source for r in rules})
            mode = settings.service_knowledge_mode
            return dict(
                role=role.value,
                knowledge_mode=mode,
                embedding_model=settings.embedding_model
                if mode == "pgvector"
                else "lexical-bge-m3-stub",
                embedding_dimensions=1024,
                sources_count=len(sources),
                chunks_count=len(rules),
                published_chunks_count=sum(r.status is RuleStatus.PUBLISHED for r in rules),
                sources=sources,
            )

    @api.get(BASE + "documents")
    def documents(request: Request) -> Row:
        with current().knowledge_limiter.acquire_slot():
            role: Role = request.state.data_lab_role
            docs = _documents(_rules(active(), role))
            return dict(role=role.value, documents=[meta for meta, _ in docs.values()])

    @api.get(BASE + "documents/{name}")
    def download(request: Request, name: str) -> Response:
        with current().knowledge_limiter.acquire_slot():
            role: Role = request.state.data_lab_role
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name) or ".." in name:
                raise HTTPException(404, "Document not found")
            doc = _documents(_rules(active(), role)).get(name)
            if doc is None:
                raise HTTPException(404, "Document not found")
            return Response(
                content=doc[1],
                media_type="text/markdown; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{name}"',
                    "X-Content-Type-Options": "nosniff",
                },
            )

    @api.get(BASE + "warehouse/tables")
    def warehouse(request: Request) -> Row:
        with current().knowledge_limiter.acquire_slot():
            role: Role = request.state.data_lab_role
            try:
                return _warehouse(
                    current(),
                    active(),
                    role,
                    database(),
                    credential=getattr(request.state, "credential", None),
                )
            except Exception:
                raise HTTPException(503, "Warehouse unavailable") from None
