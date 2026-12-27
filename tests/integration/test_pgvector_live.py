"""Opt-in integration checks for a dedicated PostgreSQL test database."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from jun_commerce.domain.service_compliance.models import (
    KnowledgeRule,
    MatchChannel,
    RMARecord,
    RMAStage,
    RuleStatus,
    SearchQuery,
)
from jun_commerce.domain.shared.control_plane import (
    ActionLedgerRecord,
    ActionType,
    ControlPlaneDecision,
    PolicyOutcome,
    RiskLevel,
    Role,
)
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain.models import ApprovalRoute, ReplenishmentDraft
from jun_commerce.domain.supply_chain.purchase_order import (
    PurchaseOrder,
    PurchaseOrderConflictError,
    PurchaseOrderStatus,
)
from jun_commerce.infrastructure.knowledge import PgVectorHybridKnowledgeStore
from jun_commerce.infrastructure.repositories import (
    PostgresDraftRepository,
    PostgresLedgerStore,
    PostgresPurchaseOrderRepository,
    PostgresRMARepository,
    open_postgres_connection,
)

if TYPE_CHECKING:
    import psycopg

DATABASE_URL = os.getenv("DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL not set")
DAY = date(2026, 1, 1)
VECTOR = (Decimal(1),) + (Decimal(0),) * 1023


@pytest.fixture(scope="module", autouse=True)
def schema() -> None:
    assert DATABASE_URL
    migration = Path(__file__).resolve().parents[2] / "migrations/001_init_schema.sql"
    with open_postgres_connection(DATABASE_URL) as db:
        db.autocommit = True
        db.execute(migration.read_text(encoding="utf-8"))


@pytest.fixture
def db() -> Iterator[psycopg.Connection]:
    assert DATABASE_URL
    with open_postgres_connection(DATABASE_URL) as conn:
        try:
            yield conn
        finally:
            conn.rollback()


class Dense:
    def embed_dense(self, text: str) -> tuple[Decimal, ...]:
        return VECTOR


def test_br007_and_rrf(db: psycopg.Connection) -> None:
    # The recall query ranks all positive cosine similarities before filtering.
    db.execute("CREATE TEMP TABLE knowledge_rules (LIKE public.knowledge_rules INCLUDING ALL)")
    store = PgVectorHybridKnowledgeStore(db, Dense())
    key = uuid4().hex
    query = SearchQuery("paid_cents", "paid_cents", ("paid_cents",), DAY, "US", "3C", 10)
    current = KnowledgeRule(
        key + "a",
        "policy",
        "1",
        "paid_cents",
        "必须审核",
        "v2",
        RuleStatus.PUBLISHED,
        DAY,
        DAY,
        "US",
        "3C",
        frozenset({Role.CS_AGENT}),
        "digest",
    )
    rejected = (
        replace(current, rule_id=key + "b", version="v1"),
        replace(current, rule_id=key + "c", status=RuleStatus.DRAFT),
        replace(current, rule_id=key + "d", status=RuleStatus.WITHDRAWN),
        replace(
            current,
            rule_id=key + "e",
            effective_from=date(2025, 1, 1),
            effective_to=date(2025, 12, 31),
        ),
        replace(current, rule_id=key + "f", allowed_roles=frozenset({Role.ADMIN})),
    )
    for rule in rejected:
        store.upsert_rule(rule, VECTOR)
    store.upsert_rule(replace(current, status=RuleStatus.DRAFT), VECTOR)
    store.upsert_rule(current, VECTOR)
    trace = store.search(query, actor_role=Role.CS_AGENT)
    assert not trace.rule_conflicts
    assert set(trace.filtered_out_rule_ids) == {rule.rule_id for rule in rejected}
    (hit,) = trace.hits
    assert hit.rule == current
    assert hit.match_channel is MatchChannel.HYBRID
    assert hit.score == Decimal(1) / 61 + Decimal(1) / 61
    store.upsert_rule(replace(current, rule_id=key + "g", text="无需审核"), VECTOR)
    limited = store.search(replace(query, limit=1), actor_role=Role.CS_AGENT)
    assert len(limited.hits) == 1
    assert any("规则要求相反" in reason for reason in limited.rule_conflicts)


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM service_conversation_turns WHERE false",
        "INSERT INTO service_conversation_turns (session_id, turn_index, redacted_user_text) "
        "SELECT 'probe', 0, '' WHERE false",
    ],
)
def test_read_only(db: psycopg.Connection, statement: str) -> None:
    import psycopg

    db.set_read_only(True)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        db.execute(statement)


def test_repositories(db: psycopg.Connection) -> None:
    key = uuid4().hex
    money = Money(9007199254740993, "USD")
    decision = ControlPlaneDecision(
        RiskLevel.HIGH, PolicyOutcome.APPROVAL, "v1", "ap", ("manager",)
    )
    drafts = PostgresDraftRepository(db)
    draft = ReplenishmentDraft(key, "sku", DAY, 1, money, ApprovalRoute.APPROVAL, decision)
    drafts.save(draft)
    drafts.save(draft)
    with pytest.raises(ValueError):
        drafts.save(replace(draft, suggested_qty=2))
    assert drafts.get_by_idempotency_key(key) == draft

    orders = PostgresPurchaseOrderRepository(db)
    po = PurchaseOrder(
        key,
        "sku",
        "supplier",
        1,
        money,
        money,
        key,
        PurchaseOrderStatus.PENDING_APPROVAL,
        "ap",
        control_plane_decision=decision,
    )
    orders.save(po)
    orders.save(po)
    with pytest.raises(PurchaseOrderConflictError):
        orders.save(replace(po, po_id=key + "other"))
    assert orders.get(key) == orders.get_by_idempotency_key(key) == po

    ledger = PostgresLedgerStore(db)
    entry = ActionLedgerRecord(
        key,
        ActionType.PAYMENT,
        "ref",
        RiskLevel.HIGH,
        PolicyOutcome.DENY,
        None,
        key,
        "policy-" + key,
    )
    ledger.append(entry, actor_role=Role.BUYER)
    assert ledger.query(policy_version=entry.policy_version) == [entry]
    assert ledger.query(policy_version="other-" + key) == []

    rmas = PostgresRMARepository(db)
    record = RMARecord(key, key, key, RMAStage.REQUESTED, "sku", 1, 0, 0, money)
    rmas.add(record)
    assert rmas.list_by_order(key) == (record,)
