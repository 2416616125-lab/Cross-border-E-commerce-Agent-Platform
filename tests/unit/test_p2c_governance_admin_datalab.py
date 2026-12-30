"""Governance decisions against the offline business fixtures."""

import logging
from contextlib import closing
from datetime import date
from decimal import Decimal
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from jun_commerce.application.operations.advertising import AdScope, ad_report
from jun_commerce.application.operations.reporting import Period
from jun_commerce.application.operations.statements import (
    SoDViolationError,
    parse_evidence_import,
    statement_report,
    update_issue,
)
from jun_commerce.config import Settings
from jun_commerce.domain.shared import Money
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.llm import StubLLMAdapter
from jun_commerce.infrastructure.repositories.operations import ChangedError, OperationsJournal
from jun_commerce.infrastructure.repositories.runtime_config import (
    InMemoryRuntimeConfigStore,
    RuntimeConfigConflictError,
)
from jun_commerce.interfaces.api import admin_config
from jun_commerce.interfaces.api.admin_config import apply_runtime_config
from jun_commerce.interfaces.api.data_lab import _SQL, _TABLES, _documents, _rules, _table
from jun_commerce.interfaces.api.deps import build_default_container
from jun_commerce.interfaces.api.operations import _effective
from jun_commerce.interfaces.api.operations_source import read_stores


@pytest.fixture
def shop():
    return next(s for s in read_stores()[1] if s.store_id == "US-DEMO")


@pytest.mark.parametrize("legacy", [False, True])
def test_receipt_review_survives_batch_reconstruction(shop, legacy):
    history = {}

    def issue():
        bill = statement_report(shop, "2026-12", history, [])
        return next(i for i in bill["issues"] if i["difference"] == 8000)

    owners = ["finance", "reviewer"]
    original = issue()
    body = dict(
        action="receipt",
        owner="finance",
        due="2027-01-03",
        note="matched",
        reference="R1",
        recovered="80.00",
    )
    event = update_issue(original, body, owners, actor="finance")
    assert event["recorded_by"] == "finance"
    if legacy:
        event["recorded_by"] = None
    history[original["key"]] = [event]
    pending = issue()
    assert pending["legacy_unattributed_receipt"] is legacy
    assert pending["status"] == "review" and pending["recovered"] == 0
    for action in ("assign", "normal", "receipt", "claim"):
        with pytest.raises(ValueError, match="independent verification"):
            update_issue(pending, body | {"action": action}, owners, actor="reviewer")
    verify = dict(action="verify", note="checked")
    with pytest.raises(SoDViolationError):
        update_issue(pending, verify, owners, actor="finance")
    checked = update_issue(pending, verify, owners, actor="reviewer")
    history[original["key"]].append(checked)
    final = issue()
    assert final["verified_by"] == "reviewer" and final["recorded_by"] == event["recorded_by"]
    assert final["status"] == "verified" and final["recovered"] == 8000


ITEM = dict(reference="B1", evidence_date="2026-12-09", amount="123.45")
BODY = dict(evidence_type="bank_receipt", format="json", items=[ITEM], idempotency_key="batch-1")
CSV = "reference,evidence_date,amount\nB1,2026-12-09,123.45\n"


def test_evidence_normalization_replay_and_conflict(shop):
    bill = statement_report(shop, "2026-12", {}, [])
    first = parse_evidence_import(shop, bill, BODY, existing_references=set())
    cents = first["items"][0]["amount_cents"]
    assert type(cents) is int and cents == Money.from_str("123.45", "USD").cents == 12345
    csv = BODY | dict(format="csv", items=None, csv_content=CSV)
    assert parse_evidence_import(shop, bill, csv, existing_references=set()) == first
    prior = [first]
    existing = dict(existing_references={"B1"}, imports=prior)
    assert parse_evidence_import(shop, bill, csv, **existing) == first | {"replayed": True}
    assert prior == [first]
    for change in (
        dict(items=[ITEM, ITEM]),
        dict(idempotency_key="other"),
        dict(items=[ITEM | {"reference": "B2"}]),
    ):
        with pytest.raises(ChangedError):
            parse_evidence_import(shop, bill, BODY | change, **existing)


@pytest.mark.parametrize(
    "change",
    [
        dict(items=[ITEM | {"currency": "EUR"}]),
        dict(items=[ITEM | {"issue_key": "unknown"}]),
        dict(items=[ITEM | {"batch_id": "unknown"}]),
        dict(format="csv", items=None, csv_content=CSV + '"unterminated'),
    ],
)
def test_invalid_evidence(shop, change):
    with pytest.raises(ValueError):
        parse_evidence_import(
            shop,
            statement_report(shop, "2026-12", {}, []),
            BODY | change,
            existing_references=set(),
        )


def test_policy_overlay_preserves_catalog_and_filters_stale_links(shop):
    c = build_default_container()
    base = shop.ads
    attrs = dict(base.incompatible_attributes_by_sku)
    assert attrs
    event = dict(
        brand_terms=["white"],
        trademarks=["jun"],
        prohibited_phrases=["shirt"],
        incompatible_attributes_by_sku={},
        source="manual",
        policy_version="v2",
        linked_rule_ids=["returns", "withdrawn", "internal"],
    )
    with closing(OperationsJournal(":memory:", "policy")) as db:
        db.append(shop.store_id, "search_policy", "default", 0, "operator", event)
        effective, meta = _effective(c, db, shop)
    assert shop.ads is base and shop.ads.incompatible_attributes_by_sku == attrs
    assert (
        shop.ads.brand_terms != effective.ads.brand_terms
        and shop.ads.policy != effective.ads.policy
    )
    assert effective is not shop and effective.ads.incompatible_attributes_by_sku == attrs
    assert meta["linked_rule_ids"] == ["returns"]
    assert meta["filtered_linked_rule_ids"] == ["withdrawn", "internal"]
    scope = AdScope(Period(date(2026, 12, 8), date(2026, 12, 14)), "USD", 7)
    row = ad_report(effective, scope, finance=True)["rows"][0]
    assert row["brand_terms"] == ["white"]
    reviews = {t["label"]: t["review_detail"] for t in row["terms"]}
    assert reviews["jun white tee"]["matched_trademarks"] == ["jun"]
    assert reviews["white t shirt"]["matched_prohibited_phrases"] == ["shirt"]


def test_paid_request_bounds():
    assert Settings.model_construct().research_max_paid_requests == 4
    for limit in range(13):
        assert (
            Settings(_env_file=None, research_max_paid_requests=limit).research_max_paid_requests
            == limit
        )
    for limit in (-1, 13):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, research_max_paid_requests=limit)


def test_runtime_revision_and_live_dependencies():
    store = InMemoryRuntimeConfigStore()
    values = dict(
        default_target_profit_margin="0.37",
        cache_ttl_hours=9,
        log_level="WARNING",
        research_max_paid_requests=2,
    )
    saved = store.save(values, updated_by="admin", expected_version=0)
    with pytest.raises(RuntimeConfigConflictError):
        store.save({}, updated_by="other", expected_version=0)
    assert store.load() == saved and saved.version == 1
    c = build_default_container()
    logger = logging.getLogger("jun_commerce")
    old = logger.level
    try:
        assert apply_runtime_config(c, saved.values) is c.settings
        assert c.settings.research_max_paid_requests == 2
        assert c.product_research_service.target == Decimal("0.37")
        assert c.product_research_service.cache.ttl_seconds == 9 * 3600
        assert logger.level == logging.WARNING
    finally:
        logger.setLevel(old)


def test_documents_and_warehouse():
    svc = build_default_container().service_compliance_service
    rules = _rules(svc, Role.ADMIN)
    admin = _documents(rules)
    assert admin == _documents(tuple(reversed(rules)))
    public = _documents(_rules(svc, Role.CS_AGENT))
    name = "after-sales-manual.md"
    restricted = "after-sales-manual-restricted.md"
    assert public[name] == admin[name] and restricted not in public
    assert b"internal" in admin[restricted][1] and b"internal" not in public[name][1]
    assert set(_TABLES) == {
        "knowledge_rules",
        "rma_records",
        "service_conversation_turns",
        "supply_chain_drafts",
        "purchase_orders",
        "control_plane_ledger",
    }
    assert "redacted_user_text" not in _SQL["service_conversation_turns"].lower()
    rows = _table(
        "service_conversation_turns",
        [(1, "none", "Zhang Weiming buyer@example.com 13812345678")] * 5,
    )
    assert len(rows["sample_rows"]) == 3
    assert "buyer@example.com" not in str(rows) and "13812345678" not in str(rows)
    assert all(row["redacted_user_text"] == "[REDACTED_TEXT]" for row in rows["sample_rows"])


@pytest.mark.parametrize("provider", ["deepseek", "openai"])
def test_model_replacement_and_offline_fallback(provider):
    c = build_default_container(Settings.model_construct(llm_provider=provider), llm=Mock())
    model = provider + "_model"
    online = Mock()
    with patch.object(admin_config, "build_llm_adapter", return_value=online) as build:
        apply_runtime_config(c, {model: "new-model"})
        build.assert_called_once_with(c.settings)
        assert c.llm is c.procurement_v2_service._llm is c.profit_service.llm is online
        assert c.product_research_service.llm is c.service_compliance_service.llm is online
        assert c.service_compliance_service.query_rewriter.llm is online
        assert c.supply_chain_service.llm is online
        assert all(case.service.llm is online for case in c.supply_cases.values())
        apply_runtime_config(c, {"cache_ttl_hours": 12})
        assert c.llm is online and build.call_count == 1
        build.side_effect = RuntimeError("unavailable")
        apply_runtime_config(c, {model: "missing-model"})
    assert isinstance(c.llm, StubLLMAdapter)
    assert c.profit_service.llm is c.supply_chain_service.llm is None
    assert all(case.service.llm is None for case in c.supply_cases.values())
    assert c.product_research_service.llm is None
    assert c.procurement_v2_service._llm is c.llm
    assert c.service_compliance_service.llm is c.llm
    assert c.service_compliance_service.query_rewriter.llm is c.llm


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scraper_delay_seconds", 0.25),
        ("scraper_max_retries", 7),
        ("scraper_timeout_seconds", 23.5),
    ],
)
def test_http_provider_rebuilt_for_each_setting(field, value):
    c = build_default_container(Settings.model_construct(research_data_mode="http"))
    previous = c.product_research_service
    apply_runtime_config(
        c, {field: value, "cache_ttl_hours": 11, "default_target_profit_margin": "0.32"}
    )
    service = c.product_research_service
    provider = service.market_data
    assert provider is not previous.market_data
    assert getattr(provider, field.removeprefix("scraper_")) == value
    assert service.llm is None
    assert service.target == Decimal("0.32")
    assert service.cache is not previous.cache and service.cache.ttl_seconds == 39600


@pytest.mark.parametrize(
    ("table", "row"),
    [
        ("rma_records", ("private prose", "private prose")),
        ("service_conversation_turns", (1, "private prose", "private prose")),
        ("supply_chain_drafts", ("private prose", 12)),
        ("purchase_orders", ("private prose", "private prose")),
        ("control_plane_ledger", ("private prose", "private prose")),
        (
            "knowledge_rules",
            ("private prose", "private prose", "private prose", "private prose", 2),
        ),
    ],
)
def test_warehouse_rejects_free_text_in_structural_fields(table, row):
    sample = _table(table, [row])["sample_rows"][0]
    assert "private prose" not in str(sample).lower()
    if table == "knowledge_rules":
        assert sample["region"] == "OTHER" and sample["category"] == "other"
        assert sample["chunk_index"] == 2
    elif table == "supply_chain_drafts":
        assert sample["recommended_qty"] == 12
