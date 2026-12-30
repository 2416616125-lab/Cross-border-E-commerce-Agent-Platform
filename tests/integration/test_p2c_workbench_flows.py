"""Exercise the in-process HTTP client and the real Streamlit views together."""

import logging
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from jun_commerce.config import AccountSettings, Settings
from jun_commerce.domain.shared.control_plane import (
    ActionLedgerRecord,
    ActionType,
    PolicyOutcome,
    RiskLevel,
)
from jun_commerce.domain.supply_chain.purchase_order import PurchaseOrderStatus
from jun_commerce.infrastructure.repositories.accounts_postgres import initialize_accounts
from jun_commerce.infrastructure.repositories.postgres_store import open_postgres_connection
from jun_commerce.infrastructure.repositories.runtime_config import ALLOWED_RUNTIME_CONFIG_FIELDS
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient

STORE = "US-DEMO"
BILL = dict(store_id=STORE, month="2026-12")
AD = dict(store_id=STORE, start="2026-12-08", end="2026-12-14", window=7, currency="USD")


@pytest.fixture
def client():
    logger = logging.getLogger("jun_commerce")
    old = logger.level
    try:
        with WorkbenchApiClient() as api:
            yield api
    finally:
        logger.setLevel(old)


def receipt(client):
    bill = client.operations("statements", **BILL)
    issue = next(i for i in bill["issues"] if i["difference"] == 8000)
    action = dict(**BILL, key=issue["key"], source=issue["source"], note="checked")
    result = client.operations(
        "resolve",
        **action,
        version=0,
        action="receipt",
        owner="finance_demo",
        due="2027-01-03",
        reference="BANK-99",
        recovered="80.00",
    )
    assert result["status"] == "review" and result["recorded_by"] == "finance_demo"
    return action | {"version": result["version"]}


def test_import_list_and_independent_review(client):
    client.login("finance_demo", "finance_demo-demo")
    issue = next(
        i for i in client.operations("statements", **BILL)["issues"] if i["difference"] == 8000
    )
    payload = dict(
        **BILL,
        format="json",
        evidence_type="bank_receipt",
        idempotency_key="bank-99",
        items=[
            dict(
                reference="BANK-99",
                amount="80.00",
                evidence_date="2026-12-14",
                issue_key=issue["key"],
                batch_id=issue["batch"],
            )
        ],
    )
    bank = client.operations_evidence_import(**payload)
    assert bank["recorded_by"] == "finance_demo"
    assert client.operations_evidence_import(**payload) == bank | {"replayed": True}
    client.operations_evidence_import(
        **BILL,
        format="csv",
        evidence_type="platform_dispute",
        csv_content="reference,evidence_date,amount\nCASE-1,2026-12-13,10.01\n",
    )
    ledger = client.operations_evidence_list(STORE, BILL["month"])
    assert len(ledger["batches"]) == 2
    assert {i["reference"]: i["amount_cents"] for i in ledger["items"]} == {
        "BANK-99": 8000,
        "CASE-1": 1001,
    }
    verify = receipt(client)
    assert client.operations("statements", **BILL)["recovered"] == 0
    client.login("ops_demo", "ops_demo-demo")
    client.operations("resolve", **verify, action="verify")
    final = client.operations("statements", **BILL)
    checked = next(i for i in final["issues"] if i["key"] == verify["key"])
    assert final["recovered"] == 8000 and checked["status"] == "verified"
    assert checked["verified_by"] == "ops_demo" and checked["recorded_by"] == "finance_demo"


def test_policy_changes_live_ad_diagnostics(client):
    client.login("ops_demo", "ops_demo-demo")
    initial = client.operations_search_policy_get(STORE)
    assert "returns" in {r["rule_id"] for r in initial["available_knowledge_rules"]}
    before = client.operations("ads", **AD)["rows"][0]
    fields = dict(
        store_id=STORE,
        version=initial["version"],
        brand_terms=["white"],
        trademarks=["jun"],
        prohibited_phrases=["shirt"],
        source="manual",
        policy_version="policy-2",
        linked_rule_ids=["returns"],
        note="confirmed",
    )
    saved = client.operations_search_policy_upsert(**fields)
    assert saved == client.operations_search_policy_get(STORE)
    assert saved["version"] == initial["version"] + 1
    with pytest.raises(httpx.HTTPStatusError) as stale:
        client.operations_search_policy_upsert(**fields)
    assert stale.value.response.status_code == 409
    report = client.operations("ads", **AD)
    assert report["search_policy"]["linked_rule_ids"] == ["returns"]
    row = report["rows"][0]
    assert row["brand_terms"] == ["white"] != before["brand_terms"]
    details = {term["label"]: term["review_detail"] for term in row["terms"]}
    assert details["jun white tee"]["matched_trademarks"] == ["jun"]
    assert details["white t shirt"]["matched_prohibited_phrases"] == ["shirt"]


def test_admin_persistence_and_health(client):
    client.login("admin", "admin-demo")
    initial = client.admin_get_runtime_config()
    payload = {k: initial[k] for k in ALLOWED_RUNTIME_CONFIG_FIELDS}
    payload.update(
        research_max_paid_requests=2, cache_ttl_hours=8, expected_version=initial["version"]
    )
    saved = client.admin_update_runtime_config(**payload)
    assert saved["persisted"] and saved["updated_by"] == "admin" and saved["updated_at"]
    assert saved["version"] == initial["version"] + 1
    with pytest.raises(httpx.HTTPStatusError) as stale:
        client.admin_update_runtime_config(**payload)
    assert stale.value.response.status_code == 409
    client.logout()
    client.login("admin", "admin-demo")
    assert client.admin_get_runtime_config() == saved
    health = client.health()["settings"]
    assert health["research_max_paid_requests"] == 2 and health["cache_ttl_hours"] == 8


def test_admin_research_limit_and_fx_on_http_rebuild(client):
    client.login("admin", "admin-demo")
    container = client._client.app.state.container
    container.settings = container.settings.model_copy(update={"research_data_mode": "http"})
    previous = container.product_research_service
    assert previous.fx_resolver is not None
    initial = client.admin_get_runtime_config()
    payload = {k: initial[k] for k in ALLOWED_RUNTIME_CONFIG_FIELDS}
    payload.update(
        research_max_paid_requests=8,
        scraper_max_retries=1 if initial["scraper_max_retries"] != 1 else 2,
        expected_version=initial["version"],
    )
    client.admin_update_runtime_config(**payload)
    health = client.health()["settings"]
    assert health["research_max_paid_requests"] == 8
    assert health["research_paid_request_ceiling"] == 12
    assert container.product_research_service is not previous
    assert container.product_research_service.fx_resolver is previous.fx_resolver


@pytest.mark.parametrize(("key", "role"), [("key-cs-agent", "cs_agent"), ("key-admin", "admin")])
def test_data_lab_client(client, key, role):
    status = client.data_lab_knowledge_status(api_key=key)
    registry = client.data_lab_documents(api_key=key)
    warehouse = client.data_lab_warehouse_tables(api_key=key)
    assert status["role"] == registry["role"] == warehouse["role"] == role
    docs = {d["name"]: d for d in registry["documents"]}
    assert "after-sales-manual.md" in docs
    assert ("after-sales-manual-restricted.md" in docs) == (role == "admin")
    for name, meta in docs.items():
        content = client.data_lab_document(name, api_key=key)
        assert len(content) == meta["size_bytes"] and sha256(content).hexdigest() == meta["sha256"]
    tables = {t["table_name"]: t for t in warehouse["tables"]}
    assert tables["knowledge_rules"]["row_count"] == status["chunks_count"]
    assert ("purchase_orders" in tables) == (role == "admin")


def render(client, section):
    page = AppTest.from_string(
        """
import streamlit as st
from jun_commerce.interfaces.web.view_admin import admin
from jun_commerce.interfaces.web.view_ads import ads
from jun_commerce.interfaces.web.view_statements import statements
views = {"账号管理": admin, "投放分析": ads, "结算对账": statements}
views[st.session_state.jc_section](st.session_state.api)
""",
        default_timeout=15,
    )
    page.session_state["api"] = client
    page.session_state["jc_section"] = section
    page.run()
    assert not page.exception and not page.error
    return page


def switch(page, key, value):
    page.segmented_control(key=key).set_value(value).run()
    assert not page.exception and not page.error


def test_admin_panel_submits_on_demand(client):
    client.login("admin", "admin-demo")
    with patch.object(
        client, "admin_get_runtime_config", wraps=client.admin_get_runtime_config
    ) as read:
        page = render(client, "账号管理")
        read.assert_not_called()
        assert not page.form_submit_button
        assert any(b.label == "新建业务账号" for b in page.button)
        with patch.object(client, "admin_list_accounts") as accounts:
            switch(page, "admin_view", "系统运行配置")
            accounts.assert_not_called()
        read.assert_called_once_with()
    assert any("不接收、不入库、不回显" in c.value for c in page.caption)
    timeout_input = next(n for n in page.number_input if n.label == "抓取超时（秒）")
    assert timeout_input.min == 0.1
    next(n for n in page.number_input if n.label == "调研付费请求上限").set_value(2)
    next(t for t in page.text_input if t.label == "默认站点").set_value(" uk ")
    next(t for t in page.text_input if t.label == "默认币种").set_value(" gbp ")
    next(t for t in page.text_input if t.label == "目标利润率（0 到 1）").set_value(" 0.30 ")
    next(b for b in page.form_submit_button if b.label == "保存运行配置").click().run()
    assert not page.exception and not page.error and page.success
    saved = client.admin_get_runtime_config()
    assert saved["research_max_paid_requests"] == 2
    assert saved["default_marketplace"] == "UK"
    assert saved["default_currency"] == "GBP"
    assert saved["default_target_profit_margin"] == "0.30"
    # Existing valid sub-0.1s timeouts are preserved when saving unrelated fields.
    payload = {k: saved[k] for k in ALLOWED_RUNTIME_CONFIG_FIELDS}
    client.admin_update_runtime_config(
        **(payload | {"scraper_timeout_seconds": 0.05}), expected_version=saved["version"]
    )
    page2 = render(client, "账号管理")
    switch(page2, "admin_view", "系统运行配置")
    next(t for t in page2.text_input if t.label == "默认站点").set_value("DE")
    next(b for b in page2.form_submit_button if b.label == "保存运行配置").click().run()
    assert not page2.exception and not page2.error and page2.success
    preserved = client.admin_get_runtime_config()
    assert preserved["default_marketplace"] == "DE"
    assert preserved["scraper_timeout_seconds"] == 0.05
    switch(page, "admin_view", "账号与权限")
    assert not page.form_submit_button


def test_statements_evidence_and_self_review(client):
    client.login("finance_demo", "finance_demo-demo")
    receipt(client)
    with patch.object(
        client, "operations_evidence_list", wraps=client.operations_evidence_list
    ) as read:
        page = render(client, "结算对账")
        read.assert_not_called()
        switch(page, "bill_view", "回单与争议凭证")
        read.assert_called_once_with(STORE, BILL["month"])
        assert any(b.label == "导入凭证" for b in page.form_submit_button)
        switch(page, "bill_view", "差异跟进与预审")
        read.assert_called_once()
    if not any("不能自填自核" in w.value for w in page.warning):
        next(s for s in page.selectbox if s.label == "处理状态").set_value("review").run()
    assert not page.exception and any("不能自填自核" in w.value for w in page.warning)
    assert all(s.label != "处理方式" for s in page.selectbox)


def test_ads_policy_on_demand(client):
    client.login("ops_demo", "ops_demo-demo")
    with patch.object(
        client, "operations_search_policy_get", wraps=client.operations_search_policy_get
    ) as read:
        page = render(client, "投放分析")
        read.assert_not_called()
        switch(page, "ads_view", "品牌词与合规规则")
        read.assert_called_once_with(STORE)
    assert any("绝不自动否定搜索词" in c.value for c in page.caption)
    options = next(m for m in page.multiselect if m.label == "关联知识规则").options
    eligible = client.operations_search_policy_get(STORE)["available_knowledge_rules"]
    assert options == [f"{r['rule_id']} · {r['title']}" for r in eligible]
    assert any(b.label == "保存店铺规则" for b in page.form_submit_button)
    next(t for t in page.text_input if t.label == "规则变更说明").input("reviewed")
    next(b for b in page.form_submit_button if b.label == "保存店铺规则").click().run()
    assert not page.exception and not page.error and page.success
    assert client.operations_search_policy_get(STORE)["version"] == 1


@pytest.mark.usefixtures("account_database")
def test_workbench_warehouse_identity_and_turn_projection(monkeypatch):
    monkeypatch.delenv("JUN_COMMERCE_OPERATIONS_DB")
    monkeypatch.delenv("JUN_COMMERCE_SERVICE_DIR")
    database = initialize_accounts(AccountSettings())
    settings = Settings.model_construct(database_url=database, erp_mode="stub", llm_provider="stub")
    path = "/data-lab/warehouse/tables"
    marker = "Zhang Weiming"
    po = "PO-PERSISTENT-WAREHOUSE"
    digest = sha256(po.encode()).hexdigest()[:12]
    with open_postgres_connection(database.get_secret_value()) as db:
        db.execute(
            """INSERT INTO purchase_orders(po_id,idempotency_key,supplier_id,status,payload_json)
            VALUES (%s,%s,'supplier','draft','{}')""",
            (po, uuid4().hex),
        )

    def read(api, key, backend):
        result = api.get(path, headers={"X-API-Key": key})
        assert result.status_code == 200 and result.json()["backend"] == backend
        assert marker not in result.text
        tables = {t["table_name"]: t for t in result.json()["tables"]}
        turns = tables["service_conversation_turns"]
        assert turns["sample_rows"] and all(
            row["redacted_user_text"] == "[REDACTED_TEXT]" for row in turns["sample_rows"]
        )
        if backend == "memory":
            assert po not in result.text
        else:
            assert turns["row_count"] == 1
            assert po not in result.text
            assert (digest in result.text) == (result.json()["role"] == "admin")
        return tables

    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        TestClient(create_app(research_from_env=True)) as api,
    ):
        login = api.post(
            "/api/v1/auth/login", json={"username": "cs_demo", "password": "cs_demo-demo"}
        )
        assert login.status_code == 200
        turn_id = uuid4().hex
        turn = api.post(
            "/api/v1/service/conversations/turn",
            headers={"Authorization": "Bearer " + login.json()["access_token"]},
            json={
                "request_id": turn_id,
                "message": f"Hello, I am {marker} and my order arrived late",
            },
        )
        assert turn.status_code == 200
        with open_postgres_connection(database.get_secret_value()) as db:
            stored = db.execute(
                "SELECT redacted_user_text FROM service_conversation_turns WHERE session_id=%s",
                (turn_id,),
            ).fetchone()
            assert stored and marker in stored[0]
        with patch("jun_commerce.interfaces.api.data_lab.open_postgres_connection") as connect:
            assert "purchase_orders" in read(api, "key-admin", "memory")
            assert "purchase_orders" not in read(api, "key-cs-agent", "memory")
            connect.assert_not_called()

    admin, agent = "provisioned-admin", "provisioned-agent"
    for keys in (
        {"service_admin_api_key": SecretStr(admin)},
        {"service_admin_api_key": SecretStr(admin), "service_api_key": SecretStr(agent)},
    ):
        with (
            patch(
                "jun_commerce.interfaces.api.app.get_settings",
                return_value=settings.model_copy(update=keys),
            ),
            TestClient(create_app(research_from_env=True)) as api,
        ):
            for demo in ("key-admin", "key-cs-agent"):
                assert api.get(path, headers={"X-API-Key": demo}).status_code == 403
            orders = read(api, admin, "postgres")["purchase_orders"]
            assert orders["sample_rows"][0]["po_id"] == digest
            if "service_api_key" in keys:
                assert "purchase_orders" not in read(api, agent, "postgres")


def test_demo_warehouse_ignores_restored_purchase_state():
    with TestClient(create_app()) as api:
        c = api.app.state.container

        def read(key):
            result = api.get("/data-lab/warehouse/tables", headers={"X-API-Key": key})
            assert result.is_success and result.json()["backend"] == "memory"
            return {t["table_name"]: t for t in result.json()["tables"]}

        clean = read("key-admin")
        po = "PO-PERSISTED-999"
        supply = c.supply_chain_service
        supply.po_repo._orders[po] = SimpleNamespace(po_id=po, status=PurchaseOrderStatus.CONFIRMED)
        supply.draft_repo._data[po] = SimpleNamespace(sku_key=po, suggested_qty=999)
        c.control_plane.ledger.append(
            ActionLedgerRecord(
                "record-999",
                ActionType.PURCHASE_ORDER,
                po,
                RiskLevel.HIGH,
                PolicyOutcome.APPROVAL,
                None,
                po,
                "v1",
            )
        )
        demo = read("key-admin")
        assert po not in str(demo)
        for name in ("purchase_orders", "supply_chain_drafts", "control_plane_ledger"):
            assert demo[name] == clean[name]
            assert demo[name]["row_count"] == 0 and demo[name]["sample_rows"] == []
        c.settings = c.settings.model_copy(
            update={"service_admin_api_key": SecretStr("live-admin")}
        )
        live = read("live-admin")
        assert (
            live["purchase_orders"]["sample_rows"][0]["po_id"]
            == sha256(po.encode()).hexdigest()[:12]
        )
        assert live["control_plane_ledger"]["row_count"] >= 1
        assert live["supply_chain_drafts"]["row_count"] >= 1
