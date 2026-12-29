import json
from datetime import date, timedelta
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.config import Settings
from jun_commerce.domain.shared.accounts import FeatureCode
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.erp.refund_evidence import ERPRefundEvidenceAdapter
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container, runtime_accounts
from jun_commerce.interfaces.api.purchase_plans import plan_service

PLANS = "/api/v1/procurement/plans"
READS = [("POST", "/api/auth-server/oauth/access-token"), ("GET", "/api/v1/suppliers")]


def login(client):
    response = client.post(
        "/api/v1/auth/login", json={"username": "operator1", "password": "operator-test-pass"}
    )
    client.headers.update({"Authorization": "Bearer " + response.json()["access_token"]})


def purchase(client, sku, expected):
    catalog = client.get("/api/v1/procurement/catalog").json()
    assert {row["stock_source"] for row in catalog} == {"ERP 接口"}
    assert {row["sku_key"] for row in catalog} == {"MSE-WL-BK", "MSE-WL-WH"}
    quote = next(
        row for row in catalog if row["sku_key"] == sku and row["supplier_id"] == "ERP-01A"
    )
    body = {
        "name": "补货",
        "idempotency_key": sku,
        "lines": [
            {
                "sku_key": sku,
                "supplier_id": "ERP-01A",
                "order_qty": 60,
                "unit_price": quote["unit_price"],
                "order_date": "2026-12-26",
                "expected_arrival_date": "2027-01-03",
            }
        ],
    }
    draft = client.post(PLANS, json=body).json()
    path = PLANS + "/" + draft["plan_id"]
    submitted = client.post(path + "/submit", json={"version": draft["version"]}).json()
    line = client.post(path + "/execute", json={"version": submitted["version"]}).json()["lines"][0]
    assert line["status"] == "pending_approval"
    decision = client.post(
        f"/api/v1/approvals/{line['approval_id']}/decide", json={"decision": "approve"}
    )
    assert decision.json()["state"] == "approved"
    resume = f"/api/v1/supply-chain/runs/{line['run_id']}/resume"
    assert client.post(resume, json={}).json()["erp_po_no"] == expected
    return body, resume


@pytest.fixture
def erp_runtime(account_database, monkeypatch):
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "false")
    monkeypatch.setenv("ADMIN_INITIAL_PASSWORD", "admin-rotated-pass")
    monkeypatch.setenv("MAINTAINER_INITIAL_PASSWORD", "maintainer-rotated-pass")
    monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB", raising=False)
    accounts = runtime_accounts("workbench")
    _, admin = accounts.login("admin", "admin-rotated-pass")
    accounts.create_business_account(
        admin,
        "operator1",
        "采购员",
        "operator-test-pass",
        frozenset(
            {
                FeatureCode.SUPPLY_CHAIN_PLAN,
                FeatureCode.SUPPLY_CHAIN_BUY,
                FeatureCode.SUPPLY_CHAIN_VIEW,
                FeatureCode.APPROVAL_DECIDE,
            }
        ),
        frozenset({Role.APPROVER_MANAGER}),
    )
    plans = plan_service(build_default_container())
    try:
        sample = plans.store.stock()
        plans.store.import_stock(
            sample.model_copy(update={"source": "ERP 接口", "products": sample.products[:2]})
        )
    finally:
        plans.store.close()
    settings = Settings(
        _env_file=None,
        llm_provider="stub",
        erp_mode="http",
        erp_base_url="https://isolated.invalid",
        erp_app_id="test-client-id",
        erp_app_secret=SecretStr("test-client-secret"),
        service_api_key=SecretStr("service-only-test"),
        service_store_name="  Store  ",
        research_data_mode="http",
        supplier_catalog_path=None,
    )
    calls = []

    def transport(method, url, headers, body, timeout):
        calls.append((method, urlsplit(url).path))
        assert urlsplit(url).netloc == "isolated.invalid"
        if method == "POST":
            assert body == {"appId": "test-client-id", "appSecret": "test-client-secret"}
            return 200, json.dumps({"data": {"access_token": "test-token", "expires_in": 3600}})
        assert body is None and headers["Authorization"] == "Bearer test-token"
        return 200, json.dumps({"items": [{"supplier_id": "ERP-01A"}, {"supplier_id": "ERP-01B"}]})

    return sample, settings, calls, transport


def approve_standalone(client, sku):
    runs = "/api/v1/supply-chain/runs"
    draft = client.post(runs, json={"sku": sku, "idempotency_key": sku}).json()
    standalone = f"{runs}/{draft['run_id']}/resume"
    for stage in ("draft", "order"):
        line = draft if stage == "draft" else client.post(standalone, json={}).json()
        decision = client.post(
            f"/api/v1/approvals/{line['approval_id']}/decide", json={"decision": "approve"}
        )
        assert decision.json()["state"] == "approved"
    assert line["po_id"] and not line["erp_po_no"]
    return standalone, line


def test_standalone_unchanged_quantity_and_replay(erp_runtime):
    _, settings, calls, transport = erp_runtime
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        patch("jun_commerce.infrastructure.erp.jun_commerce_erp._transport", transport),
        TestClient(create_app(research_from_env=True)) as client,
    ):
        login(client)
        path, line = approve_standalone(client, "MSE-WL-BK")
        assert line["suggested_qty"] == 280
        assert not calls
        erp = client.app.state.container.erp_client
        assert client.post(path, json={}).json()["erp_po_no"] == "LOCAL-PO-000001"
        assert calls == READS
        before = erp.snapshot_state()
        replay = client.post(path, json={}).json()
        assert replay["erp_po_no"] == "LOCAL-PO-000001"
        assert replay["suggested_qty"] == 280
        assert erp.snapshot_state() == before
        assert calls == READS


def test_workbench_restart_and_read_only_erp(erp_runtime):
    sample, settings, calls, transport = erp_runtime
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings) as config,
        patch("jun_commerce.infrastructure.erp.jun_commerce_erp._transport", transport),
    ):
        with TestClient(create_app(research_from_env=True)) as client:
            health = client.get("/health")
            assert health.json()["settings"]["erp_mode"] == "http"
            for value in (
                "isolated.invalid",
                "test-client-id",
                "test-client-secret",
                "service-only-test",
            ):
                assert value not in health.text
            c = client.app.state.container
            assert c.settings.research_data_mode == "http"
            assert c.product_research_service.supplier_data._erp_supplier_fetcher is None
            c.product_research_service.supplier_data.fetch_suppliers("鼠标", platforms=())
            for field in ("erp_app_id", "erp_app_secret", "erp_base_url", "service_api_key"):
                assert getattr(c.settings, field) is None
            assert c.erp_client is c.supply_chain_service.erp_port
            assert c.erp_client._control_plane is c.control_plane
            assert all(case.service.erp_port is c.erp_client for case in c.supply_cases.values())
            evidence = c.service_compliance_service.refund_evidence
            assert isinstance(evidence, ERPRefundEvidenceAdapter) and evidence._store == "Store"
            assert evidence._client is not c.erp_client
            assert evidence._client._control_plane is None and not evidence._client._po_repositories
            login(client)
            assert not calls
            body, resume = purchase(client, "MSE-WL-BK", "LOCAL-PO-000001")
            assert calls == READS
        config.return_value = settings.model_copy(update={"service_store_name": None})
        with TestClient(create_app(research_from_env=True)) as client:
            assert client.app.state.container.service_compliance_service.refund_evidence is None
            login(client)
            replay = client.post(PLANS, json=body).json()
            assert replay["lines"][0]["erp_po_no"] == "LOCAL-PO-000001"
            assert client.post(resume, json={}).json()["erp_po_no"] == "LOCAL-PO-000001"
            assert calls == READS
            purchase(client, "MSE-WL-WH", "LOCAL-PO-000002")
            assert calls == READS * 2

        plans = plan_service(build_default_container())
        try:
            hub = sample.products[2]
            assert hub.sku == "HUB-7C"
            offer = hub.offers[0].model_copy(
                update={
                    "valid_from": date.today() - timedelta(days=1),
                    "valid_to": date.today() + timedelta(days=1),
                }
            )
            hub = hub.model_copy(update={"offers": [offer]})
            plans.store.import_stock(
                sample.model_copy(update={"source": "ERP 接口", "products": [hub]})
            )
        finally:
            plans.store.close()
        with TestClient(create_app(research_from_env=True)) as client:
            login(client)
            standalone, _ = approve_standalone(client, hub.sku)
            assert calls == READS * 2
            receipt = client.post(standalone, json={}).json()["erp_po_no"]
            assert receipt == "LOCAL-PO-000003"
            assert calls == READS * 3

        plans = plan_service(build_default_container())
        try:
            plans.store.import_stock(
                sample.model_copy(update={"source": "ERP 接口", "products": sample.products[:1]})
            )
        finally:
            plans.store.close()
        with TestClient(create_app(research_from_env=True)) as client:
            login(client)
            catalog = client.get("/api/v1/procurement/catalog").json()
            assert {row["sku_key"] for row in catalog} == {"MSE-WL-BK"}
            erp = client.app.state.container.erp_client
            before = erp.snapshot_state()
            assert client.post(standalone, json={}).json()["erp_po_no"] == receipt
            assert erp.snapshot_state() == before
            assert calls == READS * 3
