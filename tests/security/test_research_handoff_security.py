"""Credential, privacy and compliance boundaries of the research transfer."""

import pytest
from fastapi.testclient import TestClient

from jun_commerce.application.account_service import AccountService
from jun_commerce.application.purchase_plans import SupplierRecord
from jun_commerce.infrastructure.repositories.accounts_golden import load_golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import (
    InMemoryAccountWork,
    InMemorySessionRepository,
    ScryptPasswordHasher,
)
from jun_commerce.infrastructure.repositories.purchase_plans import SQLitePlanStore
from jun_commerce.interfaces.api.app import create_app

from .test_research_history_security import login

PATH = "/api/v1/product-research/handoff"
OFFER = dict(
    supplier_code="SAFE-FACTORY",
    supplier_name="工厂",
    currency="CNY",
    unit_price_cents=1200,
    moq=100,
)
BODY = dict(
    idempotency_key="safe",
    sku="SAFE-LAMP",
    product_name="台灯",
    cost_cents=1200,
    budget_cents=150000,
    suppliers=[OFFER],
)


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    path = str(tmp_path / "secure.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", path)
    accounts = AccountService(
        InMemoryAccountWork(load_golden_accounts(), InMemorySessionRepository()),
        ScryptPasswordHasher(),
    )
    monkeypatch.setattr(
        "jun_commerce.interfaces.api.app.runtime_accounts", lambda audience: accounts
    )
    with TestClient(create_app()) as client:
        store = SQLitePlanStore(path)
        try:
            yield client, store
        finally:
            store.close()


def test_access_control(endpoint):
    client, store = endpoint
    before = store.stock()
    owner = login(client, "ops_demo")
    admin = login(client, "admin")
    legacy = {"X-API-Key": "planner-key"}
    for headers, status in [
        ({}, 401),
        (legacy, 401),
        (owner | legacy, 401),
        (admin, 403),
        (login(client, "maintainer"), 403),
    ]:
        assert client.post(PATH, headers=headers, json=BODY).status_code == status
    assert client.post(PATH + "?x=1", headers=owner, json=BODY).status_code == 422
    assert client.post("/api/v1/auth/logout", headers=owner).is_success
    assert client.post(PATH, headers=owner, json=BODY).status_code == 401
    base = "/api/v1/admin/accounts/buyer_demo"

    def assign(features):
        response = client.post(
            base + "/features", headers=admin, json={"granted_features": features}
        )
        assert response.is_success
        return login(client, "buyer_demo")

    for feature in ["research:use", "supply_chain:plan", "supply_chain:buy"]:
        assert client.post(PATH, headers=assign([feature]), json=BODY).status_code == 403
    disabled = login(client, "ops_demo")
    assert client.post(
        "/api/v1/admin/accounts/ops_demo/status", headers=admin, json={"is_active": False}
    ).is_success
    assert client.post(PATH, headers=disabled, json=BODY).status_code == 401
    assert store.stock() == before and store.handoff_signature() == "0"
    for feature in ["plan", "buy"]:
        headers = assign(["research:use", "supply_chain:" + feature])
        data = BODY | {"idempotency_key": feature, "sku": "NEW-" + feature, "suppliers": []}
        assert client.post(PATH, headers=headers, json=data).status_code == 200


def test_invalid_inputs_never_persist_or_echo(endpoint, caplog):
    client, store = endpoint
    before = store.stock()
    client.headers.update(login(client, "ops_demo"))
    for marker in ["synthetic@example.test", "13800138000", "sk-synthetic-private"]:
        for field in [
            "store_name",
            "sku",
            "product_name",
            "marketplace",
            "source_kind",
            "source_record_id",
            "cost_currency",
            "budget_currency",
            "notes",
            "idempotency_key",
        ]:
            response = client.post(PATH, json=BODY | {field: marker})
            assert response.status_code == 422 and marker not in response.text
        for field in ["supplier_code", "supplier_name", "platform", "currency", "quality_note"]:
            response = client.post(PATH, json=BODY | {"suppliers": [OFFER | {field: marker}]})
            assert response.status_code == 422 and marker not in response.text
        assert marker not in caplog.text
    for extra in [{"compliance": "ok"}, {"extra": True}]:
        for data in [BODY | extra, BODY | {"suppliers": [OFFER | extra]}]:
            assert client.post(PATH, json=data).status_code == 422
    assert store.stock() == before and store.handoff_signature() == "0"


def test_existing_override_cannot_approve_new_supplier(endpoint):
    client, store = endpoint
    before = store.stock()
    record = SupplierRecord(
        supplier_id=OFFER["supplier_code"],
        supplier_name="既有工厂",
        compliance_status="ok",
        version=1,
    )
    store.update_supplier(record, 0)
    response = client.post(PATH, headers=login(client, "ops_demo"), json=BODY)
    assert response.status_code == 409 and response.json()["detail"] == "supplier_code_conflict"
    assert store.stock() == before and store.handoff_signature() == "0"
    assert store.supplier_overrides()[record.supplier_id] == record
