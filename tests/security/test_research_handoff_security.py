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


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_retired_supplier_code_stays_reserved(backend, request, monkeypatch, account_test_url):
    import os

    from jun_commerce.infrastructure.repositories.purchase_plans import PostgresPlanStore

    if backend == "postgres":
        if not account_test_url:
            pytest.skip("Requires an isolated PostgreSQL test database")
        request.getfixturevalue("account_database")
        monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB")
        client = request.getfixturevalue("postgres_client")
        store = PostgresPlanStore(os.environ["DATABASE_URL"])
    else:
        client, store = request.getfixturevalue("endpoint")
    headers = login(client, "ops_demo")
    original = store.stock()
    assert client.post(PATH, json=BODY, headers=headers).is_success
    store.import_stock(original)
    base = "/api/v1/procurement"
    assert client.post(base + "/erp/reload", headers=login(client, "maintainer")).is_success
    suppliers = client.get(base + "/suppliers", headers=headers)
    assert suppliers.is_success and "SAFE-FACTORY" not in suppliers.text
    other = dict(
        BODY,
        idempotency_key="other",
        sku="OTHER-LAMP",
        suppliers=[dict(OFFER, supplier_name="另一工厂")],
    )
    rejected = client.post(PATH, json=other, headers=headers)
    assert rejected.status_code == 409 and rejected.json()["detail"] == "supplier_code_conflict"
    assert store.stock() == original and len(store.handoff_event_keys()) == 1
    overview = client.get("/api/v1/supply-chain/overview", headers=headers)
    assert overview.is_success and "SAFE-LAMP" not in overview.text


@pytest.fixture
def postgres_client():
    with TestClient(create_app()) as client:
        yield client


def test_publication_rejects_split_supplier_identity(endpoint):
    from jun_commerce.interfaces.api.purchase_plans import _CatalogValidationError, _effective_stock

    _, store = endpoint
    snapshot = store.stock()
    first, second = snapshot.products[:2]
    second.offers[0].supplier_code = first.offers[0].supplier_code
    second.offers[0].supplier_name = "另一工厂"
    with pytest.raises(_CatalogValidationError):
        _effective_stock(snapshot, {})


@pytest.mark.parametrize("field", ["offers", "raw_offers", "excluded_suppliers", "receipt"])
def test_each_historical_code_source_reserves_identity(endpoint, field):
    import json

    from jun_commerce.application.research_handoff import (
        ResearchHandoffConflictError,
        ResearchHandoffRequest,
    )

    _, store = endpoint
    code = OFFER["supplier_code"]
    product = {}
    receipt = {"imported_supplier_codes": []}
    if field == "receipt":
        receipt["imported_supplier_codes"] = [code]
    elif field == "excluded_suppliers":
        product[field] = [{"supplier_id": code}]
    else:
        product[field] = [{"supplier_code": code}]
    # Historical data predates the current snapshot and can lack a product payload.
    with store.transaction():
        store._db.execute(
            "INSERT INTO research_handoff_events "
            "(owner,idempotency_key,request_hash,product_payload,response_payload,created_at) "
            "VALUES (?,?,?,?,?,?)",
            (
                "earlier",
                "previous",
                "hash",
                json.dumps(product) if product else "",
                json.dumps(receipt),
                "2026-01-01T00:00:00Z",
            ),
        )
    with pytest.raises(ResearchHandoffConflictError, match="supplier_code_conflict"):
        store.apply_research_handoff(
            "owner",
            ResearchHandoffRequest.model_validate(BODY),
            protected_skus=set(),
            protected_supplier_codes=set(),
        )
    assert store.handoff_event_keys() == frozenset({("earlier", "previous")})
