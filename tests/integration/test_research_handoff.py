"""Research handoff through independent API workers and shared inventory."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from jun_commerce.application.account_service import AccountService
from jun_commerce.infrastructure.repositories.accounts_golden import load_golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import (
    InMemoryAccountWork,
    InMemorySessionRepository,
    ScryptPasswordHasher,
)
from jun_commerce.infrastructure.repositories.purchase_plans import SQLitePlanStore
from jun_commerce.interfaces.api.app import create_app

from .test_erp_hot_reload import CATALOG, RELOAD, inventory
from .test_purchase_plans import PLANS, login
from .test_supplier_compliance_maintenance import SUPPLIERS, change

PATH = "/api/v1/product-research/handoff"
OVERVIEW = "/api/v1/supply-chain/overview"
OFFER = dict(
    supplier_code="LAMP-WORKS",
    supplier_name="灯具工厂",
    currency="CNY",
    unit_price_cents=1250,
    moq=100,
)
BODY = dict(
    idempotency_key="lamp",
    sku="NEW-LAMP",
    product_name="台灯",
    cost_cents=1250,
    budget_cents=200000,
    suppliers=[OFFER],
)


@pytest.fixture
def sqlite_inventory(tmp_path, monkeypatch):
    path = str(tmp_path / "inventory.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", path)
    accounts = AccountService(
        InMemoryAccountWork(load_golden_accounts(), InMemorySessionRepository()),
        ScryptPasswordHasher(),
    )
    monkeypatch.setattr(
        "jun_commerce.interfaces.api.app.runtime_accounts", lambda audience: accounts
    )
    return path


def assert_pending(client):
    suppliers = client.get(SUPPLIERS).json()
    row = next(s for s in suppliers if s["supplier_id"] == "LAMP-WORKS")
    assert row["effective_status"] == "pending"
    catalog = client.get(CATALOG, params={"include_screening": True}).json()
    assert "LAMP-WORKS" in catalog["reviews"]["NEW-LAMP"]["excluded_supplier_ids"]
    assert all(q["sku_key"] != "NEW-LAMP" for q in catalog["quotes"])


@pytest.fixture(params=["sqlite", "postgres"])
def inventory_backend(request, monkeypatch, account_test_url):
    if request.param == "postgres":
        if not account_test_url:
            pytest.skip("Requires an isolated PostgreSQL test database")
        request.getfixturevalue("account_database")
        monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB")
    else:
        request.getfixturevalue("sqlite_inventory")


@pytest.mark.usefixtures("inventory_backend")
def test_review_and_plan():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        first = client.post(PATH, json=BODY)
        assert first.status_code == 200 and first.json()["pending_compliance_count"] == 1
        replay = client.post(PATH, json=BODY)
        assert replay.json() == first.json() | {"idempotent_replay": True}
        for fields, code in [
            ({"cost_cents": 1350}, "idempotency_conflict"),
            ({"idempotency_key": "next"}, "sku_already_exists"),
            ({"idempotency_key": "next", "sku": "NEW-DESK"}, "supplier_code_conflict"),
        ]:
            rejected = client.post(PATH, json=BODY | fields)
            assert rejected.status_code == 409 and rejected.json()["detail"] == code
        assert_pending(client)
        assert client.post(RELOAD, headers=login(client, "maintainer")).is_success
        assert_pending(client)
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        assert_pending(client)
        assert client.patch(SUPPLIERS + "/LAMP-WORKS/compliance", json=change("ok", 0)).is_success
        quote = next(q for q in client.get(CATALOG).json() if q["sku_key"] == "NEW-LAMP")
        assert quote["supplier_id"] == "LAMP-WORKS"
        today = date.today()
        line = dict(
            sku_key="NEW-LAMP",
            supplier_id="LAMP-WORKS",
            order_qty=100,
            unit_price=quote["unit_price"],
            order_date=today.isoformat(),
            expected_arrival_date=(today + timedelta(days=14)).isoformat(),
        )
        plan = client.post(
            PLANS, json=dict(name="台灯采购", idempotency_key="buy-lamp", lines=[line])
        )
        assert plan.status_code == 200 and plan.json()["plan_id"]


def test_event_refresh_does_not_publish_unreloaded_inventory(sqlite_inventory):
    with TestClient(create_app()) as a, TestClient(create_app()) as b:
        a.headers.update(login(a))
        b.headers.update(login(b))
        store = SQLitePlanStore(sqlite_inventory)
        try:
            store.import_stock(inventory())
            assert "CAB-1" not in b.get(CATALOG).text
            assert a.post(PATH, json=BODY).status_code == 200
            overview = b.get(OVERVIEW)
            assert (
                overview.is_success and "NEW-LAMP" in overview.text and "CAB-1" not in overview.text
            )
            assert_pending(b)
            assert "CAB-1" not in b.get(CATALOG).text
            (product,) = store.handoff_products()
            assert not product.offers and product.raw_offers[0].compliance == "pending"
            assert product.excluded_suppliers[0].supplier_id == "LAMP-WORKS"
            assert product in store.stock().products
        finally:
            store.close()


@pytest.mark.parametrize("same_key", [True, False])
@pytest.mark.usefixtures("inventory_backend")
def test_concurrent_workers(same_key):
    with TestClient(create_app()) as a, TestClient(create_app()) as b:
        a.headers.update(login(a))
        b.headers.update(login(b))
        other = BODY if same_key else BODY | {"idempotency_key": "second"}
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(c.post, PATH, json=data) for c, data in [(a, BODY), (b, other)]]
            responses = [j.result() for j in jobs]
        assert sorted(r.status_code for r in responses) == [200, 200 if same_key else 409]
        assert sum(r.json().get("idempotent_replay") is False for r in responses) == 1
        if same_key:
            assert responses[0].json()["handoff_id"] == responses[1].json()["handoff_id"]
        else:
            assert any(r.json().get("detail") == "sku_already_exists" for r in responses)
        assert_pending(a)
        assert_pending(b)


def test_postgres_handoff_ddl_waits_for_outer_commit(monkeypatch):
    from unittest.mock import MagicMock

    from jun_commerce.infrastructure.repositories import purchase_plans as stores

    db = MagicMock()
    db.execute.return_value.fetchone.return_value = (0,)
    monkeypatch.setattr(stores, "open_postgres_connection", lambda url: db)
    store = stores.PostgresPlanStore("test")
    with pytest.raises(RuntimeError, match="cancel"), store.transaction():
        assert store.handoff_signature() == "0"
        assert not store._handoff_table_ready
        raise RuntimeError("cancel")
    db.rollback.assert_called_once()
    assert not store._handoff_table_ready
    with store.transaction():
        assert store.handoff_signature() == "0"
        assert not store._handoff_table_ready
    db.commit.assert_called_once()
    assert store._handoff_table_ready
    assert sum(c.args[0] == stores._HANDOFF_TABLE for c in db.execute.call_args_list) == 2


def test_event_insert_failure_rolls_back_inventory():
    import sqlite3

    from jun_commerce.application.research_handoff import ResearchHandoffRequest

    store = SQLitePlanStore(":memory:")
    try:
        before = store.stock()
        store._db.execute(
            """CREATE TRIGGER fail_event BEFORE INSERT ON research_handoff_events
               BEGIN SELECT RAISE(ABORT, 'event unavailable'); END"""
        )
        with pytest.raises(sqlite3.IntegrityError, match="event unavailable"):
            store.apply_research_handoff(
                "owner",
                ResearchHandoffRequest.model_validate(BODY),
                protected_skus=set(),
                protected_supplier_codes=set(),
            )
        assert store.stock() == before and store.handoff_signature() == "0"
    finally:
        store.close()


@pytest.fixture
def replacement_store(inventory_backend):
    import os

    from jun_commerce.infrastructure.repositories.purchase_plans import PostgresPlanStore

    path = os.getenv("JUN_COMMERCE_PROCUREMENT_DB")
    store = SQLitePlanStore(path) if path else PostgresPlanStore(os.environ["DATABASE_URL"])
    try:
        yield store
    finally:
        store.close()


def test_reloaded_snapshot_only_receives_new_events(replacement_store):
    def views(client):
        responses = [
            client.get(OVERVIEW),
            client.get(SUPPLIERS),
            client.get(CATALOG, params={"include_screening": True}),
        ]
        assert all(r.is_success for r in responses)
        assert all("NEW-LAMP" not in r.text and "LAMP-WORKS" not in r.text for r in responses)
        return [r.json() for r in responses]

    with TestClient(create_app()) as reader:
        reader.headers.update(login(reader))
        assert reader.post(PATH, json=BODY).is_success
        assert_pending(reader)
        old = replacement_store.handoff_event_keys()
        replacement_store.import_stock(inventory())
        assert reader.post(RELOAD, headers=login(reader, "maintainer")).is_success
        views(reader)
        with TestClient(create_app()) as writer:
            writer.headers.update(login(writer))
            other = dict(
                BODY,
                sku="NEW-DESK",
                store_name="主店",
                idempotency_key="desk",
                suppliers=[dict(OFFER, supplier_code="DESK-WORKS", supplier_name="桌厂")],
            )
            assert writer.post(PATH, json=other).is_success
            new = replacement_store.handoff_event_keys() - old
            assert [p.sku for p in replacement_store.handoff_products_for(new)] == ["NEW-DESK"]
            current = views(reader)
            assert "NEW-DESK" in str(current[0]) and "DESK-WORKS" in str(current[1])
            assert "NEW-DESK" in current[2]["reviews"]
            assert views(writer) == current
        with TestClient(create_app()) as restarted:
            restarted.headers.update(login(restarted))
            assert views(restarted) == current
