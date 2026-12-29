"""Store-specific reservations and mixed-money safeguards."""

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jun_commerce.application.purchase_plans import Item, Price, PurchasePlans
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.repositories.procurement_v2_snapshot import (
    SnapshotProcurementV2DataPort,
)
from jun_commerce.interfaces.api.app import create_app

from .test_erp_hot_reload import ORDER, RELOAD, pending_line
from .test_procurement_snapshot import AS_OF, DATA, STOCK, imported
from .test_procurement_v2_imported_stock import install, stock
from .test_purchase_plans import BASE, PLANS, PREVIEW, QUERY, decide, login, resume


def item(currency: str) -> Item:
    return Item(
        sku_key="CAB-1",
        supplier_id="S001",
        order_qty=100,
        unit_price=Price(cents=1190, currency=currency),
        order_date=AS_OF,
        expected_arrival_date=AS_OF + timedelta(days=4),
    )


def test_mixed_total_requires_fx() -> None:
    rows = [item("CNY"), item("USD")]
    with pytest.raises(ValueError, match="currency_mismatch"):
        PurchasePlans._total(rows)
    assert PurchasePlans._total(rows, ExchangeRate.create(7, date.today(), "fixture")) == Money(
        952000, "CNY"
    )


def test_two_stores_one_sku(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = imported(
        {
            **DATA,
            "replenishment": [
                {**STOCK, "store_name": "A", "unit_profit_cents": 200},
                {**STOCK, "store_name": "B", "unit_profit_cents": 200, "local_available": 10},
            ],
        }
    )
    install(snapshot, tmp_path / "shops.db", monkeypatch)
    for name, qty in [("A", 35), ("B", 15)]:
        (fact,) = SnapshotProcurementV2DataPort(snapshot, name).list_sku_facts(AS_OF)
        assert fact.available_qty == qty
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        body = {
            "name": "采购",
            "store_name": "A",
            "idempotency_key": "one",
            "submit": True,
            "lines": [item("CNY").model_dump(mode="json")],
        }
        plan = client.post(PLANS, json=body).json()
        assert client.post(PLANS, json={**body, "store_name": "B"}).status_code == 409
        pending = client.post(f"{PLANS}/{plan['plan_id']}/execute", json={"version": 1}).json()
        assert pending["status"] == "pending_approval"
        quotes = client.get(BASE + "/catalog").json()
        assert {q["store_name"]: q["open_purchase_qty"] for q in quotes} == {"A": 100, "B": 0}
        for name, occupied in [("A", 100), ("B", 0)]:
            response = client.post(
                PREVIEW, json={**QUERY, "store_name": name, "as_of": AS_OF.isoformat()}
            )
            (line,) = response.json()["plans"][0]["lines"]
            assert line["open_purchase_qty"] == occupied
        second = client.post(
            PLANS, json={**body, "store_name": "B", "idempotency_key": "two"}
        ).json()
        assert second["lines"][0]["store_name"] == "B"


def test_usd_manual_plan_keeps_currency_and_stops_before_unsupported_po(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = stock()
    snapshot.products[0].budget_currency = "USD"
    snapshot.products[0].cost_currency = "USD"
    install(snapshot, tmp_path / "usd.db", monkeypatch)
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        line = item("USD")
        line.unit_price.cents = 200
        body = {
            "name": "美元采购",
            "budget_currency": "USD",
            "budget_cents": 20000,
            "idempotency_key": "usd-only",
            "lines": [line.model_dump(mode="json")],
            "submit": True,
        }
        plan = client.post(PLANS, json=body).json()
        assert plan["total_cost"] == plan["budget"] == {"currency": "USD", "cents": 20000}
        response = client.post(f"{PLANS}/{plan['plan_id']}/execute", json={"version": 1})
        assert response.status_code == 409
        assert client.get(PLANS).json()[0]["lines"][0]["po_id"] is None


def legacy_payloads(path):
    """Simulate serialized records from before store attribution."""
    with sqlite3.connect(path) as db:
        db.execute("""UPDATE purchase_plans SET payload = json_remove(
            payload, '$.document.lines[0].store_explicit', '$.executions."1".store_explicit')""")
        db.execute("""UPDATE standalone_purchase_executions SET payload =
            json_remove(payload, '$.store_explicit')""")


@pytest.mark.parametrize("stores", [("主店",), ("A", "B")])
def test_legacy_reservation_after_reload(tmp_path, monkeypatch, stores):
    path = tmp_path / "legacy.db"
    install(
        imported(DATA | {"replenishment": [STOCK | {"store_name": "default"}]}), path, monkeypatch
    )
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        line = pending_line(client)
    legacy_payloads(path)
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        candidate = imported(
            DATA | {"replenishment": [STOCK | {"store_name": name} for name in stores]}
        )
        install(candidate, path, monkeypatch)
        assert client.post(RELOAD, headers=login(client, "maintainer")).status_code == 200
        quotes = client.get(BASE + "/catalog").json()
        assert {
            q["store_name"]: q["open_purchase_qty"] for q in quotes if q["sku_key"] == "CAB-1"
        } == dict.fromkeys(stores, 100)
        duplicate = {
            "name": "重复采购",
            "store_name": stores[0],
            "idempotency_key": "duplicate",
            "submit": True,
            "lines": [item("CNY").model_dump(mode="json")],
        }
        assert client.post(PLANS, json=duplicate).status_code == 409
        assert client.post(decide(line), json={"decision": "approve"}).status_code == 200
        response = client.post(resume(line), json={})
        assert response.status_code == (200 if len(stores) == 1 else 409)


@pytest.mark.parametrize("endpoint", ["runs", "replenish"])
def test_standalone_store_replay(tmp_path, monkeypatch, endpoint):
    snapshot = imported(
        DATA | {"replenishment": [STOCK | {"store_name": name} for name in ("A", "B")]}
    )
    install(snapshot, tmp_path / "runs.db", monkeypatch)
    url = "/api/v1/supply-chain/" + endpoint
    a = {"case_id": "erp:1:ACAB-1", "idempotency_key": "shop-a"}
    b = a | {"case_id": "erp:1:BCAB-1"}
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        first = client.post(url, json=a)
        assert first.status_code == 200
        assert client.post(url, json=a).json() == first.json()
        conflict = client.post(url, json=b)
        assert conflict.status_code == 409
        assert conflict.json() == {"detail": "idempotency_conflict"}
        other = client.post(url, json=b | {"idempotency_key": "shop-b"})
        assert other.status_code == 200
        assert other.json()["suggested_qty"] == first.json()["suggested_qty"] == 100
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        assert client.post(url, json=b).status_code == 409
        assert client.post(url, json=a).json() == first.json()


def test_legacy_standalone_order_survives_named_inventory(tmp_path, monkeypatch):
    path = tmp_path / "legacy-run.db"
    install(
        imported(DATA | {"replenishment": [STOCK | {"store_name": "default"}]}), path, monkeypatch
    )
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        run = client.post(
            "/api/v1/supply-chain/runs", json={"sku": "CAB-1", "idempotency_key": "legacy-run"}
        ).json()
        if not run["po_id"]:
            assert client.post(decide(run), json={"decision": "approve"}).is_success
            run = client.post(resume(run), json={}).json()
        assert run["po_id"] and run["suggested_qty"] == 100
    legacy_payloads(path)
    install(imported(DATA), path, monkeypatch)
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        result = client.post("/api/v1/supply-chain/replenish", json={"sku": "CAB-1"}).json()
        assert result["open_purchase_qty"] == 100
        assert result["suggested_qty"] == 0


@pytest.mark.parametrize("stores", [("主店",), ("A", "B")])
def test_legacy_submitted_plan_requires_unique_store(tmp_path, monkeypatch, stores):
    path = tmp_path / "submitted.db"
    install(
        imported(DATA | {"replenishment": [STOCK | {"store_name": "default"}]}), path, monkeypatch
    )
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        plan = client.post(PLANS, json=ORDER).json()
    legacy_payloads(path)
    install(
        imported(DATA | {"replenishment": [STOCK | {"store_name": name} for name in stores]}),
        path,
        monkeypatch,
    )
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        response = client.post(
            f"{PLANS}/{plan['plan_id']}/execute", json={"version": plan["version"]}
        )
        if len(stores) == 1:
            assert response.json()["lines"][0]["po_id"]
        else:
            assert response.status_code == 409
            assert client.get(PLANS).json()[0]["lines"][0]["po_id"] is None


@pytest.mark.parametrize("stores", [("default", "B"), ("B",)])
def test_explicit_default_reservation(tmp_path, monkeypatch, stores):
    path = tmp_path / "default.db"
    install(
        imported(DATA | {"replenishment": [STOCK | {"store_name": "default"}]}), path, monkeypatch
    )
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        line = pending_line(client)
        assert line["store_explicit"]
        assert client.post(decide(line), json={"decision": "approve"}).is_success
    install(
        imported(DATA | {"replenishment": [STOCK | {"store_name": n} for n in stores]}),
        path,
        monkeypatch,
    )
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        quotes = client.get(BASE + "/catalog").json()
        assert {
            q["store_name"]: q["open_purchase_qty"] for q in quotes if q["sku_key"] == "CAB-1"
        } == {n: 100 if n == "default" else 0 for n in stores}
        response = client.post(resume(line), json={})
        assert response.status_code == (200 if "default" in stores else 409)


@pytest.mark.parametrize("endpoint", ["runs", "replenish"])
def test_default_replay_and_ambiguous_request(tmp_path, monkeypatch, endpoint):
    path = tmp_path / "scope.db"
    url = "/api/v1/supply-chain/" + endpoint
    body = {"sku": "CAB-1", "idempotency_key": "default-order"}
    for stores in (("default",), ("default", "B"), ("B",)):
        install(
            imported(DATA | {"replenishment": [STOCK | {"store_name": n} for n in stores]}),
            path,
            monkeypatch,
        )
        with TestClient(create_app()) as client:
            client.headers.update(login(client))
            if len(stores) > 1:
                service = client.app.state.container.supply_chain_service
                before = len(service.control_plane.ledger)
                assert (
                    client.post(url, json=body | {"idempotency_key": "ambiguous"}).status_code
                    == 422
                )
                assert service.draft_repo.get_by_idempotency_key("ambiguous") is None
                assert len(service.control_plane.ledger) == before
            elif stores == ("default",):
                assert client.post(url, json=body).status_code == 200
            else:
                conflict = client.post(url, json=body)
                assert conflict.status_code == 409
                assert conflict.json()["detail"] == "idempotency_conflict"
                other = client.post(url, json=body | {"idempotency_key": "new-b"})
                assert other.json()["suggested_qty"] == 100
