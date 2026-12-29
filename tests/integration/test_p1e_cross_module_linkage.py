"""FR-073 / FR-052. Only committed disposals may update stock and start a refund check."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from importlib import import_module
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from jun_commerce.application.purchase_plans import PurchasePlans
from jun_commerce.application.service_cases import canonical_rma_effect_key
from jun_commerce.domain.service_compliance.models import RMARecord, RMAStage
from jun_commerce.domain.shared import Money
from jun_commerce.infrastructure.repositories.purchase_plans import SQLitePlanStore
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.operations import journal, record_rma_refund_linkage
from jun_commerce.interfaces.api.operations_source import read_stores

SKU = "TEE-WH-M"
ORDER = "US-1842"
PRIVATE = "synthetic@example.test"


def login(client, user):
    response = client.post(
        "/api/v1/auth/login", json={"username": user, "password": user + "-demo"}
    )
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def dispose(client, qty, *, user="cs_demo", case=None, return_no="RET-1", order=ORDER, sku=SKU):
    headers = login(client, user)
    case = case or uuid4().hex
    commands = [
        dict(
            action="return",
            request_id=case,
            sku=sku,
            order_no=order,
            return_no=return_no,
            requested_qty=3,
            reason="退货",
            review=PRIVATE,
        ),
        dict(stage="authorized"),
        dict(stage="received", received_qty=3),
        dict(stage="inspected", inspection="INSP-2026-001"),
        dict(stage="disposed", restock_qty=qty, refund_cents=5000, currency="USD"),
    ]
    for revision, body in enumerate(commands):
        if revision:
            body.update(action="advance", case_id=case, revision=revision, request_id=uuid4().hex)
        response = client.post("/api/v1/service/cases", headers=headers, json=body)
        assert response.status_code == 200
        result = response.json()
        assert result["summary"]["rma"]["stage"] == body.get("stage", "requested")
    replay = client.post("/api/v1/service/cases", headers=headers, json=commands[-1])
    assert replay.json() == result
    return result["summary"]["rma"]["rma_id"]


def refund(rma_id):
    return RMARecord(
        rma_id,
        ORDER,
        "RET-1",
        RMAStage.DISPOSED,
        SKU,
        3,
        3,
        3,
        Money(5000, "USD"),
        True,
        inspection_record="INSP-2026-001",
    )


@pytest.mark.parametrize(
    "mode", ["normal", "zero", "unknown", "ambiguous", "failure", "finance_failure"]
)
def test_disposal_linkage(tmp_path, monkeypatch, mode, caplog):
    path = str(tmp_path / "stock.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", path)
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", str(tmp_path / "finance.db"))
    monkeypatch.setenv("JUN_COMMERCE_SERVICE_DIR", str(tmp_path / "cases"))
    calls = []
    original = PurchasePlans.apply_rma_restock

    def track(self, rma_id, sku, qty, **kwargs):
        calls.append((rma_id, sku, qty, kwargs["store_name"]))
        if mode == "failure":
            raise RuntimeError(PRIVATE)
        return original(self, rma_id, sku, qty, **kwargs)

    monkeypatch.setattr(PurchasePlans, "apply_rma_restock", track)
    if mode == "finance_failure":

        def unavailable(*args, **kwargs):
            raise RuntimeError(PRIVATE)

        monkeypatch.setattr(
            import_module(create_app.__module__), "record_rma_refund_linkage", unavailable
        )
    with closing(SQLitePlanStore(path)) as stock:
        snapshot = stock.stock()
        first = snapshot.products[0].model_copy(
            update={
                "sku": "OTHER" if mode == "unknown" else SKU,
                "store_name": "first" if mode == "ambiguous" else "US-DEMO",
            }
        )
        snapshot.products[:] = [first]
        if mode == "ambiguous":
            snapshot.products.append(first.model_copy(update={"store_name": "second"}))
        stock.import_stock(snapshot)
        before = stock.stock()
        qty = 0 if mode == "zero" else 3
        with TestClient(create_app()) as client:
            rma_id = dispose(client, qty)
            targets = ["US-DEMO"]
            if mode in {"unknown", "ambiguous"}:
                targets.append(next(s.name for s in read_stores()[1] if s.store_id == "US-DEMO"))
            assert calls == [(rma_id, SKU, qty, target) for target in targets]
            assert PRIVATE not in caplog.text
            after = stock.stock()
            if mode in {"normal", "finance_failure"}:
                assert after.products[0].local_available == first.local_available + 3
                assert after.products[0].fba_available == first.fba_available
                assert stock.apply_rma_restock(rma_id, SKU, 3) == dict(
                    applied=False, reason="already_applied"
                )
            else:
                assert after == before
                if mode != "failure":
                    reason = {
                        "unknown": "sku_not_found",
                        "ambiguous": "ambiguous_store",
                        "zero": "zero_or_invalid_qty",
                    }[mode]
                    assert stock.apply_rma_restock(rma_id, SKU, qty) == dict(
                        applied=False, reason=reason
                    )
            assert stock.stock() == after
            with closing(journal()) as db:
                if mode == "finance_failure":
                    assert "RMA refund linkage failed" in caplog.text
                    assert not db.history("US-DEMO", "refund_check")
                    return
                assert record_rma_refund_linkage(
                    db, read_stores()[1], replace(refund(rma_id), restock_qty=qty), actor="cs_demo"
                ) == dict(recorded=False, reason="already_recorded")
            response = client.post(
                "/api/v1/operations/profit",
                headers=login(client, "ops_demo"),
                json=dict(store_id="US-DEMO", start="2026-12-08", end="2026-12-14", orders=[ORDER]),
            )
            assert response.status_code == 200
            (event,) = response.json()["lines"][0]["refund_verifications"]
            assert event["rma_id"] == rma_id and event["source"] == "rma_linkage"
            assert event["status"] == "evidence_required" and event["reversal_allowed"] is False
            assert (event["restock_qty"], event["refund_cents"], event["currency"]) == (
                qty,
                5000,
                "USD",
            )
            assert PRIVATE not in str(event) and "INSP-2026-001" not in str(event)


def test_evidence_and_matching():
    shop = next(s for s in read_stores()[1] if s.store_id == "US-DEMO")
    line = next(row for row in shop.lines if row.record.order_no == ORDER and row.sku == SKU)
    with closing(journal(configured=False)) as db:

        def check(rma, shops=(shop,)):
            return record_rma_refund_linkage(db, shops, rma, actor="cs_demo")

        assert check(refund("A"), [])["reason"] == "order_line_not_found"
        assert check(refund("A"), [shop, shop])["reason"] == "ambiguous_order_line"
        assert (
            check(replace(refund("A"), refund_executed=False, refund_amount=None))["reason"]
            == "no_refund_receipt"
        )
        assert not db.history(shop.store_id, "refund_check")
        only = check(
            replace(
                refund("A"), return_no="RET-A", received_qty=0, restock_qty=0, inspection_record=""
            )
        )
        assert only["status"] == "do_not_reverse" and not only["reversal_allowed"]
        missing = replace(
            line, record=replace(line.record, cogs_usd=None, cogs_local=None, cogs_cny=None)
        )
        pending = check(replace(refund("B"), return_no="RET-B"), [replace(shop, lines=(missing,))])
        assert pending["status"] == "evidence_required" and not pending["reversal_allowed"]
        proof = dict(
            return_id="RET-1",
            refund_type="return_to_sellable",
            inspection_record_id="INSP-2026-001",
            inventory_disposal_record_id="WH-1",
            cost_reversal_evidence="FIN-1",
        )
        verified = replace(shop, lines=(replace(line, refund_evidence=proof),))
        confirmed = replace(refund("C"), refund_amount=line.record.refund)
        incomplete = check(
            replace(confirmed, rma_id="D", return_no="RET-D", inspection_record=""),
            [replace(shop, lines=(replace(line, refund_evidence=dict(proof, return_id="RET-D")),))],
        )
        assert incomplete["status"] == "evidence_required" and not incomplete["reversal_allowed"]
        supported = check(confirmed, [verified])
        assert supported["status"] == "reversal_supported" and supported["reversal_allowed"]
        assert "FIN-1" not in str(supported)


@pytest.mark.parametrize("shared_return", [False, True])
def test_concurrent_restock_and_refund(shared_return):
    def identity(n):
        return f"RMA-{n}" if shared_return else "A"

    def effect(n):
        if not shared_return:
            return None
        return (
            canonical_rma_effect_key(" us-1842 ", "ret-1", identity(n))
            if n % 2
            else canonical_rma_effect_key(ORDER, "RET-1", identity(n))
        )

    with closing(SQLitePlanStore(":memory:")) as stock, closing(journal(configured=False)) as db:
        snapshot = stock.stock()
        item = snapshot.products[0]
        snapshot.products.append(item.model_copy(update={"store_name": "second"}))
        stock.import_stock(snapshot)
        shops = read_stores()[1]
        with ThreadPoolExecutor(4) as pool:
            results = list(
                pool.map(
                    lambda n: stock.apply_rma_restock(
                        identity(n), item.sku, 3, store_name="second", idempotency_key=effect(n)
                    ),
                    range(8),
                )
            )
            checks = list(
                pool.map(
                    lambda n: record_rma_refund_linkage(
                        db, shops, refund(identity(n)), actor="cs_demo"
                    ),
                    range(8),
                )
            )
        assert sum(row["applied"] for row in results) == 1
        assert sum(row["recorded"] for row in checks) == 1
        assert stock.stock().products[0] == item
        assert stock.stock().products[-1].local_available == item.local_available + 3


def test_event_insert_failure_rolls_back_inventory():
    with closing(SQLitePlanStore(":memory:")) as store:
        before = store.stock()
        sku = before.products[0].sku
        for key, qty in [("", 1), ("A", 0), ("A", -1)]:
            assert store.apply_rma_restock(key, sku, qty)["reason"] == "zero_or_invalid_qty"
        assert not store._db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='rma_restock_events'"
        ).fetchone()
        assert store.apply_rma_restock("A", "UNKNOWN", 3)["reason"] == "sku_not_found"
        store._db.execute("""CREATE TRIGGER fail_event BEFORE INSERT ON rma_restock_events
            WHEN NEW.rma_id='A' BEGIN SELECT RAISE(ABORT,'failed'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            store.apply_rma_restock("A", sku, 3)
        assert store.stock() == before
        assert not store._db.execute("SELECT 1 FROM rma_restock_events").fetchone()
        assert store.apply_rma_restock("B", sku, 3)["available_stock"] == (
            before.products[0].local_available + before.products[0].fba_available + 3
        )


@pytest.mark.parametrize(
    ("user", "number", "count"),
    [("cs_demo", "RET-2", 2), ("ops_demo", "RET-1", 1), ("ops_demo", "ret-1", 1)],
)
def test_physical_return_effects(tmp_path, monkeypatch, user, number, count):
    path = str(tmp_path / "stock.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", path)
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", str(tmp_path / "finance.db"))
    monkeypatch.setenv("JUN_COMMERCE_SERVICE_DIR", str(tmp_path / "cases"))
    with closing(SQLitePlanStore(path)) as stock:
        snapshot = stock.stock()
        item = snapshot.products[0].model_copy(update={"sku": SKU, "store_name": "US-DEMO"})
        snapshot.products[:] = [item]
        stock.import_stock(snapshot)
        first = "a" * 31 + "1"
        second = ("a" if count == 2 else "b") * 31 + "2"
        with TestClient(create_app()) as client:
            one = dispose(client, 3, case=first)
            two = dispose(client, 3, case=second, user=user, return_no=number)
            assert (one, two) == ("RMA-" + first.upper(), "RMA-" + second.upper())
            assert stock.stock().products[0].local_available == item.local_available + 3 * count
            with closing(journal()) as db:
                checks = db.history("US-DEMO", "refund_check")
                ids = [row["rma_id"] for events in checks.values() for row in events]
                assert sorted(ids) == [one, two][:count]


@pytest.mark.parametrize(
    ("name", "destination", "expected"),
    [("B", "B", 0), ("ShopA", "B", 0), ("ShopA", "A", 3), ("ShopA", "ShopA", 3)],
)
def test_disposal_targets_only_order_store(tmp_path, monkeypatch, name, destination, expected):
    path = str(tmp_path / "stock.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", path)
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", str(tmp_path / "finance.db"))
    monkeypatch.setenv("JUN_COMMERCE_SERVICE_DIR", str(tmp_path / "cases"))
    shop = next(s for s in read_stores()[1] if s.store_id == "US-DEMO")
    line = next(row for row in shop.lines if row.record.order_no == ORDER and row.sku == SKU)
    line = replace(line, record=replace(line.record, sku_key="S", order_no="ORD-A", store_id="A"))
    a = replace(shop, store_id="A", name=name, lines=(line,), access=("cs_demo",))
    b = replace(shop, store_id="B", name="ShopB", lines=(), access=("other",))
    monkeypatch.setattr(
        "jun_commerce.interfaces.api.operations.read_stores", lambda: (False, [a, b])
    )
    with closing(SQLitePlanStore(path)) as stock:
        snapshot = stock.stock()
        snapshot.products[:] = [
            snapshot.products[0].model_copy(
                update={
                    "sku": "S",
                    "store_name": destination,
                    "local_available": 0,
                    "fba_available": 0,
                }
            )
        ]
        stock.import_stock(snapshot)
        with TestClient(create_app()) as client:
            dispose(client, 3, order="ORD-A", sku="S")
        assert stock.stock().products[0].local_available == expected


@pytest.mark.parametrize("multiple", [False, True])
def test_empty_operations_requires_single_procurement_store(tmp_path, monkeypatch, multiple):
    path = str(tmp_path / "stock.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", path)
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", str(tmp_path / "finance.db"))
    monkeypatch.setenv("JUN_COMMERCE_SERVICE_DIR", str(tmp_path / "cases"))
    monkeypatch.setattr("jun_commerce.interfaces.api.operations.read_stores", lambda: (False, []))
    with closing(SQLitePlanStore(path)) as stock:
        snapshot = stock.stock()
        item = snapshot.products[0].model_copy(update={"sku": SKU, "store_name": "A"})
        snapshot.products[:] = [item]
        if multiple:
            snapshot.products.append(item.model_copy(update={"sku": "OTHER", "store_name": "B"}))
        stock.import_stock(snapshot)
        with TestClient(create_app()) as client:
            dispose(client, 3)
        assert stock.stock().products[0].local_available == item.local_available + (
            0 if multiple else 3
        )
