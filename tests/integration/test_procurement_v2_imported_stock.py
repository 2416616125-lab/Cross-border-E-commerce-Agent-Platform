"""Imported facts and budget conversion through the authenticated API."""

from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.erp.procurement_snapshot import Snapshot, normalize
from jun_commerce.infrastructure.repositories.procurement_v2_snapshot import (
    SnapshotProcurementV2DataPort,
)
from jun_commerce.infrastructure.repositories.purchase_plans import SQLitePlanStore
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container

from .test_procurement_snapshot import AS_OF, DATA, QUOTE, STOCK
from .test_purchase_plans import PLANS, PREVIEW, QUERY, login


def stock(currency: str = "USD", profit: int | None = 300) -> Snapshot:
    return normalize(
        {
            **DATA,
            "replenishment": [{**STOCK, "unit_profit_cents": profit}],
            "supplier_quotes": [
                {**QUOTE, "currency": currency, "unit_price": "2.00", "minimum_amount": "100"}
            ],
        },
        source="ERP 导出",
        budget=Money(1000000, "CNY"),
        safety_days=7,
        as_of=AS_OF,
    )


def install(snapshot: Snapshot, path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(path))
    store = SQLitePlanStore(str(path))
    try:
        store.import_stock(snapshot)
        assert store.stock() == snapshot
    finally:
        store.close()


class Rates:
    def __init__(self) -> None:
        self.calls: list[date | None] = []

    def get_rate(
        self, base_currency: str, quote_currency: str, as_of: date | None = None
    ) -> ExchangeRate:
        assert (base_currency, quote_currency) == ("USD", "CNY")
        self.calls.append(as_of)
        return ExchangeRate.create("7.125", AS_OF, "fixture")


def test_imported_fx_preview_and_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = stock()
    install(snapshot, tmp_path / "stock.db", monkeypatch)
    (fact,) = SnapshotProcurementV2DataPort(snapshot, "主店").list_sku_facts(AS_OF)
    assert fact.in_transit == () and fact.available_qty == 35 and fact.moq == 50
    assert fact.unit_cost == Money(200, "USD")
    container = build_default_container()
    rates = Rates()
    planner = container.procurement_v2_service
    planner.fx_port = rates
    with TestClient(create_app(container)) as client:
        client.headers.update(login(client))
        preview = client.post(
            PREVIEW, json={**QUERY, "store_name": "主店", "as_of": AS_OF.isoformat()}
        ).json()
        assert preview["status"] == "planned" and rates.calls == [AS_OF]
        option = preview["plans"][0]
        (line,) = option["lines"]
        qty = line["order_qty"]
        assert line["sku_key"] == "CAB-1" and qty > 0
        assert line["line_cost"] == {"currency": "CNY", "cents": 1425 * qty}
        body = {
            "name": "外币采购",
            "store_name": "主店",
            "idempotency_key": "usd",
            "preview_id": preview["preview_id"],
            "option_id": option["plan_id"],
        }
        assert client.post(PLANS, json={**body, "store_name": "其他"}).status_code == 404
        plan = client.post(PLANS, json=body).json()
        assert plan["total_cost"] == {"currency": "USD", "cents": 200 * qty}
        assert plan["budget"]["currency"] == "CNY" and plan["lines"][0]["store_name"] == "主店"
        before = rates.calls.copy()
        override = planner.plan(
            QUERY["query"],
            as_of=AS_OF,
            store_name="主店",
            fx_override=ExchangeRate.create(8, AS_OF, "override"),
        )
        assert override.plans[0].total_cost == Money(1600 * qty, "CNY")
        assert rates.calls == before


def test_missing_profit_blocks_imported_sku(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = stock("CNY", None)
    install(snapshot, tmp_path / "missing.db", monkeypatch)
    (fact,) = SnapshotProcurementV2DataPort(snapshot).list_sku_facts(AS_OF)
    assert fact.unit_profit is None
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        result = client.post(PREVIEW, json={**QUERY, "as_of": AS_OF.isoformat()}).json()
        assert result["status"] == "incomplete_data" and not result["plans"]
        assert result["affected_missing_skus"] == ["CAB-1"]
        assert "unit_profit" in result["missing_data_details"][0]
