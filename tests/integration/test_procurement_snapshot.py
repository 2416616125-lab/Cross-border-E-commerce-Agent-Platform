"""ERP list import and the same inventory in replenishment, planning and approval."""

import json
import sqlite3
from datetime import date
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.erp import ERPAdapterError, JunCommerceERPAdapter
from jun_commerce.infrastructure.erp.procurement_snapshot import normalize, pages, read_erp
from jun_commerce.infrastructure.repositories.purchase_plans import SQLitePlanStore
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient

AS_OF = date(2026, 12, 25)
PRODUCT = dict(
    sku="CAB-1", name="充电线", moq=40, default_carton_qty=20, procurement_lead_days=8, cost="12.00"
)
STOCK = dict(
    sku="CAB-1",
    generated_at="2026-12-03T15:00:00",
    daily_sales="8.5",
    local_available=30,
    fba_available=5,
    safety_days=7,
    inbound=500,
    store_name="主店",
)
QUOTE = dict(
    sku="CAB-1",
    supplier_code="S001",
    unit_price="11.90",
    minimum_quantity=40,
    lead_days=4,
    status="effective",
    enabled=True,
    valid_from="2026-01-01",
    valid_to="2099-12-31",
    currency="CNY",
)
DATA = dict(
    products=[PRODUCT],
    replenishment=[STOCK],
    supplier_quotes=[QUOTE],
    suppliers=[
        dict(
            supplier_code="S001",
            name="供应商甲",
            phone="private-contact",
            status_text="启用",
            compliance="ok",
        )
    ],
)


def imported(data):
    return normalize(
        data, source="ERP 接口", budget=Money(1000000, "CNY"), safety_days=14, as_of=AS_OF
    )


def test_erp_pages_authenticate_only_for_read_and_reject_incomplete_responses():
    calls = []

    def transport(method, url, headers, body, timeout):
        route = urlsplit(url)
        if method == "POST":
            assert route.path.endswith("/oauth/access-token")
            return 200, json.dumps({"data": {"access_token": "test-access", "expires_in": 3600}})
        assert method == "GET" and body is None and headers["Authorization"] == "Bearer test-access"
        path = route.path.split("/")[-1].replace("-", "_")
        params = parse_qs(route.query)
        offset = int(params["offset"][0])
        assert params["limit"] == ["100"]
        calls.append((path, offset))
        rows = DATA[path]
        if path == "products":
            rows = [dict(PRODUCT, sku=f"CAB-{i}") for i in range(1, 104)]
        return 200, json.dumps(
            dict(items=rows[offset : offset + 100], total=len(rows), offset=offset)
        )

    client = JunCommerceERPAdapter("https://erp.invalid", "user", "test", transport=transport)
    assert imported(read_erp(client)).products[0].sku == "CAB-1"
    assert calls == [
        ("products", 0),
        ("products", 100),
        ("replenishment", 0),
        ("suppliers", 0),
        ("supplier_quotes", 0),
    ]
    for broken in [
        {"total": 3, "items": []},
        {"total": False, "items": []},
        {"total": 1, "items": [2]},
        {"total": 1, "items": [{}], "offset": 10},
        {"items": []},
        {"total": 0, "items": [{}]},
    ]:
        with pytest.raises(ERPAdapterError):
            pages(lambda row=broken, **kwargs: row)


@pytest.mark.parametrize(
    "override",
    [
        {"enabled": False},
        {"status": "future"},
        {"currency": "XXX"},
        {"valid_to": "2025-12-31"},
        {"valid_from": "2027-01-01"},
        {"unit_price": "-1"},
        {"supplier_code": "unknown"},
    ],
)
def test_discard_unusable_quotes(override):
    item = imported(DATA | {"supplier_quotes": [QUOTE | override]}).products[0]
    assert not item.offers
    assert len(item.excluded_suppliers) == 1


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({}, "缺少供应商合规状态"),
        ({"compliance": None}, "缺少供应商合规状态"),
        ({"compliance": " "}, "缺少供应商合规状态"),
        ({"compliance": "pending"}, "待审核"),
        ({"compliance": "expired"}, "已过期"),
        ({"compliance": "failed"}, "未通过"),
        ({"compliance": "OK"}, "无法识别"),
        ({"compliance": " ok "}, "无法识别"),
        ({"compliance": True}, "无法识别"),
        ({"compliance": "ok", "status_text": "停用"}, "未启用"),
    ],
)
def test_active_or_quote_claim_is_not_supplier_approval(fields, reason):
    master = {"supplier_code": "S001", "name": "供应商甲", "status_text": "启用"} | fields
    data = DATA | {"suppliers": [master], "supplier_quotes": [QUOTE | {"compliance": "ok"}]}
    item = imported(data).products[0]
    assert item.local_available == 30 and not item.offers
    (excluded,) = item.excluded_suppliers
    assert excluded.supplier_id == "S001" and reason in excluded.reason


def test_supplier_screening_is_shared_and_filtered_before_ranking(monkeypatch, tmp_path):
    db = str(tmp_path / "stock.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", db)
    a = DATA["suppliers"][0] | {"quality_note": "上批有划痕"}
    b = dict(supplier_code="S002", name="供应商乙", status_text="正常", compliance="ok")
    c = dict(supplier_code="S003", name="供应商丙", status_text="正常", compliance="pending")
    quotes = [
        QUOTE,
        QUOTE | {"supplier_code": "S002", "unit_price": "12.00", "lead_days": 2},
        QUOTE | {"supplier_code": "S003", "unit_price": "0.10", "lead_days": 1},
    ]
    store = SQLitePlanStore(db)
    store.import_stock(imported(DATA | {"suppliers": [a, b, c], "supplier_quotes": quotes}))
    store.close()
    with WorkbenchApiClient(None) as client:
        client.login("ops_demo", "ops_demo-demo")
        catalog = client.supplier_screening()
        review = catalog.reviews["CAB-1"]
        assert client.stock_overview()[0].suppliers == review
        assert [q.supplier_id for q in catalog.quotes if q.sku_key == "CAB-1"] == ["S002", "S001"]
        assert review.excluded_supplier_ids == ("S003",)
        assert "待审核" in review.exclusions[0].reason
        winner, other = review.rankings
        assert winner == review.selected and winner.lead_time_score == 100
        assert other.price_score == 100 and other.quality_score == 60 and other.total_score == 77
        assert other.quality_note == "上批有划痕" and "降缺货风险" in review.rationale
        client.login("ads_demo", "ads_demo-demo")
        with pytest.raises(httpx.HTTPStatusError) as denied:
            client.supplier_screening()
        assert denied.value.response.status_code == 403


def test_only_unchanged_demo_quotes_can_reuse_explicit_sample_approval(tmp_path):
    db = str(tmp_path / "sample.db")
    store = SQLitePlanStore(db)
    first = store.stock().products[0]
    with sqlite3.connect(db) as conn:
        conn.execute(
            """UPDATE procurement_stock SET payload=json_set(
                 json_remove(payload,'$.offers[0].compliance','$.offers[1].compliance'),
                 '$.offers[0].price_cents',1,'$.local_available',999
               ) WHERE sku=?""",
            (first.sku,),
        )
    restored = store.stock().products[0]
    store.close()
    assert restored.local_available == 999
    assert restored.offers == [first.offers[1]]
    assert restored.excluded_suppliers[0].supplier_id == first.offers[0].supplier_code


def test_old_erp_snapshot_without_evidence_keeps_stock_but_stops_purchase(monkeypatch, tmp_path):
    db = str(tmp_path / "stock.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", db)
    store = SQLitePlanStore(db)
    store.import_stock(imported(DATA))
    store.close()
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE procurement_stock SET payload=json_remove(payload,'$.offers[0].compliance')"
        )
    with WorkbenchApiClient(None) as client:
        client.login("ops_demo", "ops_demo-demo")
        (item,) = client.stock_overview()
        assert item.suggested_qty == 100 and item.purchase_review is None
        assert item.suppliers.selected is None and not item.suppliers.rankings
        assert "缺少供应商合规状态" in item.suppliers.exclusions[0].reason
        assert client.supplier_screening().reviews[item.sku] == item.suppliers
        assert not any(q["sku_key"] == item.sku for q in client.procurement_catalog())
        line = dict(
            sku_key=item.sku,
            order_qty=100,
            supplier_id="S001",
            unit_price={"currency": "CNY", "cents": 1190},
            order_date="2026-12-28",
            expected_arrival_date="2027-01-01",
        )
        with pytest.raises(httpx.HTTPStatusError) as denied:
            client.create_plan(
                dict(name="越过筛选", idempotency_key="bad", lines=[line], submit=True)
            )
        assert denied.value.response.status_code == 422
        assert not client.procurement_plans() and not client.pending_purchases()


def test_missing_or_ambiguous_stock_does_not_turn_into_zero():
    stores = imported(DATA | {"replenishment": [STOCK, STOCK | {"store_name": "另一店"}]})
    assert {p.store_name for p in stores.products} == {"主店", "另一店"}
    for rows in [
        [STOCK | {"fba_available": None}],
        [STOCK, STOCK | {"daily_sales": "28"}],
        [STOCK | {"generated_at": "2030-01-05"}],
    ]:
        with pytest.raises(ValueError):
            imported(DATA | {"replenishment": rows})
    rows = [STOCK | {"generated_at": "2026-11-01", "daily_sales": "7"}, STOCK]
    assert str(imported(DATA | {"replenishment": rows}).products[0].daily_sales) == "8.5"


def test_sqlite_snapshot_feeds_web_and_keeps_previous_purchase_data(monkeypatch, tmp_path):
    path = tmp_path / "procurement.sqlite3"
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(path))
    with WorkbenchApiClient(None) as web:
        web.login("ops_demo", "ops_demo-demo")
        assert len(web.stock_overview()) == 38
        assert sum(1 for q in web.procurement_catalog() if q["stock_source"] == "模拟 ERP") == 72
    store = SQLitePlanStore(str(path))
    snapshot = imported(DATA)
    store.import_stock(snapshot)
    store.close()
    assert b"private-contact" not in path.read_bytes()
    with WorkbenchApiClient(None) as web:
        web.login("ops_demo", "ops_demo-demo")
        (item,) = web.stock_overview()
        assert (item.sku, item.product_name, item.stock_source) == ("CAB-1", "充电线", "ERP 接口")
        assert item.in_transit == 0 and item.unverified_inbound == 500 and item.suggested_qty == 100
        assert web.supply_chain_replenish("CAB-1")["suggested_qty"] == 100
        quote = next(q for q in web.procurement_catalog() if q["sku_key"] == item.sku)
        assert quote["unit_price"]["cents"] == 1190
        line = dict(
            sku_key=item.sku,
            order_qty=100,
            supplier_id="S001",
            unit_price=quote["unit_price"],
            order_date="2026-12-28",
            expected_arrival_date="2027-01-01",
        )
        plan = web.create_plan(
            dict(name="验证导入", idempotency_key="first", lines=[line], submit=True)
        )
        pending = web.change_plan(plan["plan_id"], "execute", {"version": 1})
        assert pending["status"] == "pending_approval"
        assert web.stock_overview()[0].suggested_qty == 0
    store = SQLitePlanStore(str(path))
    store.import_stock(snapshot)
    store.close()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM procurement_stock").fetchone() == (1,)
    with WorkbenchApiClient(None) as web:
        web.login("ops_demo", "ops_demo-demo")
        assert web.procurement_plans() == [pending]
        assert web.stock_overview()[0].suggested_qty == 0
        (ticket,) = web.pending_purchases()
        assert (
            web.approve_or_reject(ticket.run.approval_id, "approve", "核对完成")["state"]
            == "approved"
        )
        assert web.supply_chain_resume(ticket.run.run_id)["erp_po_no"]


def test_conflicting_supplier_quotes_do_not_hide_stock_or_other_prices():
    prices = [QUOTE, QUOTE | {"unit_price": "14.00"}, QUOTE | {"supplier_code": "S002"}]
    other = dict(supplier_code="S002", name="供应商乙", status_text="正常", compliance="ok")
    item = imported(
        DATA | {"supplier_quotes": prices, "suppliers": [*DATA["suppliers"], other]}
    ).products[0]
    assert item.sku == "CAB-1" and [q.supplier_code for q in item.offers] == ["S002"]
    assert item.excluded_suppliers[0].reason == "多条有效报价冲突"


@pytest.mark.parametrize("already_placed", [False, True])
def test_revoked_supplier_blocks_new_dispatch_but_preserves_arrivals(
    monkeypatch, tmp_path, already_placed
):
    db = str(tmp_path / "stock.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", db)
    store = SQLitePlanStore(db)
    store.import_stock(imported(DATA))
    store.close()
    with WorkbenchApiClient(None) as web:
        web.login("ops_demo", "ops_demo-demo")
        line = dict(
            sku_key="CAB-1",
            order_qty=100,
            supplier_id="S001",
            unit_price={"currency": "CNY", "cents": 1190},
            order_date="2026-12-28",
            expected_arrival_date="2027-01-01",
        )
        plan = web.create_plan(
            dict(name="待下单", idempotency_key="first", lines=[line], submit=True)
        )
        web.change_plan(plan["plan_id"], "execute", {"version": 1})
        (ticket,) = web.pending_purchases()
        web.approve_or_reject(ticket.run.approval_id, "approve", "核对完成")
        if already_placed:
            receipt = web.supply_chain_resume(ticket.run.run_id)["erp_po_no"]
    store = SQLitePlanStore(db)
    store.import_stock(
        imported(DATA | {"suppliers": [DATA["suppliers"][0] | {"compliance": "expired"}]})
    )
    store.close()
    with WorkbenchApiClient(None) as web:
        web.login("ops_demo", "ops_demo-demo")
        if already_placed:
            tracked = web.supply_chain_resume(ticket.run.run_id, as_of="2027-01-01")
            assert (
                tracked["erp_po_no"] == receipt
                and tracked["arrival_tracking"]["status"] == "arrived"
            )
            return
        with pytest.raises(httpx.HTTPStatusError) as blocked:
            web.supply_chain_resume(ticket.run.run_id)
        assert blocked.value.response.status_code == 409
        assert not web.procurement_plans()[0]["lines"][0]["erp_po_no"]


def test_import_command_accepts_full_export_but_never_overwrites_on_error(
    monkeypatch,
    tmp_path,
    capsys,
):
    import runpy
    import sys
    from pathlib import Path

    command = Path(__file__).parents[2] / "scripts/import_procurement.py"
    db = tmp_path / "warehouse.sqlite3"
    export = tmp_path / "orders.json"
    export.write_text(json.dumps(DATA), encoding="utf-8")
    command_args = [str(command), "--file", str(export), "--database", str(db)]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [*command_args, "--dry-run"])
    runpy.run_path(str(command), run_name="__main__")
    assert not db.exists() and "匹配库存 1 款" in capsys.readouterr().out
    unverified = DATA | {"suppliers": [DATA["suppliers"][0] | {"compliance": None}]}
    export.write_text(json.dumps(unverified), encoding="utf-8")
    runpy.run_path(str(command), run_name="__main__")
    report = capsys.readouterr().out
    assert "可用报价 0 条" in report and "缺少供应商合规状态" in report
    assert not db.exists() and "private-contact" not in report
    export.write_text(json.dumps(DATA), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", command_args)
    runpy.run_path(str(command), run_name="__main__")
    assert db.exists() and b"private-contact" not in db.read_bytes()
    before = db.read_bytes()
    export.write_text(json.dumps(DATA | {"replenishment": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        runpy.run_path(str(command), run_name="__main__")
    assert db.read_bytes() == before
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT sku, source FROM procurement_stock").fetchall() == [
            ("CAB-1", "ERP 导出")
        ]


def test_read_only_token_import_paginates_and_redacts_credentials(monkeypatch, tmp_path, capsys):
    import runpy
    import sys
    from pathlib import Path

    from jun_commerce.infrastructure.erp import jun_commerce_erp

    # Match the four documented totals with synthetic rows. The extra suggestions
    # are older snapshots, while the extra quotations are from other suppliers.
    data = {
        "products": [dict(PRODUCT, sku=f"SKU-{i}", cost=12.75) for i in range(516)],
        "replenishment": [
            dict(
                STOCK,
                sku=f"SKU-{i % 516}",
                generated_at=STOCK["generated_at"] if i < 516 else "2026-12-02T15:00:00",
                daily_sales=8.5 if i < 516 else 20,
            )
            for i in range(799)
        ],
        "suppliers": [dict(DATA["suppliers"][0], supplier_code=f"S{i}") for i in range(26)],
        "supplier_quotes": [
            dict(QUOTE, sku=f"SKU-{i % 516}", supplier_code=f"S{i % 26}", minimum_amount="50.00")
            for i in range(852)
        ],
    }
    pages_seen = {name: [] for name in data}

    def read(method, url, headers, body, timeout):
        assert (
            method == "GET" and body is None and headers["Authorization"] == "Bearer test-read-only"
        )
        path = urlsplit(url)
        table = path.path.rsplit("/", 1)[-1].replace("-", "_")
        rows = data[table]
        offset = int(parse_qs(path.query)["offset"][0])
        assert parse_qs(path.query)["limit"] == ["100"]
        pages_seen[table].append(offset)
        return 200, json.dumps(
            dict(total=len(rows), limit=100, offset=offset, items=rows[offset : offset + 100])
        )

    command = Path(__file__).parents[2] / "scripts/import_procurement.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(jun_commerce_erp, "_transport", read)
    monkeypatch.setenv("ERP_BASE_URL", "https://erp.invalid/lingxing-erp")
    monkeypatch.setenv("ERP_ACCESS_TOKEN", "test-read-only")
    monkeypatch.setattr(
        sys, "argv", [str(command), "--erp", "--database", str(tmp_path / "stock.db")]
    )
    runpy.run_path(str(command), run_name="__main__")
    assert pages_seen == {name: list(range(0, len(rows), 100)) for name, rows in data.items()}
    output = capsys.readouterr()
    assert "原始商品 516 款，匹配库存 516 款，可用报价 852 条" in output.out
    assert "test-read-only" not in output.out + output.err
    database = tmp_path / "stock.db"
    saved = database.read_bytes()
    assert b"test-read-only" not in saved and b"private-contact" not in saved
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(database))
    with WorkbenchApiClient(None) as client:
        client.login("ops_demo", "ops_demo-demo")
        stock = client.stock_overview()
        assert len(stock) == 516 and all(item.stock_source == "ERP 接口" for item in stock)
        assert sum(q["stock_source"] == "ERP 接口" for q in client.procurement_catalog()) == 852
        for sku in ["SKU-0", "SKU-515"]:
            assert client.supply_chain_replenish(sku)["suggested_qty"] == 100
        assert client.procurement_plans() == []


@pytest.mark.usefixtures("account_database")
def test_import_command_defaults_to_postgres_and_dry_run_does_not_connect(monkeypatch, tmp_path):
    import runpy
    import sys
    from pathlib import Path
    from unittest.mock import patch

    from jun_commerce.config import AccountSettings
    from jun_commerce.infrastructure.repositories.accounts_postgres import initialize_accounts
    from jun_commerce.infrastructure.repositories.purchase_plans import PostgresPlanStore

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB")
    command = Path(__file__).parents[2] / "scripts/import_procurement.py"
    export = tmp_path / "stock.json"
    export.write_text(json.dumps(DATA), encoding="utf-8")
    args = [str(command), "--file", str(export)]
    settings = AccountSettings()
    initialize_accounts(settings)
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run"])
    with patch(
        "jun_commerce.infrastructure.repositories.purchase_plans.open_postgres_connection"
    ) as write:
        runpy.run_path(str(command), run_name="__main__")
        write.assert_not_called()
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(str(command), run_name="__main__")
    store = PostgresPlanStore(settings.required_database().get_secret_value())
    assert [p.sku for p in store.stock().products] == ["CAB-1"]
