"""Exercise the same authenticated boundary as the workbench, without live accounts."""

import json
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest

from jun_commerce.domain.profit_reconciliation import compute_profit_bridge
from jun_commerce.interfaces.api import operations as operations_api
from jun_commerce.interfaces.api.operations_source import StoreInput
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient

CURRENT = {"store_id": "US-DEMO", "start": "2026-12-08", "end": "2026-12-14"}
GOLDEN = {"store_id": "US", "start": "2026-01-01", "end": "2026-01-31"}
BOOK = Path("data/golden/operations.json")


@pytest.fixture
def operator() -> Iterator[WorkbenchApiClient]:
    with WorkbenchApiClient(None) as client:
        client.login("ops_demo", "ops_demo-demo")
        yield client


def test_finance_job_follows_selection_and_line_evidence(operator: WorkbenchApiClient) -> None:
    catalog = operator.operations("catalog")
    assert catalog["sample"] is True
    result = operator.operations("profit", **CURRENT)
    assert result["total"]["profit"] == 190000
    assert result["total"]["adjustment_delta"] == 0
    assert result["total"]["adjusted_profit"] == 190000
    assert result["previous"]["profit"] == 250000
    assert result["total"]["rate"] == "17.27%"
    assert {item["sku"]: item["profit"] for item in result["products"]} == {
        "TEE-WH-M": -20000,
        "TEE-RD-S": 210000,
    }
    loss = operator.operations("profit", **CURRENT, skus=["TEE-WH-M", "TEE-WH-M"])
    assert loss["total"]["ad"] == 190000
    assert loss["total"]["profit"] == -20000
    assert loss["total"]["delta"] == -80000
    order = operator.operations("profit", **CURRENT, orders=["US-1842"])
    assert order["total"]["rate"] is None and order["total"]["profit"] == -10400
    assert order["lines"][0]["refund_evidence"]["return_id"]
    assert order["previous"] is None
    assert not operator.operations("profit", **CURRENT, orders=["P1"])["lines"]


def test_missing_data_never_produces_complete_portfolio(operator: WorkbenchApiClient) -> None:
    pair = operator.operations("profit", **GOLDEN, skus=["SKU-A", "SKU-B"])
    assert pair["total"]["rate"] == "82.73%"
    assert pair["total"]["net"] == 110000
    partial = operator.operations("profit", **GOLDEN, orders=["P1", "P4"])
    assert partial["total"]["profit"] is None
    assert partial["total"]["covered_net"] == 85000
    assert partial["total"]["missing"] == ["P4"]
    assert partial["lines"][0]["bridge"]["fx_metadata"]["fx_source"] == "historical"
    assert len(partial["lines"][0]["bridge"]["calibers"]) == 4
    both = operator.operations("profit", **GOLDEN, orders=["P1", "P2"])
    assert len(both["products"]) == 1 and both["total"]["orders"] == 2


def test_operations_store_scope_and_demo_isolation(monkeypatch, tmp_path):
    source = json.loads(BOOK.read_text())
    shop = source["stores"][0]
    shop["access"] = ["finance_demo"]
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(source))
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))
    with WorkbenchApiClient(None) as api:
        api.login("ops_demo", "ops_demo-demo")
        assert not api.operations("catalog")["stores"]
        for scope in (CURRENT, GOLDEN):
            with pytest.raises(httpx.HTTPStatusError) as denied:
                api.operations("profit", **scope)
            assert denied.value.response.status_code == 403
        api.login("finance_demo", "finance_demo-demo")
        assert not api.operations("catalog")["sample"]
        assert api.operations("profit", **CURRENT)["total"]["profit"] == 190000
        api.login("buyer_demo", "buyer_demo-demo")
        with pytest.raises(httpx.HTTPStatusError) as denied:
            api.operations("catalog")
        assert denied.value.response.status_code == 403


def test_trial_and_refund_are_scoped_to_selected_rows_and_never_post(operator):
    trial = operator.operations(
        "trial", **CURRENT, skus=["TEE-WH-M"], factor="ad_fee", delta="-100.00"
    )
    assert trial["adjusted_profit"] == "-100.00"
    assert operator.operations("profit", **CURRENT)["total"]["profit"] == 190000
    returned = operator.operations(
        "refund", store_id="US-DEMO", line="US-1842-TEE-WH-M", refund_type="damaged"
    )
    assert returned["missing_evidence"] and not returned["auto_reversed"]
    with pytest.raises(httpx.HTTPStatusError):
        operator.operations(
            "refund", store_id="US-DEMO", line="US-1843-TEE-RD-S", refund_type="refund_only"
        )
    with pytest.raises(httpx.HTTPStatusError):
        operator.operations("trial", **CURRENT, factor="ad_fee", delta="-10000.00")


STORE = {"store_id": "US-DEMO"}
DEC = STORE | {"month": "2026-12"}


def test_statement_journal_survives_restart_and_rejects_stale_actions(tmp_path, monkeypatch):
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", str(tmp_path / "operations.sqlite3"))
    with WorkbenchApiClient() as first:
        first.login("ops_demo", "ops_demo-demo")
        bill = first.operations("statements", **DEC)
        assert (bill["expected"], bill["actual"], bill["received"]) == (926000, 914000, 914000)
        assert bill["unresolved"] == 12000 and bill["recovered"] == 0
        assert len(bill["batches"]) == 2
        issue = next(i for i in bill["issues"] if i["difference"] == 8000)
        fields = dict(
            **DEC,
            key=issue["key"],
            source=issue["source"],
            version=0,
            owner="finance_demo",
            due="2027-01-03",
            note="复核规格和计费依据",
            action="assign",
        )
        assert first.operations("resolve", **fields)["version"] == 1
        with pytest.raises(httpx.HTTPStatusError) as stale:
            first.operations("resolve", **fields)
        assert stale.value.response.status_code == 409
    with WorkbenchApiClient() as second:
        second.login("finance_demo", "finance_demo-demo")
        issue = next(i for i in second.operations("statements", **DEC)["issues"] if i["version"])
        assert issue["owner"] == "finance_demo" and issue["history"][0]["actor"] == "ops_demo"
        update = dict(**DEC, key=issue["key"], source=issue["source"], note="已核对", version=1)
        with pytest.raises(httpx.HTTPStatusError):
            second.operations("resolve", **update, action="verify")
        with pytest.raises(httpx.HTTPStatusError):
            second.operations("resolve", **update, action="receipt", recovered="80.00")
        assert (
            second.operations(
                "resolve", **update, action="receipt", reference="BANK-021", recovered="80.00"
            )["status"]
            == "review"
        )
        review = second.operations("statements", **DEC)
        assert review["recovered"] == 0
        pending = next(i for i in review["issues"] if i["version"])
        assert pending["recorded_by"] == "finance_demo"
        assert not pending["legacy_unattributed_receipt"]
        with pytest.raises(httpx.HTTPStatusError) as bypass:
            second.operations(
                "resolve", **(update | {"version": 2}), action="normal", reference="BANK-021"
            )
        assert bypass.value.response.status_code == 422
        with pytest.raises(httpx.HTTPStatusError) as denied:
            second.operations("resolve", **(update | {"version": 2}), action="verify")
        assert denied.value.response.status_code == 403
        with WorkbenchApiClient() as first:
            first.login("ops_demo", "ops_demo-demo")
            first.operations("resolve", **(update | {"version": 2}), action="verify")
        latest = second.operations("statements", **DEC)
        assert latest["recovered"] == 8000 and latest["unresolved"] == 4000
        assert latest["received"] == 914000
        verified = next(i for i in latest["issues"] if i["version"])
        assert len(verified["history"]) == 3
        assert verified["recorded_by"] == "finance_demo"
        assert verified["verified_by"] == "ops_demo"


def test_whole_month_snapshots_preserve_prior_and_block_duplicate_adjustment(operator):
    args = dict(
        **DEC,
        version=0,
        note="补扣仓储费",
        reference="F-142",
        effective="2026-12-16",
        amount="-3.50",
        kind="fee_adjustment",
    )
    preview = operator.operations("month", **args, action="preview")
    assert (preview["before"], preview["after"]) == (440000, 439650)
    assert not operator.operations("statements", **DEC)["snapshots"]
    args["basis"] = preview["basis"]
    operator.operations("month", **args, action="save")
    with pytest.raises(httpx.HTTPStatusError):
        operator.operations("month", **(args | {"version": 1}), action="save")
    operator.operations(
        "month",
        **(args | {"version": 1, "reference": "F-143", "kind": "refund", "amount": "-20.51"}),
        action="save",
    )
    report = operator.operations("profit", **CURRENT)
    adjustments = report["month_end_adjustments"]
    assert adjustments["delta"] == -2401
    assert adjustments["adjusted_profit"] == 187599
    assert adjustments["adjusted_rate"] == "17.05%"
    assert [i["reference"] for i in adjustments["items"]] == ["F-142", "F-143"]
    assert not any(i["locked"] for i in adjustments["items"])
    assert report["total"]["profit"] == 190000
    assert report["total"]["cost"] == sum(p["cost"] for p in report["products"])
    assert operator.operations("management", **CURRENT)["month_end_adjustments"] == adjustments
    versions = operator.operations("statements", **DEC)["snapshots"]
    assert [v["after"] for v in versions] == [439650, 437599]
    with pytest.raises(httpx.HTTPStatusError):
        operator.operations("month", **DEC, action="lock", version=2, note="月份未完整")


def test_unknown_signs_and_fees_cannot_be_presented_as_losses(operator):
    data = operator.operations("statements", store_id="S4", month="2026-01")
    assert data["unresolved"] is None and data["unknown"] > 0
    assert data["received"] is None
    assert not any(i["difference"] is not None for i in data["issues"])


AD = CURRENT | {"window": 7, "currency": "USD"}
CAMPAIGN = AD | {"sku": "TEE-WH-M", "campaign": "campaign-A"}


def test_ad_report_keeps_denominators_scope_and_stock_risk(operator):
    report = operator.operations("ads", **AD)
    assert report["total"]["spend"] == 240000
    assert report["total"]["acos"] == "38.10%"
    assert report["previous"]["spend"] == 150000
    top = report["rows"][0]
    assert top["campaign"] == "campaign-A"
    assert top["acos"] == "50.00%" and top["previous"]["acos"] == "25.00%"
    assert top["cvr"] == "5.00%" and top["cpc"] == "1.00"
    assert top["cost_per_order"] == "20.00" and top["previous"]["cost_per_order"] == "10.00"
    assert top["margin"] == "34.00%" and top["cap"] == 129200
    assert top["stock"]["risk"] == "high"
    assert top["nonbrand"]["acos"] == "75.00%"
    assert not report["alerts"] and top["ready"]
    assert {term["label"] for term in top["terms"]} == {"white t shirt", "jun white tee"}
    assert len(top["placements"]) == 2
    assert top["profit"] == -20000
    assert operator.operations("ads", **CAMPAIGN)["total"]["spend"] == 190000
    assert len(operator.operations("ads", **AD, group="sku")["rows"]) == 2


def test_reviews_scope_product_fit_and_do_not_disclose_unmatched_rules(
    operator, monkeypatch, tmp_path
):
    shop = json.loads(BOOK.read_text())["stores"][0]
    shop["access"] = ["ops_demo"]
    path = tmp_path / "ads.json"
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))
    for fact in shop["ads"]:
        fact["search_term"] = "red tee"
    path.write_text(json.dumps({"stores": [shop]}))
    for group in ("campaign", "sku"):
        rows = operator.operations("ads", **AD, group=group)["rows"]
        details = {row["sku"]: row["terms"][0]["review_detail"] for row in rows}
        assert {r["sku"]: r["terms_for_review"] for r in rows} == {"TEE-WH-M": 1, "TEE-RD-S": 0}
        assert details["TEE-WH-M"]["status"] == "fit_mismatch_review"
        assert details["TEE-WH-M"]["matched_incompatible_attributes"] == ["red"]
        assert details["TEE-RD-S"]["status"] == "allow_with_monitor"
        assert not details["TEE-RD-S"]["handoff_required"]
        assert "Rival" not in str(rows) and "100% guaranteed" not in str(rows)
    shop.pop("search_policy")
    path.write_text(json.dumps({"stores": [shop]}))
    report = operator.operations("ads", **CAMPAIGN)
    review = report["rows"][0]["terms"][0]["review_detail"]
    assert review["status"] == "handoff_no_applicable_rule" and review["handoff_required"]
    assert not review["legal_verdict_declared"] and not review["auto_batch_negated"]
    assert not operator.operations("tasks", **STORE)["items"]


def test_term_evidence_is_frozen_and_rechecked_at_approval(operator, monkeypatch, tmp_path):
    shop = json.loads(BOOK.read_text())["stores"][0]
    shop["access"] = ["ops_demo"]
    shop["search_policy"]["competitor_trademarks"] = ["white"]
    path = tmp_path / "ads.json"
    path.write_text(json.dumps({"stores": [shop]}))
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))
    task = operator.operations(
        "create-task",
        **CAMPAIGN,
        owner="ops_demo",
        due="2027-01-04",
        goal="核查商标",
        term="white t shirt",
        request_id="review",
    )
    term = next(t for t in task["baseline"]["terms"] if t["label"] == task["term"])
    assert term["review_detail"]["matched_trademarks"] == ["white"]
    assert task["status"] == "new" and not task["external_write"]
    operator.operations(
        "task-action",
        **STORE,
        key=task["key"],
        version=1,
        action="submit",
        note="下调竞价",
        variable="bid_change",
        cap="500.00",
        stop="超出预算",
        rollback="恢复原价",
    )
    assert not operator.operations("tasks", **STORE)["items"][0]["basis_changed"]
    shop["search_policy"]["policy_version"] = "revised"
    path.write_text(json.dumps({"stores": [shop]}))
    pending = operator.operations("tasks", **STORE)["items"][0]
    assert pending["basis_changed"] and pending["baseline"]["terms"] == task["baseline"]["terms"]
    with pytest.raises(httpx.HTTPStatusError):
        operator.operations(
            "task-action",
            **STORE,
            key=task["key"],
            version=2,
            action="approve",
            note="同意",
        )
    assert operator.operations("tasks", **STORE)["items"][0]["status"] == "pending"


def test_campaign_quality_separates_windows_and_keeps_missing_rows_visible(operator):
    response = operator.operations(
        "ads",
        store_id="acc_035_grouping_and_blocking",
        window=7,
        currency="USD",
        start="2026-01-01",
        end="2026-01-01",
    )
    assert response["alerts"] and response["blocked"]
    assert [row["campaign"] for row in response["rows"]] == ["campaign-usd7"]
    assert not response["rows"][0]["ready"]
    assert response["total"]["currency"] == "USD"
    response = operator.operations(
        "ads", store_id="immature", window=7, currency="USD", start="2026-01-19", end="2026-01-19"
    )
    assert not response["rows"][0]["ready"] and not response["total"]["mature"]
    with pytest.raises(httpx.HTTPStatusError) as denied:
        operator.login("finance_demo", "finance_demo-demo")
        operator.operations("ads", **AD)
    assert denied.value.response.status_code == 403


def test_task_permission_transition_persistence_and_receipts(tmp_path, monkeypatch):
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", str(tmp_path / "operations.sqlite3"))
    with WorkbenchApiClient() as employee:
        employee.login("ads_demo", "ads_demo-demo")
        data = employee.operations("ads", **CAMPAIGN)["rows"][0]
        assert "profit" not in data and "net" not in data and data["margin"] == "34.00%"
        fields = dict(
            **CAMPAIGN,
            owner="ads_demo",
            due="2027-01-04",
            goal="降低获客成本",
            term="white t shirt",
            request_id="same-creation",
        )
        task = employee.operations("create-task", **fields)
        assert task["status"] == "new" and task["version"] == 1
        assert employee.operations("create-task", **fields)["key"] == task["key"]
        assert len(employee.operations("tasks", **STORE)["items"]) == 1
        key = task["key"]
        args = dict(
            **STORE,
            key=key,
            version=1,
            note="下调竞价 10%",
            action="submit",
            variable="bid_change",
            cap="500.00",
            stop="获客成本超过 20 美元",
            rollback="恢复原价",
        )
        with pytest.raises(httpx.HTTPStatusError):
            employee.operations("task-action", **(args | {"cap": "5000.00"}))
        preview = employee.operations("task-action", **(args | {"action": "preview"}))
        assert preview["status"] == "preview" and preview["plan"]["cap"] == 50000
        pending = employee.operations("task-action", **args)
        assert pending["status"] == "pending" and not pending["external_write"]
        fields = dict(**STORE, key=key, version=2, note="同意", action="approve")
        with pytest.raises(httpx.HTTPStatusError) as forbidden:
            employee.operations("task-action", **fields)
        assert forbidden.value.response.status_code == 403
        with pytest.raises(httpx.HTTPStatusError):
            employee.operations(
                "task-action", **(fields | {"action": "execute", "reference": "ABCD"})
            )
    with WorkbenchApiClient() as manager:
        manager.login("ops_demo", "ops_demo-demo")
        item = manager.operations("tasks", **STORE)["items"][0]
        assert item["status"] == "pending" and item["can_approve"]
        result = manager.operations("task-action", **fields)
        assert result["status"] == "approved"
        with pytest.raises(httpx.HTTPStatusError):
            manager.operations("task-action", **fields)
    with WorkbenchApiClient() as employee:
        employee.login("ads_demo", "ads_demo-demo")
        command = dict(**STORE, key=key, version=3, action="execute", note="按计划手动调整")
        with pytest.raises(httpx.HTTPStatusError):
            employee.operations("task-action", **command)
        receipt = employee.operations("task-action", **command, reference="ADS-R1")
        assert receipt["status"] == "observing" and receipt["reference"] == "ADS-R1"
        with pytest.raises(httpx.HTTPStatusError):
            employee.operations(
                "task-action",
                **STORE,
                key=key,
                version=4,
                action="review",
                verdict="retain",
                note="观察期未完成",
            )
        assert "profit" not in employee.operations("tasks", **STORE)["items"][0]["baseline"]


def test_check_only_task_allows_conclusion_without_adjustment(operator):
    task = operator.operations(
        "create-task",
        **CAMPAIGN,
        owner="ops_demo",
        due="2027-01-04",
        goal="核查非品牌词",
        request_id="just-investigate",
    )
    result = operator.operations(
        "task-action",
        **STORE,
        key=task["key"],
        version=1,
        action="conclude",
        note="已交商品运营核查商品详情页",
    )
    assert result["status"] == "closed"
    assert not result["external_write"]


def test_management_reconciles_both_views_and_has_no_write_access():
    with WorkbenchApiClient(None) as api:
        api.login("owner_demo", "owner_demo-demo")
        catalog = api.operations("catalog")
        assert not catalog["advertising"] and not catalog["finance"]
        view = api.operations("management", **CURRENT, window=7)
        assert view["effects"] == {"net": 100000, "cost": -50000, "fees": -20000, "ad": -90000}
        assert sum(view["effects"].values()) == view["total"]["delta"] == -60000
        assert sum(row["delta"] for row in view["products"]) == -60000
        assert view["rate_gap"] == "-4.73" and view["rate_change"] == "-7.73"
        assert view["cash"]["unresolved"] == 12000
        assert view["cash"]["received"] == 914000
        assert view["ads"]["rows"][0]["cost_per_order"] == "20.00"
        assert view["ads"]["rows"][0]["nonbrand"]["acos"] == "75.00%"
        assert any(line["order_no"] == "US-1842" for line in view["lines"])
        assert api.operations("management", **GOLDEN, window=7)["effects"] == {}
        for endpoint, payload in [
            ("profit", CURRENT),
            ("tasks", {"store_id": "US-DEMO"}),
            ("statements", {"store_id": "US-DEMO", "month": "2026-12"}),
            ("ads", dict(**CURRENT, window=7, currency="USD")),
        ]:
            with pytest.raises(httpx.HTTPStatusError) as denied:
                api.operations(endpoint, **payload)
            assert denied.value.response.status_code == 403


@pytest.mark.parametrize(
    ("actor", "jobs"), [("finance_demo", {"loss", "settlement"}), ("ads_demo", {"spend"})]
)
def test_personal_work_items_are_scoped_to_jobs(actor, jobs):
    with WorkbenchApiClient(None) as api:
        api.login(actor, actor + "-demo")
        inbox = api.operations("inbox")
        assert {item["kind"] for item in inbox["items"]} == jobs
        assert all(item["fields"]["store_id"] == "US-DEMO" for item in inbox["items"])
        assert inbox["sample"]
        if actor == "ads_demo":
            assert all(
                not shop["months"] and not shop["has_orders"]
                for shop in api.operations("catalog")["stores"]
            )
        with pytest.raises(httpx.HTTPStatusError) as e:
            api.operations("management", **CURRENT, window=7)
        assert e.value.response.status_code == 403


def _imported(monkeypatch, tmp_path, shop):
    shop["access"] = ["ops_demo", "owner_demo", "finance_demo", "ads_demo"]
    path = tmp_path / "operations.json"
    path.write_text(json.dumps({"stores": [shop]}))
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))
    return path


def test_eur_profit_statement_and_refund_history_survive_restart(tmp_path, monkeypatch):
    shop = json.loads(BOOK.read_text())["stores"][0]
    shop["currency"] = "EUR"
    shop["approval_fx"] = dict(
        rate="8", day=shop["as_of"], source="bank", base_currency="EUR", quote_currency="CNY"
    )
    for order in shop["orders"]:
        order["cogs_local"] = order.pop("cogs_usd")
    _imported(monkeypatch, tmp_path, shop)
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", str(tmp_path / "journal.sqlite3"))
    with WorkbenchApiClient() as api:
        api.login("finance_demo", "finance_demo-demo")
        report = api.operations("profit", **CURRENT)
        assert report["total"]["profit"] == 190000
        assert report["total"]["cost"] > 0
        assert report["lines"]
        for line in report["lines"]:
            bridge = line["bridge"]
            assert bridge["currency"] == "EUR"
            assert bridge["cogs_converted"] is not None
            assert bridge["cogs_converted"]["currency"] == "EUR"
        bill = api.operations("statements", **DEC)
        assert bill["received"] == 914000
        assert {i["currency"] for i in bill["issues"]} == {"EUR"}
        for inspection in (None, "I-42"):
            decision = api.operations(
                "refund",
                **STORE,
                line="US-1842-TEE-WH-M",
                refund_type="damaged",
                inspection_record_id=inspection,
                inventory_disposal_record_id="D-42",
            )
            assert decision["adjusted_net_cost"]["currency"] == "EUR"
    with WorkbenchApiClient() as api:
        api.login("finance_demo", "finance_demo-demo")
        result = api.operations("profit", **CURRENT, orders=["US-1842"])
        events = result["lines"][0]["refund_verifications"]
        assert [e["version"] for e in events] == [1, 2]
        assert events[0]["missing_evidence"] == ["inspection_record_id"]
        assert events[1]["inspection_record_id"] == "I-42"
        assert events[1]["actor"] == "finance_demo"
        assert all(events[1][k] == v for k, v in decision.items())
        assert not events[1]["auto_reversed"]


def test_workbench_financial_explanation_and_hypotheses(operator):
    single = operator.operations(
        "explain", **CURRENT, orders=["US-1842"], evidence_refs=["receipt"]
    )
    assert single["subject_id"] == "US-1842"
    assert single["evidence_refs"] == ["receipt"]
    summary = operator.operations("explain", **CURRENT, month=DEC["month"])
    assert summary["subject_id"] == "multi_sku" and "1900.00 USD" in summary["summary"]
    pack = operator.operations("hypotheses", **DEC, finance_owner="复核人")
    assert pack["finance_confirmation_required"]
    assert not any(pack[k] for k in ("ledger_modified", "refund_altered", "dispute_auto_filed"))
    assert {h["finance_owner"] for h in pack["hypotheses"]} == {"复核人"}
    operator.login("owner_demo", "owner_demo-demo")
    for endpoint, body in (("explain", CURRENT), ("hypotheses", DEC)):
        with pytest.raises(httpx.HTTPStatusError) as denied:
            operator.operations(endpoint, **body)
        assert denied.value.response.status_code == 403


def test_shared_fees_round_once_before_order_and_product_filters(tmp_path, monkeypatch):
    sample = json.loads(BOOK.read_text())["stores"][0]
    lines = sorted(
        (r for r in sample["orders"] if r["order_no"] == "US-1843"), key=lambda r: r["id"]
    )
    for r in lines:
        r.pop("ad_fee", None)
    sample["shared_fees"] = [
        {
            "reference": "ADS-01",
            "field": "ad_fee",
            "amount": "9.99",
            "basis": "平台点击明细",
            "weights": {r["id"]: 1 for r in reversed(lines)},
        }
    ]
    path = _imported(monkeypatch, tmp_path, sample)
    with WorkbenchApiClient() as api:
        api.login("ops_demo", "ops_demo-demo")
        scope = dict(**CURRENT, orders=["US-1843"])
        full = api.operations("profit", **scope)
        assert full["total"]["ad"] == 999
        one = api.operations("profit", **scope, skus=[lines[0]["sku_key"]])
        assert one["total"]["ad"] == 500
        assert one["lines"][0]["allocations"][0]["reference"] == "ADS-01"
        other = api.operations("profit", **scope, skus=[lines[1]["sku_key"]])
        assert other["total"]["ad"] == 499
        assert not api.operations("ads", **CAMPAIGN)["rows"][0]["matched"]
        lines[1]["ad_fee"] = "4.99"
        path.write_text(json.dumps({"stores": [sample]}))
        with pytest.raises(httpx.HTTPStatusError) as conflict:
            api.operations("catalog")
        assert conflict.value.response.status_code == 503


def test_ad_ready_cannot_bypass_missing_expected_campaign_by_filter(tmp_path, monkeypatch):
    sample = json.loads(BOOK.read_text())["stores"][0]
    sample["expected_campaigns"].append("missing")
    _imported(monkeypatch, tmp_path, sample)
    with WorkbenchApiClient() as api:
        api.login("ops_demo", "ops_demo-demo")
        report = api.operations("ads", **CAMPAIGN)
        assert report["alerts"] and not report["rows"][0]["ready"]
        assert report["rows"][0]["cap"] is None
        assert not any(i["kind"] == "spend" for i in api.operations("inbox")["items"])


def test_ledger_changes_require_fresh_review_and_a_lock_preserves_history(tmp_path, monkeypatch):
    shop = json.loads(BOOK.read_text())["stores"][0]
    path = _imported(monkeypatch, tmp_path, shop)
    adjustment = dict(
        **DEC,
        version=0,
        note="补扣仓储费",
        reference="F-142",
        effective="2026-12-16",
        amount="-3.50",
        kind="fee_adjustment",
    )
    with WorkbenchApiClient(None) as api:
        api.login("finance_demo", "finance_demo-demo")
        initial = api.operations("statements", **DEC)
        issue = next(i for i in initial["issues"] if i["difference"] == 8000)
        old = api.operations("month", **adjustment, action="preview")
        shop["batches"][0]["actual"][1]["amount"] = "120"
        path.write_text(json.dumps({"stores": [shop]}))
        with pytest.raises(httpx.HTTPStatusError) as stale:
            api.operations(
                "resolve",
                **DEC,
                version=0,
                key=issue["key"],
                source=issue["source"],
                owner="finance_demo",
                note="原始凭据",
                action="normal",
                reference="W-CHECK",
                due="2026-12-30",
            )
        assert stale.value.response.status_code == 409
        with pytest.raises(httpx.HTTPStatusError) as stale:
            api.operations("month", **adjustment, action="save", basis=old["basis"])
        assert stale.value.response.status_code == 409
        preview = api.operations("month", **adjustment, action="preview")
        api.operations("month", **adjustment, action="save", basis=preview["basis"])
        assert not preview["complete"]

        # Import a full month, including corrected settlement rows and one updated order.
        shop.update(as_of="2027-01-02", coverage_to="2026-12-31")
        shop["orders"][0]["gross_sales"] = "2100"
        for batch in shop["batches"]:
            batch["actual"] = [
                line | {"record_id": "B-" + line["record_id"]} for line in batch["expected"]
            ]
        path.write_text(json.dumps({"stores": [shop]}))
        bill = api.operations("statements", **DEC)
        assert bill["changed"] and bill["count"] == 0
        review = dict(**DEC, kind="review", version=1, note="复核历史调整及新增明细")
        fresh = api.operations("month", **review, action="preview")
        assert fresh["complete"]
        assert (fresh["before"], fresh["after"]) == (449650, 449650)
        assert fresh["carried"] == -350 and fresh["base"] == 450000
        api.operations("month", **review, action="save", basis=fresh["basis"])
        monkeypatch.setattr(operations_api, "_today", lambda: date(2027, 1, 2))
        lock = dict(**DEC, action="lock", version=2, note="已核对账期", basis=fresh["basis"])
        api.operations("month", **lock)
        scope = dict(**STORE, start="2026-12-01", end="2026-12-31")
        report = api.operations("profit", **scope)
        assert report["total"]["profit"] == 450000
        assert report["total"]["adjustment_delta"] == -350
        assert report["total"]["adjusted_profit"] == 449650
        assert report["month_end_adjustments"]["items"][0]["locked"] is True
        api.login("owner_demo", "owner_demo-demo")
        view = api.operations("management", **scope)
        assert view["month_end_adjustments"] == report["month_end_adjustments"]
        api.login("finance_demo", "finance_demo-demo")
        shop["orders"][0]["gross_sales"] = "2101"
        path.write_text(json.dumps({"stores": [shop]}))
        final = api.operations("statements", **DEC)
        assert final["locked"] and final["changed"]
        assert [v["after"] for v in final["snapshots"]] == [439650, 449650, 449650]
        with pytest.raises(httpx.HTTPStatusError):
            api.operations("month", **(review | {"version": 3}), action="preview")


def test_zero_adjustments_do_not_manufacture_monthly_versions(operator):
    for kind, amount in [("fee_adjustment", "0.00"), ("refund", "5.00")]:
        with pytest.raises(httpx.HTTPStatusError):
            operator.operations(
                "month",
                **DEC,
                action="preview",
                version=0,
                kind=kind,
                amount=amount,
                reference="Z-1",
                effective="2026-12-16",
                note="应拒绝",
            )
    result = operator.operations(
        "month",
        **DEC,
        action="preview",
        version=0,
        kind="review",
        note="无调整项",
    )
    assert (result["before"], result["after"]) == (440000, 440000)


def test_rejected_plan_can_be_revised_and_reviewed_from_a_later_import(tmp_path, monkeypatch):
    shop = json.loads(BOOK.read_text())["stores"][0]
    path = _imported(monkeypatch, tmp_path, shop)
    monkeypatch.setattr(operations_api, "_today", lambda: date(2026, 12, 23))
    with WorkbenchApiClient(None) as api:
        api.login("ads_demo", "ads_demo-demo")
        task = api.operations(
            "create-task",
            **AD,
            sku="TEE-RD-S",
            campaign="campaign-B",
            owner="ads_demo",
            due="2026-12-24",
            goal="控制获客成本",
            request_id="review",
        )
        target = dict(**STORE, key=task["key"])
        proposal = dict(
            action="submit",
            variable="bid_change",
            cap="500",
            stop="超过每单 20 美元",
            rollback="恢复原价",
            note="调整出价",
        )
        first = api.operations("task-action", **target, **proposal, version=1)
        assert first["status"] == "pending"
        api.login("ops_demo", "ops_demo-demo")
        rejected = api.operations(
            "task-action",
            **target,
            version=2,
            action="reject",
            note="降低上限",
        )
        assert rejected["status"] == "rejected"
        api.login("ads_demo", "ads_demo-demo")
        with pytest.raises(httpx.HTTPStatusError):
            api.operations(
                "task-action",
                **target,
                action="execute",
                version=3,
                reference="ADS-1",
                note="未获批",
            )
        proposal.update(cap="300", note="竞价下调 5%")
        revised = api.operations("task-action", **target, version=3, **proposal)
        assert revised["status"] == "pending"
        assert revised["plan"]["id"] != first["plan"]["id"]
        api.login("ops_demo", "ops_demo-demo")
        result = api.operations(
            "task-action",
            **target,
            version=4,
            action="approve",
            note="按修订版执行",
        )
        assert result["status"] == "approved"
        api.login("ads_demo", "ads_demo-demo")
        started = api.operations(
            "task-action",
            **target,
            action="execute",
            version=5,
            reference="ADS-2",
            note="已按修订版调整",
        )
        assert (started["observe_until"], started["due"]) == ("2026-12-29", "2027-01-05")
        decision = dict(
            **target,
            version=6,
            action="review",
            note="获客成本上升，恢复竞价",
            verdict="rollback",
            promotions=["节日活动"],
        )
        with pytest.raises(httpx.HTTPStatusError):
            api.operations("task-action", **decision)
        monkeypatch.setattr(operations_api, "_today", lambda: date(2027, 1, 6))
        with pytest.raises(httpx.HTTPStatusError):
            api.operations("task-action", **decision)

        # Same shop and seven-day window. The new export only contains the observation week.
        shop.update(
            as_of="2027-01-06",
            coverage_from="2026-12-23",
            coverage_to="2026-12-29",
            start="2026-12-23",
            end="2026-12-29",
            shared_fees=[],
        )
        for key in ("ads", "orders"):
            shop[key] = [v for v in shop[key] if v["business_date"] < CURRENT["start"]]
            for row in shop[key]:
                day = date.fromisoformat(row["business_date"])
                row["business_date"] = (day + timedelta(days=22)).isoformat()
        path.write_text(json.dumps({"stores": [shop]}))
        assert api.operations("inbox")["items"][0]["kind"] == "review"
        reviewed = api.operations("task-action", **decision)
        assert reviewed["status"] == "reviewed"
        assert reviewed["interference"] and reviewed["verdict"] == "rollback"
        assert "profit" not in reviewed["after"] and "profit" not in reviewed["baseline"]
        api.login("owner_demo", "owner_demo-demo")
        view = api.operations("management", **STORE, start=shop["start"], end=shop["end"], window=7)
        closed = view["tasks"][0]
        assert (closed["baseline"]["profit"], closed["after"]["profit"]) == (210000, 190000)
        assert [event["action"] for event in closed["history"]] == [
            "create",
            "submit",
            "reject",
            "submit",
            "approve",
            "execute",
            "review",
        ]
        assert not closed["external_write"]

        # Even when the next extract drops ads completely, stored task evidence must remain.
        for field in ("ads", "plans", "targets", "expected_campaigns"):
            shop.pop(field, None)
        path.write_text(json.dumps({"stores": [shop]}))
        api.login("ads_demo", "ads_demo-demo")
        stores = api.operations("catalog")["stores"]
        assert len(stores) == 1 and stores[0]["has_tasks"] and not stores[0]["has_ads"]
        assert api.operations("tasks", **STORE)["items"][0]["verdict"] == "rollback"


def test_price_volume_discount_and_returns_reconcile_per_sku(operator: WorkbenchApiClient):
    overview = operator.operations("management", **CURRENT, window=7)
    ledger = operator.operations("profit", **CURRENT)
    for data in (overview, ledger):
        rows = {r["sku"]: r for r in data["products"]}
        assert rows["TEE-WH-M"]["sales_change"] == {
            "units": 100000,
            "price": 40000,
            "discount": -20000,
            "refund": -20000,
        }
        for r in data["products"]:
            assert sum(r["sales_change"].values()) == r["net"] - r["previous"]["net"]
    unique = operator.operations("profit", **CURRENT, orders=["US-1843"])
    assert all(r["sales_change"] is None for r in unique["products"])


def test_pending_plan_rechecks_evidence_and_keeps_rejection_possible(tmp_path, monkeypatch):
    shop = json.loads(BOOK.read_text())["stores"][0]
    path = _imported(monkeypatch, tmp_path, shop)
    with WorkbenchApiClient(None) as api:
        api.login("ads_demo", "ads_demo-demo")
        task = api.operations(
            "create-task",
            **CAMPAIGN,
            owner="ads_demo",
            due="2027-01-05",
            goal="核对获客成本",
            request_id="check-before-approval",
        )
        key = dict(**STORE, key=task["key"])
        api.operations(
            "task-action",
            **key,
            version=1,
            action="submit",
            note="下调竞价",
            variable="bid_change",
            cap="200",
            stop="每单超 20 美元",
            rollback="恢复原竞价",
        )
        api.login("ops_demo", "ops_demo-demo")
        fact = next(
            r
            for r in shop["ads"]
            if r["sku"] == CAMPAIGN["sku"] and r["business_date"] >= CAMPAIGN["start"]
        )
        fact["attributed_sales_cents"] -= 1000
        path.write_text(json.dumps({"stores": [shop]}))
        with pytest.raises(httpx.HTTPStatusError) as conflict:
            api.operations("task-action", **key, version=2, action="approve", note="核准")
        assert conflict.value.response.status_code == 409
        pending = api.operations("tasks", **STORE)["items"][0]
        assert pending["status"] == "pending" and pending["version"] == 2
        assert pending["baseline"]["sales"] == 380000 and pending["basis_changed"]
        rejected = api.operations(
            "task-action", **key, version=2, action="reject", note="重新核对更新后的归因销售"
        )
        assert rejected["status"] == "rejected" and len(rejected["history"]) == 3


def test_campaign_filter_preserves_full_spend_and_reports_unconfirmed_stock(tmp_path, monkeypatch):
    shop = json.loads(BOOK.read_text())["stores"][0]
    for fact in shop["ads"]:
        if fact["fact_id"] in {"AD-8", "AD-11"}:
            fact["campaign_id"] = "campaign-C"
    shop["expected_campaigns"].append("campaign-C")
    shop["plans"]["TEE-WH-M"].update(inventory=0, incoming=0, eta=None)
    _imported(monkeypatch, tmp_path, shop)
    with WorkbenchApiClient(None) as api:
        api.login("ops_demo", "ops_demo-demo")
        single = api.operations("ads", **CAMPAIGN)["rows"][0]
        assert single["spend"] == 120000 and single["matched"]
        assert single["margin"] == "34.00%" and single["stock"] is None
        assert "无可售库存" in single["stock_note"] and "到货" in single["stock_note"]
        product = api.operations("ads", **AD, group="sku", sku=CAMPAIGN["sku"])["rows"][0]
        assert product["spend"] == 190000 and product["profit"] == -20000
        assert product["campaigns"] == ["campaign-A", "campaign-C"]
        report = api.operations("management", **CURRENT, window=7)
        assert report["total"]["ad"] == 240000
        assert report["ads"]["rows"][0]["stock_note"] == single["stock_note"]


def test_eur_rejects_usd_before_profit_or_refund(tmp_path, monkeypatch):
    shop = json.loads(BOOK.read_text())["stores"][0]
    shop["currency"] = "EUR"
    shop["approval_fx"].update(base_currency="EUR", quote_currency="CNY")
    path = _imported(monkeypatch, tmp_path, shop)
    with pytest.raises(
        ValueError, match="USD cost requires explicit FX conversion for non-USD store"
    ):
        StoreInput.model_validate(shop).shop()
    with WorkbenchApiClient(None) as api:
        api.login("finance_demo", "finance_demo-demo")
        for endpoint, body in (
            ("profit", CURRENT),
            ("refund", dict(**STORE, line="US-1842-TEE-WH-M", refund_type="damaged")),
        ):
            with pytest.raises(httpx.HTTPStatusError) as rejected:
                api.operations(endpoint, **body)
            assert rejected.value.response.status_code == 503
        for order in shop["orders"]:
            order["cogs_local"] = order.pop("cogs_usd")
        path.write_text(json.dumps({"stores": [shop]}))
        report = api.operations("profit", **CURRENT, orders=["US-1842"])
        assert report["lines"][0]["refund_verifications"] == []


@pytest.mark.parametrize(("base", "quote", "rate"), [("EUR", "CNY", "8"), ("CNY", "EUR", "0.125")])
def test_eur_cny_cost_requires_explicit_pair(base, quote, rate):
    shop = json.loads(BOOK.read_text())["stores"][0]
    shop["currency"] = "EUR"
    for order in shop["orders"]:
        order["cogs_local"] = order.pop("cogs_usd")
    first = shop["orders"][0]
    first.pop("cogs_local")
    first["cogs_cny"] = "800"
    with pytest.raises(ValueError, match="matching historical FX"):
        StoreInput.model_validate(shop).shop()
    shop["approval_fx"].update(base_currency=base, quote_currency=quote, rate=rate)
    imported = StoreInput.model_validate(shop).shop()
    record = imported.lines[0].record
    assert (record.fx_rate.base_currency, record.fx_rate.quote_currency) == (base, quote)
    assert record.cogs_usd is None
    cost = compute_profit_bridge(record).cogs_converted
    assert (cost.currency, cost.cents) == ("EUR", 10000)
    first.update(fx_rate="7", fx_source="bank", fx_date=shop["as_of"])
    with pytest.raises(ValueError, match="matching historical FX"):
        StoreInput.model_validate(shop).shop()


def test_month_adjustments_follow_store_currency(tmp_path, monkeypatch):
    monkeypatch.setattr(operations_api, "_today", lambda: date(2026, 12, 23))
    shop = json.loads(BOOK.read_text())["stores"][0]
    path = _imported(monkeypatch, tmp_path, shop)
    usd = path.read_text()
    adjustment = dict(
        **DEC,
        version=0,
        note="补扣仓储费",
        reference="F-142",
        effective="2026-12-16",
        amount="-3.50",
        kind="fee_adjustment",
    )
    with WorkbenchApiClient(None) as api:
        api.login("finance_demo", "finance_demo-demo")
        preview = api.operations("month", **adjustment, action="preview")
        assert preview["currency"] == "USD"
        api.operations("month", **adjustment, action="save", basis=preview["basis"])
        shop["currency"] = "EUR"
        shop["approval_fx"].update(base_currency="EUR", quote_currency="CNY")
        for order in shop["orders"]:
            order["cogs_local"] = order.pop("cogs_usd")
        path.write_text(json.dumps({"stores": [shop]}))
        for endpoint in ("profit", "management"):
            if endpoint == "management":
                api.login("owner_demo", "owner_demo-demo")
            adjustments = api.operations(endpoint, **CURRENT)["month_end_adjustments"]
            assert adjustments["delta"] == 0 and adjustments["items"] == []
            assert adjustments["adjusted_profit"] == 190000
        api.login("finance_demo", "finance_demo-demo")
        review = api.operations(
            "month", **DEC, version=1, kind="review", action="preview", note="复核"
        )
        assert review["currency"] == "EUR" and review["carried"] == 0
        path.write_text(usd)
        assert api.operations("profit", **CURRENT)["month_end_adjustments"]["delta"] == -350
