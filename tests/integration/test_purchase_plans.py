"""Offline document lifecycle, quote validation, authorization and restart checks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.application.procurement_v2_service import ProcurementV2Service
from jun_commerce.config import Settings
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.supply_chain.models import InTransitShipment
from jun_commerce.infrastructure.erp import ERPStubAdapter, JunCommerceERPAdapter
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container
from jun_commerce.interfaces.api.purchase_plans import plan_service

BASE = "/api/v1/procurement"
PLANS = BASE + "/plans"
PREVIEW = BASE + "/v2/plan"
PENDING = "/api/v1/approvals/pending-purchases"
LEDGER = "/api/v1/audit/ledger"
REPORT = "/api/v1/supply-chain/audit-dashboard"
QUERY = {"query": "30天 预算10万元 高利润 单位贡献利润"}
MANUAL = {
    "sku_key": "store-A_T恤_白_M",
    "supplier_id": "SUP-B",
    "order_qty": 240,
    "unit_price": {"cents": 1000, "currency": "CNY"},
    "order_date": "2026-01-01",
    "expected_arrival_date": "2026-01-06",
}
DRAFT = {"name": "一月补货", "idempotency_key": "manual", "lines": [MANUAL]}


def login(client, name="ops_demo"):
    token = client.post(
        "/api/v1/auth/login", json={"username": name, "password": name + "-demo"}
    ).json()["access_token"]
    return {"Authorization": "Bearer " + token}


def decide(line):
    return f"/api/v1/approvals/{line['approval_id']}/decide"


def resume(line):
    return f"/api/v1/supply-chain/runs/{line['run_id']}/resume"


def smart(preview, index=1):
    return {
        "name": "智能采购",
        "preview_id": preview["preview_id"],
        "option_id": preview["plans"][index]["plan_id"],
        "idempotency_key": "smart",
        "submit": True,
    }


def test_smart_selection_saves_exact_server_option_and_retries_once():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        preview = client.post(
            PREVIEW,
            json={
                "query": "30天 预算20万元 高利润 单位贡献利润",
                "scenario_id": "sales_spike_promo",
            },
        ).json()
        selected = preview["plans"][1]
        assert selected["plan_id"] != preview["recommended_plan_id"]
        assert selected["lines"][1]["order_qty"] == 1200
        body = smart(preview)
        assert client.post(PLANS, json={**body, "lines": [MANUAL]}).status_code == 422
        assert client.post(PLANS, json={**body, "option_id": "invented"}).status_code == 422
        assert client.post(PLANS, json={**body, "preview_id": "missing"}).status_code == 404
        with patch.object(ProcurementV2Service, "plan", side_effect=AssertionError):
            result = client.post(PLANS, json=body).json()
            assert client.post(PLANS, json=body).json() == result
            duplicate = client.post(PLANS, json={**body, "idempotency_key": "retry"})
            assert duplicate.json() == result
            assert client.post(PLANS, json=smart(preview, 0)).status_code == 409
        assert client.get(PLANS).json() == [result]
        assert result["status"] == "submitted" and result["source"] == "smart"
        assert result["option_id"] == selected["plan_id"]
        assert result["selected_option"] == selected
        assert result["total_cost"] == selected["total_cost"]
        for line, row in zip(result["lines"], selected["lines"], strict=True):
            for key in (
                "sku_key",
                "supplier_id",
                "order_qty",
                "order_date",
                "expected_arrival_date",
            ):
                assert line[key] == row[key]
            assert line["unit_price"]["cents"] * line["order_qty"] == row["line_cost"]["cents"]
            assert line["run_id"] is None and line["po_id"] is None
        assert client.get(PENDING).json() == []
        assert not client.app.state.container.control_plane.ledger


def test_manual_edit_submit_execute_and_reject(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "plans.db"))
    with TestClient(create_app()) as client:
        buyer = login(client, "buyer_demo")
        manager = login(client)
        catalog = client.get(BASE + "/catalog", headers=buyer).json()
        alternative = next(
            row
            for row in catalog
            if row["sku_key"] == MANUAL["sku_key"] and row["supplier_id"] == "SUP-A"
        )
        draft = client.post(PLANS, headers=buyer, json=DRAFT).json()
        assert draft["status"] == "draft" and draft["source"] == "manual"
        assert draft["created_by"] == "buyer_demo"
        path = PLANS + "/" + draft["plan_id"]
        assert client.post(path + "/execute", headers=buyer, json={"version": 1}).status_code == 409
        edited_line = {
            **MANUAL,
            "supplier_id": alternative["supplier_id"],
            "unit_price": alternative["unit_price"],
            "expected_arrival_date": "2026-01-21",
        }
        edit = {"version": 1, "name": "甲厂补货", "lines": [edited_line]}
        updated = client.post(path + "/edit", headers=buyer, json=edit).json()
        assert updated["version"] == 2 and updated["total_cost"]["cents"] == 240 * 950
        assert client.post(path + "/edit", headers=buyer, json=edit).status_code == 409
        assert client.post(path + "/submit", headers=buyer, json={"version": 1}).status_code == 409
        submitted = client.post(path + "/submit", headers=buyer, json={"version": 2}).json()
        assert submitted["status"] == "submitted"
        assert (
            client.post(path + "/edit", headers=buyer, json={**edit, "version": 3}).status_code
            == 409
        )
        with ThreadPoolExecutor(max_workers=3) as pool:
            docs = list(
                pool.map(
                    lambda _: client.post(
                        path + "/execute", headers=buyer, json={"version": 3}
                    ).json(),
                    range(3),
                )
            )
        assert docs[0] == docs[1] == docs[2]
        line = docs[0]["lines"][0]
        assert line["status"] == "pending_approval"
        (pending,) = client.get(PENDING, headers=manager).json()
        assert pending["run"]["selected_supplier_id"] == "SUP-A"
        assert pending["run"]["suggested_qty"] == 240
        reject = {"decision": "reject", "reason": "交期过长"}
        assert client.post(decide(line), json=reject, headers=buyer).status_code == 403
        assert client.post(decide(line), json=reject, headers=manager).json()["state"] == "rejected"
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        (rejected,) = client.get(PLANS).json()
        assert rejected["status"] == "rejected" and rejected["lines"][0]["detail"] == "交期过长"
        assert [row["action"] for row in rejected["history"]] == [
            "创建",
            "编辑",
            "提交",
            "执行",
            "驳回",
        ]
        assert client.get(PENDING).json() == []
        assert client.post(resume(line), json={}).json()["status"] == "rejected"
        assert client.get(PLANS).json()[0]["lines"][0]["erp_po_no"] is None


def test_two_line_approval_and_erp_recovery(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "plans.db"))
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        preview = client.post(PREVIEW, json=QUERY).json()
        plan = client.post(PLANS, json=smart(preview)).json()
        assert plan["deferred_skus"] == ["LOW"]
        execute = PLANS + "/" + plan["plan_id"] + "/execute"
        response = client.post("/api/v1/supply-chain/runs", json={})
        assert response.status_code == 200
        standalone = response.json()
        result = client.post(execute, json={"version": 1}).json()
        one, two = result["lines"]
        assert one["po_id"] != two["po_id"]
        assert one["approval_id"] != two["approval_id"]
        assert standalone["approval_id"] not in (one["approval_id"], two["approval_id"])
        assert result["status"] == "pending_approval"
        assert client.post(resume(one), json={}).status_code == 403
    with TestClient(create_app()) as client:
        manager = login(client)
        pending = client.get(PENDING, headers=manager).json()
        assert len(pending) == 3
        assert {row["run"]["approval_id"] for row in pending} == {
            standalone["approval_id"],
            one["approval_id"],
            two["approval_id"],
        }
        approve = {"decision": "approve"}
        legacy = {"X-API-Key": "procurement-manager-key"}
        assert client.post(decide(one), headers=legacy, json=approve).status_code == 403
        assert client.post(decide(one), headers=manager, json=approve).json()["state"] == "approved"
        assert client.get(PLANS, headers=manager).json()[0]["status"] == "partial"
        assert client.post(decide(two), headers=manager, json=approve).json()["state"] == "approved"
        assert client.get(PLANS, headers=manager).json()[0]["status"] == "approved"
        assert (
            client.post(resume(one), headers={"X-API-Key": "planner-key"}, json={}).status_code
            == 403
        )
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        pending = client.get(PENDING).json()
        assert [row["run"]["approval_id"] for row in pending] == [standalone["approval_id"]]
        first = client.post(resume(one), json={}).json()
        assert first["arrival_tracking"]["status"] == "scheduled"
        assert first["suggested_qty"] == one["order_qty"]
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        second = client.post(resume(two), json={}).json()
        assert second["erp_po_no"] and second["erp_po_no"] != first["erp_po_no"]
        assert client.get(PLANS).json()[0]["status"] == "scheduled"
        with patch.object(ERPStubAdapter, "create_purchase_order", side_effect=AssertionError):
            for line in (one, two):
                tracked = client.post(resume(line), json={"as_of": line["expected_arrival_date"]})
                assert tracked.json()["arrival_tracking"]["status"] == "arrived"
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        (final,) = client.get(PLANS).json()
        assert final["status"] == "arrived"
        assert all(row["approved_by"] == ["采购经理"] for row in final["lines"])
        assert client.post(execute, json={"version": 1}).json() == final
        assert client.post(execute, json={"version": 999}).status_code == 409
        assert client.post(PLANS, json=smart(preview)).json() == final
        filters = {k: one[k] for k in ("policy_version", "risk_level")}
        report = client.post(REPORT, json={**filters, "object_ref": one["po_id"]}).json()
        assert report["total_count"] == 1 and report["by_risk_level"][one["risk_level"]] == 1
        assert "record_id" not in report["records"][0]
        assert "idempotency_key" not in report["records"][0]
        assert client.get(LEDGER).status_code == 403
        next_run = client.post("/api/v1/supply-chain/runs", json={}).json()
        assert next_run["approval_id"] not in (one["approval_id"], two["approval_id"])
        records = client.get(LEDGER, headers=login(client, "maintainer")).json()
        assert all(r["record_id"] and r["idempotency_key"] for r in records)


@pytest.mark.parametrize(
    "invalid",
    [
        {"supplier_id": "SUP-NONE"},
        {"sku_key": "missing"},
        {"unit_price": {"cents": 500, "currency": "CNY"}},
        {"unit_price": {"cents": 1000, "currency": "USD"}},
        {"expected_arrival_date": "2026-01-02"},
        {"order_qty": 80},
        {"order_qty": 201},
        {"order_qty": True},
        {"order_qty": 1040},
        {"status": "approved"},
    ],
)
def test_invalid_batches_rejected(invalid):
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        body = {**DRAFT, "submit": True, "lines": [{**MANUAL, **invalid}]}
        assert client.post(PLANS, json=body).status_code == 422
        assert client.get(PLANS).json() == []


def test_aggregate_budget_duplicate_batches_and_smart_edits():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        one = {**MANUAL, "order_qty": 600}
        two = {**one, "order_date": "2026-01-02", "expected_arrival_date": "2026-01-07"}
        for lines in ([MANUAL, MANUAL], [one, two]):
            assert client.post(PLANS, json={**DRAFT, "lines": lines}).status_code == 422
        draft = client.post(PLANS, json={**DRAFT, "lines": [MANUAL, two]}).json()
        assert len(draft["lines"]) == 2 and draft["total_cost"]["cents"] == 840000
        preview = client.post(PREVIEW, json=QUERY).json()
        chosen = client.post(PLANS, json={**smart(preview), "submit": False}).json()
        edit = PLANS + "/" + chosen["plan_id"] + "/edit"
        row, other = ({k: line[k] for k in MANUAL} for line in chosen["lines"])
        body = {"name": "调整方案", "version": 1, "submit": True}
        for invalid in ([{**row, "order_qty": 610}, other], [MANUAL, other], [row]):
            assert client.post(edit, json={**body, "lines": invalid}).status_code == 422
        revised = client.post(
            edit, json={**body, "lines": [{**row, "order_qty": 500}, other]}
        ).json()
        assert revised["total_cost"]["cents"] == 9000000 and revised["status"] == "submitted"
        assert revised["selected_option"] == preview["plans"][1]
        assert "人工调整" in revised["reason"]


@pytest.mark.usefixtures("account_database")
def test_plan_roles_and_private_preview():
    with TestClient(create_app()) as client:
        manager = login(client)
        preview = client.post(PREVIEW, json=QUERY, headers=manager).json()
        assert (
            client.post(PLANS, json=smart(preview), headers=login(client, "buyer_demo")).status_code
            == 403
        )
        for headers, status in [
            ({}, 401),
            ({"X-API-Key": "planner-key"}, 403),
            (login(client, "finance_demo"), 403),
            (login(client, "maintainer"), 403),
        ]:
            assert client.get(PLANS, headers=headers).status_code == status
            assert client.post(PLANS, headers=headers, json=DRAFT).status_code == status
        admin = login(client, "admin")
        for name, permission in [("reader", "view"), ("planner", "plan")]:
            account = {
                "username": name,
                "password": name + "-demo",
                "display_name": name,
                "granted_features": ["supply_chain:" + permission],
            }
            assert (
                client.post("/api/v1/admin/accounts", headers=admin, json=account).status_code
                == 200
            )
        reader = login(client, "reader")
        assert client.get(PLANS, headers=reader).status_code == 200
        assert client.post(PLANS, headers=reader, json=DRAFT).status_code == 403
        planner = login(client, "planner")
        assert client.post(PLANS, headers=planner, json=smart(preview)).status_code == 404
        assert client.post(PLANS, headers=manager, json=smart(preview)).status_code == 200


def test_deferred_zero_quantity_is_retained_as_evidence_without_creating_po():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        infeasible = client.post(
            PREVIEW, json={"query": "30天 预算500元 高利润 单位贡献利润"}
        ).json()
        assert infeasible["status"] == "infeasible" and "preview_id" not in infeasible
        preview = client.post(PREVIEW, json={"query": "30天 预算1000元 高利润 单位贡献利润"}).json()
        plan = client.post(PLANS, json=smart(preview)).json()
        assert len(plan["selected_option"]["lines"]) == 2
        assert plan["selected_option"]["lines"][1]["order_qty"] == 0
        assert len(plan["lines"]) == 1 and plan["lines"][0]["order_qty"] == 10
        assert (
            client.post(PLANS + "/" + plan["plan_id"] + "/execute", json={"version": 1}).status_code
            == 200
        )
        (ticket,) = client.get(PENDING).json()
        assert ticket["run"]["sku_key"] == "HIGH" and ticket["run"]["suggested_qty"] == 10


@pytest.mark.usefixtures("account_database")
def test_high_risk_plan_survives_partial_approval_and_requires_all_roles(monkeypatch, tmp_path):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "approvals.db"))
    with TestClient(create_app()) as client:
        manager = login(client)
        batch = {
            **MANUAL,
            "sku_key": "HIGH",
            "supplier_id": "SUP-HIGH",
            "order_qty": 5100,
            "unit_price": {"cents": 10_000, "currency": "CNY"},
            "expected_arrival_date": "2026-01-03",
        }
        body = {**DRAFT, "submit": True, "lines": [batch]}
        plan = client.post(PLANS, json=body, headers=manager).json()
        action = PLANS + "/" + plan["plan_id"] + "/execute"
        result = client.post(action, headers=manager, json={"version": 1}).json()
        (line,) = result["lines"]
        assert line["risk_level"] == "high" and line["required_approvers"] == [
            "采购经理",
            "财务",
            "负责人",
        ]
        approve = {"decision": "approve"}
        assert client.post(decide(line), headers=manager, json=approve).json()["state"] == "pending"
    with TestClient(create_app()) as client:
        manager = login(client)
        assert client.get(PENDING, headers=manager).json() == []
        assert client.post(decide(line), headers=manager, json=approve).status_code == 403
        admin = login(client, "admin")
        for name, role, state in [
            ("finance_demo", "approver_finance", "pending"),
            ("buyer_demo", "approver_director", "approved"),
        ]:
            assert client.post(resume(line), headers=manager, json={}).status_code == 403
            update = {"granted_features": ["approval:decide"], "approver_roles": [role]}
            assert (
                client.post(
                    f"/api/v1/admin/accounts/{name}/features", headers=admin, json=update
                ).status_code
                == 200
            )
            approver = login(client, name)
            assert len(client.get(PENDING, headers=approver).json()) == 1
            assert (
                client.post(decide(line), headers=approver, json=approve).json()["state"] == state
            )
        assert client.post(resume(line), headers=manager, json={}).json()["erp_po_no"]
        (document,) = client.get(PLANS, headers=manager).json()
        approved_by = [ev["actor"] for ev in document["history"] if ev["action"] == "批准"]
        assert approved_by == ["ops_demo", "finance_demo", "buyer_demo"]


def test_workbench_database_opens_only_inside_lifespan(monkeypatch, tmp_path):
    from jun_commerce.config import Settings

    database = tmp_path / "workbench" / "orders.db"
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(database))
    app = create_app(research_from_env=True)
    assert not database.exists()
    settings = Settings.model_construct(llm_provider="stub")
    with patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings):
        with TestClient(app) as client:
            stored = client.post(PLANS, headers=login(client), json=DRAFT).json()
        assert database.is_file()
        with TestClient(app) as client:
            assert client.get(PLANS, headers=login(client)).json() == [stored]
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "other.db"))
    with TestClient(create_app()) as client:
        assert client.get(PLANS, headers=login(client)).json() == []


def test_execution_checks_assisted_mode_and_never_calls_another_erp():
    with TestClient(create_app()) as client:
        manager, maintainer = login(client), login(client, "maintainer")
        mode = "/api/v1/supply-chain/autonomy"
        plan = client.post(PLANS, json={**DRAFT, "submit": True}, headers=manager).json()
        action = PLANS + "/" + plan["plan_id"] + "/execute"
        assert (
            client.post(mode, json={"autonomy_level": "assisted"}, headers=maintainer).status_code
            == 200
        )
        assert client.post(action, json={"version": 1}, headers=manager).status_code == 403
        assert not client.get(PENDING, headers=manager).json()
        assert (
            client.post(mode, json={"autonomy_level": "semi_auto"}, headers=maintainer).status_code
            == 200
        )
        service = client.app.state.container.supply_chain_service
        with patch.object(service, "erp_port") as foreign:
            assert client.post(action, json={"version": 1}, headers=manager).status_code == 403
            foreign.create_purchase_order.assert_not_called()
        result = client.post(action, json={"version": 1}, headers=manager).json()
        (line,) = result["lines"]
        assert (
            client.post(decide(line), json={"decision": "approve"}, headers=manager).status_code
            == 200
        )
        with patch.object(service, "erp_port") as foreign:
            assert client.post(resume(line), json={}, headers=manager).status_code == 403
            foreign.create_purchase_order.assert_not_called()
        assert client.get(PLANS, headers=manager).json()[0]["status"] == "approved"


def test_supplier_moq_warning_follows_the_exact_quantity_into_approval():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        row = {**MANUAL, "sku_key": "TEE-RD-S", "order_qty": 72}
        body = {**DRAFT, "submit": True, "lines": [row]}
        plan = client.post(PLANS, json=body).json()
        review = plan["lines"][0]["purchase_review"]
        assert review["quantity"] == 72 and review["supplier_moq"] == 100
        assert review["reference_quantity"] == 120 and review["extra_cost"]["cents"] == 48_000
        assert plan["total_cost"]["cents"] == 72_000
        execute = PLANS + "/" + plan["plan_id"] + "/execute"
        assert client.post(execute, json={"version": 1}).status_code == 200
        (pending,) = client.get(PENDING).json()
        assert pending["run"]["purchase_review"] == review
        assert pending["run"]["suggested_qty"] == 72


def test_renaming_smart_draft_keeps_original_decision_reason():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        preview = client.post(PREVIEW, json=QUERY).json()
        draft = client.post(PLANS, json={**smart(preview), "submit": False}).json()
        lines = [{k: line[k] for k in MANUAL} for line in draft["lines"]]
        reply = client.post(
            PLANS + "/" + draft["plan_id"] + "/edit",
            json={"version": draft["version"], "name": "下一季备货", "lines": lines},
        )
        assert reply.status_code == 200
        assert reply.json()["reason"] == draft["reason"]


OVERVIEW = "/api/v1/supply-chain/overview"
REPLENISH = "/api/v1/supply-chain/replenish"
RUNS = "/api/v1/supply-chain/runs"
RED = {**MANUAL, "sku_key": "TEE-RD-S", "order_qty": 72}


def stock(client, sku=MANUAL["sku_key"]):
    return next(item for item in client.get(OVERVIEW).json() if item["sku"] == sku)


def submitted(client, key, *lines):
    response = client.post(
        PLANS, json={**DRAFT, "submit": True, "idempotency_key": key, "lines": lines}
    )
    assert response.status_code == 200
    return response.json()


def execute_plan(client, plan):
    return client.post(
        PLANS + "/" + plan["plan_id"] + "/execute", json={"version": plan["version"]}
    )


def test_pending_order_blocks_repeat_then_rejection_releases_after_restart(monkeypatch, tmp_path):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "recalculate.db"))
    with TestClient(create_app()) as client:
        client.headers.update(login(client, "buyer_demo"))
        plan = submitted(client, "first", MANUAL)
        assert stock(client)["suggested_qty"] == 240  # not yet executed
        pending = execute_plan(client, plan).json()
        assert pending["status"] == "pending_approval"
        assert execute_plan(client, plan).json() == pending
        line = pending["lines"][0]
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        preview = stock(client)
        assert preview["suggested_qty"] == 0
        assert preview["net_gap"] == "230" and preview["in_transit"] == 50
        assert preview["open_purchase_qty"] == preview["pending_approval_qty"] == 240
        assert preview["remaining_gap"] == "0" and preview["cargo_amount"] == "0.00"
        assert preview["purchase_review"] is None and preview["draft_policy"] is None
        repeat = {**DRAFT, "idempotency_key": "other-user", "submit": True}
        assert client.post(PLANS, json=repeat).status_code == 409
        assert len(client.get(PLANS).json()) == len(client.get(PENDING).json()) == 1
        reason = {"decision": "reject", "reason": "重新议价"}
        assert client.post(decide(line), json=reason).json()["state"] == "rejected"
        assert stock(client)["suggested_qty"] == 240  # no resume needed
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        preview = stock(client)
        assert preview["open_purchase_qty"] == preview["pending_approval_qty"] == 0
        assert preview["net_gap"] == preview["remaining_gap"] == "230"
        assert preview["suggested_qty"] == 240
        old = client.get(PLANS).json()[0]
        assert old["status"] == "rejected" and old["lines"][0]["detail"] == "重新议价"
        assert execute_plan(client, plan).json() == old
        replacement = client.post(PLANS, json=repeat).json()
        new_line = execute_plan(client, replacement).json()["lines"][0]
        assert new_line["status"] == "pending_approval" and new_line["erp_po_no"] is None
        assert all(new_line[k] != line[k] for k in ("po_id", "run_id", "approval_id"))
        assert client.get(PLANS).json()[1] == old
        assert len(client.get(PENDING).json()) == 1
        assert stock(client)["open_purchase_qty"] == 240


def test_pending_quantities_aggregate_across_batches_and_partial_rejection():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        half = {**MANUAL, "order_qty": 120}
        later = {**half, "order_date": "2026-01-02", "expected_arrival_date": "2026-01-07"}
        first = submitted(client, "multi", half, later, RED)
        lines = execute_plan(client, first).json()["lines"]
        assert stock(client)["suggested_qty"] == stock(client, RED["sku_key"])["suggested_qty"] == 0
        assert client.post(decide(lines[0]), json={"decision": "reject"}).is_success
        assert client.get(PLANS).json()[0]["status"] == "partial"
        item = stock(client)
        assert item["open_purchase_qty"] == 120 and item["remaining_gap"] == "110"
        assert item["suggested_qty"] == item["purchase_review"]["quantity"] == 120
        assert item["cargo_amount"] == "2400.00"
        assert stock(client, RED["sku_key"])["suggested_qty"] == 0
        too_much = dict(DRAFT, idempotency_key="split", submit=True, lines=[half, later])
        assert client.post(PLANS, json=too_much).status_code == 409
        supplement = submitted(client, "remaining", half)
        assert execute_plan(client, supplement).json()["status"] == "pending_approval"
        assert stock(client)["open_purchase_qty"] == 240
        assert stock(client)["suggested_qty"] == 0
        assert client.post(decide(lines[2]), json={"decision": "reject"}).is_success
        assert stock(client, RED["sku_key"])["suggested_qty"] == 72
        assert stock(client)["suggested_qty"] == 0


def test_concurrent_execution_rechecks_all_lines_before_creating_any_po():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        draft = client.post(PLANS, json=DRAFT).json()
        plans = [submitted(client, key, MANUAL) for key in ("a", "b")]
        stale = submitted(client, "stale", RED, MANUAL)
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(lambda plan: execute_plan(client, plan), plans))
        assert sorted(r.status_code for r in replies) == [200, 409]
        assert execute_plan(client, stale).status_code == 409
        path = PLANS + "/" + draft["plan_id"]
        assert client.post(path + "/submit", json={"version": 1}).status_code == 409
        edit = {"version": 1, "name": "换名", "lines": [MANUAL], "submit": True}
        assert client.post(path + "/edit", json=edit).status_code == 409
        assert len(client.get(PENDING).json()) == 1
        assert stock(client, RED["sku_key"])["suggested_qty"] == 72
        assert client.get(PLANS).json()[-1] == draft


def test_other_workbench_cannot_bypass_pending_po_by_changing_supplier(monkeypatch, tmp_path):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "shared.db"))
    with TestClient(create_app()) as first, TestClient(create_app()) as second:
        first.headers.update(login(first))
        second.headers.update(login(second, "buyer_demo"))
        other_supplier = {
            **MANUAL,
            "supplier_id": "SUP-A",
            "unit_price": {"cents": 950, "currency": "CNY"},
            "expected_arrival_date": "2026-01-21",
        }
        prior = submitted(second, "other-supplier", other_supplier)
        line = execute_plan(first, submitted(first, "first", MANUAL)).json()["lines"][0]
        assert stock(second)["pending_approval_qty"] == 240
        assert execute_plan(second, prior).status_code == 409
        quotes = second.get(BASE + "/catalog").json()
        assert {
            row["supplier_id"]: row["additional_limit"]
            for row in quotes
            if row["sku_key"] == MANUAL["sku_key"]
        } == {"SUP-A": 0, "SUP-B": 0}
        assert first.post(decide(line), json={"decision": "reject"}).is_success
        assert stock(second)["suggested_qty"] == 240
        replacement = execute_plan(second, prior).json()["lines"][0]
        assert replacement["status"] == "pending_approval"
        assert replacement["approval_id"] != line["approval_id"]
        assert stock(first)["open_purchase_qty"] == 240
    with TestClient(create_app()) as restored:
        restored.headers.update(login(restored))
        assert stock(restored)["pending_approval_qty"] == 240
        assert len(restored.get(PENDING).json()) == 1


def test_stale_approval_cannot_reopen_rejected_plan_after_replacement(monkeypatch, tmp_path):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "shared.db"))
    with TestClient(create_app()) as first:
        first.headers.update(login(first))
        line = execute_plan(first, submitted(first, "first", MANUAL)).json()["lines"][0]
        with TestClient(create_app()) as second:
            second.headers.update(login(second))
            assert first.post(decide(line), json={"decision": "reject"}).is_success
            replacement = submitted(second, "new", MANUAL)
            assert execute_plan(second, replacement).json()["status"] == "pending_approval"
            assert second.post(decide(line), json={"decision": "approve"}).status_code == 409
            assert stock(second)["open_purchase_qty"] == 240
            (active,) = second.get(PENDING).json()
            assert active["run"]["approval_id"] != line["approval_id"]
            assert first.get(PLANS).json()[-1]["status"] == "rejected"


def test_approved_and_outstanding_po_still_cover_replenishment_until_arrival():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        plan = submitted(client, "approve", MANUAL)
        line = execute_plan(client, plan).json()["lines"][0]
        assert client.post(decide(line), json={"decision": "approve"}).is_success
        assert stock(client)["pending_approval_qty"] == 0 and stock(client)["suggested_qty"] == 0
        assert client.post(resume(line), json={}).json()["erp_po_no"]
        assert stock(client)["open_purchase_qty"] == 240
        assert stock(client)["in_transit"] == 50
        assert client.post(resume(line), json={"as_of": line["expected_arrival_date"]}).is_success
        assert stock(client)["open_purchase_qty"] == 0


def test_replanned_smart_options_cover_only_new_demand_and_recheck_stale_selections():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        preview = client.post(PREVIEW, json=QUERY).json()
        stale = client.post(PREVIEW, json=QUERY).json()
        plan = client.post(PLANS, json=smart(preview)).json()
        high, low = execute_plan(client, plan).json()["lines"]
        assert (high["order_qty"], low["order_qty"]) == (600, 400)
        old = {**smart(stale), "idempotency_key": "stale"}
        assert client.post(PLANS, json=old).status_code == 409
        revised = client.post(PREVIEW, json=QUERY).json()
        for option in revised["plans"]:
            assert {r["sku_key"]: r["order_qty"] for r in option["lines"]} == {
                "HIGH": 0,
                "LOW": 200,
            }
        assert client.post(decide(high), json={"decision": "reject"}).is_success
        fresh = client.post(PREVIEW, json=QUERY).json()
        body = {**smart(fresh), "idempotency_key": "new"}
        replacement = client.post(PLANS, json=body).json()
        assert {r["sku_key"]: r["order_qty"] for r in replacement["lines"]} == {
            "HIGH": 600,
            "LOW": 200,
        }
        assert execute_plan(client, replacement).json()["status"] == "pending_approval"
        assert all(
            not row["order_qty"]
            for option in client.post(PREVIEW, json=QUERY).json()["plans"]
            for row in option["lines"]
        )


def test_smart_plan_can_buy_remainder_when_erp_order_also_appears_in_transit():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        small = {"query": "30天 预算1000元 高利润 单位贡献利润"}
        preview = client.post(PREVIEW, json=small).json()
        plan = client.post(PLANS, json=smart(preview)).json()
        (line,) = execute_plan(client, plan).json()["lines"]
        assert line["sku_key"] == "HIGH" and line["order_qty"] == 10
        assert client.post(decide(line), json={"decision": "approve"}).is_success
        receipt = client.post(resume(line), json={}).json()
        shipment = InTransitShipment(receipt["erp_po_no"], 10, date(2026, 1, 3), True)
        planner = client.app.state.container.procurement_v2_service
        facts = tuple(
            replace(row, in_transit=(shipment,)) if row.sku_key == "HIGH" else row
            for row in planner._port.facts
        )
        with patch.object(planner, "_port", replace(planner._port, facts=facts)):
            current = client.post(PREVIEW, json=QUERY).json()
            high = next(row for row in current["plans"][1]["lines"] if row["sku_key"] == "HIGH")
            assert high["order_qty"] == 590 and high["open_purchase_qty"] == 0
            body = {**smart(current), "idempotency_key": "rest"}
            next_plan = client.post(PLANS, json=body)
            assert next_plan.status_code == 200
            assert execute_plan(client, next_plan.json()).json()["status"] == "pending_approval"


def test_standalone_draft_does_not_freeze_preview_or_bypass_new_purchase():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        assert client.post(REPLENISH, json={}).json()["suggested_qty"] == 240
        draft = client.post(RUNS, json={"idempotency_key": "started-early"}).json()
        assert not draft["po_id"]
        assert client.post(decide(draft), json={"decision": "approve"}).is_success
        document = submitted(client, "batch", MANUAL)
        (line,) = execute_plan(client, document).json()["lines"]
        result = stock(client)
        assert result["suggested_qty"] == 0 and result["stop_reason"] is None
        assert client.post(resume(draft), json={}).status_code == 409
        count = len(client.get(PENDING).json())
        current = client.post(REPLENISH, json={}).json()
        assert current["suggested_qty"] == 0 and not current["requires_approval"]
        assert current["stop_reason"] is None
        run = client.post(RUNS, json={"idempotency_key": "repeat"}).json()
        assert run["suggested_qty"] == 0 and run["approval_id"] is None
        assert len(client.get(PENDING).json()) == count
        assert client.post(decide(line), json={"decision": "reject"}).is_success
        assert stock(client)["suggested_qty"] == 240
        replacement = client.post(resume(draft), json={}).json()
        assert replacement["po_id"] and replacement["suggested_qty"] == 240


def test_standalone_po_also_reserves_stock_until_rejection_without_resume():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        request = {"sku": RED["sku_key"], "idempotency_key": "standalone"}
        draft = client.post(RUNS, json=request).json()
        assert client.post(decide(draft), json={"decision": "approve"}).is_success
        line = client.post(resume(draft), json={}).json()
        assert line["po_id"] and line["status"] == "pending_approval"
        assert client.post(RUNS, json=request).json() == line
        assert stock(client, RED["sku_key"])["suggested_qty"] == 0
        body = {**DRAFT, "lines": [RED], "submit": True}
        assert client.post(PLANS, json=body).status_code == 409
        assert client.post(decide(line), json={"decision": "reject"}).is_success
        assert stock(client, RED["sku_key"])["suggested_qty"] == 72
        assert client.post(PLANS, json=body).is_success


def test_withdrawal_survives_restart_preserves_terms_and_rechecks_submission(monkeypatch, tmp_path):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "withdraw.db"))
    with TestClient(create_app()) as client:
        user = login(client, "buyer_demo")
        body = {**DRAFT, "submit": True, "purpose": "节日备货", "budget_cents": 250_000}
        assert (
            client.post(PLANS, headers=user, json=body | {"budget_cents": 239_999}).status_code
            == 422
        )
        plan = client.post(PLANS, headers=user, json=body).json()
        assert plan["purpose"] == "节日备货" and plan["budget"]["cents"] == 250_000
        path = PLANS + "/" + plan["plan_id"]
        req = {"version": 1, "reason": "调整到货时间"}
        assert client.post(path + "/withdraw", json=req).status_code == 401
        assert (
            client.post(
                path + "/withdraw", json=req, headers=login(client, "finance_demo")
            ).status_code
            == 403
        )
        client.headers.update(user)
        assert client.post(path + "/withdraw", json={"version": 2}).status_code == 409
        rec = client.post(path + "/withdraw", json=req).json()
        assert rec["version"] == 2 and rec["status"] == "withdrawn"
        assert [x["status"] for x in rec["lines"]] == ["withdrawn"]
        assert rec["history"][-1]["detail"] == req["reason"]
        assert rec["history"][-1]["actor"] == "buyer_demo"
        assert client.post(path + "/withdraw", json=req).status_code == 409
        assert client.post(path + "/execute", json={"version": 2}).status_code == 409
        assert not client.app.state.container.control_plane.ledger
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        assert client.get(PLANS).json() == [rec]
        assert client.get(PENDING).json() == []
        assert client.post(path + "/submit", json={"version": 1}).status_code == 409
        bad = {"name": "新交期", "version": 2, "budget_cents": 10}
        assert client.post(path + "/edit", json=bad).status_code == 422
        edit = client.post(path + "/edit", json=bad | {"budget_cents": 300000}).json()
        assert edit["status"] == "withdrawn" and edit["purpose"] == plan["purpose"]
        other = submitted(client, "replacement", MANUAL)
        line = execute_plan(client, other).json()["lines"][0]
        assert client.post(path + "/submit", json={"version": 3}).status_code == 409
        assert client.post(
            decide(line), json={"decision": "reject", "reason": "保留原单"}
        ).is_success
        fresh = client.post(path + "/submit", json={"version": 3}).json()
        assert fresh["plan_id"] == plan["plan_id"] and fresh["status"] == "submitted"
        assert fresh["budget"]["cents"] == 300000 and fresh["name"] == "新交期"
        assert [h["action"] for h in fresh["history"]] == [
            "创建",
            "提交",
            "撤回",
            "编辑",
            "重新发起",
        ]
        assert fresh["lines"][0]["status"] == "submitted"
        assert client.get(PENDING).json() == []
        pending = execute_plan(client, fresh).json()
        assert (
            client.post(path + "/withdraw", json={"version": pending["version"]}).status_code == 409
        )
        assert len(client.get(PENDING).json()) == 1


def test_withdraw_racing_execution_leaves_one_consistent_outcome():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        plan = submitted(client, "race", MANUAL)
        path = PLANS + "/" + plan["plan_id"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(
                pool.map(
                    lambda action: client.post(path + "/" + action, json={"version": 1}),
                    ["execute", "withdraw"],
                )
            )
        assert sorted(r.status_code for r in responses) == [200, 409]
        (stored,) = client.get(PLANS).json()
        assert stored["status"] in {"pending_approval", "withdrawn"}
        assert len(client.get(PENDING).json()) == int(stored["status"] == "pending_approval")
        assert stored["version"] == 2 and len(stored["history"]) == 3


def test_smart_plan_withdrawal_preserves_original_budget_and_option():
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        preview = client.post(PREVIEW, json=QUERY).json()
        form = smart(preview)
        assert client.post(PLANS, json=form | {"budget_cents": 1}).status_code == 422
        doc = client.post(PLANS, json=form).json()
        path = PLANS + "/" + doc["plan_id"]
        assert client.post(path + "/withdraw", json={"version": 1}).is_success
        assert (
            client.post(
                path + "/edit", json={"version": 2, "name": "篡改", "budget_cents": 1}
            ).status_code
            == 422
        )
        restored = client.post(path + "/submit", json={"version": 2}).json()
        assert restored["selected_option"] == doc["selected_option"]
        assert restored["budget"] == doc["budget"]
        assert execute_plan(client, restored).is_success


def test_workbench_initialization_failure_closes_plans_and_restores_container():
    from jun_commerce.config import Settings

    app = create_app(research_from_env=True)
    offline = app.state.container
    settings = Settings.model_construct(llm_provider="stub")
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        patch("jun_commerce.interfaces.api.app.plan_service") as purchase_factory,
        patch(
            "jun_commerce.interfaces.api.app.journal",
            side_effect=RuntimeError("journal unavailable"),
        ),
        pytest.raises(RuntimeError, match="journal unavailable"),
        TestClient(app),
    ):
        pytest.fail("Startup should fail")
    purchase_factory.return_value.store.close.assert_called_once_with()
    assert app.state.container is offline


def test_sqlite_preview_cross_worker_and_restart(monkeypatch, tmp_path):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "preview.db"))
    with TestClient(create_app()) as first, TestClient(create_app()) as second:
        first.headers.update(login(first))
        second.headers.update(login(second))
        body = smart(first.post(PREVIEW, json=QUERY).json())
        plan = second.post(PLANS, json=body)
        assert plan.is_success
    with TestClient(create_app()) as restarted:
        assert restarted.post(PLANS, json=body, headers=login(restarted)).json() == plan.json()


def _purchase_container(http):
    if not http:
        return build_default_container()
    return build_default_container(
        Settings.model_construct(
            llm_provider="stub",
            erp_mode="http",
            erp_base_url="https://erp.invalid/demo",
            erp_app_id="sample",
            erp_app_secret=SecretStr("sample"),
        )
    )


def _confirm_imported(plans, sku, expected):
    service = plans.service
    erp = service.erp_port
    quote = next(q for q in plans.catalog().quotes if q.sku_key == sku)
    with plans.replenishing(sku, sku):
        run = service.submit_plan_line(
            key=sku,
            actor_role=Role.PLANNER,
            sku_key=sku,
            supplier_id=quote.supplier_id,
            qty=60,
            unit_price=quote.unit_price,
            order_date=date(2026, 12, 26),
            eta=date(2027, 1, 3),
            rationale="补货",
            purchase_review=service.preview_purchase(sku, quote, 60, quote.carton, Role.PLANNER),
        )
    with plans.tracking(None, approval_id=run.approval_id, action="批准"):
        service.approve_purchase_order(run.po_id, Role.APPROVER_MANAGER)
    assert erp.snapshot_state() == (0, {})
    with (
        patch.object(
            plans.store, "save_standalone_execution", side_effect=RuntimeError("save failed")
        ),
        pytest.raises(RuntimeError, match="save failed"),
        plans.tracking(None, run_id=run.run_id, action="执行"),
    ):
        assert service.resume_run(run.run_id, actor_role=Role.PLANNER).erp_po_no == expected
    assert erp.snapshot_state() == (0, {})
    assert service.get_checkpoint(run.run_id) == run
    with plans.tracking(None, run_id=run.run_id, action="执行"):
        done = service.resume_run(run.run_id, actor_role=Role.PLANNER)
        assert done.erp_po_no == expected
    erp.restore_state((0, {}))
    plans.sync()
    assert erp.snapshot_state()[1][sku][1].po_number == expected
    return done


@pytest.mark.parametrize("first_http", [True, False])
def test_switch_erp_and_restore_imported_stock(tmp_path, monkeypatch, first_http):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "switch.db"))
    container = _purchase_container(True)
    plans = plan_service(container)
    try:
        assert not container.supply_cases and not plans.catalog().quotes
        sample = plans.store.stock()
        assert sample.source == "模拟 ERP"
        plans.store.import_stock(sample.model_copy(update={"source": "ERP 接口"}))
    finally:
        plans.store.close()

    numbers = {True: "LOCAL-PO-000001", False: "PO-2026-0001"}
    runs = {}
    for http, sku in [(first_http, "MSE-WL-BK"), (not first_http, "MSE-WL-WH")]:
        container = _purchase_container(http)
        original = container.supply_chain_service
        plans = plan_service(container)
        try:
            assert plans.service is not original
            if http:
                assert {q.stock_source for q in plans.catalog().quotes} == {"ERP 接口"}
            for previous in runs.values():
                assert plans.service.get_checkpoint(previous.run_id) == previous
                assert plans.open_purchases()[previous.sku_key][0].erp_po_no == previous.erp_po_no
            with patch.object(
                JunCommerceERPAdapter,
                "list_suppliers",
                return_value={"items": [{"supplier_id": "ERP-01A"}, {"supplier_id": "ERP-01B"}]},
            ) as suppliers:
                runs[http] = _confirm_imported(plans, sku, numbers[http])
                assert suppliers.call_count == (2 if http else 0)
        finally:
            plans.store.close()

    for http, run in runs.items():
        plans = plan_service(_purchase_container(http))
        try:
            assert len(plans.open_purchases()) == 2
            seq, orders = plans.service.erp_port.snapshot_state()
            assert seq == 1 and set(orders) == {run.idempotency_key}
            assert orders[run.idempotency_key][1].po_number == numbers[http]
        finally:
            plans.store.close()

    plans = plan_service(_purchase_container(False))
    try:
        entry = plans.store.standalone_executions()[0]
        entry.order = replace(
            entry.order, erp_receipt=replace(entry.order.erp_receipt, po_number="EXT-999")
        )
        entry.run = replace(
            entry.run,
            erp_po_no="EXT-999",
            arrival_tracking=replace(entry.run.arrival_tracking, erp_po_no="EXT-999"),
        )
        plans.store.save_standalone_execution(entry)
    finally:
        plans.store.close()
    for http in (True, False):
        with pytest.raises(ValueError, match="Foreign ERP confirmation"):
            plan_service(_purchase_container(http))
