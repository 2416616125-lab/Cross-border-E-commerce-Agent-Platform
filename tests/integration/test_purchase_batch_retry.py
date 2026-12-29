"""A rejected ERP dispatch can only be replaced by a fresh, independently approved PO."""

from dataclasses import replace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from jun_commerce.domain.supply_chain.purchase_order import ERPReceipt, ERPReceiptStatus
from jun_commerce.infrastructure.erp import ERPStubAdapter
from jun_commerce.infrastructure.repositories.purchase_plans import SQLitePlanStore
from jun_commerce.interfaces.api.app import create_app

from .test_purchase_plans import (
    BASE,
    MANUAL,
    PENDING,
    PLANS,
    decide,
    execute_plan,
    login,
    resume,
    submitted,
)
from .test_supplier_compliance_maintenance import change

HALF = MANUAL | {"order_qty": 120}
LATER = HALF | {"order_date": "2026-01-02", "expected_arrival_date": "2026-01-07"}


def path(plan, number=2):
    return f"{PLANS}/{plan['plan_id']}/lines/{number}/retry"


def body(plan):
    return {"version": plan["version"], "idempotency_key": "retry-one", "reason": "重新申请"}


@pytest.fixture
def partial_plan(tmp_path, monkeypatch):
    database = str(tmp_path / "retry.db")
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", database)
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        plan = execute_plan(client, submitted(client, "split", HALF, LATER)).json()
        first, second = plan["lines"]
        for line in plan["lines"]:
            assert (
                client.post(decide(line), json={"decision": "approve"}).json()["state"]
                == "approved"
            )
        assert client.post(resume(first), json={}).json()["erp_po_no"]

        def reject(adapter, po):
            return ERPReceipt(None, ERPReceiptStatus.REJECTED, "拒单", po.idempotency_key)

        with patch.object(ERPStubAdapter, "create_purchase_order", reject):
            assert client.post(resume(second), json={}).is_success
        plan = client.get(PLANS).json()[0]
        assert plan["status"] == "partial"
        assert [row["status"] for row in plan["lines"]] == ["scheduled", "failed"]
    return database, plan


def test_retry_only_failed_batch_and_replay_after_restart(partial_plan):
    database, plan = partial_plan
    first, failed = plan["lines"]
    request = body(plan)
    with (
        TestClient(create_app()) as client,
        patch.object(ERPStubAdapter, "create_purchase_order", side_effect=AssertionError),
    ):
        client.headers.update(login(client))
        assert client.post(path(plan, 1), json=request).status_code == 409
        assert client.post(path(plan, 3), json=request).status_code == 404
        assert client.post(path(plan), json=request | {"version": 1}).status_code == 409
        response = client.post(path(plan), json=request)
        assert response.status_code == 200, response.text
        saved = response.json()
        assert saved["version"] == plan["version"] + 1
        assert saved["lines"][0] == first
        retry = saved["lines"][1]
        assert retry["attempt_no"] == 2 and retry["status"] == "pending_approval"
        assert not retry["erp_po_no"] and not retry["approved_by"]
        for field in ("run_id", "po_id", "approval_id"):
            assert retry[field] and retry[field] != failed[field]
        assert client.post(resume(failed), json={}).status_code == 409
        assert client.post(resume(retry), json={}).status_code == 403
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        assert client.post(path(plan), json=request).json() == saved
        assert len(client.get(PENDING).json()) == 1
        for number, payload in [(1, request), (2, request | {"reason": "变更"})]:
            conflict = client.post(path(plan, number), json=payload)
            assert conflict.status_code == 409
            assert conflict.json()["detail"] == "idempotency_conflict"
        assert client.post(decide(retry), json={"decision": "approve"}).is_success
        new_number = client.post(resume(retry), json={}).json()["erp_po_no"]
        assert new_number and new_number != first["erp_po_no"]
        final = client.post(path(plan), json=request).json()
        assert final["status"] == "scheduled" and final["lines"][0] == first
    store = SQLitePlanStore(database)
    try:
        record = store.read(plan["plan_id"])
        (old,) = record.attempt_history
        assert old["execution"]["order"]["po_id"] == failed["po_id"]
        assert record.executions[2].run.idempotency_key == f"plan-{record.execution_key}-2-a2"
    finally:
        store.close()


def test_live_supplier_and_reservation_checks(partial_plan):
    _, plan = partial_plan
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        supplier = BASE + "/suppliers/SUP-B/compliance"
        assert client.patch(supplier, json=change("blocked", 0)).is_success
        assert client.post(path(plan), json=body(plan)).status_code == 409
        assert client.patch(supplier, json=change("ok", 1)).is_success
        assert execute_plan(client, submitted(client, "replacement", HALF)).is_success
        assert client.post(path(plan), json=body(plan)).status_code == 409


@pytest.mark.parametrize("outcome", ["missing", "conflict", "number"])
def test_unsafe_erp_outcome_cannot_be_retried(partial_plan, outcome):
    database, plan = partial_plan
    store = SQLitePlanStore(database)
    try:
        with store.transaction():
            record = store.read(plan["plan_id"])
            state = record.executions[2]
            receipt = state.order.erp_receipt
            if outcome == "missing":
                receipt = None
            elif outcome == "conflict":
                receipt = replace(receipt, message="idempotency_conflict")
            else:
                receipt = replace(receipt, po_number="ERP-1")
            state.order = replace(state.order, erp_receipt=receipt)
            store.save(record)
    finally:
        store.close()
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        assert client.post(path(plan), json=body(plan)).status_code == 409
        assert client.get(PLANS).json()[0] == plan


@pytest.mark.usefixtures("account_database")
def test_read_only_and_ineligible_states():
    with TestClient(create_app()) as client:
        assert client.post(
            "/api/v1/admin/accounts",
            headers=login(client, "admin"),
            json={
                "username": "reader",
                "password": "reader-demo",
                "display_name": "只读",
                "granted_features": ["supply_chain:view"],
            },
        ).is_success
        reader = login(client, "reader")
        client.headers.update(login(client))
        plan = execute_plan(client, submitted(client, "states", HALF, LATER)).json()
        assert client.post(path(plan), json=body(plan), headers=reader).status_code == 403
        first, second = plan["lines"]

        def blocked(number, status):
            current = client.get(PLANS).json()[0]
            assert current["lines"][number - 1]["status"] == status
            assert client.post(path(current, number), json=body(current)).status_code == 409

        blocked(2, "pending_approval")
        assert client.post(decide(second), json={"decision": "reject"}).is_success
        blocked(2, "rejected")
        assert client.post(decide(first), json={"decision": "approve"}).is_success
        blocked(1, "approved")
        assert client.post(resume(first), json={"as_of": "2027-01-01"}).is_success
        blocked(1, "arrived")
