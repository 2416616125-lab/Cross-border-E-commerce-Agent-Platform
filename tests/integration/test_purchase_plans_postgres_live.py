"""Plan transactions in a private PostgreSQL schema."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from jun_commerce.application.purchase_plans import CreatePlan, PlanNotFoundError
from jun_commerce.config import AccountSettings
from jun_commerce.infrastructure.repositories.purchase_plans import PostgresPlanStore
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container, runtime_accounts
from jun_commerce.interfaces.api.purchase_plans import plan_service

from .test_purchase_plans import (
    DRAFT,
    MANUAL,
    PENDING,
    PLANS,
    QUERY,
    RED,
    RUNS,
    decide,
    execute_plan,
    login,
    resume,
    stock,
    submitted,
)

pytestmark = pytest.mark.usefixtures("account_database")


@pytest.fixture(autouse=True)
def postgres(account_database, monkeypatch):
    monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB")


def test_workers_reserve_once():
    with TestClient(create_app()) as left, TestClient(create_app()) as right:
        clients = [left, right]
        for client in clients:
            client.headers.update(login(client))
        barrier = Barrier(2)

        def run(index):
            client = clients[index]
            plan = submitted(client, str(index), MANUAL)
            barrier.wait(timeout=15)
            return execute_plan(client, plan)

        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(run, range(2)))
        assert sorted(reply.status_code for reply in replies) == [200, 409]
        for client in clients:
            assert stock(client)["open_purchase_qty"] == 240
            assert len(client.get(PENDING).json()) == 1


def test_worker_preview_owner_and_replay():
    accounts = runtime_accounts("embedded")
    _, owner = accounts.login("ops_demo", "ops_demo-demo")
    container = build_default_container()
    left, right = plan_service(container), plan_service(build_default_container())
    assert isinstance(left.store, PostgresPlanStore)
    preview = container.procurement_v2_service.plan(**QUERY)
    token = left.remember(owner, preview)
    body = CreatePlan(
        name="智能采购",
        idempotency_key="preview",
        preview_id=token,
        option_id=preview.plans[1].plan_id,
        submit=True,
    )
    with pytest.raises(PlanNotFoundError):
        right.create(replace(owner, account_id="other"), body)
    created = right.create(owner, body)
    assert created.selected_option == preview.plans[1]
    assert left.create(owner, body) == created


def test_restart_approval_execution_and_stock_replacement():
    with TestClient(create_app()) as left, TestClient(create_app()) as right:
        for client in (left, right):
            client.headers.update(login(client))
        plan = submitted(left, "manual", MANUAL)
        assert right.post(PLANS, json={**DRAFT, "submit": True}).json() == plan
        assert right.post(PLANS, json={**DRAFT, "submit": True, "name": "其他"}).status_code == 409
        line = execute_plan(left, plan).json()["lines"][0]
        assert right.post(decide(line), json={"decision": "approve"}).is_success
    store = PostgresPlanStore(AccountSettings().required_database().get_secret_value())
    snapshot = store.stock()
    replacement = snapshot.model_copy(update={"products": list(reversed(snapshot.products))})
    store.import_stock(replacement)
    assert store.stock() == replacement
    with TestClient(create_app()) as restarted:
        restarted.headers.update(login(restarted))
        assert restarted.get(PLANS).json()[0]["status"] == "approved"
        receipt = restarted.post(resume(line), json={}).json()["erp_po_no"]
        assert receipt
    with TestClient(create_app()) as again:
        again.headers.update(login(again))
        assert again.post(resume(line), json={}).json()["erp_po_no"] == receipt
        assert again.get(PLANS).json()[0]["lines"][0]["erp_po_no"] == receipt


def test_standalone_reserves_across_live_workers():
    with TestClient(create_app()) as left, TestClient(create_app()) as right:
        for client in (left, right):
            client.headers.update(login(client))
        prior = submitted(right, "prior", RED)
        request = {"sku": RED["sku_key"], "idempotency_key": "standalone"}
        draft = left.post(RUNS, json=request).json()
        assert left.post(decide(draft), json={"decision": "approve"}).is_success
        line = left.post(resume(draft), json={}).json()
        assert line["po_id"] and line["status"] == "pending_approval"
        assert stock(right, RED["sku_key"])["suggested_qty"] == 0
        assert right.post(PLANS, json={**DRAFT, "lines": [RED], "submit": True}).status_code == 409
        assert execute_plan(right, prior).status_code == 409
        assert right.post(RUNS, json=request).json() == line
        assert right.post(decide(line), json={"decision": "approve"}).is_success
        number = left.post(resume(line), json={}).json()["erp_po_no"]
        assert number and right.post(resume(line), json={}).json()["erp_po_no"] == number
        assert stock(right, RED["sku_key"])["open_purchase_qty"] == 72
        assert execute_plan(right, prior).status_code == 409


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_original_worker_reconciles_other_worker_decision(decision):
    with TestClient(create_app()) as left, TestClient(create_app()) as right:
        for client in (left, right):
            client.headers.update(login(client))
        line = execute_plan(left, submitted(left, "initial", MANUAL)).json()["lines"][0]
        assert right.post(decide(line), json={"decision": decision}).is_success
        result = left.post(resume(line), json={}).json()
        if decision == "approve":
            assert result["erp_po_no"]
            assert right.post(resume(line), json={}).json()["erp_po_no"] == result["erp_po_no"]
        else:
            assert result["status"] == "rejected" and not result.get("erp_po_no")
            assert left.post(decide(line), json={"decision": "approve"}).status_code == 409
            assert right.get(PLANS).json()[0]["status"] == "rejected"
            assert stock(left)["open_purchase_qty"] == 0


def test_draft_and_manual_approvals_are_separate_across_workers():
    with TestClient(create_app()) as left, TestClient(create_app()) as right:
        for client in (left, right):
            client.headers.update(login(client))
        sku = RED["sku_key"]
        draft = left.post(RUNS, json={"sku": sku, "idempotency_key": "red-draft"}).json()
        assert draft["approval_id"] and not draft["po_id"]
        assert stock(right, sku)["open_purchase_qty"] == 0
        line = execute_plan(right, submitted(right, "manual", MANUAL)).json()["lines"][0]
        assert line["approval_id"] != draft["approval_id"]
        approved = right.post(decide(draft), json={"decision": "approve"}).json()
        assert approved["state"] == "approved" and approved["approval_id"] == draft["approval_id"]
        assert right.get(PLANS).json()[0]["status"] == "pending_approval"
        assert [entry["run"]["approval_id"] for entry in right.get(PENDING).json()] == [
            line["approval_id"]
        ]
        assert stock(left, sku)["open_purchase_qty"] == 0
        po = left.post(resume(draft), json={}).json()
        assert po["po_id"] and po["approval_id"] not in (draft["approval_id"], line["approval_id"])
        assert stock(right, sku)["open_purchase_qty"] == RED["order_qty"]
        assert right.post(decide(draft), json={"decision": "reject"}).status_code == 409
        assert right.get(PLANS).json()[0]["status"] == "pending_approval"


def test_failed_decision_rolls_back_worker_and_allows_retry(monkeypatch):
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        client.headers.update(login(client))
        line = execute_plan(client, submitted(client, "manual", MANUAL)).json()["lines"][0]
        service = client.app.state.container.supply_chain_service
        ticket = line["approval_id"]
        pending = service.control_plane.get_approval(ticket)
        order = service.po_repo.get(line["po_id"])
        assert pending.state.value == "pending"
        assert order.status.value == "pending_approval"
        invalid = {"decision": "reject", "reason": "bad\x00reason"}
        assert client.post(decide(line), json=invalid).status_code == 422
        assert service.control_plane.get_approval(ticket) == pending
        assert service.po_repo.get(line["po_id"]) == order
        writes = []

        def fail(store, record):
            writes.append(record.document.status)
            raise RuntimeError("db write failed")

        with monkeypatch.context() as fault:
            fault.setattr(PostgresPlanStore, "save", fail)
            response = client.post(decide(line), json={"decision": "reject", "reason": "retry"})
            assert response.status_code == 500 and writes == ["rejected"]
        assert service.control_plane.get_approval(ticket) == pending
        assert service.po_repo.get(line["po_id"]) == order
        assert client.get(PENDING).json()[0]["run"]["approval_id"] == ticket
        assert client.post(decide(line), json={"decision": "approve"}).json()["state"] == "approved"
        assert client.post(resume(line), json={}).json()["erp_po_no"]
