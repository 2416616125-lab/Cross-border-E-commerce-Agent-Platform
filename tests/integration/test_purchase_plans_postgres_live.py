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
