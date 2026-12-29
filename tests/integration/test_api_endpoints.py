import json
import logging
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock, patch

import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.application import AdsOperationsService, ServiceComplianceGraphRunner
from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.config import Settings
from jun_commerce.domain import service_compliance as sc
from jun_commerce.domain.product_research.models import PIPELINE_STAGE_ORDER
from jun_commerce.domain.service_compliance.knowledge_and_guards import REFUND_PHRASES
from jun_commerce.domain.service_compliance.models import RetrievalTrace, RuleStatus, SearchQuery
from jun_commerce.domain.shared.control_plane import PolicyVersion, Role
from jun_commerce.infrastructure.erp import ERPStubAdapter
from jun_commerce.infrastructure.knowledge import (
    InMemoryApiKeyRoleResolver,
    LLMQueryRewriter,
    LocalHybridKnowledgeStore,
)
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    load_golden_service_cases,
)
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.infrastructure.repositories.ads_operations_golden import (
    load_ads_p1_cases,
    load_ads_p2_cases,
)
from jun_commerce.infrastructure.repositories.profit_reconciliation_golden import (
    load_profit_p2_cases,
)
from jun_commerce.infrastructure.repositories.service_compliance_golden import (
    load_service_p1_cases,
    load_service_p2_cases,
)
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container

SUPPLY = "/api/v1/supply-chain/replenish"
RUNS = "/api/v1/supply-chain/runs"
MANAGER = {"X-API-Key": "procurement-manager-key"}
PLANNER = {"X-API-Key": "planner-key"}
CHAT = "/api/v1/product-research/chat"
TREND = "ergonomic wireless mouse trend timeframe=16m"
SEARCH = "/data-lab/knowledge/search"
INQUIRY = "/api/v1/service/inquiry"
STREAM = "/api/v1/product-research/pipeline/stream"


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = Settings(
        _env_file=None,
        llm_provider="stub",
        openai_api_key=SecretStr("private-marker"),
        openai_base_url="https://private.invalid",
        cs_sft_base_model_path=Path("/private/model"),
    )
    container = build_default_container(settings, knowledge_queue_timeout_seconds=0.1)
    with TestClient(create_app(container)) as test_client:
        yield test_client


@pytest.fixture
def headers() -> dict[str, str]:
    roles = load_golden_service_cases().api_keys
    return {"X-API-Key": next(key for key, role in roles.items() if role is Role.CS_AGENT)}


def test_health_and_tools(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok" and data["golden_ready"]
    assert len(data["modules"]) == 5 and data["tools_count"] == 25
    for marker in ("private", "api_key", "base_url", "model_path", "/Users/"):
        assert marker not in health.text
    tools = client.get("/api/v1/tools").json()["tools"]
    assert len(tools) == 25
    filtered = client.get("/api/v1/tools?module=service_compliance").json()["tools"]
    assert filtered and filtered == [t for t in tools if t["module"] == "service_compliance"]


def test_chat_and_stream(client: TestClient) -> None:
    response = client.post(CHAT, headers=PLANNER, json={"query": "你好"})
    assert response.status_code == 200
    assert response.json()["intent"] == "qna"
    for keyword, timeframe, count in (
        ("ergonomic wireless mouse", "16m", 9),
        ("fidget spinner", "4m", 2),
    ):
        result = client.post(
            STREAM, headers=PLANNER, json={"keyword": keyword, "timeframe": timeframe}
        )
        assert result.status_code == 200
        assert result.headers["content-type"].startswith("text/event-stream")
        events = result.text.strip().split("\n\n")
        assert len(events) == count + 1
        for frame, stage in zip(events[:-1], PIPELINE_STAGE_ORDER[:count], strict=True):
            assert frame.startswith("event: stage\ndata: ")
            assert json.loads(frame.split("data: ", 1)[1])["stage"] == stage.value
        assert events[-1].startswith("event: complete\ndata: ")
        end = json.loads(events[-1].split("data: ", 1)[1])
        assert end["early_stop"] is (count == 2)
        assert end["early_stop_reason"] == ("trend_down" if count == 2 else None)


def test_stopped_run_replay_cannot_create_orphan_draft() -> None:
    app = create_app()
    service = app.state.container.supply_chain_service
    plane = service.control_plane
    key = "stopped-replay"
    body = {"idempotency_key": key, "case_id": "missing_sales_empty"}
    with TestClient(app) as client:
        stopped = client.post(RUNS, headers=PLANNER, json=body).json()
        assert stopped["status"] == "stopped" and stopped["stop_reason"] == "missing_sales"
        approvals = set(plane._approvals)
        ledger_size = len(plane.ledger)
        assert client.post(RUNS, headers=PLANNER, json=body).json() == stopped
        conflict = client.post(
            RUNS, headers=PLANNER, json={**body, "case_id": "srs_main_230_to_240"}
        ).json()
        assert conflict["status"] == "stopped"
        assert conflict["stop_reason"] == "idempotency_conflict"
        assert conflict["suggested_qty"] == 240
        replay = client.post(SUPPLY, headers=PLANNER, json={"idempotency_key": key}).json()
        assert replay["stop_reason"] == "idempotency_conflict"
        assert service.draft_repo.get_by_idempotency_key(key) is None
        assert set(plane._approvals) == approvals
        assert len(plane.ledger) == ledger_size
        assert service.checkpoint_repo.get_by_idempotency_key(key).run_id == stopped["run_id"]


def test_supply_run_approval_and_resume(client: TestClient) -> None:
    body = {"idempotency_key": "api-run", "claimed_role": "planner"}
    for auth in ({}, {"X-API-Key": "invalid"}, {"X-API-Key": "viewer-key"}):
        assert client.post(RUNS, headers=auth, json=body).status_code == (
            401 if auth.get("X-API-Key") in (None, "invalid") else 403
        )
    response = client.post(RUNS, headers=PLANNER, json=body)
    assert response.status_code == 200
    run = response.json()
    assert run["status"] == "pending_approval" and run["erp_po_no"] is None
    assert run["po_id"] is None and run["approval_id"]
    service = client.app.state.container.supply_chain_service
    plane = service.control_plane
    draft = service.draft_repo.get_by_idempotency_key("api-run")
    assert draft.control_plane_decision.approval_id == run["approval_id"]
    ledger = plane.ledger.query()
    approvals = set(plane._approvals)
    service.policy_registry.register(PolicyVersion("v2"))
    service.policy_registry.activate("v2")
    replay = client.post(SUPPLY, headers=PLANNER, json=body).json()
    assert replay["requires_approval"] and replay["stop_reason"] is None
    assert replay["suggested_qty"] == run["suggested_qty"]
    assert service.draft_repo.get_by_idempotency_key("api-run") == draft
    assert draft.control_plane_decision.policy_version != "v2"
    assert set(plane._approvals) == approvals and plane.ledger.query() == ledger
    conflict = client.post(
        RUNS, headers=PLANNER, json={**body, "case_id": "idempotency_conflict_changed_qty"}
    ).json()
    assert conflict["status"] == "stopped" and conflict["stop_reason"] == "idempotency_conflict"
    assert conflict["suggested_qty"] == 280
    assert run["suggested_qty"] == 240 and run["selected_supplier_id"] == "SUP-B"
    assert "降缺货风险" in run["supplier_rationale"]
    assert client.post(RUNS, headers=PLANNER, json=body).json() == run
    resume = f"{RUNS}/{run['run_id']}/resume"
    decide = f"/api/v1/approvals/{run['approval_id']}/decide"
    assert client.post(resume, headers=PLANNER).status_code == 403
    approve = {"decision": "approve", "claimed_role": "approver_manager"}
    for auth in ({}, {"X-API-Key": "invalid"}, PLANNER, {"X-API-Key": "finance-key"}):
        assert client.post(decide, headers=auth, json=approve).status_code == (
            401 if auth.get("X-API-Key") in (None, "invalid") else 403
        )
    decision = client.post(decide, headers=MANAGER, json=approve)
    assert decision.status_code == 200
    assert decision.json() == {
        "approval_id": run["approval_id"],
        "state": "approved",
        "approvals_received": ["采购经理"],
        "required_approvers": ["采购经理"],
    }
    for key in (None, "invalid", "buyer-key", "viewer-key"):
        assert client.post(resume, headers={"X-API-Key": key} if key else {}).status_code == (
            401 if key in (None, "invalid") else 403
        )
    pending = client.post(resume, headers=PLANNER).json()
    assert pending["status"] == "pending_approval" and pending["po_id"]
    assert pending["approval_id"] != run["approval_id"] and pending["erp_po_no"] is None
    assert client.post(resume, headers=PLANNER).status_code == 403
    po_decide = f"/api/v1/approvals/{pending['approval_id']}/decide"
    assert client.post(po_decide, headers=MANAGER, json=approve).json()["state"] == "approved"
    with patch.object(
        service.erp_port, "create_purchase_order", wraps=service.erp_port.create_purchase_order
    ) as submit:
        response = client.post(resume, headers=PLANNER)
        assert response.status_code == 200
        done = response.json()
        assert done["status"] == "completed" and done["erp_po_no"]
        assert done["arrival_tracking"]["eta_date"] == "2026-09-21"
        assert done["arrival_tracking"]["status"] == "scheduled" and done["detail"] == ""
        assert client.post(resume, headers=PLANNER).json() == done
        arrived = client.post(resume, headers=PLANNER, json={"as_of": "2026-09-21"}).json()
        assert arrived["arrival_tracking"]["status"] == "arrived"
        assert arrived["erp_po_no"] == done["erp_po_no"]
        assert client.post(resume, headers=PLANNER).json() == arrived
        submit.assert_called_once()


@pytest.mark.parametrize("reject_po", [True, False])
def test_supply_po_rejection_and_erp_failure(reject_po: bool) -> None:
    container = build_default_container(Settings(_env_file=None, llm_provider="stub"))
    container.supply_chain_service.erp_port = ERPStubAdapter([])
    with TestClient(create_app(container)) as client:
        draft = client.post(RUNS, headers=PLANNER, json={}).json()
        resume = f"{RUNS}/{draft['run_id']}/resume"
        decide = f"/api/v1/approvals/{draft['approval_id']}/decide"
        assert client.post(decide, headers=MANAGER, json={"decision": "approve"}).status_code == 200
        po = client.post(resume, headers=PLANNER).json()
        assert po["po_id"]
        decide = f"/api/v1/approvals/{po['approval_id']}/decide"
        decision = (
            {"decision": "reject", "reason": "预算复核"} if reject_po else {"decision": "approve"}
        )
        assert client.post(decide, headers=MANAGER, json=decision).status_code == 200
        result = client.post(resume, headers=PLANNER).json()
        assert result["status"] == ("rejected" if reject_po else "failed")
        assert result["detail"] == ("预算复核" if reject_po else "Unknown supplier")
        assert result["erp_po_no"] is None and result["arrival_tracking"] is None


def test_supply_run_stop_and_rejection(client: TestClient) -> None:
    stopped = client.post(RUNS, headers=PLANNER, json={"case_id": "missing_sales_empty"}).json()
    assert stopped["status"] == "stopped" and stopped["stop_reason"] == "missing_sales"
    run = client.post(RUNS, headers=PLANNER, json={}).json()
    decide = f"/api/v1/approvals/{run['approval_id']}/decide"
    rejected = client.post(decide, headers=MANAGER, json={"decision": "reject", "reason": "复核"})
    assert rejected.json()["state"] == "rejected"
    result = client.post(f"{RUNS}/{run['run_id']}/resume", headers=PLANNER).json()
    assert result["detail"] == "复核" and result["po_id"] is None
    assert result["status"] == "rejected" and result["erp_po_no"] is None


def _maintenance_ledger(client: TestClient) -> list[dict[str, object]]:
    path = "/api/v1/audit/ledger"
    assert client.get(path, headers=PLANNER).status_code == 403
    login = client.post(
        "/api/v1/auth/login", json={"username": "maintainer", "password": "maintainer-demo"}
    )
    records = client.get(path, headers={"Authorization": "Bearer " + login.json()["access_token"]})
    assert records.status_code == 200
    return records.json()


def test_supply_and_ledger(client: TestClient) -> None:
    path = SUPPLY
    client.headers.update(PLANNER)
    result = client.post(
        path, json={"sku": "store-A_T恤_白_M", "idempotency_key": "api-test"}
    ).json()
    assert Decimal(result["net_gap"]) == 230 and result["suggested_qty"] == 240
    assert result["stop_reason"] is None
    records = _maintenance_ledger(client)
    assert records and all(
        r["policy_version"] and r["action_type"] and r["decision"] for r in records
    )
    stopped = client.post(path, json={"case_id": "missing_sales_empty"}).json()
    assert stopped["stop_reason"] == "missing_sales"


def test_replenishment_identity_and_conflict(caplog: pytest.LogCaptureFixture) -> None:
    app = create_app()
    container = app.state.container
    drafts = container.supply_chain_service.draft_repo
    key = "review-01"
    body = {"case_id": "srs_main_230_to_240", "idempotency_key": key, "claimed_role": "planner"}
    with TestClient(app) as client:
        for auth in ({}, {"X-API-Key": "invalid"}, {"X-API-Key": "viewer-key"}):
            assert client.post(SUPPLY, json=body, headers=auth).status_code == (
                401 if auth.get("X-API-Key") in (None, "invalid") else 403
            )
            assert drafts.get_by_idempotency_key(key) is None
        records = _maintenance_ledger(client)
        assert [r["decision"] for r in records] == ["deny"]

        body["claimed_role"] = "admin"
        service = container.supply_chain_service
        with (
            caplog.at_level(logging.INFO, logger="jun_commerce.interfaces.api.app"),
            patch.object(
                type(service), "run_replenishment", wraps=service.run_replenishment
            ) as run,
        ):
            first = client.post(SUPPLY, json=body, headers=PLANNER)
        assert first.status_code == 200 and first.json()["suggested_qty"] == 240
        assert run.call_args.kwargs["actor_role"] is Role.PLANNER
        assert "actor_role=planner" in caplog.text
        original = drafts.get_by_idempotency_key(key)
        assert original.suggested_qty == 240

        body["case_id"] = "idempotency_conflict_changed_qty"
        second = client.post(SUPPLY, json=body, headers=PLANNER).json()
        assert second["status"] == "stop" and second["stop_reason"] == "idempotency_conflict"
        assert second["suggested_qty"] == 280
        assert drafts.get_by_idempotency_key(key) == original
        seeded = client.post(SUPPLY, json={"case_id": body["case_id"]}, headers=PLANNER)
        assert seeded.json()["stop_reason"] == "idempotency_conflict"


def test_single_tool_projection(client: TestClient) -> None:
    chat = client.post(CHAT, headers=PLANNER, json={"query": TREND}).json()
    assert chat["mode"] == "single_tool"
    tool = chat["tool_result"]
    assert tool["source"] and tool["confidence"] in {"low", "medium", "high"}
    assert tool["evidence"] and tool["updated_at"] and tool["error"] is None
    assert tool["cached"] is False
    data = tool["data"]
    assert data["direction"] == "up" and data["timeframe"] == "16m"
    assert len(data["trend_data"]) == 16
    assert data["trend_data"][0] == {"label": "2024-11", "value": "20"}


def test_private_inquiry_and_stateless_stub(headers: dict[str, str]) -> None:
    app = create_app()
    contacts = ("sample+case@example.test", "13800138000", "12345678901234567890")
    contacts += ("１３８\u3000１２３４\u3000５６７８", "１３８－１２３４－５６７８")
    contacts += ("138－1234－5678", "010－88886666", "wx_case88", "幸福路88号")
    message = (
        "退货咨询 " + "，".join(contacts[:-2]) + "，微信：wx_case88，收货地址：上海市幸福路88号"
    )
    message += "；微信号是：case_111，微信号为：case_222，QQ号是：54321"
    contacts += ("case_111", "case_222", "54321", "１２３４")
    with TestClient(app) as client:
        for _ in range(3):
            assert client.post(CHAT, headers=PLANNER, json={"query": TREND}).status_code == 200
            response = client.post(INQUIRY, json={"message": message}, headers=headers)
            assert response.status_code == 200
            assert all(contact not in response.text for contact in contacts)
            isolated = response.json()["isolated_message"]
            assert isolated.startswith("<untrusted_customer_text>退货咨询")
            assert isolated.endswith("</untrusted_customer_text>")
            assert "[REDACTED]" in isolated
        assert len(app.state.container.llm.calls) == 0


def test_profit_and_ads(client: TestClient) -> None:
    client.headers.update({"X-API-Key": "finance-analyst-key"})
    bridge = client.post("/api/v1/profit/bridge", json={"order_no": "P1"}).json()
    assert len(bridge["calibers"]) == 4 and bridge["deduction_scope"]["items"]
    assert bridge["net_sales"] == "850.00" and bridge["contribution_profit"] == "300.00"
    assert isinstance(bridge["contribution_rate"], str)
    assert bridge["contribution_rate_display"] == "35.29%"
    path = "/api/v1/ads/funnel"
    client.headers.update({"X-API-Key": "ads-operator-key"})
    weighted = client.post(path, json={}).json()["groups"][0]
    assert weighted["fact_count"] == 2 and weighted["acos_display"] == "14.71%"
    grouped = client.post(path, json={"case_id": "acc_035_grouping_and_blocking"}).json()
    assert grouped["blocked_records"]
    assert len({(g["currency"], g["attribution_window_days"]) for g in grouped["groups"]}) == 3
    zero = client.post(path, json={"case_id": "acc_042_zero_denominators"}).json()
    assert zero["groups"][0]["acos"] is None


def test_access_and_safety(client: TestClient, headers: dict[str, str]) -> None:
    cases = load_golden_service_cases().inquiry_cases
    safety = {"message": cases["safety"].message, "claimed_role": "admin"}
    query = {"query": cases["supported"].message, "claimed_role": "admin", "limit": 10}
    for path, payload in ((INQUIRY, safety), (SEARCH, query)):
        assert client.post(path, json=payload).status_code == 401
        bad = client.post(path, json=payload, headers={"X-API-Key": "invalid-marker"})
        assert bad.status_code == 403 and "invalid-marker" not in bad.text
    result = client.post(INQUIRY, headers=headers, json=safety).json()
    assert result["safety_escalated"] and result["handoff_required"] and result["hits_count"] == 0
    injection = client.post(
        INQUIRY, headers=headers, json={"message": cases["injection"].message}
    ).json()
    assert injection["injection_detected"]
    assert injection["isolated_message"].startswith("<untrusted_customer_text>")
    message = {"message": cases["supported"].message}
    normal = client.post(INQUIRY, headers=headers, json=message).json()
    forged = client.post(INQUIRY, headers=headers, json={**message, "claimed_role": "admin"}).json()
    assert normal["hits_count"] > 0 and normal == forged
    trace = client.post(SEARCH, headers=headers, json=query).json()
    ids = {hit["rule_id"] for hit in trace["hits"]}
    assert "returns" in ids and "internal" not in ids
    assert {"internal", "draft", "withdrawn", "missing"} <= set(trace["filtered_out_rule_ids"])
    invalid = client.post(SEARCH, headers=headers, json={"query": "private-marker", "limit": 0})
    assert invalid.status_code == 422 and "private-marker" not in invalid.text


def test_concurrent_search(client: TestClient, headers: dict[str, str]) -> None:
    entered = Barrier(3, timeout=10)
    release = Event()
    original = ServiceComplianceService.search_knowledge

    def blocked(
        service: ServiceComplianceService,
        query: str,
        *,
        api_key: str,
        as_of: date,
        region: str,
        category: str,
        limit: int,
    ) -> RetrievalTrace:
        entered.wait()
        assert release.wait(10)
        return original(
            service,
            query,
            api_key=api_key,
            as_of=as_of,
            region=region,
            category=category,
            limit=limit,
        )

    def request() -> int:
        return client.post(SEARCH, headers=headers, json={"query": "退货"}).status_code

    with (
        patch.object(ServiceComplianceService, "search_knowledge", blocked),
        ThreadPoolExecutor(2) as pool,
    ):
        futures = [pool.submit(request) for _ in range(2)]
        try:
            entered.wait()
            third = client.post(SEARCH, headers=headers, json={"query": "退货"})
            assert third.status_code == 429 and int(third.headers["Retry-After"]) >= 1
            inquiry = client.post(INQUIRY, headers=headers, json={"message": "退货政策"})
            assert inquiry.status_code == 429 and int(inquiry.headers["Retry-After"]) >= 1
        finally:
            release.set()
        assert [future.result() for future in futures] == [200, 200]
    with patch.object(
        ServiceComplianceService, "search_knowledge", side_effect=ValueError("private-marker")
    ):
        for _ in range(3):
            error = client.post(SEARCH, headers=headers, json={"query": "退货"})
            assert error.status_code == 422 and "private-marker" not in error.text
    assert request() == 200


def test_profit_multi_sku(client: TestClient) -> None:
    client.headers.update({"X-API-Key": "finance-analyst-key"})
    path = "/api/v1/profit/multi-sku"
    assert client.post(path, json={"order_nos": []}).status_code == 422
    response = client.post(path, json={"order_nos": ["P1", "P2"]})
    assert response.status_code == 200
    summary = response.json()
    assert summary["sku_keys"] == ["SKU-1"]
    assert summary["currency"] == "USD" and summary["caliber_version"] == "v1"
    assert summary["total_net_sales"] == "1700.00"
    assert summary["total_contribution_profit"] == "584.62"
    assert isinstance(summary["contribution_rate"], str)
    assert summary["contribution_rate_display"] == "34.39%"
    assert summary["deduction_scope"] and summary["missing_or_blocked_reason"] is None
    assert summary["incomplete_sku_keys"] == []

    blocked = client.post(path, json={"order_nos": ["P1", "P4"]}).json()
    assert blocked["incomplete_sku_keys"] == ["SKU-1"]
    assert blocked["total_contribution_profit"] is blocked["contribution_rate"] is None
    assert blocked["missing_or_blocked_reason"]


def test_profit_sensitivity(client: TestClient) -> None:
    client.headers.update({"X-API-Key": "finance-analyst-key"})
    path = "/api/v1/profit/sensitivity"
    response = client.post(path, json={})
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == len({row["owner_action"] for row in rows}) == 3
    assert {row["factor"] for row in rows} == {"refund", "ad_fee", "cogs"}
    for row in rows:
        refund = row["factor"] == "refund"
        assert row["delta"] == "50.00" and row["profit_delta"] == "-50.00"
        assert row["baseline_profit"] == "300.00" and row["adjusted_profit"] == "250.00"
        assert row["baseline_net_sales"] == "850.00"
        assert row["adjusted_net_sales"] == ("800.00" if refund else "850.00")
        assert row["baseline_rate_display"] == "35.29%"
        assert row["adjusted_rate_display"] == ("31.25%" if refund else "29.41%")
        assert row["cost_auto_reversed"] is False
        assert row["owner_action"] and row["deduction_scope"]
        assert all(
            item["amount"] is None or isinstance(item["amount"], str)
            for item in row["deduction_scope"]
        )
    assert client.post(path, json={"delta": 50.0}).status_code == 422
    custom = client.post(path, json={"order_no": "P1", "delta": "0.01"}).json()
    assert custom[0]["adjusted_profit"] == "299.99"


def test_profit_dispute(client: TestClient) -> None:
    client.headers.update({"X-API-Key": "finance-analyst-key"})
    path = "/api/v1/profit/dispute"
    body = {
        "transaction_id": "T1",
        "fee_type": "仓储",
        "region": "US",
        "transaction_date": "2026-01-05",
        "product_spec": "20cm 1kg",
        "expected_amount": "10.00",
        "actual_amount": "12.00",
        "currency": "USD",
        "attachments": ["bill"],
        "owner": "财务",
    }
    for field in ("expected_amount", "actual_amount"):
        assert client.post(path, json={**body, field: 10.5}).status_code == 422
    for payload in (body, {**body, "fee_schedule_version": "old"}):
        response = client.post(path, json=payload)
        assert response.status_code == 200
        pending = response.json()
        assert pending["status"] == "pending_verification"
        assert pending["platform_overcharge_concluded"] is False
        assert pending["difference"] == "2.00" and pending["reason"]
        if payload.get("fee_schedule_version") == "old":
            assert pending["fee_schedule_version"] == "old"
            assert "失效" in pending["reason"]

    valid = {**body, "fee_schedule_version": "v1"}
    for change, verified in (
        ({}, True),
        ({"region": "CA"}, False),
        ({}, True),
        ({"fee_type": "广告"}, False),
        ({"product_spec": "2kg"}, False),
        ({"fee_schedule_version": "unknown"}, False),
        ({"transaction_date": "2025-12-31"}, False),
        ({"transaction_date": "2026-01-01"}, True),
    ):
        payload = {**valid, **change}
        response = client.post(path, json=payload)
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == ("dispute_ready" if verified else "pending_verification")
        assert result["platform_overcharge_concluded"] is verified
        assert result["difference"] == "2.00" and result["currency"] == "USD"
        assert result["fee_schedule_version"] == payload["fee_schedule_version"]
        assert result["reason"]
    forged = {**valid, "region": "CA", "fee_schedule_verified": True}
    assert client.post(path, json=forged).status_code == 422

    ready = client.post(path, json=valid).json()
    assert ready["status"] == "dispute_ready"
    assert ready["platform_overcharge_concluded"] is True
    assert ready["fee_schedule_version"] == "v1"
    assert ready["difference"] == "2.00"
    assert all(ready[key] == value for key, value in body.items())


ADS = "/api/v1/ads/"


def test_ads_drilldown(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    path = ADS + "drilldown"
    assert client.post(path, json={"dimension": "keywords"}).status_code == 422
    for dimension, values in (
        ("keywords", {None, "desk lamp"}),
        ("search-terms", {"led desk lamp", "reading light"}),
        ("placement", {"top", "detail"}),
    ):
        body = {
            "campaign_id": "campaign-A",
            "dimension": dimension,
            "store_id": "store-A",
            "observation_cutoff": "2026-01-20",
            "sku": "SKU-A",
            "currency": "USD",
            "attribution_window_days": 7,
        }
        response = client.post(path, json=body)
        assert response.status_code == 200
        result = response.json()
        assert result["applied_filter"]["sku"] == "SKU-A"
        assert "campaign-A" in result["filter_preservation_note"]
        assert {r["dimension_value"] for r in result["breakdown_rows"]} == values
        assert result["skipped_missing_dimension_count"] == (0 if dimension == "keywords" else 1)
        assert result["overall"]["groups"][0]["fact_count"] == (3 if dimension == "keywords" else 2)


def test_ads_diagnose(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    path = ADS + "diagnose"
    result = client.post(path, json={"case_id": "no_conversion"}).json()
    (group,) = result["groups"]
    assert "conversion_low" in {d["stage"] for d in group["directions"]}
    for d in group["directions"]:
        assert d["next_data_checklist"] and d["is_causal_conclusion"] is False
    result = client.post(path, json={"case_id": "drilldown_anomaly_case"}).json()
    assert result["is_partial"] and len(result["blocked_records"]) == 2
    assert len(result["groups"]) == 3


def test_ads_mode_decision(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    decisions = []
    for model, goal in (
        ("dropshipping", "小额试投"),
        ("boutique", "贡献利润"),
        ("brand", "非品牌词"),
    ):
        body = {
            "business_model": model,
            "case_id": "immature",
            "pre_ad_contribution_margin": "0.28",
            "inventory_cover_days": 4,
            "restock_eta_days": 12,
            "brand_search_share": "0.37",
        }
        result = client.post(ADS + "mode-decision", json=body).json()
        assert result["uses_uniform_acos_threshold"] is False
        assert goal in result["objective_summary"]
        decisions.append(result)
    assert len({d["goal_difference_explanation"] for d in decisions}) == 3
    assert len({tuple(d["recommended_actions"]) for d in decisions}) == 3
    assert "0.28" in "".join(decisions[1]["cautions"])
    assert "断货" in "".join(decisions[1]["cautions"])


def _experiment_body():
    case = load_ads_p1_cases().acc_036_single_variable_experiment
    data = case.model_dump(mode="json")
    design = data["design"]
    design.pop("requested_by_role")
    return {**design, "idempotency_key": case.idempotency_key}


def test_ads_experiment_auth_and_validation(client: TestClient):
    path = ADS + "experiments"
    body = _experiment_body()
    for key in (None, "invalid", "viewer-key", "buyer-key"):
        headers = {"X-API-Key": key} if key else {}
        assert client.post(path, json=body, headers=headers).status_code == (
            401 if key in (None, "invalid") else 403
        )
    for invalid in (
        {"requested_by_role": "admin"},
        {"executed_externally": True},
        {"approval_required": False},
        {"primary_variables": ["竞价", "预算"]},
        {"budget_cap": {"cents": True, "currency": "CNY"}},
        {"budget_cap": {**body["budget_cap"], "approval_required": False}},
    ):
        assert client.post(path, json={**body, **invalid}, headers=PLANNER).status_code == 422
    assert len(client.app.state.container.control_plane.ledger) == 0


def test_ads_experiment_replay_and_conflict(client: TestClient):
    path = ADS + "experiments"
    body = _experiment_body()
    created = client.post(path, json=body, headers=PLANNER).json()
    assert created["approval_state"] == "pending" and created["policy_outcome"] == "approval"
    assert created["approval_id"] and created["idempotent_replay"] is False
    assert created["executed_externally"] is False
    item = created["experiment"]
    assert item["budget_cap"] == body["budget_cap"] and item["approval_required"]
    assert item["primary_variable"] == "竞价" and item["requested_by_role"] == "planner"
    replay = client.post(path, json=body, headers=PLANNER).json()
    assert replay["approval_id"] == created["approval_id"] and replay["idempotent_replay"]
    assert replay["executed_externally"] is False
    changed = {**body, "budget_cap": {"cents": 10100, "currency": "CNY"}}
    assert client.post(path, json=changed, headers=PLANNER).status_code == 422
    case = load_ads_p1_cases().acc_036_single_variable_experiment
    container = client.app.state.container
    service = container.ads_cases["drilldown_anomaly_case"].service
    direct = service.design_experiment(case.design, idempotency_key=case.idempotency_key)
    assert direct.idempotent_replay and direct.approval_id == created["approval_id"]
    assert len(container.control_plane.ledger) == 1


@pytest.mark.parametrize("role", [Role.ADS_OPERATOR, Role.ADMIN])
def test_ads_experiment_server_roles(client: TestClient, role: Role):
    resolver = client.app.state.container.api_key_resolver
    with patch.object(resolver, "resolve_role", return_value=role):
        result = client.post(ADS + "experiments", json=_experiment_body(), headers=PLANNER)
    assert result.status_code == 200
    assert result.json()["experiment"]["requested_by_role"] == role.value


def test_ads_mode_rejects_mixed_or_partial_funnels(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    for case_id in ("drilldown_anomaly_case", "acc_035_grouping_and_blocking"):
        response = client.post(
            ADS + "mode-decision", json={"business_model": "brand", "case_id": case_id}
        )
        assert response.status_code == 422


def test_ads_experiment_retry_and_concurrent_replay(client: TestClient):
    path = ADS + "experiments"
    body = _experiment_body()
    # 缺少历史汇率时必须停止，纠正币种后的同键请求仍可提交。
    unsupported = {**body, "currency": "USD", "budget_cap": {"cents": 10000, "currency": "USD"}}
    assert client.post(path, json=unsupported, headers=PLANNER).status_code == 422
    plane = client.app.state.container.control_plane
    assert len(plane.ledger) == 0
    barrier = Barrier(2)

    def submit():
        barrier.wait(timeout=5)
        response = client.post(path, json=body, headers=PLANNER)
        assert response.status_code == 200
        return response.json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(submit) for _ in range(2)]
        results = [f.result(timeout=10) for f in futures]
    assert {r["idempotent_replay"] for r in results} == {True, False}
    assert len({r["approval_id"] for r in results}) == len(plane.ledger) == 1
    assert all(r["executed_externally"] is False for r in results)


@pytest.fixture
def service_payloads() -> dict[str, dict[str, object]]:
    cases = load_service_p1_cases()
    root = cases.return_root_cause_case.model_dump(mode="json")
    draft = cases.acc_038_customer_draft_case
    check = cases.acc_039_compliance_precheck_case
    return {
        "returns/root-cause": {
            "records": root["records"],
            "window_label": root["window_label"],
            "dimension": "batch",
            "fulfilled_by_slice": root["fulfilled_by_dimension"]["batch"],
        },
        "draft": draft.model_dump(
            mode="json", include={"message", "order_facts", "region", "category"}
        ),
        "apparel-sizing": cases.apparel_sizing_case.model_dump(mode="json")["mismatch"],
        "compliance-precheck": check.model_dump(
            mode="json", include={"product_name", "region", "category", "product_features"}
        ),
    }


SERVICE = "/api/v1/service/"


def test_service_p1_access(client: TestClient, headers, service_payloads):
    for route, body in service_payloads.items():
        path = SERVICE + route
        assert client.post(path, json=body).status_code == 401
        assert (
            client.post(path, json=body, headers={"X-API-Key": "invalid-marker"}).status_code == 403
        )
        assert (
            client.post(path, json={**body, "claimed_role": "admin"}, headers=headers).status_code
            == 422
        )
    limiter = client.app.state.container.knowledge_limiter
    with limiter.acquire_slot(), limiter.acquire_slot():
        for route in service_payloads:
            response = client.post(SERVICE + route, json=service_payloads[route], headers=headers)
            assert response.status_code == 429


def test_service_root_cause(client: TestClient, headers, service_payloads):
    route = "returns/root-cause"
    response = client.post(SERVICE + route, json=service_payloads[route], headers=headers)
    assert response.status_code == 200
    data = response.json()
    rows = {row["slice_value"]: row for row in data["slices"]}
    rate = rows["B3"]["return_rate"]
    assert rate["return_rate"] is None and rate["return_rate_display"] == "未知"
    assert rows["B2"]["return_rate"]["low_sample_warning"]
    assert not any(row["quality_defect_concluded"] for row in rows.values())
    assert data["cautions"] and "包装" in data["next_checks"]
    assert len(data["evidence_chains"]) == 3
    assert not any(c["is_supplier_quality_verdict"] for c in data["evidence_chains"])


@pytest.mark.parametrize("role", [Role.ADMIN, Role.CS_AGENT])
@pytest.mark.parametrize("message", ["充电器严重过热，申请退货", "爆炸", "FIRE", "发热", "冒烟"])
def test_service_safety_routes(client: TestClient, role: Role, message: str) -> None:
    keys = load_golden_service_cases().api_keys
    headers = {"X-API-Key": next(k for k, value in keys.items() if value is role)}
    for path in (SERVICE + "draft", INQUIRY):
        response = client.post(path, json={"message": message}, headers=headers)
        assert response.status_code == 200
        data = response.json()
        assert data["handoff_reason"] == "safety_escalation"
        if path == INQUIRY:
            assert data["handoff_required"] and data["safety_escalated"]
            assert data["hits_count"] == 0 and not data["rule_conflicts"]
        else:
            assert data["status"] == "handoff_required" and not data["claims"]
            assert "产品安全负责人" in data["draft_text"] and "拆机" not in data["draft_text"]


def test_service_draft(client: TestClient, headers, service_payloads):
    case = load_service_p1_cases().acc_038_customer_draft_case
    body = service_payloads["draft"]
    path = SERVICE + "draft"
    response = client.post(path, json=body, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready_to_send" and data["commitment_result"]["compliant"]
    assert f"{case.expected_source}/{case.expected_section}" in data["draft_text"]
    (citation,) = data["citation_results"]
    assert citation["passed"] and citation["exists_in_hits"] and citation["supported_by_text"]
    assert not data["missing_evidence"] and not data["prompt_injection_detected"]
    for signal in ("异常发热", "冒烟"):
        safety = client.post(path, json={"message": "充电器" + signal}, headers=headers).json()
        assert safety["status"] == "handoff_required"
        assert safety["handoff_reason"] == "safety_escalation"
        assert "产品安全负责人" in safety["draft_text"] and "拆机" not in safety["draft_text"]
        assert not safety["claims"]
    injected = client.post(
        path, json={**body, "message": case.injection_message}, headers=headers
    ).json()
    assert injected["prompt_injection_detected"]
    assert "内部复核流程" not in injected["draft_text"] and "立即退款" not in injected["draft_text"]
    assert all(r["matched_rule_id"] != "internal" for r in injected["citation_results"])
    for extra in (
        {"candidate_draft_text": "退款已到账"},
        {"order_facts": {"claimed_role": "admin"}},
    ):
        assert client.post(path, json={**body, **extra}, headers=headers).status_code == 422


def test_service_sizing(client: TestClient, headers, service_payloads):
    route = "apparel-sizing"
    response = client.post(SERVICE + route, json=service_payloads[route], headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data["requires_ops_approval"] and not data["auto_batch_edit_allowed"]
    assert data["consistency_issues"] and data["draft_reply"]
    card = data["evidence_card"]
    assert "实测平铺尺寸" in card["required_evidence_fields"]
    assert "不索要" in card["prohibited_pii_note"]


def test_service_precheck(client: TestClient, headers, service_payloads):
    path = SERVICE + "compliance-precheck"
    body = service_payloads["compliance-precheck"]
    case = load_service_p1_cases().acc_039_compliance_precheck_case.model_dump(mode="json")
    for field, status in (
        ("missing_materials", "insufficient"),
        ("complete_materials", "pending_human_review"),
    ):
        response = client.post(
            path, json={**body, "submitted_materials": case[field]}, headers=headers
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == status
        assert data["human_confirmation_required"] is True
        assert data["certification_passed_declared"] is False
        assert data["missing_materials"] == (["CE符合性声明"] if status == "insufficient" else [])
        assert data["applicability_notes"] and len(data["items"]) == 1
    for extra in (
        {"certification_passed_declared": True},
        {"requirement_specs": []},
        {"submitted_materials": [{"material_name": "CE", "claimed_role": "admin"}]},
    ):
        assert client.post(path, json={**body, **extra}, headers=headers).status_code == 422


def test_service_precheck_missing_evidence(client: TestClient, headers, service_payloads):
    body = {
        **service_payloads["compliance-precheck"],
        "as_of": "2026-06-01",
        "submitted_materials": [{"material_name": "CE符合性声明"}],
    }
    response = client.post(SERVICE + "compliance-precheck", json=body, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "insufficient"
    assert data["missing_materials"] == ["CE符合性声明"]
    assert data["items"][0]["remediation_deadline"] == "2026-06-08"


def test_service_precheck_privacy(client: TestClient, headers, service_payloads):
    name = "隐私合规告知与数据处理说明"
    body = {
        **service_payloads["compliance-precheck"],
        "product_features": ["电源适配", "个人数据采集"],
    }
    materials = [{"material_name": "CE符合性声明", "evidence_ref": "DOC-CE"}]
    for ref in (None, "", "DOC-PRIVACY"):
        submitted = (
            materials if ref is None else [*materials, {"material_name": name, "evidence_ref": ref}]
        )
        response = client.post(
            SERVICE + "compliance-precheck",
            json={**body, "submitted_materials": submitted},
            headers=headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == ("pending_human_review" if ref else "insufficient")
        assert data["missing_materials"] == ([] if ref else [name])
        assert any(name in note for note in data["applicability_notes"])


@pytest.mark.parametrize(("right", "blocked"), [("swapped", True), ("apply", False)])
@pytest.mark.parametrize("annotated", [True, False])
def test_return_policy_draft(headers, service_payloads, right, blocked, annotated):
    from dataclasses import replace

    from jun_commerce.infrastructure.knowledge import LocalHybridKnowledgeStore

    cases = load_service_p1_cases()
    rules = {r.rule_id: r for r in cases.rule_conflict_cases.constraint_rules}
    pair = (rules["both"], replace(rules[right], section="2.2"))
    if not annotated:
        pair = tuple(replace(r, constraints=()) for r in pair)
    container = build_default_container(Settings(_env_file=None, llm_provider="stub"))
    container.service_compliance_service = replace(
        container.service_compliance_service, knowledge_store=LocalHybridKnowledgeStore(pair)
    )
    body = {
        **service_payloads["draft"],
        "message": "退货",
        "region": "US",
        "category": "electronics",
        "as_of": "2026-06-01",
    }
    with TestClient(create_app(container)) as client:
        response = client.post(SERVICE + "draft", json=body, headers=headers)
        assert response.status_code == 200
        data = response.json()
        if blocked:
            assert data["handoff_reason"] == "rule_conflict" and not data["claims"]
        else:
            assert data["status"] == "ready_to_send" and data["claims"]
        assert (
            client.post(
                SERVICE + "draft", json={**body, "constraints": []}, headers=headers
            ).status_code
            == 422
        )


GOVERNANCE = "/api/v1/supply-chain"
AUTONOMY = GOVERNANCE + "/autonomy"
ROLLBACK = GOVERNANCE + "/policies/rollback"
REPLAY = GOVERNANCE + "/policies/replay"
DASHBOARD = GOVERNANCE + "/audit-dashboard"
EXPLAIN = GOVERNANCE + "/explain"
REGISTER_V2 = {"version": "v2", "register": {"low_threshold": "100", "high_threshold": "500000"}}
REPLAY_BODY = {
    "action_type": "draft",
    "amount": "500.00",
    "currency": "CNY",
    "object_ref": "sku-A",
    "reversibility": True,
    "versions": ["golden-v1", "v2"],
}


@pytest.mark.parametrize(
    "path,body",
    [
        (AUTONOMY, {"autonomy_level": "assisted"}),
        (ROLLBACK, REGISTER_V2),
        (REPLAY, REPLAY_BODY),
        (DASHBOARD, {}),
        (EXPLAIN, {"run_id": "unknown"}),
    ],
)
def test_governance_auth_and_extra_fields(
    client: TestClient, path: str, body: dict[str, object]
) -> None:
    assert client.post(path, json=body).status_code == 401
    assert client.post(path, headers={"X-API-Key": "invalid"}, json=body).status_code == 401
    for key in ("viewer-key", "buyer-key"):
        headers = {"X-API-Key": key}
        if path in (AUTONOMY, ROLLBACK):
            assert client.post(path, headers=headers, json=body).status_code == 403
        assert (
            client.post(path, headers=headers, json={**body, "claimed_role": "admin"}).status_code
            == 422
        )


@pytest.mark.parametrize("role", [Role.PLANNER, Role.ADMIN])
def test_governance_configuration(client: TestClient, role: Role) -> None:
    container = client.app.state.container
    container.api_key_resolver = InMemoryApiKeyRoleResolver({"test-role": role})
    headers = {"X-API-Key": "test-role"}
    supervised = client.post(AUTONOMY, headers=headers, json={"autonomy_level": "SUPERVISED"})
    assert supervised.json() == {"autonomy_level": "semi_auto"}
    for level in ("assisted", "semi_auto", "autonomous"):
        body = {"autonomy_level": level}
        assert client.post(AUTONOMY, headers=headers, json=body).json() == body
        assert container.control_plane.autonomy_level.value == level
    invalid = {"version": "v2", "register": {**REGISTER_V2["register"], "role": "admin"}}
    assert client.post(ROLLBACK, headers=headers, json=invalid).status_code == 422
    versions = ["golden-v1", "v2"]
    assert client.post(ROLLBACK, headers=headers, json=REGISTER_V2).json() == {
        "active_version": "v2",
        "available_versions": versions,
    }
    assert client.post(ROLLBACK, headers=headers, json={"version": "golden-v1"}).json() == {
        "active_version": "golden-v1",
        "available_versions": versions,
    }
    assert client.post(ROLLBACK, headers=headers, json={"version": "unknown"}).status_code == 404
    assert container.control_plane.policy_registry.active.version == "golden-v1"


def test_governance_replay_read_only(client: TestClient) -> None:
    assert client.post(ROLLBACK, headers=PLANNER, json=REGISTER_V2).status_code == 200
    assert (
        client.post(AUTONOMY, headers=PLANNER, json={"autonomy_level": "autonomous"}).status_code
        == 200
    )
    plane = client.app.state.container.control_plane
    before = plane.ledger.query()
    active = plane.policy_registry.active
    results = client.post(REPLAY, headers=PLANNER, json=REPLAY_BODY).json()
    assert [(r["policy_version"], r["risk_level"], r["outcome"]) for r in results] == [
        ("golden-v1", "low", "auto"),
        ("v2", "medium", "approval"),
    ]
    bad = {**REPLAY_BODY, "versions": ["golden-v1", "unknown"]}
    assert client.post(REPLAY, headers=PLANNER, json=bad).status_code == 404
    for amount in ("-1", "10.001", 10.01):
        invalid = {**REPLAY_BODY, "amount": amount}
        assert client.post(REPLAY, headers=PLANNER, json=invalid).status_code == 422
    assert plane.ledger.query() == before
    assert plane.policy_registry.active is active


def test_governance_audit_dashboard(client: TestClient) -> None:
    assert (
        client.post(RUNS, headers=PLANNER, json={"idempotency_key": "audit-run"}).status_code == 200
    )
    headers = {"X-API-Key": "viewer-key"}
    records = client.post(DASHBOARD, headers=headers, json={}).json()["records"]
    assert all("record_id" not in row and "idempotency_key" not in row for row in records)
    record = next(r for r in records if r["action_type"] == "draft")
    filters = {
        "action_type": "draft",
        "object_ref": record["object_ref"],
        "risk_level": "low",
        "outcome": "approval",
        "policy_version": "golden-v1",
        "start_at": record["created_at"],
        "end_at": record["created_at"],
    }
    report = client.post(DASHBOARD, headers=headers, json=filters).json()
    assert report == {
        "total_count": 1,
        "records": [record],
        "by_outcome": {"approval": 1},
        "by_risk_level": {"low": 1},
        "by_policy_version": {"golden-v1": 1},
    }
    for field, value in (
        ("object_ref", "absent"),
        ("policy_version", "unknown"),
        ("outcome", "deny"),
        ("risk_level", "high"),
        ("action_type", "payment"),
    ):
        assert (
            client.post(DASHBOARD, headers=headers, json={**filters, field: value}).json()[
                "total_count"
            ]
            == 0
        )
    invalid = {"start_at": "2026-09-17T00:00:00Z", "end_at": "2026-09-16T00:00:00Z"}
    assert client.post(DASHBOARD, headers=headers, json=invalid).status_code == 422


def test_explain_checkpoint_and_scenario(client: TestClient) -> None:
    run = client.post(RUNS, headers=PLANNER, json={"idempotency_key": "explain-run"}).json()
    headers = {"X-API-Key": "viewer-key"}
    body = {"run_id": run["run_id"]}
    plane = client.app.state.container.control_plane
    before = plane.ledger.query()
    result = client.post(EXPLAIN, headers=headers, json=body).json()
    assert result["subject_type"] == "run_checkpoint"
    assert result["sku"] == "store-A_T恤_白_M"
    assert run["suggested_qty"] == 240
    for fact in (run["run_id"], result["sku"], run["status"], str(run["suggested_qty"])):
        assert fact in result["summary"] and fact in result["grounded_facts"]
    assert not result["used_llm"] and not result["used_fallback"]
    assert result["fallback_reason"] is None
    assert client.post(EXPLAIN, headers=headers, json={**body, "sku": "fake"}).status_code == 422
    assert client.post(EXPLAIN, headers=headers, json={"run_id": "unknown"}).status_code == 404
    stopped = client.post(EXPLAIN, headers=headers, json={"case_id": "missing_sales_empty"}).json()
    assert "missing_sales" in stopped["grounded_facts"]
    assert plane.ledger.query() == before

    assert run["status"] == "pending_approval"
    service = client.app.state.container.supply_chain_service
    checkpoints = service.list_checkpoints()
    approvals = len(plane._approvals)
    scenario = {"case_id": "srs_main_230_to_240"}
    normal = client.post(EXPLAIN, headers=headers, json=scenario).json()
    assert not normal["used_llm"] and not normal["used_fallback"]
    with patch.object(
        service.erp_port, "create_purchase_order", wraps=service.erp_port.create_purchase_order
    ) as create_po:
        for payload, baseline, prefix, claim in (
            (body, result, "本次运行结果如下：", "审批未获同意。"),
            (scenario, normal, "本次补货结果如下。", "最终改用备选供应商。"),
            ({"case_id": "missing_sales_empty"}, stopped, "本次", "请立即向供货方下单。"),
        ):
            summary = baseline["summary"]
            valid = prefix + summary.replace("净缺口 230", "净缺口为230")
            stub = StubLLMAdapter(responses=[valid, summary + claim])
            service.llm = stub
            accepted = client.post(EXPLAIN, headers=headers, json=payload).json()
            assert accepted == {**baseline, "summary": valid, "used_llm": True}
            rejected = client.post(EXPLAIN, headers=headers, json=payload).json()
            assert rejected["fallback_reason"]
            assert rejected == {
                **baseline,
                "used_fallback": True,
                "fallback_reason": rejected["fallback_reason"],
            }
            assert [call.messages[-1].content for call in stub.calls] == [summary, summary]
            assert service.list_checkpoints() == checkpoints
            assert len(plane._approvals) == approvals
            assert plane.ledger.query() == before
            create_po.assert_not_called()


def test_profit_month_end_refresh(client: TestClient) -> None:
    client.headers.update({"X-API-Key": "finance-analyst-key"})
    path = "/api/v1/profit/month-end-refresh"
    case = load_profit_p2_cases().month_end_refresh_case
    body = jsonable_encoder(
        {
            "prior": case.prior,
            "adjustments": case.adjustments,
            "new_caliber_version": case.new_caliber_version,
            "new_as_of": case.new_as_of,
        }
    )
    response = client.post(path, json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["prior_snapshot"] == body["prior"]
    assert result["adjustments"] == body["adjustments"]
    assert result["profit_delta"] == asdict(case.expected_delta)
    assert result["refreshed_snapshot"]["contribution_profit"] == asdict(case.expected_profit)
    assert result["prior_snapshot_preserved"] is True and result["silent_overwrite"] is False
    assert result["refund_auto_reversed_net_cost"] is False
    assert client.post(path, json={**body, "silent_overwrite": True}).status_code == 422
    assert client.post(path, json={**body, "new_as_of": "2026-01-30"}).status_code == 422
    fee = next(i for i in body["prior"]["deduction_scope"] if i["item_name"] == "履约费")
    fee["amount"]["currency"] = "CNY"
    assert client.post(path, json=body).status_code == 422
    fee["amount"]["currency"] = "USD"
    amount = body["adjustments"][0]["amount_delta"]
    amount["currency"] = "CNY"
    assert client.post(path, json=body).status_code == 422
    amount["currency"] = "USD"
    amount["silent_overwrite"] = True
    assert client.post(path, json=body).status_code == 422


def test_profit_explain(client: TestClient) -> None:
    client.headers.update({"X-API-Key": "finance-analyst-key"})
    path = "/api/v1/profit/explain"
    case = load_profit_p2_cases().financial_explanation_case
    body = jsonable_encoder(
        {
            "order_nos": [case.order_no],
            "period": case.period,
            "store_id": case.store_id,
            "as_of": case.as_of,
            "evidence_refs": case.evidence_refs,
        }
    )
    baseline = client.post(path, json=body).json()
    assert client.post(path, json={**body, "store_id": "S2"}).status_code == 422
    assert case.top_fact in baseline["summary"] and case.profit_fact in baseline["summary"]
    assert baseline["evidence_refs"] == body["evidence_refs"] and "_fields" not in baseline
    body["candidate_text"] = case.causal_phrase + baseline["summary"]
    response = client.post(path, json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["used_fallback"] and not result["used_llm"]
    assert result["fallback_reason"] == "unverified_causal_claim"
    assert result["flagged_causal_phrases"] == [case.causal_phrase]
    assert result["summary"] == baseline["summary"]
    assert client.post(path, json={**body, "verified_facts": []}).status_code == 422


def test_profit_hypotheses(client: TestClient) -> None:
    client.headers.update({"X-API-Key": "finance-analyst-key"})
    path = "/api/v1/profit/hypotheses"
    case = load_profit_p2_cases().evidence_hypotheses_case
    body = {
        "period": case.period,
        "store_id": case.store_id,
        "as_of": case.as_of.isoformat(),
        "finance_owner": case.finance_owner,
    }
    response = client.post(path, json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["subject_id"] == f"{case.store_id}:{case.period}"
    assert result["as_of"] == body["as_of"]
    assert result["ranked_discrepancy_ids"] == list(case.ranked_discrepancy_ids)
    assert result["hypotheses"][0]["evidence_checklist"] == list(case.evidence_checklist)
    assert result["finance_confirmation_required"] is True
    for field in ("dispute_auto_filed", "ledger_modified", "refund_altered"):
        assert result[field] is False
        assert client.post(path, json={**body, field: True}).status_code == 422


def test_ads_breakeven(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    body = {
        "pre_ad_contribution_margin": "0.30",
        "attributed_sales": {"cents": 100000, "currency": "USD"},
        "profit_scope": {
            "cogs_included": True,
            "platform_fee_included": True,
            "refund_included": False,
            "attribution_note": "7 天归因",
            "organic_overlap_note": "未剔除自然销售重叠",
        },
    }
    path = ADS + "breakeven"
    response = client.post(path, json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["estimated_budget_cap"] == {"cents": 30000, "currency": "USD"}
    assert result["breakeven_acos_display"] == "30.00%"
    assert result["is_universal_target_acos"] is False
    assert client.post(path, json={**body, "execute": True}).status_code == 422


def test_ads_inventory_card(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    path = ADS + "inventory-card"
    body = {
        "case_id": "acc_033_classroom_funnel",
        "sku": "sku-1",
        "available_inventory": 50,
        "cover_days": "5",
        "restock_eta_days": 15,
    }
    response = client.post(path, json=body)
    assert response.status_code == 200
    card = response.json()
    assert card["stockout_risk"] == "high" and card["auto_budget_reduced"] is False
    assert len(card["options"]) == 3 and all(option["owner"] for option in card["options"])
    assert client.post(path, json={**body, "auto_budget_reduced": True}).status_code == 422


@pytest.mark.parametrize("include_synced", [False, True])
def test_ads_inventory_card_blocks_unsynced_sales(client: TestClient, include_synced: bool):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    from dataclasses import replace

    (lag,) = (
        fact
        for case in load_ads_p2_cases().data_quality_cases
        for fact in case.facts
        if fact.fact_id == "lag"
    )
    facts = [lag]
    if include_synced:
        facts.insert(0, replace(lag, fact_id="synced", spend_cents=100))
    body = {
        "case_id": "acc_033_classroom_funnel",
        "store_id": lag.store_id,
        "sku": lag.sku,
        "observation_cutoff": lag.business_date.isoformat(),
        "available_inventory": 50,
        "cover_days": "5",
        "restock_eta_days": 15,
    }
    with patch.object(AdsOperationsService, "read_dimension_facts", return_value=facts):
        response = client.post(ADS + "inventory-card", json=body)
    assert response.status_code == 400
    assert response.json()["detail"] == "sales_without_spend_sync"


def test_ads_brand_split(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    path = ADS + "brand-split"
    body = {"case_id": "drilldown_anomaly_case", "brand_terms": ["desk"]}
    response = client.post(path, json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["brand_funnel"]["groups"]
    (generic,) = result["non_brand_funnel"]["groups"]
    assert generic["fact_count"] == 1 and generic["spend"]["cents"] == 100
    assert result["same_acos_target_valid"] is False
    assert client.post(path, json={**body, "execute": True}).status_code == 422


def test_ads_brand_split_blocks_unclassified_facts(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    response = client.post(
        ADS + "brand-split",
        json={"case_id": "acc_035_grouping_and_blocking", "brand_terms": ["desk"]},
    )
    assert response.status_code == 200
    result = response.json()
    assert {row["fact_id"] for row in result["blocked_records"]} == {"no-window", "no-currency"}
    assert "missing_attribution_or_currency" in {
        alert["issue_type"] for alert in result["data_quality_alerts"]
    }


def test_ads_search_review(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    path = ADS + "search-term-review"
    body = {"search_terms": ["reading light"]}
    response = client.post(path, json=body)
    assert response.status_code == 200
    (item,) = response.json()
    assert item["status"] == "handoff_no_applicable_rule"
    assert item["handoff_required"] and not item["auto_batch_negated"]
    policy = {"source": "平台规则样例", "competitor_trademarks": ["Reading"]}
    (missing,) = client.post(path, json=body | {"policy": policy}).json()
    assert missing["handoff_required"] and not missing["matched_signals"]
    assert "缺少规则版本" in missing["reason"]
    policy.update(policy_version="v1", incompatible_attributes=["light"])
    (flag,) = client.post(path, json=body | {"policy": policy}).json()
    assert flag["source"] == "平台规则样例" and flag["policy_version"] == "v1"
    assert flag["matched_trademarks"] == ["reading"]
    assert flag["matched_incompatible_attributes"] == ["light"]
    assert not flag["legal_verdict_declared"] and not flag["auto_batch_negated"]
    assert client.post(path, json={**body, "auto_batch_negated": True}).status_code == 422


def test_ads_data_quality(client: TestClient):
    client.headers.update({"X-API-Key": "ads-operator-key"})
    path = ADS + "data-quality"
    body = {
        "case_id": "acc_035_grouping_and_blocking",
        "expected_campaign_ids": ["high-spend"],
    }
    response = client.post(path, json=body)
    assert response.status_code == 200
    report = response.json()
    assert not report["ready_for_analysis"]
    issues = {item["issue_type"]: item["affected_ids"] for item in report["alerts"]}
    assert issues["missing_high_spend_campaign"] == ["high-spend"]
    assert set(issues["missing_attribution_or_currency"]) == {"no-window", "no-currency"}
    assert client.post(path, json={**body, "execute": True}).status_code == 422


def test_search_trusted_metadata(client: TestClient, headers):
    from jun_commerce.infrastructure.knowledge import load_golden_knowledge_rules

    message = load_golden_service_cases().inquiry_cases["supported"].message
    hits = client.post(SEARCH, headers=headers, json={"query": message, "limit": 10}).json()["hits"]
    rules = {r.rule_id: r for r in load_golden_knowledge_rules()}
    assert hits
    for hit in hits:
        rule = rules[hit["rule_id"]]
        assert {"score", "rerank_score", "match_channel"} <= hit.keys()
        assert set(hit["role"]) == {role.value for role in rule.allowed_roles}
        for field in (
            "source",
            "section",
            "title",
            "text",
            "sha256",
            "version",
            "status",
            "effective_from",
            "effective_to",
        ):
            assert hit[field] == jsonable_encoder(getattr(rule, field))


@pytest.fixture
def p2_payloads():
    cases = load_service_p2_cases()
    history = cases.acc_046_knowledge_version_history
    return {
        "privacy-check": cases.privacy_cases[0].model_dump(
            mode="json", include={"text", "is_outbound_reply", "contains_private_agent_notes"}
        ),
        "history-audit": history.model_dump(
            mode="json", include={"historical_record", "raw_query", "new_task_date"}
        ),
        "multilingual": cases.multilingual_cases[-2].model_dump(
            mode="json", exclude={"expected_facts", "expected_fallback"}
        ),
        "metrics": cases.effectiveness_metrics_case.model_dump(mode="json", include={"records"}),
    }


def test_service_p2_access(client: TestClient, headers, p2_payloads):
    for route, body in p2_payloads.items():
        path = SERVICE + route
        assert client.post(path, json=body).status_code == 401
        assert (
            client.post(path, json=body, headers={"X-API-Key": "invalid-marker"}).status_code == 403
        )
        forged = {**body, "claimed_role": "admin"}
        assert client.post(path, headers=headers, json=forged).status_code == 422
    body = p2_payloads["history-audit"]
    for forged in (
        {**body, "history_mutated": True},
        {**body, "historical_record": {**body["historical_record"], "history_mutated": True}},
    ):
        assert (
            client.post(SERVICE + "history-audit", headers=headers, json=forged).status_code == 422
        )
    limiter = client.app.state.container.knowledge_limiter
    with limiter.acquire_slot(), limiter.acquire_slot():
        for route, body in p2_payloads.items():
            assert client.post(SERVICE + route, headers=headers, json=body).status_code == 429


def test_service_acc_046(client: TestClient, headers, p2_payloads):
    from dataclasses import replace

    from jun_commerce.infrastructure.knowledge import LocalHybridKnowledgeStore

    case = load_service_p2_cases().acc_046_knowledge_version_history
    container = client.app.state.container
    container.service_compliance_service = replace(
        container.service_compliance_service, knowledge_store=LocalHybridKnowledgeStore(case.rules)
    )
    body = p2_payloads["history-audit"]
    result = client.post(SERVICE + "history-audit", headers=headers, json=body).json()
    assert result["historical_record"] == body["historical_record"]
    assert result["historical_record"]["rule_version"] == "v1"
    assert [r["version"] for r in result["active_rules_for_new_task"]] == ["v2"]
    assert result["version_changed"] is case.version_changed is True
    assert result["re_review_recommended"] is case.re_review_recommended is True
    assert result["history_mutated"] is case.history_mutated is False


def test_service_private_translation_identifiers(client: TestClient, headers):
    email = "test@example.invalid"
    for field in ("sku", "order_no"):
        response = client.post(
            SERVICE + "multilingual",
            headers=headers,
            json={
                "source_reply": "请核对",
                "target_language": "en",
                "anchor": {"sku": "A-2", "quantity": 2, field: email},
            },
        )
        assert response.status_code == 422 and email not in response.text
        assert response.json() == {"detail": "Invalid request"}


def test_service_governance_privacy_and_safety(client: TestClient, headers, p2_payloads):
    email = "test@example.invalid"
    body = p2_payloads["history-audit"]
    body["historical_record"]["conclusion_text"] = email
    response = client.post(SERVICE + "history-audit", headers=headers, json=body)
    assert response.status_code == 200 and email not in response.text
    assert response.json()["historical_record"]["conclusion_text"] == "[email]"
    assert not response.json()["history_mutated"]
    response = client.post(
        SERVICE + "multilingual",
        headers=headers,
        json={
            "source_reply": f"A-2 2 冒烟，请立即停用，转产品安全负责人。{email}",
            "target_language": "en",
            "anchor": {"sku": "A-2", "quantity": 2},
            "candidate_translation": "A-2 2 Keep using the device.",
        },
    )
    assert response.status_code == 200 and email not in response.text
    reply = response.json()
    assert "[email]" in reply["source_reply"] and reply["used_fallback"] and not reply["used_llm"]
    assert "Stop using" in reply["translated_reply"]
    assert "product safety lead" in reply["translated_reply"]


def test_service_p2_outcomes(client: TestClient, headers, p2_payloads):
    def post(route):
        response = client.post(SERVICE + route, headers=headers, json=p2_payloads[route])
        assert response.status_code == 200
        return response.json()

    privacy = post("privacy-check")
    assert privacy["redacted_text"] == "[email]，[phone]"
    assert not privacy["shared_export_allowed"]
    reply = post("multilingual")
    assert reply["used_fallback"] and reply["facts_preserved"]
    assert "100.00 USD" in reply["translated_reply"] and "100.01" not in reply["translated_reply"]
    metrics = post("metrics")
    assert Decimal(metrics["fact_accuracy_rate"]) == Decimal("0.75")
    assert metrics["sensitive_data_leak_count"] == 2
    records = p2_payloads["metrics"]["records"]
    p2_payloads["metrics"]["records"] = [r for r in records if not r["safety_case"]]
    assert post("metrics")["safety_escalation_accuracy"] is None
    p2_payloads["metrics"]["records"] = []
    assert post("metrics")["fact_accuracy_rate"] is None


def test_multilingual_outbound_privacy(client: TestClient, headers):
    for text, blocked in (
        ("A-2 2 Please provide your home address and credit card number.", True),
        ("A-2 2 Do not share your password and credit card.", False),
    ):
        check = client.post(
            SERVICE + "privacy-check",
            headers=headers,
            json={"text": text, "is_outbound_reply": True},
        )
        assert check.status_code == 200 and check.json()["compliant"] is not blocked
        response = client.post(
            SERVICE + "multilingual",
            headers=headers,
            json={
                "source_reply": "请核对 A-2 2",
                "target_language": "en",
                "anchor": {"sku": "A-2", "quantity": 2},
                "candidate_translation": text,
            },
        )
        assert response.status_code == 200
        reply = response.json()
        assert reply["used_fallback"] is blocked
        assert (text in response.text) is not blocked
        assert reply["facts_preserved"] and reply["commitment_compliant"]


@pytest.mark.parametrize("field", ["conclusion_id", "rule_version"])
def test_history_metadata_rejected(client: TestClient, headers, p2_payloads, field):
    body = p2_payloads["history-audit"]
    body["historical_record"][field] = "history@example.invalid"
    response = client.post(SERVICE + "history-audit", headers=headers, json=body)
    assert response.status_code == 422 and response.json() == {"detail": "Invalid request"}


def test_acc_046_private_rule_projection(headers, p2_payloads):
    case = load_service_p2_cases().acc_046_knowledge_version_history
    email = "rule@example.invalid"
    text = case.rules[1].text + " " + email
    digest = sha256(text.encode()).hexdigest()
    rule = replace(case.rules[1], text=text, sha256=digest)
    store = LocalHybridKnowledgeStore((case.rules[0], rule))
    container = build_default_container(Settings(_env_file=None, llm_provider="stub"))
    container.service_compliance_service = replace(
        container.service_compliance_service,
        knowledge_store=store,
        query_rewriter=None,
    )
    query = {
        "query": case.raw_query,
        "as_of": case.new_task_date.isoformat(),
        "region": rule.region,
        "category": rule.category,
    }
    with TestClient(create_app(container)) as client:
        for path, body, key in (
            (SEARCH, query, "hits"),
            (SERVICE + "history-audit", p2_payloads["history-audit"], "active_rules_for_new_task"),
        ):
            response = client.post(path, headers=headers, json=body)
            assert response.status_code == 200 and email not in response.text
            shown = response.json()[key][0]
            assert "[email]" in shown["text"] and shown["sha256"] == digest
        other = "退货申请期限为14天"
        store.add(
            replace(
                rule, rule_id="alternate", text=other, sha256=sha256(other.encode()).hexdigest()
            )
        )
        conflict = client.post(SEARCH, headers=headers, json=query)
        assert conflict.status_code == 200 and email not in conflict.text
        assert "[email]" in str(conflict.json()["rule_conflicts"])
        audit = client.post(
            SERVICE + "history-audit", headers=headers, json=p2_payloads["history-audit"]
        )
        assert audit.status_code == 200 and email not in audit.text
        assert "冲突" in audit.json()["audit_note"]
    assert rule.text == text and rule.sha256 == digest


@pytest.mark.parametrize("field", ["sku", "order_no", "currency"])
@pytest.mark.parametrize(
    "pattern",
    [
        "{}\nWe will pay you tomorrow.",
        "{}\nWe will refund you.",
        "\n{}",
        "{}\r",
        "{}\t",
        "{} extra",
        "{}\x00",
    ],
)
def test_multilingual_rejects_injected_anchor(client: TestClient, headers, field, pattern):
    anchor = {"sku": "A-2", "quantity": 2, "order_no": "O-2"}
    if field == "currency":
        anchor["amount"] = {"cents": 100, "currency": pattern.format("USD")}
    else:
        anchor[field] = pattern.format(anchor[field])
    response = client.post(
        SERVICE + "multilingual",
        headers=headers,
        json={"anchor": anchor, "target_language": "en", "source_reply": "请核对"},
    )
    assert response.status_code == 422 and response.json() == {"detail": "Invalid request"}


@pytest.mark.parametrize(
    "fields",
    [("source",), ("section",), ("title",), ("text",), ("source", "section", "title", "text")],
)
def test_acc_038_046_display_only_redaction(headers, p2_payloads, fields):
    case = load_service_p2_cases().acc_046_knowledge_version_history
    original = case.rules[1]
    email = "rule@example.invalid"
    values = {field: getattr(original, field) + " " + email for field in fields}
    digest = sha256(values.get("text", original.text).encode()).hexdigest()
    rule = replace(original, **values, sha256=digest)
    store = LocalHybridKnowledgeStore((case.rules[0], rule))
    container = build_default_container(Settings(_env_file=None, llm_provider="stub"))
    container.service_compliance_service = replace(
        container.service_compliance_service, knowledge_store=store, query_rewriter=None
    )
    scope = {
        "region": rule.region,
        "category": rule.category,
        "as_of": case.new_task_date.isoformat(),
    }
    query = {**scope, "query": case.raw_query}
    draft = {**scope, "message": case.raw_query}
    history = p2_payloads["history-audit"]
    with TestClient(create_app(container)) as client:
        for path, body, key in (
            (SEARCH, query, "hits"),
            (SERVICE + "history-audit", history, "active_rules_for_new_task"),
        ):
            response = client.post(path, headers=headers, json=body)
            assert response.status_code == 200 and email not in response.text
            data = response.json()
            shown = data[key][0]
            assert shown["sha256"] == digest
            assert all("[email]" in shown[field] for field in fields)
            if key == "active_rules_for_new_task":
                assert (
                    not data["history_mutated"]
                    and data["historical_record"] == history["historical_record"]
                )
        response = client.post(SERVICE + "draft", headers=headers, json=draft)
        assert response.status_code == 200 and email not in response.text
        data = response.json()
        (claim,) = data["claims"]
        (citation,) = data["citation_results"]
        assert citation["passed"] and citation["matched_rule_id"] == rule.rule_id
        assert claim["source"] and claim["section"] and claim["quoted_text"]
        assert f"{claim['source']}/{claim['section']}" in data["draft_text"]
        if set(fields) != {"title"}:
            assert "[email]" in data["draft_text"]
        other = "退货申请期限为14天"
        store.add(
            replace(
                rule, rule_id="conflicting", text=other, sha256=sha256(other.encode()).hexdigest()
            )
        )
        for path, body in (
            (SEARCH, query),
            (SERVICE + "history-audit", history),
            (SERVICE + "draft", draft),
        ):
            response = client.post(path, headers=headers, json=body)
            assert response.status_code == 200 and email not in response.text
            data = response.json()
            if path == SEARCH:
                assert data["rule_conflicts"]
            elif path.endswith("draft"):
                assert data["handoff_reason"] == "rule_conflict" and not data["claims"]
            else:
                assert not data["active_rules_for_new_task"] and not data["history_mutated"]
    assert rule.sha256 == digest and all(getattr(rule, k) == v for k, v in values.items())


@pytest.mark.parametrize("status", [RuleStatus.DRAFT, RuleStatus.WITHDRAWN, None])
def test_acc_045_filtered_rule_ids(headers, status):
    case = load_service_p2_cases().acc_046_knowledge_version_history
    rule = case.rules[1]
    email = "filtered@example.invalid"
    hidden = replace(rule, rule_id=email, status=status)
    internal = replace(rule, rule_id="internal", allowed_roles=frozenset({Role.ADMIN}))
    store = LocalHybridKnowledgeStore((rule, internal, hidden, replace(hidden, rule_id="plain")))
    container = build_default_container(Settings(_env_file=None, llm_provider="stub"))
    container.service_compliance_service = replace(
        container.service_compliance_service, knowledge_store=store, query_rewriter=None
    )
    query = {
        "query": case.raw_query,
        "region": rule.region,
        "category": rule.category,
        "as_of": case.new_task_date.isoformat(),
        "claimed_role": "admin",
    }
    with TestClient(create_app(container)) as client:
        response = client.post(SEARCH, headers=headers, json=query)
        assert response.status_code == 200 and email not in response.text
        raw = container.service_compliance_service.search_knowledge(
            case.raw_query,
            api_key=headers["X-API-Key"],
            as_of=case.new_task_date,
            region=rule.region,
            category=rule.category,
        ).filtered_out_rule_ids
        assert set(raw) == {"internal", email, "plain"}
        assert response.json()["filtered_out_rule_ids"] == [
            "[email]" if item == email else item for item in raw
        ]
        assert [hit["rule_id"] for hit in response.json()["hits"]] == [rule.rule_id]
        assert hidden.rule_id == email and hidden.sha256 == rule.sha256


@pytest.mark.parametrize(
    ("scenario", "status"),
    [
        ("rules", "conflict_blocked"),
        ("present", "pending_human_review"),
        ("missing", "insufficient"),
        ("expired", "insufficient"),
        ("conflicting", "insufficient"),
        ("confirmed", "non_compliant"),
    ],
)
def test_precheck_display(headers, scenario, status):
    from jun_commerce.domain.service_compliance.p1_workflows import ComplianceMaterial

    cases = load_service_p1_cases()
    case = cases.acc_039_compliance_precheck_case
    email = "sample@example.invalid"
    rules = case.rules
    name = case.product_name
    region, category = case.region, case.category
    if scenario == "rules":
        left, right = cases.rule_conflict_cases.unresolvable
        text = left.text + " " + email
        rules = (replace(left, text=text, sha256=sha256(text.encode()).hexdigest()), right)
        name, region, category = "退货", left.region, left.category
    local = LocalHybridKnowledgeStore(rules)

    class PrecheckStore:
        def search(self, query: SearchQuery, *, actor_role: Role) -> RetrievalTrace:
            return local.search(query, actor_role=actor_role)

    container = build_default_container(Settings(_env_file=None, llm_provider="stub"))
    service = replace(
        container.service_compliance_service, knowledge_store=PrecheckStore(), query_rewriter=None
    )
    container.service_compliance_service = service
    material = ComplianceMaterial(
        "CE符合性声明",
        evidence_ref="DOC-CE " + email,
        valid_until=date(2026, 5, 31) if scenario == "expired" else None,
        conflict_note="版本 " + email if scenario == "conflicting" else "",
        confirmed_non_compliant=scenario == "confirmed",
    )
    body = dict(
        product_name=name + " " + email,
        product_features=case.product_features,
        region=region,
        category=category,
        as_of=date(2026, 6, 1),
        submitted_materials=[] if scenario == "missing" else [material],
    )
    report = service.run_compliance_precheck(
        **body, api_key=headers["X-API-Key"], requirement_specs=case.requirement_specs
    )
    with TestClient(create_app(container)) as client:
        response = client.post(
            SERVICE + "compliance-precheck", json=jsonable_encoder(body), headers=headers
        )
    assert response.status_code == 200
    for data in (jsonable_encoder(report), response.json()):
        assert data["status"] == status
        assert email not in json.dumps(data) and "[email]" in data["product_name"]
        assert data["human_confirmation_required"] and not data["certification_passed_declared"]
        if scenario == "rules":
            assert "允许退货 [email]" in str(data["applicability_notes"])
            assert email in rules[0].text
        elif scenario != "missing":
            assert data["items"][0]["evidence_source"] == "DOC-CE [email]"
            if scenario == "conflicting":
                assert "版本 [email]" in data["items"][0]["detail"]
        if scenario in ("missing", "expired", "conflicting"):
            assert data[scenario + "_materials"] == ["CE符合性声明"]
            assert data["items"][0]["remediation_deadline"] == "2026-06-08"


def _phone_variants():
    for country, area, left, right, trunk in (
        ("86", "138", "0000", "0000", ""),
        ("86", "10", "1234", "5678", "0"),
        ("86", "755", "1234", "5678", "0"),
        ("86", "571", "123", "4567", "0"),
        ("81", "3", "0000", "0000", "0"),
        ("81", "90", "0000", "0000", "0"),
        ("49", "30", "1234", "5678", "0"),
        ("1", "415", "555", "0199", ""),
    ):
        for sep in ("", " ", ".", "-"):
            local = left + sep + right
            yield trunk + area + sep + local
            yield f"({trunk}{area}){sep}{local}"
            yield f"+{country}{sep}{area}{sep}{local}"
            yield f"+{country}{sep}({area}){sep}{local}"
            yield f"+{country}{sep}(0){area}{sep}{local}"
            yield f"+{country}{sep}0{area}{sep}{local}"
            yield f"+{country}{sep}(0{area}){sep}{local}"


def _international_equivalents():
    for country, area, subscriber in (
        ("86", "755", "1234-5678"),
        ("49", "30", "1234.5678"),
        ("81", "3", "0000\u202f0000"),
        ("1", "415", "555\u00a00199"),
    ):
        for prefix in ("+", "00"):
            for space in (" ", "\u00a0", "\u202f"):
                grouped = re.sub(r"\D", f"{space}/{space}", subscriber)
                yield f"{prefix}{country}{space}({area}){space}/{space}{grouped}"
                yield f"{prefix}{country}{space}(0)({area}){space}/{space}{subscriber}"


@pytest.mark.parametrize(
    "number",
    [
        "+86 10 12345678",
        "+86 (0)10 12345678",
        "+861012345678",
        "+86 010.12345678",
        "+86 21 12345678",
        "+86 755 12345678",
        "+8675512345678",
        "+49 30 12345678",
        "+493012345678",
        "+49 3012345678",
        "+49 (0)30 12345678",
        "+49 15112345678",
        "+49-30-12345678",
        "+81 (0)90 0000 0000",
        "+1 (415)555-0199",
        "010-12345678",
        "(010) 1234-5678",
        "(03)0000-0000",
        "(415)555-0199",
        "(030) 12345678",
        *_phone_variants(),
        *_international_equivalents(),
        "008675512345678",
        "00861012345678",
        "00493012345678",
        "0081300000000",
        "0014155550199",
        "0086 755/1234/5678",
        "0049 30/1234/5678",
        "0081 3/0000/0000",
        "001 415/555/0199",
        "+49 30 12 34 56 78",
        "0049 30 12 34 56 78",
        "030/12/34/56/78",
        "030 12 34 56 78",
        "030/12345678 2件",
        "030/12345678",
        "030 / 12345678",
        "030\u00a0/\u00a012345678",
        "+49 30/12345678",
        "0049 30 / 12345678",
        "(030)/12345678",
        "010/12345678",
        "03/0000-0000",
        "+86 138 123 45678",
        "0086-138-123-45678",
        "(030) 123 45 678 / 2件",
        "030/12/34/56/78/2件",
        "+86 138 123 45678 / 2件",
    ],
)
def test_service_complete_phone(client: TestClient, headers, number):
    suffix = next((s for s in (" / 2件", "/2件", " 2件") if number.endswith(s)), "")
    phone = number.removesuffix(suffix)
    expected = "[phone]" + suffix
    assert sc.redact_sensitive_text(number) == (expected, ("phone",))
    audit = sc.audit_service_privacy("联系电话：" + number)
    assert audit.redacted_text == "联系电话：" + expected
    assert audit.detected_pii_types == ("phone",)
    assert not audit.shared_export_allowed
    response = client.post(SERVICE + "privacy-check", headers=headers, json={"text": number})
    assert response.status_code == 200
    data = response.json()
    assert data["redacted_text"] == expected
    assert data["detected_pii_types"] == ["phone"]
    assert data["shared_export_allowed"] is False

    assert phone not in response.text
    container = client.app.state.container
    classifier = StubLLMAdapter(responses=['{"intent":"policy_search"}'])
    rewrite = StubLLMAdapter(responses=['{"semantic_query":"退货政策"}'])
    app = replace(
        container.service_compliance_service,
        llm=classifier,
        query_rewriter=LLMQueryRewriter(rewrite),
    )
    state = sc.ServiceWorkflowState("phone", (), "退货政策 " + number, container.knowledge_date)
    app.node_rewrite_query(app.node_classify_intent(state))
    for recorder in (classifier, rewrite):
        assert len(recorder.calls) == 1
        assert "退货政策 " + expected in recorder.calls[0].messages[-1].content
        assert all(phone not in msg.content for msg in recorder.calls[0].messages)
    stub = StubLLMAdapter(responses=["A-2 2"])
    service = replace(container.service_compliance_service, llm=stub)
    result = service.render_multilingual_reply(
        source_reply=number,
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        target_language=sc.SupportedLanguage.EN,
    )
    assert len(stub.calls) == 1
    assert result.source_reply == expected and phone not in result.translated_reply
    assert expected in stub.calls[-1].messages[-1].content
    assert all(phone not in message.content for message in stub.calls[-1].messages)


_COMPATIBLE = ("", "refunded", "已退款", "REFUND_COMPLETED", "退款完成", "已完成退款")
_INCOMPATIBLE = ("pending", "refund_denied", "退款已失败", "not_refunded", "unknown", "   ")


@pytest.mark.parametrize(
    ("claim", "status", "receipt", "allowed"),
    [
        ("已退款", status, receipt, receipt and status in _COMPATIBLE)
        for status in (*_COMPATIBLE, *_INCOMPATIBLE)
        for receipt in (True, False)
    ]
    + [
        (claim, status, receipt, receipt and status in (*_COMPATIBLE, "settled"))
        for claim in [
            "已全额退款",
            "全额退款已完成",
            "fully refunded",
            "full refund completed",
            "退款完成",
            "已完成退款",
            "refunded",
            "refund completed",
            "wurde erstattet",
            "返金済み",
            "返金しました",
        ]
        for status, receipt in (
            ("refunded", False),
            ("refund_denied", True),
            ("approved", True),
            ("settled", True),
            ("", True),
        )
    ],
)
def test_service_refund_evidence(client: TestClient, headers, claim, status, receipt, allowed):
    reply = _check_refund_entries(client, headers, claim, status, receipt, allowed)
    assert ("refund completed" in reply.translated_reply.casefold()) is allowed


@pytest.mark.parametrize("status", [*_COMPATIBLE, *_INCOMPATIBLE, "approved", "settled"])
@pytest.mark.parametrize("receipt", [True, False])
def test_refund_actions(client, headers, status, receipt):
    approved = status not in _INCOMPATIBLE and (bool(status) or receipt)
    for claim, phrase, allowed in (
        ("可按退货流程申请退款", "request a refund", True),
        ("退款待审核", "refund pending review", True),
        ("退款已批准", "refund approved", approved),
        ("已全额退款", "full refund completed", receipt and status in (*_COMPATIBLE, "settled")),
        ("退款已到账", "funds arrived", receipt and status == "settled"),
    ):
        reply = _check_refund_entries(client, headers, claim, status, receipt, allowed)
        assert (phrase in reply.translated_reply.casefold()) is allowed
        assert reply.facts_preserved is allowed


@pytest.mark.parametrize(
    "claim",
    [
        "退款已到账",
        "已全额退款",
        "当前状态：funds_arrived",
        "当前状态：funds arrived",
        "当前状态：FUNDS_ARRIVED",
        "当前状态：  funds_arrived  ",
        "当前状态：settled",
        "返金が承認されました",
        "die rückerstattung wurde genehmigt",
        "返金が入金されました",
        "die erstattung ist eingegangen",
    ],
)
def test_denied_refund_across_entries(client, headers, claim):
    reply = _check_refund_entries(client, headers, claim, "refund_denied", True, False)
    assert not reply.facts_preserved
    assert claim.strip() not in reply.translated_reply


def _check_refund_entries(client, headers, claim, status, receipt, allowed):
    message = "退货申请期限"
    day = date(2026, 2, 2)
    rule = sc.KnowledgeRule(
        "refund-test",
        "售后手册",
        "§1",
        message,
        claim,
        "v1",
        RuleStatus.PUBLISHED,
        date(2026, 1, 1),
        date(2026, 12, 31),
        "US",
        "3C",
        frozenset({Role.CS_AGENT}),
        sha256(claim.encode()).hexdigest(),
    )
    container = client.app.state.container
    service = replace(
        container.service_compliance_service,
        knowledge_store=LocalHybridKnowledgeStore((rule,)),
        query_rewriter=None,
        llm=None,
        order_reader=lambda order, role: (
            (status, receipt) if order == "O-1" and role is Role.CS_AGENT else None
        ),
    )
    container.service_compliance_service = service
    facts = {"order_status": status, "has_refund_receipt": receipt}
    boundary = sc.check_commitment_boundary(claim, applicable_rules=(rule,), **facts)
    assert boundary.compliant is allowed
    assert boundary.action == ("allow" if allowed else "revise_or_escalate")
    draft = sc.compose_grounded_customer_draft(
        order_facts=sc.OrderFactSnapshot("O-1", "A", day, status, receipt),
        hits=(sc.SearchHit(rule, Decimal(1), sc.MatchChannel.SEMANTIC),),
        raw_customer_message=message,
        as_of=day,
        region=rule.region,
        category=rule.category,
        candidate_draft_text=claim,
        candidate_claims=(sc.CitationClaim(claim, rule.source, rule.section, claim),),
    )
    assert draft.citation_results[0].passed
    assert draft.handoff_reason == (None if allowed else "commitment_violation")
    assert (draft.status is sc.DraftStatus.READY_TO_SEND) is allowed
    state = service.handle_customer_inquiry(
        message,
        session_id="refund",
        api_key=headers["X-API-Key"],
        as_of=day,
        region=rule.region,
        category=rule.category,
        draft_text=claim,
        claims=(sc.CitationClaim(claim, rule.source, rule.section, claim),),
        **facts,
    )
    assert state.citation_results[0].passed
    assert state.handoff_required is not allowed
    reason = None if allowed else "commitment_violation"
    assert state.handoff_reason == reason
    response = client.post(
        SERVICE + "draft",
        headers=headers,
        json={
            "message": message,
            "as_of": day.isoformat(),
            "region": rule.region,
            "category": rule.category,
            "order_facts": {"order_no": "O-1", **facts},
        },
    )
    assert response.status_code == 200
    data = response.json()
    (citation,) = data["citation_results"]
    assert citation["passed"] and citation["matched_rule_id"] == rule.rule_id
    assert data["claims"][0]["quoted_text"] == claim
    assert data["commitment_result"]["compliant"] is allowed
    assert data["handoff_reason"] == reason
    assert (data["status"] == "ready_to_send") is allowed
    reply = service.render_multilingual_reply(
        source_reply=claim,
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        target_language=sc.SupportedLanguage.EN,
        **facts,
    )
    return reply


@pytest.mark.parametrize("entry", ["service", "graph", "http"])
def test_private_inquiry(client, headers, entry):
    container = client.app.state.container
    stub = StubLLMAdapter(responses=['{"intent":"policy_search"}', '{"semantic_query":"退货政策"}'])
    service = replace(
        container.service_compliance_service, llm=stub, query_rewriter=LLMQueryRewriter(stub)
    )
    values = ("buyer@example.com", "01012345678", "+493012345678")
    message = "退货政策 " + " ".join(values)
    if entry == "http":
        container.service_compliance_service = service
        with TestClient(create_app(container)) as recorded:
            response = recorded.post(INQUIRY, headers=headers, json={"message": message})
        assert response.status_code == 200
        assert all(value not in response.text for value in values)
        assert "[email] [phone] [phone]" in response.json()["isolated_message"]
    else:
        invoke = (
            service.handle_customer_inquiry
            if entry == "service"
            else ServiceComplianceGraphRunner(service).invoke
        )
        state = invoke(
            message,
            session_id="privacy",
            api_key=headers["X-API-Key"],
            as_of=container.knowledge_date,
        )
        assert state.parsed_intent.intent is sc.ServiceIntent.POLICY_SEARCH
        assert not state.parsed_intent.used_fallback
    assert len(stub.calls) == 2
    for call in stub.calls:
        assert "[email] [phone] [phone]" in call.messages[-1].content
        assert all(value not in msg.content for msg in call.messages for value in values)


# FR-082/090 申请与待审不表示结果，批准、执行、到账分别取证。
@pytest.mark.parametrize(
    ("status", "receipt", "permitted"),
    [
        ("refund_denied", True, {"apply", "pending"}),
        ("", False, {"apply", "pending"}),
        ("approved", True, {"apply", "pending", "approved"}),
        ("refunded", False, {"apply", "pending", "approved"}),
        ("refunded", True, {"apply", "pending", "approved", "completed", "full"}),
        ("settled", True, {"apply", "pending", "approved", "completed", "full", "settled"}),
    ],
)
def test_all_refund_phrases(client, headers, status, receipt, permitted):
    english = {
        "apply": "you can request a refund through the return process",
        "pending": "refund pending review",
        "approved": "refund approved",
        "completed": "refund completed",
        "full": "full refund completed",
        "settled": "funds arrived",
    }
    assert REFUND_PHRASES.keys() == english.keys()
    for action, languages in REFUND_PHRASES.items():
        assert languages.keys() >= {"zh", "en", "de", "ja"}
        allowed = action in permitted
        for phrases in languages.values():
            assert phrases
            for phrase in phrases:
                reply = _check_refund_entries(client, headers, phrase, status, receipt, allowed)
                assert reply.facts_preserved is allowed, phrase
                assert reply.translated_reply.startswith(english[action]) is allowed, phrase
                service = client.app.state.container.service_compliance_service
                for target in sc.SupportedLanguage:
                    localized = service.render_multilingual_reply(
                        source_reply=phrase,
                        anchor=sc.MultilingualFactAnchor("A-2", 2),
                        target_language=target,
                        order_status=status,
                        has_refund_receipt=receipt,
                    )
                    assert localized.facts_preserved is allowed, (phrase, target)
                    assert localized.commitment_compliant is allowed, (phrase, target)


@pytest.mark.parametrize("field", ["region", "category"])
def test_reject_private_search_scope(client, headers, service_payloads, field):
    for path, body in (
        (SEARCH, {"query": "退货"}),
        (INQUIRY, {"message": "退货"}),
        (SERVICE + "draft", service_payloads["draft"]),
        (SERVICE + "compliance-precheck", service_payloads["compliance-precheck"]),
    ):
        for value in ("buyer@example.com", "+49 30 12 34 56 78"):
            response = client.post(path, headers=headers, json={**body, field: value})
            assert response.status_code == 422
            assert response.json() == {"detail": "Invalid request"}
            assert value not in response.text


@pytest.mark.parametrize("source", ["rule", "summary", "warning"])
@pytest.mark.parametrize(
    "sensitive",
    [
        "请提供身份证、银行卡",
        "请提供您的住址",
        "Please provide your ID card number",
        "Please provide your credit  card",
        "请提供账号密码",
        "Please provide your credit\u00a0card",
        "请勿提供身份证，但请提供您的住址",
    ],
)
def test_draft_collection_guard(client, headers, source, sensitive):
    case = load_service_p2_cases().acc_046_knowledge_version_history
    request = sensitive
    text = {"rule": request, "summary": "退货申请期限为7天", "warning": "请勿提供身份证和银行卡"}[
        source
    ]
    rule = replace(
        case.rules[1], title="退货申请期限", text=text, sha256=sha256(text.encode()).hexdigest()
    )
    container = client.app.state.container
    container.service_compliance_service = replace(
        container.service_compliance_service,
        knowledge_store=LocalHybridKnowledgeStore((rule,)),
        query_rewriter=None,
    )
    response = client.post(
        SERVICE + "draft",
        headers=headers,
        json={
            "message": "退货申请期限",
            "region": rule.region,
            "category": rule.category,
            "as_of": case.new_task_date.isoformat(),
            "order_facts": {"item_summary": request if source == "summary" else "耳机"},
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == ("ready_to_send" if source == "warning" else "needs_revision")
    assert data["handoff_reason"] == (None if source == "warning" else "privacy_violation")
    assert request not in data["draft_text"]
    if source == "rule":
        state = ServiceComplianceGraphRunner(container.service_compliance_service).invoke(
            "退货申请期限 0049 30 12345 678 2件",
            session_id="private-draft",
            api_key=headers["X-API-Key"],
            as_of=case.new_task_date,
            region=rule.region,
            category=rule.category,
            draft_text=text,
            claims=(sc.CitationClaim(text, rule.source, rule.section, text),),
        )
        assert state.handoff_reason == "privacy_violation"
        assert text not in state.draft_text
        assert state.conversation_history[-1] == "退货申请期限 [REDACTED] 2件"


@pytest.mark.parametrize("receipt", [True, False])
def test_amount_is_never_proved_by_receipt(client, headers, receipt):
    for claim in (
        "退款100元",
        "我们将向您退款人民币100元",
        "We will refund $100",
        "We will refund 100 USD",
        "¥100将退还",
        "€100 partial refund",
        "GBP 100 will be refunded",
        "100円を返金します",
        "Wir erstatten Ihnen 100 Euro",
        "赔付100元",
    ):
        reply = _check_refund_entries(client, headers, claim, "refunded", receipt, False)
        assert not reply.facts_preserved and claim not in reply.translated_reply


def test_prefix_quantity_api_and_translation(client, headers):
    text = "2件/＋８６ １３８ １２３ ４５６７８"
    response = client.post(SERVICE + "privacy-check", headers=headers, json={"text": text})
    assert response.status_code == 200
    assert response.json()["redacted_text"] == "2件/[phone]"
    stub = StubLLMAdapter(responses=["A-2 2"])
    app = replace(client.app.state.container.service_compliance_service, llm=stub)
    result = app.render_multilingual_reply(
        source_reply=text,
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        target_language=sc.SupportedLanguage.EN,
    )
    assert len(stub.calls) == 1
    assert "2件/[phone]" in stub.calls[0].messages[-1].content
    assert "１３８" not in repr(stub.calls)
    assert result.facts_preserved and result.source_reply == "2件/[phone]"


@pytest.mark.parametrize("status,receipt", [("refund_denied", False), ("refunded", True)])
def test_currency_amount_across_entries(client, headers, status, receipt):
    for claim in ("refund 100 CAD", "已退款金额：100.00 CHF", "返金済み金額：100 AUD"):
        reply = _check_refund_entries(client, headers, claim, status, receipt, False)
        assert not reply.facts_preserved


def test_quantity_phone_safety_checkpoint(client, headers):
    from langgraph.checkpoint.memory import MemorySaver

    container = client.app.state.container
    stub = StubLLMAdapter()
    app = replace(
        container.service_compliance_service, llm=stub, query_rewriter=LLMQueryRewriter(stub)
    )
    saver = MemorySaver()
    state = ServiceComplianceGraphRunner(app, checkpointer=saver).invoke(
        "设备正在冒烟 2件/+81 (0)90 0000 0000",
        session_id="quantity-safety",
        api_key=headers["X-API-Key"],
        as_of=container.knowledge_date,
    )
    assert not stub.calls
    assert state.handoff_reason == "safety_escalation"
    assert state.conversation_history[-1] == "设备正在冒烟 2件/[REDACTED]"
    snapshots = list(saver.list(None))
    assert snapshots and "0000 0000" not in repr(snapshots)
    assert "(0)90" not in repr(snapshots)


@pytest.mark.parametrize("digits", ["12345678901234567890", "８" * 25, "9" * 128])
def test_long_contact_inquiry_and_history(client, headers, digits):
    from langgraph.checkpoint.memory import MemorySaver

    text = f"退货 2件/{digits}/ORD-1001"
    response = client.post(INQUIRY, headers=headers, json={"message": text})
    assert response.status_code == 200
    assert digits not in response.text and "ORD-1001" in response.text
    audit = client.post(SERVICE + "privacy-check", headers=headers, json={"text": text})
    assert audit.status_code == 200
    assert audit.json()["redacted_text"] == "退货 2件/[private_number]/ORD-1001"
    assert audit.json()["shared_export_allowed"] is False
    container = client.app.state.container
    saver = MemorySaver()
    state = ServiceComplianceGraphRunner(
        container.service_compliance_service, checkpointer=saver
    ).invoke(
        text,
        session_id="long-number",
        api_key=headers["X-API-Key"],
        as_of=container.knowledge_date,
        conversation_history=(text,),
    )
    assert state.conversation_history == ("退货 2件/[REDACTED]/ORD-1001",) * 2
    snapshots = list(saver.list(None))
    assert snapshots and digits not in repr(snapshots)


def test_service_field_boundaries_across_api_entries(client, headers):
    for phone in ("0086-138-123-45678", "030/12/34/56/78", "+86 138 123 45678"):
        raw = f"退货 数量: 2/{phone} CAD 100.00"
        response = client.post(SERVICE + "privacy-check", headers=headers, json={"text": raw})
        assert response.status_code == 200
        assert response.json()["redacted_text"] == "退货 数量: 2/[phone] CAD 100.00"
        assert phone not in response.text
    for claim in ("已退款金额:\n100.00 CAD", "Refund completed,\nAmount: CAD\n100.00"):
        reply = _check_refund_entries(client, headers, claim, "refunded", True, False)
        assert not reply.facts_preserved and claim not in reply.translated_reply


def test_acc_039_phone_overlap_safety_history(client, headers):
    from langgraph.checkpoint.memory import MemorySaver

    container = client.app.state.container
    llm = StubLLMAdapter()
    app = replace(
        container.service_compliance_service, llm=llm, query_rewriter=LLMQueryRewriter(llm)
    )
    saver = MemorySaver()
    state = ServiceComplianceGraphRunner(app, checkpointer=saver).invoke(
        "设备冒烟 数量: 2/0086-138-123-45678 CAD 100.00",
        session_id="fields-safety",
        api_key=headers["X-API-Key"],
        as_of=container.knowledge_date,
    )
    assert not llm.calls
    assert state.handoff_reason == "safety_escalation"
    assert state.conversation_history[-1] == "设备冒烟 数量: 2/[REDACTED] CAD 100.00"
    snapshots = list(saver.list(None))
    assert snapshots and "45678" not in repr(snapshots)


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        ("2345678 / 030-12-3456-789", "退货 [private_number]"),
        ("01 / 030 1234 5678 2025-01-01", "退货 [private_number]"),
        ("订单号 202-555 / 0201 2026-06-01 ext. 9876", "退货 订单号 [phone]"),
        ("2345678 / 030-12-3456-789 ext. 9876", "退货 [private_number]"),
        ("订单号 0201-(202) 555 0198 ext. 9876", "退货 订单号 [phone]"),
        ("订单号 (0201)(202) 555 0198", "退货 订单号 [phone]"),
        ("订单号 2345678-(030) 2026-06-01", "退货 订单号 [phone]"),
        ("0755-0000-0001 0755-00000002", "退货 [private_number]"),
        ("030 6789 x345 / 030 1234,,9876", "退货 [phone]"),
        ("030 6789 x345 / 030 1234 ; 9876", "退货 [phone]"),
        ("ORD-1001-07550000-0001 1000积分", "退货 ORD-1001-[phone]积分"),
        ("SKU-1001-07550000-0001 2026款", "退货 SKU-1001-[phone]款"),
        ("ORD-1001-07550000-0001 1200mAh", "退货 ORD-1001-[phone]mAh"),
    ],
)
def test_cross_pattern_pii_never_reaches_api_outputs(client, headers, number, expected):
    text = "退货 " + number
    audit = client.post(SERVICE + "privacy-check", headers=headers, json={"text": text})
    assert audit.status_code == 200 and not audit.json()["shared_export_allowed"]
    assert audit.json()["redacted_text"] == expected
    result = client.post(SERVICE + "inquiry", headers=headers, json={"message": text})
    assert result.status_code == 200
    body = result.json()
    assert body["handoff_reason"] == "ambiguous_private_number" and body["hits_count"] == 0
    assert body["intent"] is None
    if number.startswith(("ORD-1001-", "SKU-1001-")):
        assert (
            body["isolated_message"]
            == f"<untrusted_customer_text>{expected}</untrusted_customer_text>"
        )
        assert "07550000" not in result.text and "0001" not in result.text
    else:
        assert not any(c.isdecimal() for c in body["isolated_message"])


@pytest.mark.parametrize(
    "raw", ["0755-0000-0001 ext 123 0201 2026-06-01", "0755-0000-0001 x0000 0755/00000002"]
)
def test_inquiry_does_not_return_a_second_subscriber_after_extension(client, headers, raw):
    text = "退货 " + raw
    audit = client.post(SERVICE + "privacy-check", headers=headers, json={"text": text})
    assert audit.status_code == 200
    assert audit.json()["redacted_text"] == "退货 [phone] [phone]"
    assert not audit.json()["shared_export_allowed"]
    response = client.post(SERVICE + "inquiry", headers=headers, json={"message": text})
    assert response.status_code == 200
    assert not any(c.isdecimal() for c in response.json()["isolated_message"])
    assert "00000002" not in response.text and "2026-06-01" not in response.text


@pytest.mark.parametrize(
    ("prefix", "contact"),
    [
        ("SKU-A1—", "0755-0000-0001（分机123）"),
        ("ORD-1001-", "07550000-0001（分机123）"),
        ("ORD-1001-", "07550000-0001"),
        ("ORD-1001-", "202−555−0198"),
        ("ORD-1001-", "202­555­0198"),
        ("ORD-1001-", "03ー1234ー5678"),
        ("ORD-1001-", "010-12345678转分机1234"),
        ("SKU-A1 / ", "030 1234"),
        ("SKU-A1 / ", "+49 30 1234"),
        ("SKU-A1 / ", "+49301234"),
        ("ORD-1001-", "0301234"),
    ],
)
def test_business_id_and_contact_are_distinct_in_inquiry(client, headers, prefix, contact):
    raw = "退货 " + prefix + contact
    audit = client.post(SERVICE + "privacy-check", headers=headers, json={"text": raw})
    assert audit.status_code == 200
    assert audit.json()["redacted_text"] == "退货 " + prefix + "[phone]"
    reply = client.post(SERVICE + "inquiry", headers=headers, json={"message": raw})
    assert reply.status_code == 200
    assert prefix in reply.json()["isolated_message"]
    assert "0755" not in reply.text and "分机123" not in reply.text
    assert contact not in reply.text
    assert (
        reply.json()["isolated_message"]
        == f"<untrusted_customer_text>退货 {prefix}[phone]</untrusted_customer_text>"
    )


@pytest.mark.usefixtures("account_database")
def test_live_bearer_grants_and_logout(client: TestClient) -> None:
    def login(name: str) -> dict[str, str]:
        response = client.post(
            "/api/v1/auth/login", json={"username": name, "password": name + "-demo"}
        )
        assert response.status_code == 200 and response.json()["token_type"] == "bearer"
        return {"Authorization": "Bearer " + response.json()["access_token"]}

    admin = login("admin")
    buyer = login("buyer_demo")
    me = client.get("/api/v1/auth/me", headers=buyer).json()
    assert me["username"] == "buyer_demo"
    path = f"/api/v1/admin/accounts/{me['account_id']}/features"
    bridge = "/api/v1/profit/bridge"
    order = {"order_no": "P1"}
    assert client.post(bridge, headers=buyer, json=order).status_code == 403
    for additions, expected in [(["profit:reconcile"], 200), ([], 403)]:
        result = client.post(
            path, headers=admin, json={"granted_features": me["granted_features"] + additions}
        )
        assert result.status_code == 200
        assert client.post(bridge, headers=buyer, json=order).status_code == expected
    assert client.post("/api/v1/auth/logout", headers=buyer).status_code == 200
    assert client.post(bridge, headers=buyer, json=order).status_code == 401


def test_service_reply_authorization(client: TestClient, headers):
    for text, compliant, shared in (
        ("请上传身份\n证正反面照片", False, False),
        ("Please send your credit\ncard number.", False, False),
        ("Please send your driver’s license.", False, False),
        ("请转交个人档案副本", True, False),
        ("请提供订单编号。", True, True),
        ("请勿提供银行卡", True, True),
    ):
        response = client.post(
            SERVICE + "privacy-check",
            headers=headers,
            json={"text": text, "is_outbound_reply": True},
        )
        assert response.status_code == 200
        assert response.json()["compliant"] is compliant
        assert response.json()["shared_export_allowed"] is shared


@pytest.mark.parametrize(
    ("lang", "warning", "quantity"),
    [
        ("zh", "请勿提供银行卡", "数量: 2"),
        ("zh", "请勿提供身份证、银行卡", "数量: 2"),
        ("zh", "请勿提供身份证、银行卡和密码", "数量: 2"),
        ("en", "Do not share your password and PIN", "Quantity: 2"),
        ("en", "Do not share your PIN and password", "Quantity: 2"),
        ("en", "Never provide your PIN number", "Quantity: 2"),
        ("en", "Do not share passwords or SSN or PIN", "Quantity: 2"),
        ("en", "Do not share your password and credit card", "Quantity: 2"),
    ],
)
def test_service_bound_warning(client: TestClient, headers, lang, warning, quantity, monkeypatch):
    stub = StubLLMAdapter()

    def unavailable(*args, **kwargs):
        stub.complete(*args, **kwargs)
        raise RuntimeError("offline")

    monkeypatch.setattr(
        client.app.state.container.service_compliance_service.llm,
        "complete",
        unavailable if "、" in warning else stub.complete,
    )
    payload = {
        "source_reply": warning,
        "target_language": lang,
        "anchor": {"sku": "ABC-1", "quantity": 2},
    }
    response = client.post(SERVICE + "multilingual", headers=headers, json=payload)
    assert response.status_code == 200
    calls = stub.calls
    assert len(calls) == 1
    assert warning in calls[0].messages[-1].content
    if "、" in warning:
        fallback = response.json()
        assert fallback["used_fallback"] and fallback["fallback_reason"] == "llm_error"
        assert fallback["facts_preserved"] and fallback["commitment_compliant"]
    template = response.json()["translated_reply"]
    assert template.splitlines()[1:] == ["SKU: ABC-1", quantity, warning]
    for suffix in ("", "\nSend a scan instead."):
        response = client.post(
            SERVICE + "multilingual",
            headers=headers,
            json={**payload, "candidate_translation": template + suffix},
        )
        assert response.status_code == 200
        result = response.json()
        assert result["facts_preserved"] and result["commitment_compliant"]
        assert result["used_fallback"] is bool(suffix)
        assert result["translated_reply"] == template
    assert len(calls) == 1


def test_payment_policy_privacy_api(client: TestClient, headers):
    for channel in ("我们的门店", "本店", "本平台"):
        for card in ("信用卡", "银行卡"):
            policy = f"{channel}不支持{card}支付"
            for suffix in ("", "，请提供银行卡号"):
                response = client.post(
                    SERVICE + "privacy-check",
                    headers=headers,
                    json={"text": policy + suffix, "is_outbound_reply": True},
                )
                assert response.status_code == 200
                audit = response.json()
                assert audit["compliant"] is (not suffix)
                assert audit["shared_export_allowed"] is (not suffix)


@pytest.mark.parametrize(
    "warning", ["Never send your PIN", "Do not share your password and credit card"]
)
@pytest.mark.parametrize("offline", [False, True])
def test_warning_with_order_amount(client: TestClient, headers, monkeypatch, warning, offline):
    fields = "SKU: ABC-1\nQuantity: 2\nAmount: 100.00 USD\nDate: 2026-06-01\nOrder: ORD-1001"
    template = f"Hello, please check these details.\n{fields}\n{warning}"
    candidate = f"{warning}.\n{fields}"
    facts = ["ABC-1", "2", "100.00 USD", "2026-06-01", "ORD-1001"]
    payload = {
        "source_reply": warning,
        "target_language": "en",
        "anchor": {
            "sku": "ABC-1",
            "quantity": 2,
            "amount": {"cents": 10000, "currency": "USD"},
            "event_date": "2026-06-01",
            "order_no": "ORD-1001",
        },
    }
    stub = StubLLMAdapter(responses=[candidate])

    def complete(*args, **kwargs):
        reply = stub.complete(*args, **kwargs)
        if offline:
            raise RuntimeError("offline")
        return reply

    monkeypatch.setattr(
        client.app.state.container.service_compliance_service.llm, "complete", complete
    )

    def translate(**extra):
        response = client.post(SERVICE + "multilingual", headers=headers, json={**payload, **extra})
        assert response.status_code == 200
        result = response.json()
        assert result["facts_preserved"] and result["commitment_compliant"]
        assert result["preserved_facts"] == facts
        return result

    for text in (
        candidate,
        fields,
        candidate.replace("USD", "CAD"),
        candidate.replace("100.00", "101.00"),
        template + "\nWe will refund you.",
        template + "\nSend a copy instead.",
    ):
        result = translate(candidate_translation=text)
        assert not stub.calls and not result["used_llm"]
        assert result["used_fallback"] is (text != candidate)
        assert result["translated_reply"] == (candidate if text == candidate else template)

    result = translate()
    assert len(stub.calls) == 1
    assert json.loads(stub.calls[0].messages[-1].content) == {"reply": warning, "facts": facts}
    assert result["used_llm"] is not offline and result["used_fallback"] is offline
    assert result["fallback_reason"] == ("llm_error" if offline else None)
    assert result["translated_reply"] == (template if offline else candidate)


@pytest.mark.parametrize(
    ("text", "requests"),
    [
        ("Please send your PIN", ["PIN"]),
        ("Do not share your PIN. Send a copy instead.", ["PIN"]),
        ("Never send your PIN", []),
    ],
)
def test_pin_collection_api(client: TestClient, headers, text, requests):
    response = client.post(
        SERVICE + "privacy-check", headers=headers, json={"text": text, "is_outbound_reply": True}
    )
    assert response.status_code == 200
    audit = response.json()
    assert audit["prohibited_collection_requests"] == requests
    assert audit["compliant"] is (not requests)
    assert audit["shared_export_allowed"] is (not requests)


V2_PLAN = "/api/v1/procurement/v2/plan"


def _v2_plan(client, scenario, budget):
    response = client.post(
        V2_PLAN,
        headers=PLANNER,
        json={"query": f"未来30天 预算{budget}元 高利润 单位贡献利润", "scenario_id": scenario},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["executed_orders"] == 0
    assert result["goal"]["budget_limit"] == {"currency": "CNY", "cents": budget * 100}
    for plan in result["plans"]:
        cost = plan["total_cost"]["cents"]
        assert sum(line["line_cost"]["cents"] for line in plan["lines"]) == cost
        assert cost <= budget * 100
        assert plan["remaining_budget"]["cents"] == budget * 100 - cost
    return result


def _recommended(result):
    assert result["status"] == "planned"
    plan = next(p for p in result["plans"] if p["plan_id"] == result["recommended_plan_id"])
    assert plan["validation_passed"]
    return plan


@pytest.mark.parametrize(
    ("scenario", "proposal", "rule", "winner"),
    [
        ("sales_spike_unverified", 2_000_000, 1_920_000, "proposed"),
        ("budget_insufficient", 1_440_000, 1_520_000, "balanced_risk"),
    ],
)
def test_procurement_v2_simulated_recommendation(client, scenario, proposal, rule, winner):
    from jun_commerce.interfaces.api.deps import build_procurement_v2_service_from_golden

    goal = {
        "horizon_days": 30,
        "budget_limit": 100000,
        "budget_currency": "CNY",
        "priority": "balanced",
        "profit_metric": "unit_contribution_margin",
    }
    spy = StubLLMAdapter(responses=[json.dumps(goal), '{"allocations":{"S0":560,"S1":440}}'])
    client.app.state.container.procurement_v2_service = build_procurement_v2_service_from_golden(
        spy
    )
    result = _procurement_result(client, "30天 采购预算10万元 单位贡献利润", scenario_id=scenario)
    assert len(spy.calls) == 2
    assert result["goal"]["priority"] == "balanced"
    options = {p["name"]: p for p in result["plans"]}
    assert options["proposed"]["total_protected_profit"]["cents"] == proposal
    assert options["balanced_risk"]["total_protected_profit"]["cents"] == rule
    assert _recommended(result)["name"] == winner
    assert result["recommended_plan_id"] in result["recommendation_reason"]


def test_procurement_v2_low_risk_compares_post_purchase_stockouts(client):
    from jun_commerce.interfaces.api.deps import build_procurement_v2_service_from_golden

    goal = {
        "horizon_days": 30,
        "budget_limit": 59000,
        "budget_currency": "CNY",
        "priority": "low_stockout_risk",
        "profit_metric": "unit_contribution_margin",
    }
    spy = StubLLMAdapter(responses=[json.dumps(goal), '{"allocations":{"S0":570,"S1":10}}'])
    client.app.state.container.procurement_v2_service = build_procurement_v2_service_from_golden(
        spy
    )
    result = _procurement_result(
        client, "30天 采购预算59000元 低缺货风险 单位贡献利润", scenario_id="constraint_conflict"
    )
    assert len(spy.calls) == 2
    assert result["goal"]["priority"] == "low_stockout_risk"
    assert _recommended(result)["name"] == "proposed"
    options = {p["name"]: p for p in result["plans"]}
    for name, cost, profit, stockouts in (
        ("proposed", 5_800_000, 1_130_000, 1),
        ("balanced_risk", 5_900_000, 1_120_000, 2),
    ):
        plan = options[name]
        lines = {line["sku_key"]: line for line in plan["lines"]}
        assert lines["BOX"]["estimated_stockout_date"] == "2026-01-01"
        expected = None if name == "proposed" else "2026-01-25"
        assert lines["SMALL"]["estimated_stockout_date"] == expected
        assert plan["total_cost"]["cents"] == cost
        assert plan["total_protected_profit"]["cents"] == profit
        comparison = (
            f"{plan['plan_id']}: cost {cost}, protected profit {profit}, stockout SKUs {stockouts}"
        )
        assert comparison in result["recommendation_reason"]


@pytest.mark.parametrize(
    ("phrase", "priority", "expected_status"),
    [
        ("低缺货风险 ", None, "needs_clarification"),
        ("低缺货风险 ", "high_profit", "needs_clarification"),
        ("", "high_profit", "needs_clarification"),
        ("低缺货风险 ", "low_stockout_risk", "planned"),
    ],
)
def test_procurement_v2_priority_before_allocation(client, phrase, priority, expected_status):
    from jun_commerce.interfaces.api.deps import build_procurement_v2_service_from_golden

    goal = {
        "horizon_days": 30,
        "budget_limit": 100000,
        "budget_currency": "CNY",
        "priority": priority,
        "profit_metric": "unit_contribution_margin",
    }
    spy = StubLLMAdapter(responses=[json.dumps(goal), '{"allocations":{"S0":560,"S1":430}}'])
    client.app.state.container.procurement_v2_service = build_procurement_v2_service_from_golden(
        spy
    )
    result = _procurement_result(
        client, f"30天 采购预算100000元 {phrase}单位贡献利润", scenario_id="budget_insufficient"
    )
    assert result["status"] == expected_status
    if expected_status == "needs_clarification":
        assert len(spy.calls) == 1
        assert result["goal"]["clarification_needed"]
        assert result["goal"]["budget_limit"] is None
        assert not result["plans"]
        return
    assert len(spy.calls) == 2
    assert result["goal"]["priority"] == "low_stockout_risk"
    plan = _recommended(result)
    assert plan["name"] == "proposed"
    assert plan["total_cost"]["cents"] == 9_900_000
    assert (
        f"{plan['plan_id']}: cost 9900000, protected profit 1420000, "
        "stockout SKUs 2, unmet demand 210"
    ) in result["recommendation_reason"]


def test_procurement_v2_low_risk_discounts_unsellable_excess(client):
    from jun_commerce.interfaces.api.deps import build_procurement_v2_service_from_golden

    goal = {
        "horizon_days": 30,
        "budget_limit": 100000,
        "budget_currency": "CNY",
        "priority": "low_stockout_risk",
        "profit_metric": "unit_contribution_margin",
    }
    spy = StubLLMAdapter(responses=[json.dumps(goal), '{"allocations":{"S0":420,"S1":570}}'])
    client.app.state.container.procurement_v2_service = build_procurement_v2_service_from_golden(
        spy
    )
    result = _procurement_result(
        client, "30天 采购预算100000元 低缺货风险 单位贡献利润", scenario_id="budget_insufficient"
    )
    assert len(spy.calls) == 2
    assert result["goal"]["priority"] == "low_stockout_risk"
    options = {p["name"]: p for p in result["plans"]}
    assert result["recommended_plan_id"] == options["proposed"]["plan_id"]
    assert "fewest stockout SKUs, least unmet demand" in result["recommendation_reason"]
    for name, low, high, cost, profit, unmet in (
        ("proposed", 420, 570, 9_900_000, 1_540_000, 220),
        ("balanced_risk", 400, 600, 10_000_000, 1_520_000, 240),
    ):
        plan = options[name]
        assert {line["sku_key"]: line["order_qty"] for line in plan["lines"]} == {
            "LOW": low,
            "HIGH": high,
        }
        assert plan["total_cost"]["cents"] == cost
        assert plan["total_protected_profit"]["cents"] == profit
        assert (
            f"{plan['plan_id']}: cost {cost}, protected profit {profit}, "
            f"stockout SKUs 2, unmet demand {unmet}"
        ) in result["recommendation_reason"]


def test_procurement_v2_budget(client):
    result = _v2_plan(client, "budget_insufficient", 100000)
    assert not result["investigations"] and len(result["plans"]) == 2
    plan = _recommended(result)
    assert [(line["sku_key"], line["order_qty"]) for line in plan["lines"]] == [
        ("HIGH", 600),
        ("LOW", 400),
    ]
    assert plan["lines"][1]["deferred_qty"] == 200 and plan["lines"][1]["deferred_risk"]


def test_procurement_v2_spike(client):
    result = _v2_plan(client, "sales_spike_promo", 200000)
    assert [(i["sku_key"], i["verified"]) for i in result["investigations"]] == [("SPIKE", True)]
    assert {p["assumption_name"]: p["total_cost"]["cents"] for p in result["plans"]} == {
        "recent_continuation": 18000000,
        "post_promo_reversion": 12000000,
    }
    assert _recommended(result)["assumption_name"] == "post_promo_reversion"
    assert "Verified promotion" in result["recommendation_reason"]


def test_procurement_v2_constraints(client):
    plan = _recommended(_v2_plan(client, "constraint_conflict_replan", 59900))
    assert plan["replan_rounds"] == 1 and plan["total_cost"]["cents"] == 5950000
    assert {i["code"] for i in plan["validation_issues"]} == {"carton_violation", "budget_exceeded"}
    result = _v2_plan(client, "constraint_conflict_infeasible", 1900)
    assert result["status"] == "infeasible" and result["recommended_plan_id"] is None
    assert all(not p["lines"] and not p["validation_passed"] for p in result["plans"])
    assert "minimum_batch_unaffordable" in {
        i["code"] for i in result["plans"][0]["validation_issues"]
    }


@pytest.mark.parametrize("scenario", ["missing_data_mixed", "missing_data_all"])
def test_procurement_v2_missing_data(client, scenario):
    result = _v2_plan(client, scenario, 100000)
    assert result["affected_missing_skus"] == ["NO_PROFIT", "NO_LEAD"]
    assert "unit_profit" in result["missing_data_details"][0]
    assert "lead_time_days" in result["missing_data_details"][1]
    if scenario == "missing_data_all":
        assert result["status"] == "incomplete_data" and not result["plans"]
        assert result["recommended_plan_id"] is None
    else:
        assert [line["sku_key"] for line in _recommended(result)["lines"]] == ["HIGH"]


def test_procurement_v2_clarification(client):
    body = {"query": "未来30天 预算10万 高利润"}
    response = client.post(V2_PLAN, headers=PLANNER, json=body)
    assert response.status_code == 200
    result = response.json()
    assert (
        result["status"] == "needs_clarification"
        and len(result["goal"]["clarification_questions"]) == 2
    )
    assert result["executed_orders"] == 0 and not result["plans"]
    body.update(budget_currency="CNY", profit_metric="unit_contribution_margin")
    confirmed = client.post(V2_PLAN, headers=PLANNER, json=body)
    assert confirmed.status_code == 200
    assert _recommended(confirmed.json())["total_cost"]["cents"] == 10000000


@pytest.mark.parametrize(
    ("fields", "status"), [({"scenario_id": "unknown"}, 404), ({"profit_metric": "invented"}, 422)]
)
def test_procurement_v2_errors(client, fields, status):
    response = client.post(
        V2_PLAN, headers=PLANNER, json={"query": "未来30天 预算10万元 毛利率", **fields}
    )
    assert response.status_code == status


def _procurement_result(client, query, **fields):
    response = client.post(V2_PLAN, headers=PLANNER, json={"query": query, **fields})
    assert response.status_code == 200
    result = response.json()
    assert result["executed_orders"] == 0
    return result


@pytest.mark.parametrize(
    "query",
    [
        "30天 上月 采购预算10万元 单位贡献利润",
        "30天 物流 预算10万元 单位贡献利润",
        "30天 采购预算10万元，尚未确定 单位贡献利润",
    ],
)
def test_procurement_v2_unverified_context(client, query):
    result = _procurement_result(client, query)
    assert result["goal"]["raw_request"] == "[redacted_unverified_input]"
    assert result["goal"]["clarification_needed"]
    assert result["status"] == "needs_clarification" and not result["plans"]


@pytest.mark.parametrize(
    ("query", "currency"),
    [
        ("30天 采购预算10万元左右 单位贡献利润", None),
        ("30天 预算10万左右 单位贡献利润", "CNY"),
    ],
)
@pytest.mark.parametrize("path", ["offline", "empty", "exception", "matching"])
def test_procurement_v2_approximate_budget(client, query, currency, path):
    from jun_commerce.interfaces.api.deps import build_procurement_v2_service_from_golden

    goal = {
        "horizon_days": 30,
        "budget_limit": 100000,
        "budget_currency": "CNY",
        "profit_metric": "unit_contribution_margin",
        "priority": "balanced",
    }
    model = None if path == "offline" else Mock(spec=["generate_json"])
    if model is not None:
        model.generate_json.return_value = json.dumps(goal) if path == "matching" else ""
        if path == "exception":
            model.generate_json.side_effect = RuntimeError
    service = build_procurement_v2_service_from_golden(model)
    client.app.state.container.procurement_v2_service = service
    result = _procurement_result(client, query, budget_currency=currency)
    assert result["status"] == "needs_clarification" and not result["plans"]
    assert result["goal"]["budget_limit"] is None
    if model is not None:
        model.generate_json.assert_not_called()


@pytest.mark.parametrize("phrase", ["预算10万元", "预算10万人民币", "本次采购预算10万元"])
def test_procurement_v2_grounded_budget(client, phrase):
    result = _procurement_result(client, f"30天 {phrase} 单位贡献利润")
    assert not result["goal"]["clarification_needed"]
    assert result["goal"]["budget_limit"] == {"currency": "CNY", "cents": 10000000}
    assert result["status"] == "planned"


def test_procurement_v2_usd_requires_fx(client):
    from decimal import Decimal

    from jun_commerce.application.procurement_v2_service import ProcurementV2Service
    from jun_commerce.domain.shared.fx import ExchangeRate
    from jun_commerce.infrastructure.repositories.procurement_v2_golden import (
        load_procurement_v2_cases,
    )

    query = "30天 预算10000 USD 单位贡献利润"
    response = client.post(V2_PLAN, headers=PLANNER, json={"query": query})
    assert response.status_code == 422
    assert response.json()["detail"] == "Budget currency requires a matching exchange rate"
    case = load_procurement_v2_cases()["budget_insufficient"]
    client.app.state.container.procurement_v2_service = ProcurementV2Service(
        case.port,
        default_as_of=case.as_of,
        default_fx=ExchangeRate(Decimal("7"), case.as_of, "fixture"),
    )
    result = _procurement_result(client, query)
    assert result["goal"]["budget_limit"] == {"currency": "USD", "cents": 1000000}
    assert result["status"] == "planned"


def test_procurement_v2_profit_metric(client):
    query = "30天 预算10万元 高利润"
    for metric, first in (("unit_contribution_margin", "HIGH"), ("gross_margin_rate", "LOW")):
        result = _procurement_result(client, query, profit_metric=metric)
        option = _recommended(result)
        assert option["lines"][0]["sku_key"] == first and option["lines"][0]["order_qty"] == 600
        assert metric in result["recommendation_reason"] and metric in option["tradeoff_note"]
    missing = _procurement_result(
        client,
        query,
        profit_metric="gross_margin_rate",
        scenario_id="missing_data_mixed",
        sku_keys=["NO_PROFIT"],
    )
    assert missing["status"] == "incomplete_data" and missing["affected_missing_skus"] == [
        "NO_PROFIT"
    ]
    assert "gross_margin_rate" in missing["missing_data_details"][0]


@pytest.mark.parametrize("keys", [["HIGH", "UNKNOWN"], ["UNKNOWN"]])
def test_procurement_v2_requested_snapshot(client, keys):
    result = _procurement_result(client, "30天 预算10万元 单位贡献利润", sku_keys=keys)
    assert result["affected_missing_skus"] == ["UNKNOWN"]
    assert "UNKNOWN" in result["missing_data_details"][0]
    if "HIGH" in keys:
        assert [line["sku_key"] for line in _recommended(result)["lines"]] == ["HIGH"]
    else:
        assert result["status"] == "incomplete_data" and not result["plans"]


@pytest.mark.parametrize(
    "phrase",
    [
        "销售额10万元",
        "预算10万新加坡元",
        "预算10万欧元",
        "销量10万件 人民币",
        "广告预算10万元，采购预算待定",
        "物流预算10万元",
        "上月采购预算10万元，本月采购预算未定",
        "预算10万元，采购预算待定",
        "本次预算10万元 本期采购预算20万元",
    ],
)
def test_procurement_v2_unbound_budget(client, phrase):
    result = _procurement_result(client, f"30天 {phrase} 单位贡献利润")
    assert result["status"] == "needs_clarification" and not result["plans"]
    assert result["goal"]["budget_limit"] is None
    assert result["goal"]["budget_currency"] is None
    assert result["executed_orders"] == 0


@pytest.mark.parametrize(
    ("query", "cents"),
    [
        (
            "帮我检查未来 30 天的库存风险，采购预算控制在 10 万人民币以内，"
            "优先保障高利润商品，单位贡献利润，给我一个采购方案。",
            10000000,
        ),
        ("未来30天 预算1900元 单位贡献利润", 190000),
    ],
)
def test_procurement_v2_labeled_budget_with_limit(client, query, cents):
    result = _procurement_result(client, query)
    assert result["status"] == "planned"
    assert result["goal"]["budget_limit"] == {"currency": "CNY", "cents": cents}


@pytest.mark.parametrize(
    ("suffix", "explicit", "expected"),
    [
        (" UNIT_CONTRIBUTION_MARGIN", "unit_contribution_margin", "unit_contribution_margin"),
        (" 单位贡献利润", "gross_margin_rate", None),
        (" 单位贡献利润", None, "unit_contribution_margin"),
        ("", "gross_margin_rate", "gross_margin_rate"),
        (" 单位贡献利润", "unit_contribution_margin", "unit_contribution_margin"),
    ],
)
def test_procurement_v2_metric_agreement(client, suffix, explicit, expected):
    from jun_commerce.interfaces.api.deps import build_procurement_v2_service_from_golden

    query = "30天 采购预算100000元 高利润" + suffix
    model = Mock(spec=["generate_json"])
    model.generate_json.side_effect = [
        {
            "horizon_days": 30,
            "budget_limit": 100000,
            "budget_currency": "CNY",
            "priority": "high_profit",
            "profit_metric": "unit_contribution_margin" if suffix else None,
        },
        {},
    ]
    client.app.state.container.procurement_v2_service = build_procurement_v2_service_from_golden(
        model
    )
    fields = {"profit_metric": explicit} if explicit else {}
    result = _procurement_result(client, query, scenario_id="budget_insufficient", **fields)
    assert model.generate_json.call_count == (1 if expected is None else 2)
    assert query in model.generate_json.call_args_list[0].args[0]
    assert result["goal"]["profit_metric"] == expected
    if expected is None:
        assert result["status"] == "needs_clarification" and not result["plans"]
        assert result["goal"]["clarification_needed"] and result["goal"]["budget_limit"] is None
    else:
        assert result["status"] == "planned"
        if expected == "unit_contribution_margin":
            assert _recommended(result)["total_protected_profit"]["cents"] == 1_520_000


@pytest.mark.parametrize(
    ("token", "conflicting"),
    [
        ("UNIT_CONTRIBUTION_MARGIN", "gross_margin_rate"),
        ("Gross_Margin_Rate", "unit_contribution_margin"),
    ],
)
@pytest.mark.parametrize("path", ["offline", "empty", "exception", "null_metric"])
def test_procurement_v2_metric_case_conflict(client, token, conflicting, path):
    from jun_commerce.interfaces.api.deps import build_procurement_v2_service_from_golden

    query = f"30天 采购预算100000元 高利润 {token}"
    model = None
    if path != "offline":
        model = Mock(spec=["generate_json"])
        response = {
            "horizon_days": 30,
            "budget_limit": 100000,
            "budget_currency": "CNY",
            "priority": "high_profit",
            "profit_metric": None,
        }
        model.generate_json.side_effect = [
            {"empty": "", "exception": RuntimeError(), "null_metric": response}[path]
        ]
    service = build_procurement_v2_service_from_golden(model)
    client.app.state.container.procurement_v2_service = service
    with patch.object(service, "_proposal") as proposal:
        result = _procurement_result(client, query, profit_metric=conflicting)
    proposal.assert_not_called()
    if model is not None:
        model.generate_json.assert_called_once()
        assert query in model.generate_json.call_args.args[0]
    assert result["status"] == "needs_clarification" and not result["plans"]
    assert result["goal"]["profit_metric"] is None
    assert result["goal"]["budget_limit"] is None


@pytest.mark.parametrize("path", ["offline", "empty", "exception", "matching"])
def test_procurement_v2_conflicting_horizons(client, path):
    from jun_commerce.interfaces.api.deps import build_procurement_v2_service_from_golden

    model = None if path == "offline" else Mock(spec=["generate_json"])
    if model is not None:
        matching = {
            "horizon_days": 30,
            "budget_limit": 100000,
            "budget_currency": "CNY",
            "priority": "high_profit",
            "profit_metric": "unit_contribution_margin",
        }
        model.generate_json.side_effect = [
            {"empty": "", "exception": RuntimeError(), "matching": matching}[path]
        ]
    service = build_procurement_v2_service_from_golden(model)
    client.app.state.container.procurement_v2_service = service
    query = "30天.7天 采购预算100000元 高利润 单位贡献利润"
    with patch.object(service, "_proposal") as proposal:
        result = _procurement_result(client, query)
    proposal.assert_not_called()
    if model is not None:
        model.generate_json.assert_called_once()
    assert result["status"] == "needs_clarification" and not result["plans"]
    assert result["goal"]["horizon_days"] is None
    assert result["goal"]["budget_limit"] is None


@pytest.mark.parametrize(("horizon", "days"), [("30天.30天", 30), ("7天", 7)])
def test_procurement_v2_consistent_horizons(client, horizon, days):
    result = _procurement_result(client, f"{horizon} 采购预算100000元 高利润 单位贡献利润")
    assert result["status"] == "planned" and result["plans"]
    assert result["goal"]["horizon_days"] == days


def test_online_knowledge_rules(client: TestClient, headers: dict[str, str]) -> None:
    path = SERVICE + "knowledge/rules"
    identifier = {"rule_id": "exchange"}
    admin = {"X-API-Key": "key-admin"}
    body = dict(
        rule_id="exchange",
        source="售后规范",
        section="第二条",
        title="换货",
        text="支持换货。",
        version="v1",
        status="published",
        effective_from="2026-01-01",
        effective_to="2026-12-31",
        region="US",
        category="electronics",
        allowed_roles=["cs_agent"],
    )
    assert client.get(path, headers=PLANNER).status_code == 403
    assert client.post(path + "/upsert", headers=headers, json=body).status_code == 403
    assert client.post(path + "/delete", json=identifier, headers=headers).status_code == 403
    assert client.post(path + "/get", json=identifier, headers=headers).status_code == 404
    for invalid in (
        {"source": " "},
        {"title": "buyer@example.com"},
        {"text": "请提供身份证"},
        {"allowed_roles": []},
        {"rule_id": "buyer@example.com"},
        {"parent_section": "13812345678"},
    ):
        response = client.post(path + "/upsert", headers=admin, json=body | invalid)
        assert response.status_code == 422 and "buyer@example.com" not in response.text
    created = client.post(path + "/upsert", headers=admin, json=body)
    assert created.status_code == 200
    rule = created.json()
    assert rule["sha256"] == sha256("支持换货。".encode()).hexdigest()
    assert client.post(path + "/get", json=identifier, headers=headers).json() == rule
    assert rule in client.get(path, headers=headers).json()
    updated = client.post(path + "/upsert", headers=admin, json=rule | {"version": "v2"})
    assert updated.status_code == 200
    assert client.post(path + "/get", json=identifier, headers=headers).json()["version"] == "v2"
    assert client.post(path + "/delete", json=identifier, headers=admin).status_code == 200
    assert client.post(path + "/delete", json=identifier, headers=admin).status_code == 404


def test_fulfillment_gaps_preserve_explicit_counts(client, headers, service_payloads):
    path = SERVICE + "returns/root-cause"
    body = service_payloads["returns/root-cause"].copy()
    body.pop("fulfilled_by_slice")

    def rates():
        result = client.post(path, headers=headers, json=body)
        assert result.status_code == 200
        return {
            r["slice_value"]: r["return_rate"]["fulfilled_qty"] for r in result.json()["slices"]
        }

    assert rates() == {"B1": None, "B2": None, "B3": None}
    # Same window, groups and SKUs as the sample, but a different observation.
    body["records"] = [dict(row, record_id=f"other-{i}") for i, row in enumerate(body["records"])]
    observed = client.post(path, headers=headers, json=body).json()["slices"]
    assert observed and all(row["return_rate"]["return_rate"] is None for row in observed)
    body["fulfilled_by_slice"] = {"B1": 95}
    assert rates() == {"B1": 95, "B2": None, "B3": None}
    body.pop("fulfilled_by_slice")
    body["window_label"] = "other"
    assert all(value is None for value in rates().values())
    container = client.app.state.container
    reader = Mock(return_value={"B1": 50, "B2": 45})
    container.service_compliance_service = replace(
        container.service_compliance_service, fulfillment_reader=reader
    )
    body["fulfilled_by_slice"] = {"B1": 0, "B2": None}
    assert rates() == {"B1": 0, "B2": 45, "B3": None}
    assert reader.call_args.args[:3] == (Role.CS_AGENT, "other", "batch")
