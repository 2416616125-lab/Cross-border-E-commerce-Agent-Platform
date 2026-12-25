import json
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.application import AdsOperationsService
from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.config import Settings
from jun_commerce.domain.product_research.models import PIPELINE_STAGE_ORDER
from jun_commerce.domain.service_compliance.models import RetrievalTrace
from jun_commerce.domain.shared.control_plane import PolicyVersion, Role
from jun_commerce.infrastructure.erp import ERPStubAdapter
from jun_commerce.infrastructure.knowledge import InMemoryApiKeyRoleResolver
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
from jun_commerce.infrastructure.repositories.service_compliance_golden import load_service_p1_cases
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
    response = client.post("/api/v1/product-research/chat", json={"query": "你好"})
    assert response.status_code == 200
    assert response.json()["intent"] == "qna"
    for keyword, timeframe, count in (
        ("ergonomic wireless mouse", "16m", 9),
        ("fidget spinner", "4m", 2),
    ):
        result = client.post(STREAM, json={"keyword": keyword, "timeframe": timeframe})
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
        assert client.post(RUNS, headers=auth, json=body).status_code == 403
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
        assert client.post(decide, headers=auth, json=approve).status_code == 403
    decision = client.post(decide, headers=MANAGER, json=approve)
    assert decision.status_code == 200
    assert decision.json() == {
        "approval_id": run["approval_id"],
        "state": "approved",
        "approvals_received": ["采购经理"],
        "required_approvers": ["采购经理"],
    }
    for key in (None, "invalid", "buyer-key", "viewer-key"):
        assert client.post(resume, headers={"X-API-Key": key} if key else {}).status_code == 403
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


def test_supply_and_ledger(client: TestClient) -> None:
    path = SUPPLY
    client.headers.update(PLANNER)
    result = client.post(
        path, json={"sku": "store-A_T恤_白_M", "idempotency_key": "api-test"}
    ).json()
    assert Decimal(result["net_gap"]) == 230 and result["suggested_qty"] == 240
    assert result["stop_reason"] is None
    records = client.get("/api/v1/audit/ledger").json()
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
            assert client.post(SUPPLY, json=body, headers=auth).status_code == 403
            assert drafts.get_by_idempotency_key(key) is None
        records = client.get("/api/v1/audit/ledger").json()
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
    chat = client.post(CHAT, json={"query": TREND}).json()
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
            assert client.post(CHAT, json={"query": TREND}).status_code == 200
            response = client.post(INQUIRY, json={"message": message}, headers=headers)
            assert response.status_code == 200
            assert all(contact not in response.text for contact in contacts)
            isolated = response.json()["isolated_message"]
            assert isolated.startswith("<untrusted_customer_text>退货咨询")
            assert isolated.endswith("</untrusted_customer_text>")
            assert "[REDACTED]" in isolated
        assert len(app.state.container.llm.calls) == 0


def test_profit_and_ads(client: TestClient) -> None:
    bridge = client.post("/api/v1/profit/bridge", json={"order_no": "P1"}).json()
    assert len(bridge["calibers"]) == 4 and bridge["deduction_scope"]["items"]
    assert bridge["net_sales"] == "850.00" and bridge["contribution_profit"] == "300.00"
    assert isinstance(bridge["contribution_rate"], str)
    assert bridge["contribution_rate_display"] == "35.29%"
    path = "/api/v1/ads/funnel"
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
        assert client.post(path, json=payload).status_code == 403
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
        assert client.post(path, json=body, headers=headers).status_code == 403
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
    assert client.post(path, headers={"X-API-Key": "invalid"}, json=body).status_code == 403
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
    path = ADS + "search-term-review"
    body = {"search_terms": ["reading light"]}
    response = client.post(path, json=body)
    assert response.status_code == 200
    (item,) = response.json()
    assert item["status"] == "handoff_no_applicable_rule"
    assert item["handoff_required"] and not item["auto_batch_negated"]
    assert client.post(path, json={**body, "auto_batch_negated": True}).status_code == 422


def test_ads_data_quality(client: TestClient):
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
