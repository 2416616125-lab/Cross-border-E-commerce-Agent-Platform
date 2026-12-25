import json
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.config import Settings
from jun_commerce.domain.product_research.models import PIPELINE_STAGE_ORDER
from jun_commerce.domain.service_compliance.models import RetrievalTrace
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    load_golden_service_cases,
)
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container

SUPPLY = "/api/v1/supply-chain/replenish"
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
