"""Offline workbench acceptance checks (ACC-010, 011, 027, 028, 034, 035, 039, 042)."""

from decimal import Decimal
from unittest.mock import patch

import httpx
import plotly.graph_objects as go
import pytest
from typer.testing import CliRunner

from jun_commerce.domain.shared.tools import build_default_tool_registry
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    load_golden_service_cases,
)
from jun_commerce.interfaces.cli.main import app, handle_repl_command
from jun_commerce.interfaces.web import app as workbench
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient, golden_service_key
from jun_commerce.interfaces.web.charts import (
    build_ads_funnel_bar,
    build_profit_bridge_waterfall,
    build_research_stages_chart,
)

runner = CliRunner()
QUERY = "无线鼠标 完整调研"


def invoke(*args: str, stdin: str = "") -> str:
    result = runner.invoke(app, list(args), input=stdin, env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.exception
    return result.output


def test_health_and_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "private-marker")
    health = invoke("health")
    assert "stub" in health and "25" in health
    for forbidden in ("private-marker", "api_key", "://", "base_url", "/Users/", "model_path"):
        assert forbidden not in health
    registry = build_default_tool_registry()
    assert "25" in invoke("tools")
    module = "service_compliance"
    filtered = invoke("tools", "--module", module)
    assert module in filtered and "product_research" not in filtered
    assert all(t.name in filtered for t in registry.list_by_module(module))


def test_research_and_repl() -> None:
    assert "full_pipeline" in invoke("research", QUERY)
    assert "/exit" in (handle_repl_command("/help") or "")
    assert handle_repl_command("/tools") == "tools"
    assert handle_repl_command("/clear") == "clear"
    assert "2/3" in (handle_repl_command("/cache", 2, 3) or "")
    assert handle_repl_command("/exit") == "exit"
    assert handle_repl_command(QUERY) is None
    output = invoke("research", stdin="/help\n你好\n/cache\n/exit\n")
    assert "qna" in output and "缓存命中" in output


def test_single_tool_and_replenishment_credentials() -> None:
    query = "ergonomic wireless mouse trend timeframe=16m"
    with WorkbenchApiClient() as client:
        tool = client.research_chat(query)["tool_result"]
        assert tool and tool["source"] and tool["confidence"]
        assert isinstance(tool["data"], dict) and tool["data"]["trend_data"]
        with patch.object(workbench, "st") as ui:
            ui.chat_input.return_value = query
            workbench.research(client)
            rendered = ui.json.call_args.args[0]
            assert rendered["data"] == tool["data"]
            assert str(tool["source"]) in ui.text.call_args.args[0]
            assert str(tool["confidence"]) in ui.text.call_args.args[0]
        with pytest.raises(httpx.HTTPStatusError) as denied:
            client.supply_chain_replenish(api_key="viewer-key")
        assert denied.value.response.status_code == 403
        assert client.supply_chain_replenish(api_key="planner-key")["suggested_qty"] == 240
    output = invoke("research", query)
    assert all(label in output for label in ("来源", "置信度", "trend_data"))
    failure = runner.invoke(app, ["supply-chain", "--api-key", "viewer-key"])
    assert failure.exit_code == 1 and "无权限" in failure.output
    assert "viewer-key" not in failure.output


def test_golden_commands() -> None:
    plan = invoke("supply-chain")
    assert all(s in plan for s in ("230", "240", "停止原因", "需要审批"))
    bridge = invoke("profit", "--order-no", "P1")
    assert all(s in bridge for s in ("850.00", "300.00", "35.29%", "扣费范围表", "ad_fee"))
    assert "14.71%" in invoke("ads")
    safety = load_golden_service_cases().inquiry_cases["safety"].message
    assert "3C 安全升级 True" in invoke("service", safety)
    denied = runner.invoke(app, ["service", "查询", "--api-key", "invalid-marker"])
    assert denied.exit_code != 0 and "无权限" in denied.output
    assert "invalid-marker" not in denied.output


def test_workbench_session() -> None:
    with WorkbenchApiClient() as client:
        health = client.health()
        assert health["tools_count"] == len(client.list_tools()["tools"]) == 25
        tools = client.list_tools("service_compliance")["tools"]
        assert tools and all(t["module"] == "service_compliance" for t in tools)
        plan = client.supply_chain_replenish()
        assert Decimal(str(plan["net_gap"])) == 230 and plan["suggested_qty"] == 240
        records = client.audit_ledger()
        assert records and all(r["policy_version"] for r in records)
        cases = load_golden_service_cases().inquiry_cases
        key = golden_service_key()
        safety = client.service_inquiry(cases["safety"].message, key)
        assert safety["safety_escalated"] and safety["handoff_required"]
        search = client.knowledge_search(cases["supported"].message, key, limit=10)
        ids = {hit["rule_id"] for hit in search["hits"]}
        assert "returns" in ids and "internal" not in ids
        with pytest.raises(httpx.HTTPStatusError) as denied:
            client.knowledge_search("查询", "invalid-marker")
        assert denied.value.response.status_code == 403


def test_remote_transport_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "workbench.test"
        if request.method == "GET":
            assert request.url.path == "/api/v1/tools"
            assert request.url.params["module"] == "ads"
            assert "X-API-Key" not in request.headers
            return httpx.Response(200, json={"tools": []})
        assert request.url.path == "/data-lab/knowledge/search"
        assert request.headers["X-API-Key"] == "test-marker"
        assert b"test-marker" not in request.content
        return httpx.Response(403)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    with WorkbenchApiClient("https://workbench.test") as client:
        with pytest.raises(httpx.HTTPStatusError):
            client.knowledge_search("查询", "test-marker")
        assert client.list_tools("ads")["tools"] == []


def test_figures_from_workbench_responses() -> None:
    with WorkbenchApiClient() as client:
        bridge = client.profit_bridge()
        assert bridge["contribution_rate_display"] == "35.29%"
        waterfall = build_profit_bridge_waterfall(bridge)
        assert isinstance(waterfall, go.Figure) and waterfall.data[0].type == "waterfall"
        trace = waterfall.data[0]
        assert "refund" not in trace.x and "discount" not in trace.x
        assert Decimal(str(trace.y[-1])) == 300
        assert client.ads_funnel()["groups"][0]["acos_display"] == "14.71%"
        assert client.ads_funnel("acc_042_zero_denominators")["groups"][0]["acos"] is None
        grouped = client.ads_funnel("acc_035_grouping_and_blocking")
        bars = build_ads_funnel_bar(grouped["groups"])
        assert isinstance(bars, go.Figure) and len(bars.data) == 2
        assert all(t.type == "bar" and len(set(t.x)) == 3 for t in bars.data)
        chat = client.research_chat(QUERY)
        assert chat["mode"] == "full_pipeline" and chat["pipeline_stages"]
        stages = [{"stage": name} for name in chat["pipeline_stages"]]
        chart = build_research_stages_chart(stages)
        assert isinstance(chart, go.Figure) and chart.data[0].type == "bar"
        assert len(chart.data[0].y) == 9 and chart.data[0].text[0] == "完成"
