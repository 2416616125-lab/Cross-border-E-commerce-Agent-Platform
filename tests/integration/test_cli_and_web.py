"""Offline workbench acceptance checks (ACC-010, 011, 027, 028, 034, 035, 039, 042)."""

from decimal import Decimal
from unittest.mock import patch

import httpx
import plotly.graph_objects as go
import pytest
from typer.testing import CliRunner

from jun_commerce.domain.product_research import PIPELINE_STAGE_ORDER
from jun_commerce.domain.shared.tools import build_default_tool_registry
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    load_golden_service_cases,
)
from jun_commerce.interfaces.cli.main import app, handle_repl_command
from jun_commerce.interfaces.web import app as workbench
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient, golden_service_key
from jun_commerce.interfaces.web.charts import (
    build_ads_funnel_bar,
    build_competitor_price_chart,
    build_composite_score_radar,
    build_profit_bridge_waterfall,
    build_research_stages_chart,
    build_review_sentiment_chart,
    build_trend_series_chart,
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
    assert handle_repl_command("/exit") == "exit"
    assert handle_repl_command(QUERY) is None
    output = invoke("research", stdin="/help\n你好\n/cache\n/exit\n")
    assert "qna" in output and "缓存命中" in output


def test_acc_010_cache_commands() -> None:
    query = "trend ergonomic wireless mouse timeframe=16m"
    output = invoke(
        "research",
        stdin=(
            f"{query}\n{query}\n/cache\n/cache stats\n/cache clear\n"
            f"/cache\n{query}\n/cache\n/exit\n"
        ),
    )
    assert output.count("entries=1 hits=1 misses=1 ttl_seconds=21600") == 2
    assert "已清空缓存 1 条" in output
    assert "entries=0 hits=1 misses=1" in output
    assert "entries=1 hits=1 misses=2" in output


def test_acc_010_research_charts() -> None:
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")

        def data(query: str) -> dict[str, object]:
            tool = client.research_chat(query)["tool_result"]
            assert tool and isinstance(tool["data"], dict)
            return tool["data"]

        competitors = data("competitor ergonomic wireless mouse")["competitors"]
        points = data("trend ergonomic wireless mouse timeframe=16m")["trend_data"]
        assert isinstance(competitors, list) and isinstance(points, list)
        prices = build_competitor_price_chart(competitors)
        trend = build_trend_series_chart(points)
        sentiment = build_review_sentiment_chart(data("review asins=B0GOLD0000,B0GOLD0001"))
        radar = build_composite_score_radar(
            data("score mouse demand=80 trend=70 competition=60 profit=50 supply_chain=40")
        )
        for fig, kind in (
            (prices, "bar"),
            (trend, "scatter"),
            (sentiment, "pie"),
            (radar, "scatterpolar"),
        ):
            assert isinstance(fig, go.Figure) and fig.data[0].type == kind
        assert tuple(prices.data[0].y) == (20, 25)
        assert len(trend.data[0].x) == 16 and trend.data[0].y[-1] == 56
        assert tuple(sentiment.data[0].values) == tuple(map(Decimal, ("0.4", "0.2", "0.4")))
        assert tuple(radar.data[0].r) == (80, 70, 60, 50, 40)


def test_acc_002_pipeline_stage_results() -> None:
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        mouse = workbench._research_chat(
            client, "full research ergonomic wireless mouse timeframe=16m"
        )
        stages = mouse.pipeline_stage_results
        assert [row["stage"] for row in stages] == [stage.value for stage in PIPELINE_STAGE_ORDER]
        assert stages[0]["status"] == "completed"
        assert stages[6]["status"] == "failed"
        assert stages[6]["error"] == "未提供成本参数，待补充成本"
        assert stages[6]["data"] is None

        stopped = workbench._research_chat(client, "full research fidget spinner timeframe=4m")
        assert stopped.early_stop_reason == "trend_down"
        rows = stopped.pipeline_stage_results
        assert [row["status"] for row in rows] == ["completed"] * 2 + ["skipped"] * 7
        assert all(row["error"] is None and row["data"] is None for row in rows[2:])


@pytest.mark.parametrize("remote", [False, True])
def test_acc_010_pipeline_charts(remote: bool) -> None:
    with WorkbenchApiClient() as client, patch.object(workbench, "st") as ui:
        client.login("ops_demo", "ops_demo-demo")
        ui.chat_input.return_value = (
            "full research ergonomic wireless mouse timeframe=16m selling_price=30 "
            "cost_price=8 shipping_fee=2 duty_rate=0.05 category=electronics "
            "weight_grams=301 size_tier=small_standard fee_schedule_version=amz-us-2026-v1"
        )
        if remote:
            payload = workbench._research_chat(client, ui.chat_input.return_value)
            score = payload.pipeline_stage_results[-1]["data"]
            assert isinstance(score, dict) and isinstance(score["total_score"], str)
            response = httpx.Response(
                200,
                content=payload.model_dump_json(),
                request=httpx.Request(
                    "POST", "https://example.invalid/api/v1/product-research/chat"
                ),
            )
            with (
                WorkbenchApiClient("https://example.invalid") as http_client,
                patch.object(httpx.Client, "post", return_value=response),
            ):
                workbench.research(http_client)
        else:
            workbench.research(client)
        assert list(ui.plotly_chart.call_args_list[0].args[0].data[0].text) == ["完成"] * 9
        traces = [call.args[0].data[0].type for call in ui.plotly_chart.call_args_list]
        assert traces == ["bar", "scatter", "bar", "pie", "scatterpolar"]


def test_single_tool_and_replenishment_credentials() -> None:
    query = "ergonomic wireless mouse trend timeframe=16m"
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        tool = client.research_chat(query)["tool_result"]
        assert tool and tool["source"] and tool["confidence"]
        assert isinstance(tool["data"], dict) and tool["data"]["trend_data"]
        from jun_commerce.interfaces.web import view_research

        with (
            patch.object(workbench, "st") as ui,
            patch.object(
                view_research, "_tool_details", wraps=view_research._tool_details
            ) as details,
        ):
            ui.chat_input.return_value = query
            workbench.research(client)
            trace = ui.plotly_chart.call_args.args[0].data[0]
            assert trace.type == "scatter"
            assert list(trace.x) == [point["label"] for point in tool["data"]["trend_data"]]
            details.assert_called_once_with(ui, tool["data"])
            ui.json.assert_not_called()
            assert str(tool["source"]) in ui.text.call_args.args[0]
            assert str(tool["confidence"]) in ui.text.call_args.args[0]
        client.logout()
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
        client.login("ops_demo", "ops_demo-demo")
        health = client.health()
        assert health["tools_count"] == len(client.list_tools()["tools"]) == 25
        tools = client.list_tools("service_compliance")["tools"]
        assert tools and all(t["module"] == "service_compliance" for t in tools)
        plan = client.supply_chain_replenish()
        assert Decimal(str(plan["net_gap"])) == 230 and plan["suggested_qty"] == 240
        with pytest.raises(httpx.HTTPStatusError) as denied:
            client.audit_ledger()
        assert denied.value.response.status_code == 403
        client.logout()
        client.login("maintainer", "maintainer-demo")
        records = client.audit_ledger()
        assert records and all(r["policy_version"] for r in records)
        client.logout()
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
        client.login("ops_demo", "ops_demo-demo")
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
