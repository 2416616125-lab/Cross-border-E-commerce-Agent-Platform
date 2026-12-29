"""Workflow checks on the isolated in-memory workbench."""

from unittest.mock import patch

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.application.product_research_service import ProductResearchService
from jun_commerce.domain.product_research.intent import parse_intent_rule_based
from jun_commerce.domain.product_research.models import ResearchIntent
from jun_commerce.domain.service_compliance.intent_and_rewrite import (
    parse_service_intent_rule_based,
)
from jun_commerce.domain.service_compliance.models import ServiceIntent
from jun_commerce.interfaces.web import app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.presentation import ADS, SERVICE, search_results
from jun_commerce.interfaces.web.view_research import _research_chat

_PARAMS = dict(
    selling_price="29.99",
    cost_price="8",
    shipping_fee="2",
    duty_rate="0.05",
    weight_grams="301",
    size_tier="small_standard",
    category="electronics",
)


def test_research_intent_examples_and_cache_disclosure() -> None:
    parsed = parse_intent_rule_based("帮我分析宠物饮水机的市场机会")
    assert parsed.intent is ResearchIntent.FULL_PIPELINE and parsed.keyword == "宠物饮水机"
    with WorkbenchApiClient(None) as client:
        client.login("ops_demo", "ops_demo-demo")
        question = _research_chat(client, "什么是 FBA？")
        assert "亚马逊物流" in question.answer and question.paid_attempts == 0
        for cached in (False, True):
            response = _research_chat(client, "ergonomic wireless mouse 市场概览")
            assert response.tool_result["cached"] is cached
            assert response.paid_attempts == 0
        events = client.research_pipeline_stream("ergonomic wireless mouse", include_details=True)
        assert events[-1]["data"]["paid_attempts"] == 0
        assert "paid_limit" in events[-1]["data"]


def test_standalone_fees_require_grant_and_do_not_start_collection() -> None:
    with (
        WorkbenchApiClient(None) as client,
        patch.object(ProductResearchService, "run_full_pipeline") as run,
        patch.object(ProductResearchService, "classify_intent") as classify,
    ):
        client.login("ops_demo", "ops_demo-demo")
        estimate = client.research_profit("US", _PARAMS)
        assert estimate["data"]["net_profit"] == {"currency": "USD", "cents": 1289}
        assert estimate["source"] == "amz-us-2026-v1"
        assert client.research_profit("US", {**_PARAMS, "fee_schedule_version": "unknown"})["error"]
        client.logout()
        client.login("cs_demo", "cs_demo-demo")
        with pytest.raises(httpx.HTTPStatusError) as forbidden:
            client.research_profit("US", _PARAMS)
        assert forbidden.value.response.status_code == 403
        run.assert_not_called()
        classify.assert_not_called()


def test_price_only_query_opens_estimator_and_invalid_data_stays_local(monkeypatch) -> None:
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    page = AppTest.from_file(app.__file__, default_timeout=15).run()
    page.text_input[0].input("ops_demo")
    page.text_input[1].input("ops_demo-demo")
    page.form_submit_button[0].click().run()
    page.sidebar.radio[0].set_value("选品调研").run()
    page.sidebar.radio[1].set_value("选品问答").run()
    page.chat_input[0].set_value("计算一下卖 $29.99 的利润").run()
    next(b for b in page.button if b.label == "去补充利润参数").click().run()
    assert not page.exception and page.sidebar.radio[1].value == "单项调研"
    assert page.segmented_control[1].value == "单品利润测算"
    assert page.text_input(key="calc_selling_price").value == "29.99"
    with (
        patch.object(WorkbenchApiClient, "research_profit") as estimate,
        patch.object(WorkbenchApiClient, "research_pipeline_stream") as stream,
    ):
        next(b for b in page.button if b.label == "仅测算利润").click().run()
        assert any("请填齐" in w.value for w in page.warning)
        assert all(w.key != "rs_keyword" for w in page.text_input)
        page.sidebar.radio[1].set_value("完整调研").run()
        assert not page.text_input(key="rs_selling_price").value
        page.text_input(key="rs_keyword").input("lamp")
        page.text_input(key="rs_timeframe").input("0m")
        next(b for b in page.button if b.label == "开始调研").click().run()
        assert any("时间范围" in w.value for w in page.warning)
        estimate.assert_not_called()
        stream.assert_not_called()


def test_lookup_preserves_access_and_routes_to_the_requested_service() -> None:
    grants = {"service:support"}
    assert not list(search_results([SERVICE], grants, "合规预审"))
    assert list(search_results([ADS], {"ads:operate"}, "acos")) == [(ADS, "投放分析")]
    assert list(search_results([SERVICE], grants, "RMA")) == [(SERVICE, "退货处理")]
    assert list(search_results([SERVICE], grants, "退货率")) == [(SERVICE, "退货根因分析")]
    assert parse_service_intent_rule_based("退货政策").intent is ServiceIntent.POLICY_SEARCH
    assert parse_service_intent_rule_based("退货率").intent is ServiceIntent.RMA_RETURN_RATE


def test_grouped_tools_preserve_selection_and_route_deep_links():
    from unittest.mock import MagicMock

    from jun_commerce.interfaces.web import view_research as view

    ui = MagicMock()
    ui.session_state = {"jc_target": "评论分析"}
    ui.segmented_control.return_value = None
    with (
        patch.object(view, "active_section", return_value="单项调研") as section,
        patch.object(view, "_single_research") as single,
        patch.object(view, "_calculator") as calculator,
    ):
        client = MagicMock()
        view.research(client, ui)
        assert single.call_args.args[2] == "review"
        assert "jc_target" not in ui.session_state
        assert ui.segmented_control.call_args.kwargs["default"] == "评论分析"
        view.research(client, ui)
        assert ui.session_state["rs_tool"] == "评论分析"
        ui.segmented_control.side_effect = ["利润与寻源", None]
        view.research(client, ui)
        calculator.assert_called_once()
        section.return_value = "趋势分析"
        view.research(client, ui)
        assert single.call_args.args[2] == "trend"
        assert ui.session_state["rs_tool"] == "趋势分析"
