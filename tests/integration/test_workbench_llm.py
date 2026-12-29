"""Exercise the actual workbench lifespan and model transport without network access."""

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.config import Settings
from jun_commerce.infrastructure.llm import OpenAICompatibleLLMAdapter, StubLLMAdapter
from jun_commerce.infrastructure.repositories.profit_reconciliation_golden import (
    load_profit_p2_cases,
)
from jun_commerce.interfaces.api import LLM_PATHS
from jun_commerce.interfaces.api.app import create_app

CHAT = "/api/v1/product-research/chat"
LOCAL = ("127.0.0.1", 50400)
KEY = "synthetic-model-credential"


def _login(client, user="ops_demo"):
    result = client.post("/api/v1/auth/login", json={"username": user, "password": user + "-demo"})
    assert result.status_code == 200
    return {"Authorization": "Bearer " + result.json()["access_token"]}


def _reply(content):
    return 200, json.dumps({"choices": [{"message": {"content": content}}]})


@pytest.fixture
def online():
    settings = Settings.model_construct(
        llm_provider="deepseek",
        deepseek_api_key=SecretStr(KEY),
        deepseek_model="sample-chat",
        research_data_mode="http",
        erp_mode="stub",
        service_knowledge_mode="pgvector",
    )
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        patch("jun_commerce.infrastructure.llm.openai_compatible._post") as transport,
        patch("jun_commerce.infrastructure.scrapers.http_scrapers._transport") as scraper,
    ):
        yield transport
    scraper.assert_not_called()


def test_online_model_reaches_each_business_service_and_stays_isolated(online):
    app = create_app(research_from_env=True)
    initial = app.state.container
    with TestClient(app, client=LOCAL) as client:
        health = client.get("/health")
        info = health.json()["settings"]
        assert info["llm_enabled"] and info["llm_provider"] == "deepseek"
        assert info["erp_mode"] == "stub" and info["research_data_mode"] == "http"
        assert KEY not in health.text
        c = app.state.container
        assert isinstance(c.llm, OpenAICompatibleLLMAdapter)
        assert c.llm is c.product_research_service.llm is c.profit_service.llm
        assert (
            c.llm
            is c.service_compliance_service.llm
            is c.service_compliance_service.query_rewriter.llm
        )
        assert all(case.service.llm is c.llm for case in c.supply_cases.values())
        assert c.erp_client is None
        headers = _login(client)

        def post(path, body):
            response = client.post(path, json=body, headers=headers)
            assert response.status_code == 200 and KEY not in response.text
            return response.json()

        online.side_effect = [
            _reply(
                '{"intent":"profit","keyword":"台灯","marketplace":"UK","additional_params":{"selling_price":"18"}}'
            ),
            _reply("请补齐采购成本。"),
        ]
        result = post(CHAT, {"query": "在英国卖台灯标价18英镑能赚多少？"})
        assert result["intent_source"] == "llm" and result["intent"] == "profit"
        assert result["keyword"] == "台灯" and result["marketplace"] == "UK"
        assert result["additional_params"] == {"selling_price": "18"}
        assert result["answer"] == "请补齐采购成本。" and online.call_count == 2
        url, sent, body, _ = online.call_args_list[0].args
        assert url == "https://api.deepseek.com/v1/chat/completions"
        assert sent["Authorization"] == "Bearer " + KEY and body["model"] == "sample-chat"
        assert "能赚多少" in body["messages"][-1]["content"]

        online.reset_mock()
        online.side_effect = [
            _reply('{"intent":"policy_search","secondary_intents":["return_policy"]}'),
            _reply('{"semantic_query":"退货政策"}'),
        ]
        result = post("/api/v1/service/inquiry", {"message": "买回去想换一个怎么办？"})
        assert result["intent"] == "policy_search" and result["used_fallback"] is False
        assert online.call_count == 2
        assert "semantic_query" in online.call_args.args[2]["messages"][0]["content"]

        online.reset_mock()
        online.side_effect = [
            _reply(
                '{"horizon_days":30,"budget_limit":100000,"budget_currency":"CNY",'
                '"priority":"high_profit","profit_metric":"unit_contribution_margin"}'
            ),
            _reply('{"allocations":{"S0":5}}'),
        ]
        result = post(
            "/api/v1/procurement/v2/plan", {"query": "未来30天 预算10万元 高利润 单位贡献利润"}
        )
        assert result["executed_orders"] == 0 and online.call_count == 2
        assert "allocations" in online.call_args.args[2]["messages"][0]["content"]

        online.reset_mock()
        online.side_effect = lambda url, headers, payload, timeout: _reply(
            payload["messages"][-1]["content"]
        )
        assert post("/api/v1/supply-chain/explain", {"case_id": "srs_main_230_to_240"})["used_llm"]
        assert post("/api/v1/profit/explain", {"order_nos": ["P1"]})["used_llm"]
        case = load_profit_p2_cases().evidence_hypotheses_case
        result = post(
            "/api/v1/profit/hypotheses",
            {"period": case.period, "store_id": case.store_id, "as_of": case.as_of.isoformat()},
        )
        assert result["finance_confirmation_required"] and online.call_count == 3
        with TestClient(create_app()) as offline:
            assert offline.get("/health").json()["settings"]["llm_provider"] == "stub"
            assert offline.get("/api/v1/auth/me", headers=headers).status_code == 401
            result = offline.post(CHAT, json={"query": "什么是 FBA？"}, headers=_login(offline))
            assert result.json()["intent_source"] == "rules" and online.call_count == 3
    assert app.state.container is initial and isinstance(initial.llm, StubLLMAdapter)


@pytest.mark.parametrize(
    "error", [TimeoutError(), _reply("bad JSON"), _reply('{"intent":"invalid"}')]
)
def test_online_model_failure_falls_back_to_rules(online, error):
    if isinstance(error, Exception):
        online.side_effect = error
    else:
        online.return_value = error
    with TestClient(create_app(research_from_env=True), client=LOCAL) as client:
        headers = _login(client)
        # Score is a deterministic calculation and needs no external market data.
        query = "德国站台灯 评分 demand=80 trend=70 competition=60 profit=50 supply_chain=40"
        result = client.post(CHAT, headers=headers, json={"query": query})
        assert result.status_code == 200 and online.called
        data = result.json()
        assert data["intent_source"] == "rules" and data["intent"] == "score"
        assert data["keyword"] == "台灯" and data["marketplace"] == "DE"
        assert data["mode"] == "single_tool"


@pytest.mark.parametrize("provider", ["stub", "deepseek", "local_sft", "anthropic"])
def test_disabled_or_unavailable_provider_keeps_rules_without_external_calls(online, provider):
    config = Settings.model_construct(research_data_mode="http", llm_provider=provider)
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=config),
        TestClient(create_app(research_from_env=True), client=LOCAL) as client,
    ):
        settings = client.get("/health").json()["settings"]
        assert not settings["llm_enabled"] and settings["llm_provider"] == "stub"
        response = client.post(CHAT, headers=_login(client), json={"query": "什么是 FBA？"})
        assert (
            response.json()["intent_source"] == "rules"
            and "亚马逊物流" in response.json()["answer"]
        )
    online.assert_not_called()


def test_model_paths_require_local_session_and_permissions_before_inference(online):
    app = create_app(research_from_env=True)
    with TestClient(app, client=LOCAL) as client:
        for path in LLM_PATHS:
            response = client.post(path, json={}, headers={"X-API-Key": "planner-key"})
            assert response.status_code == 401, path
        bad_role = _login(client, "finance_demo")
        assert client.post(CHAT, json={"query": "水杯"}, headers=bad_role).status_code == 403
        assert (
            client.post(
                CHAT, json={"query": "台灯 buyer@example.invalid"}, headers=_login(client)
            ).status_code
            == 422
        )
    with TestClient(app, client=("192.0.2.5", 50400)) as client:
        session = _login(client)
        for path in LLM_PATHS:
            assert client.post(path, json={}, headers=session).status_code == 403, path
    online.assert_not_called()


def test_report_receipt_counts_physical_model_calls_and_never_retries_timeout():
    from jun_commerce.infrastructure.scrapers import http_scrapers

    config = Settings.model_construct(
        llm_provider="deepseek",
        deepseek_api_key=SecretStr(KEY),
        research_data_mode="http",
        scraper_delay_seconds=0,
        scraper_max_retries=0,
    )

    def fetch(url, headers, timeout):
        if "trends.google" in url:
            return 200, '{"data":[{"date":"2026-01","value":30},{"date":"2026-02","value":40}]}'
        if "www.amazon.com/s" in url:
            return 200, '[{"asin":"B0TEST0001","title":"Sample","price":10}]'
        return 200, "[]"

    narrative = _reply(
        json.dumps(
            {
                "focus": "profit",
                "summary": "优先核实成本与售价是否匹配，避免高估利润。",
                "next_step": "核对供应商报价与平台费率后重算利润。",
            }
        )
    )
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=config),
        patch("jun_commerce.infrastructure.llm.openai_compatible._post") as model,
        patch.object(http_scrapers, "_transport", fetch),
        patch.object(http_scrapers, "_trends_session", return_value=fetch),
        TestClient(create_app(research_from_env=True), client=LOCAL) as client,
    ):
        headers = _login(client)

        def stream(**options):
            response = client.post(
                "/api/v1/product-research/pipeline/stream",
                json={"keyword": "台灯", **options},
                headers=headers,
            )
            return json.loads(response.text.strip().split("data: ")[-1])

        model.side_effect = [
            narrative,
            TimeoutError(),
            _reply(
                '{"intent":"full_pipeline","keyword":"台灯",'
                '"marketplace":"US","additional_params":{}}'
            ),
            narrative,
        ]
        ok = stream()
        assert ok["report_source"] == "llm" and ok["llm_attempts"] == 1
        assert ok["direct_attempts"] > 0 and ok["paid_attempts"] == 0
        assert "核对供应商报价" in ok["narrative_action"] and "台灯" not in str(model.call_args)
        failed = stream()
        assert failed["report_source"] == "fallback" and failed["llm_attempts"] == 1
        assert "调用失败" in failed["report_reason"] and model.call_count == 2
        disabled = stream(use_llm=False)
        assert disabled["report_source"] == "rules" and disabled["llm_attempts"] == 0
        assert not disabled["narrative_summary"] and model.call_count == 2
        result = client.post(CHAT, headers=headers, json={"query": "台灯 产品调研"}).json()
        assert result["intent_source"] == result["report_source"] == "llm"
        assert result["llm_attempts"] == 2 and model.call_count == 4
        assert result["narrative_summary"] in result["report_markdown"]
        assert KEY not in str(result)
