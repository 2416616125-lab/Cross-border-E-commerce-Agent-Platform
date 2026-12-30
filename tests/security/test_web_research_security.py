"""Online research must authenticate and validate inputs before collection."""

import json
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.config import Settings
from jun_commerce.infrastructure.scrapers import http_scrapers
from jun_commerce.interfaces.api.app import app

CHAT = "/api/v1/product-research/chat"
STREAM = "/api/v1/product-research/pipeline/stream"


@pytest.fixture
def collection():
    transport = Mock(side_effect=TimeoutError("synthetic-search-marker"))
    settings = Settings(
        _env_file=None,
        research_data_mode="http",
        scraper_max_retries=0,
        scraper_delay_seconds=0,
        searchapi_api_key=SecretStr("synthetic-search-marker"),
    )
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        patch.object(http_scrapers, "_transport", transport),
        patch.object(http_scrapers, "_trends_session", return_value=transport),
    ):
        yield transport


def _login(client: TestClient, name: str) -> dict[str, str]:
    result = client.post("/api/v1/auth/login", json={"username": name, "password": name + "-demo"})
    assert result.status_code == 200
    return {"Authorization": "Bearer " + result.json()["access_token"]}


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (CHAT, {"query": "台灯 产品调研"}),
        (STREAM, {"keyword": "台灯"}),
        (CHAT, {"query": "台灯", "tool": {"stage": "market_overview", "marketplace": "US"}}),
    ],
)
def test_online_collection_requires_local_authorized_session(collection, path, body):
    with TestClient(app, client=("127.0.0.1", 50200)) as client:
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers={"X-API-Key": "planner-key"}).status_code == 401
        denied = _login(client, "finance_demo")
        assert client.post(path, json=body, headers=denied).status_code == 403
        revoked = _login(client, "ops_demo")
        assert client.post("/api/v1/auth/logout", headers=revoked).status_code == 200
        assert client.post(path, json=body, headers=revoked).status_code == 401
    with TestClient(app, client=("192.0.2.4", 50200)) as client:
        headers = _login(client, "ops_demo") | {"X-Forwarded-For": "127.0.0.1"}
        assert client.post(path, json=body, headers=headers).status_code == 403
    collection.assert_not_called()


def test_online_query_and_metadata_never_export_private_values(collection, caplog):
    with TestClient(app, client=("::1", 50200)) as client:
        headers = _login(client, "ops_demo")
        for sensitive in ("buyer@example.invalid", "+1 (202) 555-0143"):
            for path, payload in (
                (CHAT, {"query": f"{sensitive} 产品调研"}),
                (
                    CHAT,
                    {
                        "query": "指定类目",
                        "tool": {
                            "stage": "category",
                            "marketplace": "US",
                            "params": {"category_name": sensitive},
                        },
                    },
                ),
                (CHAT, {"query": f"趋势 台灯 timeframe={sensitive}"}),
                (STREAM, {"keyword": sensitive}),
                (STREAM, {"keyword": "台灯", "timeframe": sensitive}),
                (STREAM, {"keyword": "台灯", "additional_params": {"timeframe": sensitive}}),
            ):
                response = client.post(path, headers=headers, json=payload)
                assert response.status_code == 422
                assert sensitive not in response.text + caplog.text
        collection.assert_not_called()


def test_acc_020_021_no_sample_substitution_on_http_failure(collection, caplog):
    with TestClient(app, client=("127.0.0.1", 50200)) as client:
        headers = _login(client, "ops_demo")
        health = client.get("/health")
        assert "synthetic-search-marker" not in health.text
        response = client.post(
            CHAT,
            json={
                "query": "ergonomic wireless mouse 产品调研 timeframe=16m",
                "paid_request_limit": 4,
            },
            headers=headers,
        )
        assert response.status_code == 200
        rows = response.json()["pipeline_stage_results"]
        assert len(rows) == 9
        assert rows[0]["status"] == "failed" and rows[0]["data"]["total_product_count"] == 0
        assert rows[1]["data"]["direction"] == "stable" and not rows[1]["data"]["trend_data"]
        assert rows[5]["data"]["used_fallback"]
        assert rows[6]["data"] is None and rows[-1]["status"] == "failed"
        assert "low" in response.text and "golden.market" not in response.text
        # Even on failure, market and competitor share one direct/backup search.
        assert collection.call_count == 9
        assert [
            parse_qs(urlsplit(call.args[0]).query)["engine"][0]
            for call in collection.call_args_list
            if urlsplit(call.args[0]).hostname == "www.searchapi.io"
        ] == ["amazon_search", "google_trends", "search_1688", "alibaba_search"]
        assert (
            sum(
                urlsplit(call.args[0]).hostname == "www.amazon.com"
                for call in collection.call_args_list
            )
            == 1
        )
        for call in collection.call_args_list:
            url, sent_headers, _ = call.args
            assert "synthetic-search-marker" not in url
            assert headers["Authorization"] not in str(call)
            if not url.startswith("https://www.searchapi.io/"):
                assert "Authorization" not in sent_headers
        assert "synthetic-search-marker" not in response.text + caplog.text


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (CHAT, {"query": "台灯 产品调研"}),
        (STREAM, {"keyword": "台灯", "additional_params": {"paid_request_limit": "4"}}),
    ],
)
def test_online_collection_defaults_to_direct_only(collection, path, body):
    with TestClient(app, client=("127.0.0.1", 50200)) as client:
        headers = _login(client, "ops_demo")
        for invalid in (True, "1", -1, 1.5):
            rejected = client.post(
                path, headers=headers, json=body | {"paid_request_limit": invalid}
            )
            assert rejected.status_code == 422
        collection.assert_not_called()
        response = client.post(path, headers=headers, json=body)
        assert response.status_code == 200
        if path == STREAM:
            name, payload = response.text.strip().split("\n\n")[-1].splitlines()
            assert name == "event: complete"
            usage = json.loads(payload.removeprefix("data: "))
        else:
            usage = response.json()
        assert usage["research_data_mode"] == "http"
        assert usage["paid_requests"] == [] and usage["paid_limited"]
        assert usage["paid_attempts"] == usage["paid_limit"] == 0
        assert usage["direct_attempts"] == collection.call_count > 0
        assert "未授权付费查询" in usage["report_markdown"]
        assert "golden.market" not in response.text and "SearchApi" not in response.text
        for call in collection.call_args_list:
            url, sent, _ = call.args
            assert urlsplit(url).hostname not in {"www.searchapi.io", "serpapi.com"}
            assert "Authorization" not in sent


@pytest.mark.parametrize("server", [0, 4, 8, 12])
def test_elastic_api_ceiling(server, monkeypatch):
    from jun_commerce.interfaces.api.app import _ResearchCall, create_app
    from jun_commerce.interfaces.api.schemas import ResearchOptions
    from jun_commerce.interfaces.web.view_research import _access

    monkeypatch.setenv("RESEARCH_ELASTIC_MAX_PAID_REQUESTS", str(server))
    settings = Settings(
        _env_file=None,
        research_data_mode="http",
        llm_provider="stub",
        searchapi_api_key=SecretStr("synthetic-key"),
    )
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        TestClient(create_app(research_from_env=True), client=("127.0.0.1", 50200)) as client,
    ):
        health = client.get("/health").json()
        assert health["settings"]["research_max_paid_requests"] == server
        assert health["settings"]["research_paid_request_ceiling"] == 12
        browser = Mock(offline=False)
        browser.health.return_value = health
        assert _access(browser, Mock()).quota == server
        options = ResearchOptions(paid_request_limit=99, use_llm=False)
        runtime = client.app.state.container
        call = _ResearchCall(
            runtime.product_research_service, runtime.settings, options, runtime.research_paid_limit
        )
        assert call.limit == server
        with http_scrapers.research_request(call.limit), http_scrapers.research_request() as budget:
            assert budget.limit == server


@pytest.mark.parametrize("value", ["-1", "13", "abc", "true"])
def test_invalid_budget_rejects_startup(monkeypatch, value):
    from jun_commerce.interfaces.api.app import create_app
    from jun_commerce.interfaces.api.deps import build_workbench_container

    monkeypatch.setenv("RESEARCH_ELASTIC_MAX_PAID_REQUESTS", value)
    with pytest.raises(ValueError, match="Invalid RESEARCH_ELASTIC_MAX_PAID_REQUESTS"):
        create_app()
    with pytest.raises(ValueError, match="Invalid RESEARCH_ELASTIC_MAX_PAID_REQUESTS"):
        build_workbench_container(
            Settings(_env_file=None, research_data_mode="http"),
            knowledge_max_concurrent=2,
            knowledge_queue_timeout_seconds=5,
        )


def test_paid_limit_cannot_be_raised_by_stream_params():
    from concurrent.futures import ThreadPoolExecutor

    settings = Settings(
        _env_file=None,
        research_data_mode="http",
        research_max_paid_requests=1,
        scraper_delay_seconds=0,
        scraper_max_retries=2,
        searchapi_api_key=SecretStr("synthetic-key"),
    )
    transport = Mock(return_value=(200, "[]"))
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        patch.object(http_scrapers, "_transport", transport),
        patch.object(http_scrapers, "_trends_session", return_value=transport),
        TestClient(app, client=("127.0.0.1", 50200)) as client,
    ):
        headers = _login(client, "ops_demo")

        def run(keyword):
            result = client.post(
                STREAM,
                headers=headers,
                json={
                    "keyword": keyword,
                    "paid_request_limit": 4,
                    "additional_params": {"research_max_paid_requests": "99"},
                },
            )
            assert result.status_code == 200 and "付费接口请求 1/1" in result.text
            assert "synthetic-key" not in result.text

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, ["台灯", "水杯"]))
    paid = [
        call.args
        for call in transport.call_args_list
        if urlsplit(call.args[0]).hostname == "www.searchapi.io"
    ]
    assert len(paid) == 2
    assert {parse_qs(urlsplit(url).query)["q"][0] for url, _, _ in paid} == {"台灯", "水杯"}
    for url, sent, _ in paid:
        assert "synthetic-key" not in url and "99" not in url
        assert sent["Authorization"] == "Bearer synthetic-key"


@pytest.mark.parametrize(
    ("stage", "params"),
    [
        ("market_overview", {"paid_request_limit": "4"}),
        ("trend", {"timeframe": "0m"}),
        ("category", {"max_depth": "11"}),
        ("review", {}),
        ("keyword", {"max_keywords": "0"}),
        ("competitor", {"asins": "abc/def"}),
        ("supplier", {"min_price": "30", "max_price": "10"}),
        ("score", {"profit": "101"}),
        ("profit", {}),
    ],
)
def test_rejects_invalid_tool_options_before_collection(collection, stage, params):
    with TestClient(app, client=("127.0.0.1", 50200)) as client:
        payload = {"query": "台灯", "tool": {"stage": stage, "marketplace": "US", "params": params}}
        reply = client.post(CHAT, headers=_login(client, "ops_demo"), json=payload)
        assert reply.status_code == 422
        collection.assert_not_called()


def test_explicit_tool_cannot_escalate_into_pipeline_or_paid_fallback(collection):
    with TestClient(app, client=("127.0.0.1", 50200)) as client:
        payload = {
            "query": "完整调研台灯",
            "tool": {"stage": "market_overview", "marketplace": "US"},
            "use_llm": False,
        }
        reply = client.post(CHAT, headers=_login(client, "ops_demo"), json=payload)
        assert reply.status_code == 200
        result = reply.json()
        assert result["mode"] == "single_tool" and result["intent"] == "market_overview"
        assert result["direct_attempts"] == collection.call_count > 0
        assert result["llm_attempts"] == result["paid_attempts"] == 0
        assert not result["pipeline_stages"] and not result["report_markdown"]
