"""Research through the deployed ASGI entry point, without any external I/O."""

import json
from contextlib import contextmanager
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.config import Settings
from jun_commerce.domain.product_research.models import PIPELINE_STAGE_ORDER
from jun_commerce.infrastructure.scrapers import http_scrapers
from jun_commerce.interfaces.api.app import app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.view_research import _research_chat, synchronous

COSTS = dict(
    selling_price="30",
    cost_price="8",
    weight_grams="301",
    size_tier="small_standard",
    shipping_fee="2",
    duty_rate="0.05",
    category="electronics",
)
QUERY = "维生素AD产品调研 " + " ".join(f"{k}={v}" for k, v in COSTS.items())


@contextmanager
def _server(transport, mode="http", limit=4):
    settings = Settings.model_construct(
        research_data_mode=mode,
        research_max_paid_requests=limit,
        searchapi_api_key=SecretStr("search-marker"),
        scraper_delay_seconds=0,
        scraper_max_retries=0,
        llm_provider="deepseek",
        erp_mode="stub",
    )

    def forward(request):
        response = server.request(
            request.method,
            request.url.path,
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(response.status_code, content=response.content)

    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        patch.object(http_scrapers, "_transport", transport),
        patch.object(http_scrapers, "_trends_session", return_value=transport),
        TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50123)) as server,
        WorkbenchApiClient("http://127.0.0.1", transport=httpx.MockTransport(forward)) as api,
    ):
        api.login("ops_demo", "ops_demo-demo")
        yield api


def test_supplier_table_keeps_original_and_pending_prices():
    from jun_commerce.interfaces.web.view_research import _show_research_data

    ui = MagicMock()
    raw = {"unit_price": {"currency": "CNY", "cents": 5883}}
    _show_research_data(
        ui,
        {
            "offers": [dict(raw, converted_unit_price={"currency": "USD", "cents": 817})],
            "unconverted_offers": [{"unit_price": {"currency": "EUR", "cents": 500}}],
            "fx_note": "1 USD = 7.20 CNY · fixture · 2026-01-15",
        },
    )
    first, pending = ui.dataframe.call_args.args[0]
    assert first["报价"] == "CNY 58.83" and first["折算参考价"] == "USD 8.17"
    assert pending["报价"] == "EUR 5.00" and pending["折算参考价"] == "未折算"
    assert "fixture" in ui.caption.call_args.args[0] and "缺少" in ui.info.call_args.args[0]


def test_acc_002_005_006_007_010_023_configured_web_pipeline() -> None:
    calls = []

    def transport(url, headers, timeout):
        calls.append((url, headers))
        addr = urlsplit(url)
        if addr.hostname == "www.searchapi.io":
            return 200, json.dumps(
                {
                    "organic_results": [
                        {
                            "title": "Sample",
                            "asin": "B0LOCAL123",
                            "extracted_price": 29,
                            "rating": 4,
                            "reviews": 123,
                            "link": "https://example.invalid/sample",
                        }
                    ]
                }
            )
        if "trends.google" in url:
            return 200, '{"data":[{"date":"2026-01","value":30},{"date":"2026-02","value":40}]}'
        if "/dp/" in url:
            return 200, '[{"rating":5,"text":"Good quality"}]'
        if "completion.amazon" in url:
            return 200, '{"suggestions":[{"value":"Sample item"}]}'
        if "alibaba.com" in url:
            return 200, '[{"title":"Supplier","price":3.14,"rating":4.8,"moq":5,"url":"/item"}]'
        if addr.hostname == "www.amazon.com":
            return 200, '[{"asin":"A1","title":"Sample","price":"AUD 44.66"}]'
        return 200, "[]"

    with _server(transport) as api:
        settings = api.health()["settings"]
        assert settings["research_data_mode"] == "http"
        assert settings["llm_provider"] == settings["erp_mode"] == "stub"
        assert not calls
        ui = MagicMock()
        ui.chat_input.return_value = QUERY
        synchronous(api, ui, paid_request_limit=4)
        assert list(ui.plotly_chart.call_args_list[0].args[0].data[0].text) == ["完成"] * 9
        report = ui.markdown.call_args.args[0]
        assert "维生素AD (US)" in report and "SearchApi (Amazon Search)" in report
        assert "利润率 0.43" in report and "来源" in report and "置信度" in report
        assert "search-marker" not in report and "golden." not in report
        summary = next(
            call.args[0] for call in ui.html.call_args_list if "商品样本" in call.args[0]
        )
        assert "<dt>商品样本</dt><dd>1</dd>" in summary
        assert "<dt>中位价</dt><dd>USD 29.00</dd>" in summary
        assert ui.dataframe.call_args_list[0].args[0][0]["ASIN"] == "B0LOCAL123"
        assert "评论样本 1 条" in str(ui.text.call_args_list)
        assert ui.dataframe.call_args_list[1].args[0][0]["报价"] == "USD 3.14"
        assert len(calls) == 8
        for url, headers in calls:
            addr = urlsplit(url)
            params = parse_qs(addr.query)
            if addr.hostname != "www.amazon.com":
                assert "Cookie" not in headers
            if addr.hostname == "www.searchapi.io":
                assert headers["Authorization"] == "Bearer search-marker"
                assert params["q"] == ["维生素AD"]
            else:
                assert "Authorization" not in headers
            assert "search-marker" not in url and "selling_price" not in url
            assert "cost_price" not in url and "duty_rate" not in url
        stream = api.research_pipeline_stream("维生素AD", additional_params=COSTS)
        assert [e["data"]["stage"] for e in stream[:-1]] == [s.value for s in PIPELINE_STAGE_ORDER]
        assert stream[-1]["event"] == "complete"
        assert stream[-1]["data"]["direct_attempts"] == 0
        assert stream[-1]["data"]["paid_requests"] == []
        assert "利润率 0.43" in stream[-1]["data"]["report_markdown"]
        single = MagicMock()
        single.chat_input.return_value = "市场概览 维生素AD"
        synchronous(api, single)
        assert "USD 29.00" in str(single.html.call_args_list)
        assert "SearchApi (Amazon Search)" in str(single.text.call_args_list)
        assert len(calls) == 8


def test_acc_002_004_stream_early_stop_and_offline_isolation() -> None:
    calls = []

    def transport(url, headers, timeout):
        calls.append(url)
        if "trends.google" in url:
            return 200, '{"data":[{"date":"2026-01","value":90},{"date":"2026-02","value":10}]}'
        return 200, '[{"asin":"B0SAMPLE12","title":"Sample","rating":4,"price":10}]'

    with _server(transport) as api:
        events = api.research_pipeline_stream("便携灯", "UK", "2m")
        assert [e["event"] for e in events] == ["stage", "stage", "complete"]
        assert events[-1]["data"]["early_stop_reason"] == "trend_down"
        assert len(calls) == 3
        assert "www.amazon.co.uk" in calls[0] and parse_qs(urlsplit(calls[0]).query)["k"] == [
            "便携灯"
        ]
        assert "trends.google" in calls[-1]
        with WorkbenchApiClient() as offline:
            offline.login("ops_demo", "ops_demo-demo")
            assert offline.health()["settings"]["research_data_mode"] == "golden"
            assert (
                "golden.market"
                in _research_chat(offline, "完整调研 ergonomic wireless mouse").report_markdown
            )
        assert len(calls) == 3
    with _server(transport, "golden") as api:
        assert api.health()["settings"]["research_data_mode"] == "golden"
        assert (
            "golden.market"
            in _research_chat(api, "完整调研 ergonomic wireless mouse").report_markdown
        )
        assert len(calls) == 3


def test_acc_002_004_007_020_021_sparse_search_inputs() -> None:
    engines = []

    def transport(url, headers, timeout):
        address = urlsplit(url)
        if address.hostname == "www.amazon.com" and address.path == "/s":
            return (
                200,
                """<div data-component-type="s-search-result" data-asin="B0TEST0001">
                <h2>Sample</h2>
                <a aria-label="9,124 ratings" class="s-underline-text">(9.1K)</a>
                <a class="s-underline-text"><span class="a-price">
                <span class="a-offscreen">$22.97</span>
                <span class="a-price-whole">22</span></span></a></div>""",
            )
        if address.hostname != "www.searchapi.io":
            return 200, "[]"
        engine = parse_qs(address.query)["engine"][0]
        engines.append(engine)
        if engine == "google_trends":
            timeline = [
                {
                    "timestamp": 1704067200 + day * 86400,
                    "values": [{"extracted_value": value, "has_data": day < 3}],
                }
                for day, value in enumerate([80, 70, 60] + [0] * 50)
            ]
            return 200, json.dumps({"interest_over_time": {"timeline_data": timeline}})
        if engine == "amazon_product":
            return 200, '{"product":{"title":"Sample","asin":"B0TEST0001","rating":5}}'
        item = {"title": "Offer", "link": "https://example.invalid/p", "extracted_minimum_order": 2}
        if engine == "search_1688":
            item.update(price="¥58.83", currency="CNY", extracted_price=58.83)
        else:
            item.update(price="$354-386", extracted_price_min=354, extracted_price_max=386)
        return 200, json.dumps({"organic_results": [item]})

    with _server(transport) as api:
        ui = MagicMock()
        ui.chat_input.return_value = "维生素AD产品调研"
        synchronous(api, ui, paid_request_limit=4)
        assert engines == ["google_trends", "amazon_product", "search_1688", "alibaba_search"]
        statuses = list(ui.plotly_chart.call_args_list[0].args[0].data[0].text)
        assert statuses[1] == "数据不足" and statuses[4] == "无样本"
        assert statuses[7:] == ["完成", "证据不足"]
        assert "趋势序列不足" in str(ui.info.call_args_list)
        assert "评论样本" not in str(ui.text.call_args_list)
        assert ui.dataframe.call_args_list[0].args[0][0]["评价数"] == 9124
        quotes = ui.dataframe.call_args_list[1].args[0]
        assert len(quotes) == 1 and quotes[0]["报价"] == "CNY 58.83"
        assert "报价解析失败" in ui.markdown.call_args.args[0]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_backup", [False, True])
def test_acc_002_008_020_023_paid_limit_covers_whole_research(stream, use_backup):
    calls = []
    direct = []
    items = [{"asin": f"B0QUOTA{i:03}", "title": "Sample", "price": 12} for i in range(57)]

    def transport(url, headers, timeout):
        addr = urlsplit(url)
        if addr.hostname != "www.searchapi.io":
            direct.append(url)
        if addr.hostname == "www.amazon.com" and addr.path == "/s" and not use_backup:
            return 200, json.dumps(items)
        if addr.hostname != "www.searchapi.io":
            return 200, "[]"
        engine = parse_qs(addr.query)["engine"][0]
        calls.append(engine)
        if engine == "amazon_search":
            return 200, json.dumps({"organic_results": items})
        if engine == "amazon_product":
            raise TimeoutError
        return 200, '{"organic_results":[]}'

    with _server(transport) as api:
        if stream:
            events = api.research_pipeline_stream("维生素AD", paid_request_limit=4)
            assert len(events) == 10
            usage = events[-1]["data"]
        else:
            response = _research_chat(api, "维生素AD产品调研", paid_request_limit=4)
            assert len(response.pipeline_stages) == 9
            usage = response.model_dump()
        expected = ["google_trends", "amazon_product", "search_1688", "alibaba_search"]
        outcomes = ["failed", "failed", "empty", "empty"]
        if use_backup:
            expected = ["amazon_search", *expected[:3]]
            outcomes = ["success", *outcomes[:3]]
        assert calls == expected
        assert usage["paid_requests"] == [
            {"source": source, "outcome": outcome}
            for source, outcome in zip(expected, outcomes, strict=True)
        ]
        assert usage["direct_attempts"] == len(direct) > 0
        assert usage["paid_attempts"] == usage["paid_limit"] == 4
        assert usage["paid_limited"] is use_backup
        report = usage["report_markdown"]
        assert "付费接口请求 4/4" in report and "评论抽样" in report
        assert api.health()["settings"]["research_max_paid_requests"] == 4


def test_acc_020_023_failed_search_reused_only_inside_one_run():
    calls = []

    def unavailable(url, headers, timeout):
        if urlsplit(url).hostname == "www.searchapi.io":
            calls.append(parse_qs(urlsplit(url).query)["engine"][0])
        return 503, ""

    with _server(unavailable, limit=2) as api:
        for run in (1, 2):
            report = _research_chat(api, "便携灯 产品调研", paid_request_limit=4).report_markdown
            assert calls == ["amazon_search", "google_trends"] * run
            assert "付费接口请求 2/2" in report and "达到" in report
    with _server(unavailable, limit=0) as api:
        calls.clear()
        assert len(api.research_pipeline_stream("便携灯", paid_request_limit=4)) == 10
        assert not calls
