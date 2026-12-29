import json
from calendar import timegm
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from jun_commerce.application import ProductResearchService
from jun_commerce.config import Settings
from jun_commerce.domain.product_research.calculators import (
    compute_review_analysis,
    compute_trend_analysis,
)
from jun_commerce.domain.product_research.models import (
    Marketplace,
    PipelineStage,
    ToolResult,
    TrendDirection,
    TrendPoint,
)
from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.erp import JunCommerceERPAdapter
from jun_commerce.infrastructure.scrapers import (
    HttpResearchDataProvider,
    InMemoryResearchDataProvider,
    ResearchTTLCache,
    build_research_data_provider,
    load_supplier_catalog,
    make_cache_key,
)

US = Marketplace.US
SEARCH = """<div data-asin="B001"><h2>Desk lamp</h2>
<span class="a-offscreen">$12.34</span><span class="a-icon-alt">4.5 out of 5 stars</span>
<span class="s-underline-text">1,234</span></div>"""


def test_cache_expiry_and_statistics():
    now = 0
    cache = ResearchTTLCache(clock=lambda: now)
    key = make_cache_key("trend", "US", {"a": 1, "b": {"c": 2, "d": 3}})
    assert key == cache.make_cache_key("trend", "US", {"b": {"d": 3, "c": 2}, "a": 1})
    result = ToolResult(
        "trend",
        (TrendPoint("2026-01", Decimal(45)),),
        "test",
        "fixture",
        Confidence.HIGH,
        datetime.now(UTC),
    )
    assert cache.get(key) is None
    cache.set(key, result)
    now = 21599
    assert cache.get(key).cached and not result.cached
    now = 21600
    assert cache.get(key) is None
    assert cache.stats() == dict(entries=0, hits=1, misses=2, ttl_seconds=21600)
    cache.set(key, result)
    cache.set("other", result)
    assert cache.clear() == 2 and cache.clear() == 0
    assert cache.stats()["hits"] == 1
    cache.set(key, replace(result, confidence=Confidence.LOW))
    cache.set("other", replace(result, error="timeout"))
    assert cache.stats()["entries"] == 0


def test_http_sources():
    def serve(url, headers, timeout):
        assert timeout == 4 and headers["User-Agent"]
        if "trends.google" in url:
            if "/explore" in url:
                return 200, json.dumps(
                    {"widgets": [{"id": "TIMESERIES", "request": {}, "token": "test"}]}
                )
            return (
                200,
                """)]}'\n{"default":{"timelineData":[{"time":"1704067200","value":[45]}]}}""",
            )
        if "/dp/" in url:
            return (
                200,
                """<span id="productTitle">Reading lamp</span>
                <div data-hook="review"><span class="a-icon-alt">5 out of 5 stars</span>
                <span data-hook="review-body">Durable</span></div>""",
            )
        if "completion.amazon" in url:
            return 200, '{"suggestions":[{"value":"lamp for desk"}]}'
        if "1688.com" in url:
            return (
                200,
                """<div class="offer-card" data-moq="20" data-price="¥7.01"
                data-rating="4.5"><a href="/item"><span class="title">Lamp</span></a></div>""",
            )
        if "alibaba.com" in url:
            return 200, """[{"title":"Light","price":3.14,"rating":4.8,"moq":5,"url":"/lamp"}]"""
        return 200, SEARCH

    transport = Mock(side_effect=serve)
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, timeout_seconds=4, searchapi_api_key="test"
    )
    listing = provider.fetch_market_listings("desk lamp", US)[0][0]
    assert listing.price == Money(1234, "USD")
    assert listing.rating == Decimal("4.5") and listing.review_count == 1234
    assert provider.fetch_trend_series("lamp", US)[0][0].value == 45
    assert provider.fetch_competitors("lamp", US)[0][0].asin == "B001"
    assert provider.fetch_competitors("", US, ["B002"])[0][0].asin == "B002"
    assert provider.fetch_reviews(["B002"], US)[0][0].text == "Durable"
    assert provider.fetch_keyword_suggestions("lamp", US)[0][0].text == "lamp for desk"
    offers = provider.fetch_suppliers("lamp")[0]
    assert [o.unit_price for o in offers] == [Money(701, "CNY"), Money(314, "USD")]
    assert all("searchapi.io" not in call.args[0] for call in transport.call_args_list)
    assert offers[0].moq == 20 and offers[1].store_rating == Decimal("4.8")
    assert provider.fetch_category_tree()[0] and provider.get_keyword_fallbacks(US)


@pytest.mark.parametrize(
    "marker",
    [
        "Amazon Bot Check",
        "validateCaptcha",
        "opfcaptcha",
        "automated access to amazon data",
        "Sorry, we just need to make sure you're not a robot",
        "Just a moment",
        "cf-browser-verification",
        "Attention Required",
        "punish",
        "baxia",
        "rgv587_flag",
        "滑动验证",
        "安全验证",
        "访问验证",
    ],
)
def test_verification_pages_stop_immediately(marker):
    from jun_commerce.infrastructure.scrapers.http_scrapers import _CollectionError
    from jun_commerce.infrastructure.scrapers.parsers import is_anti_bot_html

    assert not is_anti_bot_html(json.dumps({"title": marker}, ensure_ascii=False))
    assert not is_anti_bot_html("<title>Robot vacuum cleaner</title>")
    transport = Mock(return_value=(503, f"<html>{marker}</html>"))
    provider = HttpResearchDataProvider(transport=transport, delay_seconds=0)
    with pytest.raises(_CollectionError, match="反爬"):
        provider._get("https://example.org")
    assert transport.call_count == 1


@pytest.mark.parametrize(
    "status,challenge,calls", [(400, True, 1), (503, True, 1), (400, False, 2)]
)
def test_competitor_http_error_stops_only_on_challenge(status, challenge, calls):
    from io import BytesIO
    from urllib.error import HTTPError

    url = "https://www.amazon.com/dp/B0TEST0001"
    page = b'<title>Robot Check</title><form action="/errors/validateCaptcha"></form>'
    stream = BytesIO(page if challenge else b"bad request")
    transport = Mock(side_effect=[HTTPError(url, status, "", {}, stream), (200, PRODUCT)])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, sleep_fn=Mock(), searchapi_api_key=None
    )
    provider.fetch_competitors("lamp", US, ["B0TEST0001", "B0TEST0002"])
    assert stream.closed
    assert transport.call_count == calls
    if not challenge:
        assert transport.call_args.args[0].endswith("/B0TEST0002")


def test_http_error_read_failure_is_bounded_and_closed():
    from urllib.error import HTTPError

    stream = Mock()
    stream.read.side_effect = OSError("incomplete response")
    error = HTTPError("https://www.amazon.com", 400, "", {}, stream)
    transport = Mock(side_effect=[error, (200, PRODUCT)])
    provider = HttpResearchDataProvider(transport=transport, delay_seconds=0)
    provider.fetch_competitors("lamp", US, ["B0TEST0001", "B0TEST0002"])
    stream.read.assert_called_once_with(65536)
    stream.close.assert_called_once()
    assert transport.call_count == 2


def test_retry_after_and_single_attempt():
    from io import BytesIO
    from urllib.error import HTTPError

    from jun_commerce.infrastructure.scrapers.http_scrapers import _CollectionError

    url = "https://example.org"
    transport = Mock(
        side_effect=[
            HTTPError(url, 429, "", {"Retry-After": value}, None) for value in ("999", "-1", "0")
        ]
        + [(200, SEARCH)]
    )
    sleeps = []
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, sleep_fn=sleeps.append
    )
    assert provider._get(url) == SEARCH
    assert sleeps == [10, 2, 0]
    transport.side_effect = [HTTPError(url, 503, "", {}, BytesIO(b"validateCaptcha"))]
    with pytest.raises(_CollectionError, match="503.*反爬"):
        provider._get(url)
    assert sleeps == [10, 2, 0]
    for option in ("paid", "once"):
        transport.reset_mock()
        transport.side_effect = None
        transport.return_value = (429, "")
        with pytest.raises(_CollectionError):
            provider._get(url, **{option: True})
        assert transport.call_count == 1


def test_retry_backoff():
    transport = Mock(side_effect=[(429, ""), (500, ""), (200, SEARCH)])
    sleeps = []
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, max_retries=2, sleep_fn=sleeps.append
    )
    assert provider.fetch_market_listings("lamp", US)[0]
    assert transport.call_count == 3 and sleeps == [1, 2]


@pytest.mark.parametrize("status", [400, 403, 404, None])
def test_safe_failure(status, caplog):
    transport = Mock(return_value=(status, "private-marker"))
    if status is None:
        transport.side_effect = TimeoutError("private-marker")
    provider = HttpResearchDataProvider(transport=transport, max_retries=2, sleep_fn=lambda _: None)
    rows, reason, _ = provider.fetch_market_listings("private-marker", US)
    assert not rows and "失败" in reason
    assert transport.call_count == (1 if status else 3)
    assert not provider.fetch_reviews(["B001"], US)[0]
    assert not provider.fetch_keyword_suggestions("lamp", US)[0]
    assert not provider.fetch_trend_series("lamp", US)[0]
    assert not provider.fetch_suppliers("lamp")[0]
    assert "private-marker" not in caplog.text + reason


def test_data_provider_factory():
    golden = build_research_data_provider(Settings(_env_file=None, research_data_mode="golden"))
    assert isinstance(golden, InMemoryResearchDataProvider)
    http = build_research_data_provider(
        Settings(_env_file=None, research_data_mode="http", scraper_max_retries=1)
    )
    assert isinstance(http, HttpResearchDataProvider) and http.max_retries == 1


@pytest.mark.parametrize("value", [None, (), [], {}, set(), frozenset(), "", b""])
def test_cache_rejects_empty_snapshots(value: object) -> None:
    cache = ResearchTTLCache()
    result = ToolResult("sample", value, "fixture", "empty", Confidence.HIGH, datetime.now(UTC))
    cache.set("sample", result)
    assert cache.get("sample") is None


@pytest.mark.parametrize("value", [0, Decimal("0"), False])
def test_cache_preserves_scalar_zero(value: object) -> None:
    cache = ResearchTTLCache()
    result = ToolResult("sample", value, "fixture", "zero", Confidence.HIGH, datetime.now(UTC))
    cache.set("sample", result)
    hit = cache.get("sample")
    assert hit and hit.cached and hit.data is value


def test_standard_search_cards_ignore_widgets_and_non_prices():
    page = """<div data-asin="AD"></div>
    <div data-component-type="s-search-result" data-asin="B001">
    <h2><span>Desk lamp</span></h2>
    <span class="a-offscreen">4.5 out of 5 stars</span>
    <span class="s-underline-text">Sponsored</span>
    <span class="a-price a-text-price"><span class="a-offscreen">$29.00</span></span>
    <span class="a-price"><span class="a-offscreen">$12.34</span></span>
    <span class="s-underline-text">(1,234)</span></div><div data-asin="B009"><h2>Ad</h2></div>"""
    provider = HttpResearchDataProvider(transport=Mock(return_value=(200, page)), delay_seconds=0)
    rows, source, _ = provider.fetch_market_listings("lamp", US)
    assert type(rows) is tuple and source == "Amazon 搜索"
    assert [(r.asin, r.price, r.review_count) for r in rows] == [("B001", Money(1234, "USD"), 1234)]


def test_detail_and_reviews_are_scoped():
    page = """<h2>Skip to</h2><span id="productTitle">Lamp</span>
    <span class="a-icon-alt">4.5 out of 5 stars</span>
    <div data-hook="review"><i data-hook="review-star-rating">
    <span class="a-icon-alt">2 out of 5 stars</span></i>
    <span data-hook="review-body"><span>Too</span> dim</span></div>
    <span data-hook="review-body">Outside</span>
    <div class="a-section review"><span class="rating">5</span><span class="text">Good</span></div>
    <div data-asin="OTHER"><h2>Related</h2></div><div data-asin="AD"></div>"""
    transport = Mock(return_value=(200, page))
    provider = HttpResearchDataProvider(transport=transport, delay_seconds=0)
    rows, source, _ = provider.fetch_competitors("", US, ["B001"])
    assert source == "Amazon 详情" and [(r.asin, r.title) for r in rows] == [("B001", "Lamp")]
    reviews, source, _ = provider.fetch_reviews(["B001", "B001"], US)
    assert source == "Amazon 评论"
    assert [(r.rating, r.text) for r in reviews] == [(2, "Too dim"), (5, "Good")]
    assert transport.call_count == 2
    assert all(c.args[0] == "https://www.amazon.com/dp/B001" for c in transport.call_args_list)
    transport.return_value = (200, "<h2>Skip to</h2>")
    assert not provider.fetch_competitors("", US, ["B002"])[0]
    transport.return_value = (500, "")
    assert not provider.fetch_reviews(["B003"], US)[0]
    assert transport.call_count == 4


@pytest.mark.parametrize("search", [True, False])
def test_trends_api_factory_and_redaction(search, caplog):
    settings = Settings(
        _env_file=None,
        research_data_mode="http",
        scraper_delay_seconds=0,
        searchapi_api_key="private-search" if search else None,
        serpapi_api_key="private-serp",
    )
    provider = build_research_data_provider(settings)
    body = """{"interest_over_time":{"timeline_data":[
        {"timestamp":"1704067200","values":[{"extracted_value":0,"value":"<1"}]},
        {"date":"2024-01-02","values":[{"value":42.75}]}]}}"""
    transport = Mock(side_effect=[(429, ""), (200, body)])
    provider._transport = transport
    points, source, _ = provider.fetch_trend_series("desk lamp", Marketplace.UK)
    assert source == ("SearchApi" if search else "SerpApi") + " (Google Trends)"
    assert points == (
        TrendPoint("2024-01-01", Decimal(0)),
        TrendPoint("2024-01-02", Decimal("42.75")),
    )
    assert "trends.google.com/trends/api/explore" in transport.call_args_list[0].args[0]
    url, headers, _ = transport.call_args.args
    query = parse_qs(urlsplit(url).query)
    if search:
        assert url.startswith("https://www.searchapi.io/api/v1/search?")
        assert "private-" not in url and headers["Authorization"] == "Bearer private-search"
    else:
        assert url.startswith("https://serpapi.com/search.json?")
        assert query.pop("api_key") == ["private-serp"] and "Authorization" not in headers
    assert query == dict(
        engine=["google_trends"],
        q=["desk lamp"],
        geo=["GB"],
        date=["today 12-m"],
        data_type=["TIMESERIES"],
    )
    transport.side_effect = RuntimeError(str(headers) + url)
    result = provider.fetch_trend_series("lamp", US)
    assert not result[0] and "private-" not in str(result) + caplog.text


@pytest.mark.parametrize("suffix", ["csv", "json"])
def test_catalog_fallback(tmp_path, suffix):
    path = tmp_path / ("offers." + suffix)
    if suffix == "csv":
        path.write_text(
            """title,platform,price,currency,moq,rating,url,product_name
Factory,1688,12.34,CNY,10,4.5,https://example.org/a,Desk Lamp
Other,1688,10,CNY,1,5,https://example.org/b,Chair""",
            encoding="utf-8",
        )
    else:
        path.write_text(
            """[{"supplier_name":"Factory","platform":"1688","unit_price":12.34,
        "currency":"CNY","moq":10,"store_rating":4.5,"url":"https://example.org/a",
        "keywords":["lamp"],"contact_info":"office","revenue_estimate":12.01},
        {"title":"Other","platform":"1688","price":10,"moq":1,"rating":5,
        "url":"https://example.org/b","keywords":["chair"]}]""",
            encoding="utf-8",
        )
    offers = load_supplier_catalog(path)
    assert len(offers) == 2 and offers[0].unit_price == Money(1234, "CNY")
    provider = build_research_data_provider(
        Settings(
            _env_file=None,
            research_data_mode="http",
            supplier_catalog_path=path,
            searchapi_api_key="test",
            scraper_delay_seconds=0,
            erp_mode="stub",
        )
    )
    transport = Mock(return_value=(200, "<html>Robot Check</html>"))
    provider._transport = transport
    rows, source, _ = provider.fetch_suppliers("lamp", min_price=Money(1000, "CNY"), max_moq=10)
    assert rows == offers[:1] and "本地报价表" in source and "失败" not in source
    assert not provider.fetch_suppliers("lamp", max_moq=9)[0]
    assert not provider.fetch_suppliers("lamp", platforms=["Alibaba"])[0]
    assert not provider.fetch_suppliers("lamp", max_price=Money(1200, "CNY"))[0]
    assert not provider.fetch_suppliers("lamp", max_price=Money(1500, "USD"))[0]
    transport.return_value = (200, "[]")
    assert provider.fetch_suppliers("lamp")[0] == offers[:1]
    assert all("searchapi.io" not in c.args[0] for c in transport.call_args_list[-2:])
    erp = Mock(return_value=offers[:1])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, erp_supplier_fetcher=erp
    )
    transport.return_value = (403, "")
    assert provider.fetch_suppliers("lamp")[0] == offers[:1]
    erp.assert_called_once_with("lamp")
    transport.return_value = (
        200,
        '{"title":"Lamp","price":"$3","rating":4,"moq":15,"url":"/item"}',
    )
    assert not provider.fetch_suppliers("lamp", max_moq=10)[0]
    erp.assert_called_once()


def test_factory_read_only_erp(monkeypatch):
    quote = dict(
        supplier_code="A",
        product_name="Desk Lamp",
        unit_price="3.25",
        currency="USD",
        minimum_quantity=5,
        enabled=True,
        status="effective",
        quote_no="Q1",
        valid_from="2000-01-01",
        valid_to="2099-12-31",
    )
    quotes = Mock(
        return_value={
            "items": [
                quote,
                dict(quote, enabled=False),
                dict(quote, status="expired"),
                dict(quote, valid_to="2001-01-01"),
                dict(quote, product_name="Chair"),
            ]
        }
    )
    suppliers = Mock(
        return_value={"items": [dict(supplier_code="A", name="Factory", contact="office")]}
    )
    monkeypatch.setattr(JunCommerceERPAdapter, "list_supplier_quotes", quotes)
    monkeypatch.setattr(JunCommerceERPAdapter, "list_suppliers", suppliers)
    settings = Settings(
        _env_file=None,
        research_data_mode="http",
        scraper_delay_seconds=0,
        erp_mode="http",
        erp_base_url="https://example.org",
        erp_app_id="demo",
        erp_app_secret="private",
    )
    provider = build_research_data_provider(settings)
    provider._transport = Mock(return_value=(403, ""))
    rows, source, _ = provider.fetch_suppliers("lamp")
    assert "ERP 供应商库" in source and len(rows) == 1
    assert rows[0].unit_price == Money(325, "USD") and rows[0].contact_info == "office"
    assert not provider.fetch_suppliers("lamp", min_price=Money(326, "USD"))[0]
    assert not provider.fetch_suppliers("lamp", max_moq=4)[0]
    assert (
        build_research_data_provider(
            settings.model_copy(update={"erp_app_secret": None})
        )._erp_supplier_fetcher
        is None
    )


@pytest.mark.parametrize("backend", ["searchapi", "serpapi", "native"])
@pytest.mark.parametrize("missing", ["empty", "flagged_zero", "isPartial", "partial_data"])
def test_incomplete_trends_never_stop_or_cache(backend, missing):
    native = backend == "native"
    timeline = []
    numbers = (50, 20, None) if missing == "empty" else (50, 50, 0)
    for day, number in enumerate(numbers):
        stamp = str(1704067200 + 86400 * day)
        observed = missing != "flagged_zero" or day < 2
        if native:
            row = {
                "time": stamp,
                "value": [] if number is None else [number],
                "hasData": [observed],
            }
        else:
            key = "has_data" if backend == "searchapi" else "hasData"
            values = [] if number is None else [{"extracted_value": number, key: observed}]
            row = {"timestamp": stamp, "values": values}
        if missing in ("isPartial", "partial_data"):
            row[missing] = day == 1
        timeline.append(row)
    payload = (
        {"default": {"timelineData": timeline}}
        if native
        else {"interest_over_time": {"timeline_data": timeline}}
    )
    transport = Mock(return_value=(200, json.dumps(payload)))
    keys = {} if native else {backend + "_api_key": "test"}
    http = HttpResearchDataProvider(transport=transport, delay_seconds=0, **keys)
    assert http.fetch_trend_series("lamp", US)[0] == ()
    local = InMemoryResearchDataProvider()
    service = ProductResearchService(local, http, local, local, cache=ResearchTTLCache())
    for _ in range(2):
        response = service.handle_query("trend lamp")
        assert response.fallback_reason == "趋势数据不足"
        assert service.cache_stats()["entries"] == 0
    for _ in range(2):
        run = service.run_full_pipeline("lamp")
        result = run.stage_results[PipelineStage.TREND]
        assert result.data.direction == TrendDirection.STABLE
        assert result.confidence == Confidence.LOW and result.error == "趋势数据不足"
        assert not result.cached
        assert run.early_stop is None or run.early_stop.reason_code != "trend_down"
        assert service.cache_stats()["entries"] == 0
    assert transport.call_count == (5 if native else 10)


@pytest.mark.parametrize("key", ["isPartial", "partial_data"])
@pytest.mark.parametrize(
    ("days", "labels"),
    [([0, 7, 14], ["2024-01-01", "2024-01-08"]), ([0, 31, 38], ["2024-01", "2024-02"])],
)
def test_native_trends_drop_only_current_period_without_fallback(key, days, labels):
    rows = [
        {"time": 1704067200 + day * 86400, "value": [value], "hasData": [True]}
        for day, value in zip(days, [50, 50, 0], strict=True)
    ]
    rows[-1][key] = True
    transport = Mock(return_value=(200, json.dumps({"default": {"timelineData": rows}})))
    http = HttpResearchDataProvider(transport=transport, delay_seconds=0, searchapi_api_key="test")
    local = InMemoryResearchDataProvider()
    run = ProductResearchService(local, http, local, local).run_full_pipeline("lamp")
    result = run.stage_results[PipelineStage.TREND]
    assert result.error is None
    assert [p.label for p in result.data.trend_data] == labels
    assert [p.value for p in result.data.trend_data] == [50, 50]
    assert result.data.direction == TrendDirection.STABLE
    assert run.early_stop is None or run.early_stop.reason_code != "trend_down"
    transport.assert_called_once()


@pytest.mark.parametrize("first_date", ["2024-01-08", "2024-01-01"])
def test_unordered_history_before_partial_period_never_stops_pipeline(first_date):
    rows = [
        {"date": first_date, "value": [80], "hasData": [True]},
        {"date": "2024-01-01", "value": [20], "hasData": [True]},
        {"date": "2024-01-15", "value": [0], "hasData": [True], "isPartial": True},
    ]
    body = json.dumps({"default": {"timelineData": rows}})
    http = HttpResearchDataProvider(transport=Mock(return_value=(200, body)), delay_seconds=0)
    assert http.fetch_trend_series("lamp", US)[0] == ()
    local = InMemoryResearchDataProvider()
    run = ProductResearchService(local, http, local, local).run_full_pipeline("lamp")
    result = run.stage_results[PipelineStage.TREND]
    assert result.error == "趋势数据不足" and result.confidence == Confidence.LOW
    assert result.data.direction == TrendDirection.STABLE
    assert run.early_stop is None or run.early_stop.reason_code != "trend_down"


@pytest.mark.parametrize(
    ("history", "overrides"),
    [
        ([0], {}),
        ([3, 0], {}),
        ([0, 2], {}),
        ([0, 1], {"hasData": [False]}),
        ([0, 1], {"value": []}),
        ([0, 1], {"value": [None]}),
        ([0, 1], {"isPartial": 1}),
        ([0, 1], {"partial_data": "true"}),
    ],
)
def test_native_trends_reject_invalid_current_period(history, overrides):
    rows = [{"time": 1704067200 + day * 86400, "value": [50]} for day in history]
    rows.append({"time": 1704067200 + 2 * 86400, "value": [0], "isPartial": True, **overrides})
    body = json.dumps({"default": {"timelineData": rows}})
    http = HttpResearchDataProvider(transport=Mock(return_value=(200, body)), delay_seconds=0)
    assert http.fetch_trend_series("lamp", US)[0] == ()


@pytest.mark.parametrize("flags", [[], [False], [1], [None]])
@pytest.mark.parametrize("key", ["hasData", "has_data"])
def test_native_trends_require_explicit_true_when_flag_present(key, flags):
    row = {"time": 1704067200, "value": [0], key: flags}
    body = json.dumps({"default": {"timelineData": [row]}})
    http = HttpResearchDataProvider(transport=Mock(return_value=(200, body)), delay_seconds=0)
    assert http.fetch_trend_series("lamp", US)[0] == ()


@pytest.mark.parametrize("backend", ["searchapi", "serpapi"])
def test_timestamped_monthly_trends_preserve_peaks_and_yoy(backend):
    months = [datetime(2024, month, 1, tzinfo=UTC) for month in range(1, 13)]
    months.append(datetime(2025, 1, 1, tzinfo=UTC))
    timeline = [
        {"timestamp": timegm(day.utctimetuple()), "values": [{"extracted_value": value}]}
        for value, day in enumerate(months, start=10)
    ]
    body = json.dumps({"interest_over_time": {"timeline_data": timeline}})
    http = HttpResearchDataProvider(
        transport=Mock(return_value=(200, body)), delay_seconds=0, **{backend + "_api_key": "test"}
    )
    points, _, _ = http.fetch_trend_series("lamp", US)
    assert [p.label for p in points] == [day.strftime("%Y-%m") for day in months]
    trend = compute_trend_analysis("lamp", US, points)
    assert [p.label for p in trend.peak_months] == ["2025-01", "2024-12", "2024-11"]
    assert trend.yoy_growth == Decimal("120")


@pytest.mark.parametrize(
    ("days", "labels"),
    [
        ([0], ["2024-01-01"]),
        ([0, 28], ["2024-01-01", "2024-01-29"]),
        ([28, 35], ["2024-01-29", "2024-02-05"]),
        ([35, 7], ["2024-01", "2024-02"]),
    ],
)
def test_native_timestamp_granularity_and_observed_zero(days, labels):
    rows = [
        {"time": 1704067200 + day * 86400, "value": [0], "hasData": [True], "isPartial": False}
        for day in days
    ]
    body = json.dumps({"default": {"timelineData": rows}})
    http = HttpResearchDataProvider(transport=Mock(return_value=(200, body)), delay_seconds=0)
    points, _, _ = http.fetch_trend_series("lamp", US)
    assert [point.label for point in points] == labels
    assert all(point.value == 0 for point in points)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"values": [{"value": 5}]},
        {"date": "2024-01-03", "values": [{}]},
        {"date": "2024-01-03", "values": [{"value": "invalid"}]},
        {"date": "2024-01-02", "values": [{"value": 20}]},
    ],
)
def test_trends_reject_invalid_or_collapsed_rows(bad):
    rows = [
        {"date": "2024-01-01", "values": [{"value": 50}]},
        {"date": "2024-01-02", "values": [{"value": 20}]},
        bad,
    ]
    body = json.dumps({"interest_over_time": {"timeline_data": rows}})
    http = HttpResearchDataProvider(
        transport=Mock(return_value=(200, body)), delay_seconds=0, searchapi_api_key="test"
    )
    assert http.fetch_trend_series("lamp", US)[0] == ()


def test_native_trends_reject_null_value():
    rows = [
        {"time": 1704067200 + day * 86400, "value": [n]} for day, n in enumerate([50, 20, None])
    ]
    body = json.dumps({"default": {"timelineData": rows}})
    http = HttpResearchDataProvider(transport=Mock(return_value=(200, body)), delay_seconds=0)
    assert http.fetch_trend_series("lamp", US)[0] == ()


def _supplier_row(**fields):
    return {
        "title": "Lamp",
        "platform": "Alibaba",
        "price": "$12.34",
        "rating": 4,
        "moq": 2,
        "url": "https://example.org/item",
        **fields,
    }


@pytest.mark.parametrize("currency", ["CAD", "AUD", "GBP", "EUR", "CNY"])
def test_explicit_currency_excludes_dollar_offer_from_usd_filter(currency):
    body = json.dumps([_supplier_row(currency=currency)])
    http = HttpResearchDataProvider(transport=Mock(return_value=(200, body)), delay_seconds=0)
    rows = http.fetch_suppliers("lamp")[0]
    assert rows[0].unit_price == Money(1234, currency)
    assert not http.fetch_suppliers("lamp", max_price=Money(1500, "USD"))[0]


@pytest.mark.parametrize(
    ("prefix", "currency"),
    [
        ("¥", "CNY"),
        ("￥", "CNY"),
        ("US$", "USD"),
        ("$", "USD"),
        ("CA$", "CAD"),
        ("C$", "CAD"),
        ("£", "GBP"),
        ("€", "EUR"),
    ],
)
def test_catalog_currency_prefixes(tmp_path, prefix, currency):
    path = tmp_path / "offers.json"
    path.write_text(json.dumps([_supplier_row(price=prefix + "10")]), encoding="utf-8")
    assert load_supplier_catalog(path)[0].unit_price == Money(1000, currency)
    if prefix != "$":
        conflicting = "CNY" if currency == "USD" else "USD"
        row = _supplier_row(price=prefix + "10", currency=conflicting)
        path.write_text(json.dumps([row]), encoding="utf-8")
        with pytest.raises(ValueError, match="^currency mismatch$"):
            load_supplier_catalog(path)


def test_catalog_io_errors_hide_path(tmp_path):
    path = tmp_path / "private-marker" / "quotes.csv"
    with pytest.raises(ValueError, match="^supplier catalog unavailable$") as exc:
        load_supplier_catalog(path)
    assert "private-marker" not in str(exc.value) and exc.value.__suppress_context__


def test_reject_supplier_url_without_host(tmp_path):
    body = json.dumps([_supplier_row(url="https:///item")])
    path = tmp_path / "offers.json"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid offer URL"):
        load_supplier_catalog(path)
    http = HttpResearchDataProvider(transport=Mock(return_value=(200, body)), delay_seconds=0)
    rows, source, _ = http.fetch_suppliers("lamp", platforms=["Alibaba"])
    assert not rows and "失败" in source


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize("zero", ["$0.00", "$0", "0", "0.00"])
def test_zero_price_is_replaced_by_first_valid_nonzero_price(detail, zero):
    head = (
        '<div><span id="productTitle">Lamp</span>'
        if detail
        else '<div data-asin="B001" data-component-type="s-search-result"><h2>Lamp</h2>'
    )
    prices = "".join(
        f'<span class="a-price"><span class="a-offscreen">{p}</span></span>'
        for p in (zero, "$...", "$12.34", "$20.00")
    )
    http = HttpResearchDataProvider(
        transport=Mock(return_value=(200, head + prices + "</div>")), delay_seconds=0
    )
    rows = http.fetch_competitors("lamp", US, ["B001"] if detail else ())[0]
    assert rows[0].price == Money(1234, "USD")


def test_searchapi_search_and_no_autocomplete_fallback():
    body = """{"organic_results":[{"title":"Desk","asin":"X1","extracted_price":19.95,
    "rating":4.8,"reviews":123,"link":"https://example.org/desk"}]}"""
    transport = Mock(side_effect=[(200, "[]"), (200, body), (403, "")])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    rows, source, _ = provider.fetch_market_listings("desk", Marketplace.UK)
    assert source == "SearchApi (Amazon Search)"
    assert rows[0].price == Money(1995, "GBP") and rows[0].review_count == 123
    url, headers, _ = transport.call_args.args
    assert parse_qs(urlsplit(url).query) == dict(
        engine=["amazon_search"], q=["desk"], amazon_domain=["amazon.co.uk"]
    )
    assert headers["Authorization"] == "Bearer test"
    assert not provider.fetch_keyword_suggestions("desk", US)[0]
    assert transport.call_count == 3


PRODUCT = """{"product":{"title":"Full","asin":"X2","brand":"Lamp","extracted_price":22.05,
"rating":4.7,"reviews":25,"best_sellers_rank":[{"rank":42}],"images":["image"],
"bullet_points":["a","b"],"videos":["video"],"a_plus_content":true,"link":"url"},
"top_reviews":[{"rating":5,"body":"Bright"}]}"""


@patch.dict("jun_commerce.infrastructure.scrapers.http_scrapers._PRODUCTS", clear=True)
def test_searchapi_product_results_share_reviews_with_detail_cache():
    payload = """{
        "product_results": {
            "asin":"X2","title":"Desk lamp","brand":{"name":"Lamp"},
            "buybox":{"price":"$22.05","extracted_price":22.05},
            "bestsellers_rank":[{"rank":42}],"feature_bullets":["bright","compact"],
            "images":[{"link":"front"},{"link":"back"}],"videos":["video"],
            "a_plus_content":{"title":"Details"}
        },
        "review_results":{
            "local":[{"asin":"R1H6N275QQFQWT","rating":5.0,"text":"Bright"},
                     null,{"rating":4.5,"text":"Fractional"},{"rating":5}],
            "global":[{"asin":"R1H6N275QQFQWT","rating":5,"text":"Translated"},
                      {"rating":5,"text":" Bright "},{"rating":6,"text":"Invalid"},
                      {"asin":"R2","rating":"4.0","body":"Compact"}]
        }
    }"""
    transport = Mock(side_effect=[(200, "[]"), (200, payload)])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    (item,), source, stamp = provider.fetch_competitors("", US, ["X2"])
    assert (item.asin, item.price, item.brand, item.bsr) == ("X2", Money(2205, "USD"), "Lamp", 42)
    assert (item.bullet_count, item.image_count, item.image_url) == (2, 2, "front")
    assert item.has_video and item.has_a_plus
    reviews, origin, updated = provider.fetch_reviews(["x2"], US)
    assert [(r.asin, r.rating, r.text) for r in reviews] == [
        ("X2", Decimal("5"), "Bright"),
        ("X2", Decimal("5"), " Bright "),
        ("X2", Decimal("4"), "Compact"),
    ]
    assert (origin, updated) == (source, stamp)
    assert transport.call_count == 2


def _searchapi_product(**fields):
    payload = {"product": {"asin": "B000000001", "title": "Lamp"}, **fields}
    provider = HttpResearchDataProvider(
        transport=Mock(return_value=(200, json.dumps(payload))),
        delay_seconds=0,
        searchapi_api_key="test",
    )
    return provider._product(US, "B000000001")


@patch.dict("jun_commerce.infrastructure.scrapers.http_scrapers._PRODUCTS", clear=True)
def test_searchapi_summary_reviews_share_product_cache():
    link = "https://www.amazon.com/gp/customer-reviews/R2VVMAWRHI6OGF"
    payload = {
        "product": {
            "asin": "B000000001",
            "title": "Wireless mouse",
            "attributes": [{"name": "Brand", "value": "Razer"}],
            "reviews": 2609,
            "rating": 4.6,
        },
        "ai_summary": {
            "summary": "Ignored when snippets exist",
            "aspects": [
                {
                    "name": "Build",
                    "sentiment": "Positive",
                    "review_snippets": [
                        {"snippet": "Durable", "link": link},
                    ],
                },
                {
                    "name": "Noise",
                    "sentiment": "NEGATIVE",
                    "review_snippets": [
                        {"snippet": "Duplicate", "link": link + "/?ref=review"},
                        {"text": "Noisy"},
                        {"body": " Noisy "},
                    ],
                },
                {"sentiment": "unknown", "review_snippets": [{"body": "Lightweight but cheap"}]},
            ],
        },
    }
    transport = Mock(side_effect=[(200, "[]"), (200, json.dumps(payload))])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    (item,), source, stamp = provider.fetch_competitors("", US, ["B000000001"])
    assert (item.brand, item.review_count) == ("Razer", 2609)
    rows, origin, updated = provider.fetch_reviews(["b000000001"], US)
    assert transport.call_count == 2
    assert (origin, updated) == (source, stamp)
    assert [(r.rating, r.text, r.sentiment, r.aspect) for r in rows] == [
        (None, "Durable", "positive", "Build"),
        (None, "Noisy", "negative", "Noise"),
        (None, "Lightweight but cheap", "mixed", None),
    ]
    data = compute_review_analysis([item.asin], rows, source=origin, updated_at=updated).data
    assert data.total_reviews == 3 and data.average_rating is None
    assert sum(data.rating_distribution.values()) == 0
    assert data.pain_points == ("noisy", "cheap")
    assert data.praise_points == ("durable", "lightweight")


def test_searchapi_summary_and_brand_fallback_order():
    product = {
        "asin": "B000000001",
        "title": "Mouse",
        "brand": " ",
        "specifications": [{"key": "bRaNd", "value": "Razer"}],
    }
    summary = {"aspects": [{"review_snippets": [{"snippet": " "}]}], "summary": "Good but noisy"}
    (item,), (row,) = _searchapi_product(
        product=product, ai_summary=summary, reviews=[{"rating": 0}]
    )
    assert item.brand == "Razer"
    assert (row.rating, row.text, row.sentiment, row.aspect) == (
        None,
        "Good but noisy",
        "mixed",
        "summary",
    )
    (item,), (row,) = _searchapi_product(
        product={**product, "brand": "Original"},
        ai_summary=summary,
        review_results={"local": [{"rating": 4, "text": "Good"}]},
    )
    assert item.brand == "Original"
    assert (row.rating, row.text) == (Decimal(4), "Good")


def test_product_reviews_deduplicate_ids_separately_from_anonymous_reviews():
    _, reviews = _searchapi_product(
        review_results={
            "local": [
                {"id": "R1", "rating": 5, "text": "OK"},
                {"asin": "R2", "rating": 1, "text": "OK"},
                {"rating": 5, "text": "OK"},
            ],
            "global": [
                {"asin": "R1", "rating": 5, "text": "Translated"},
                {"id": "R3", "rating": 5, "text": "OK"},
                {"rating": 5, "text": " OK "},
                {"rating": 1, "text": "OK"},
            ],
        }
    )
    assert [r.rating for r in reviews] == [5, 1, 5, 5, 1]
    assert all(r.text == "OK" for r in reviews)


def test_product_top_reviews_keep_body_aliases():
    _, reviews = _searchapi_product(
        top_reviews=[
            {"rating": 5, "content": "good"},
            {"rating": 4, "snippet": "nice"},
            {"rating": 5, "review": "great"},
        ]
    )
    assert [r.text for r in reviews] == ["good", "nice", "great"]


def test_product_reviews_reject_unrelated_product_asins():
    _, reviews = _searchapi_product(
        review_results=[
            {"asin": "B000000002", "rating": 1, "text": "Other"},
            {"asin": "R1H6N275QQFQWT", "rating": 5, "text": "Review ID"},
            {"asin": "B000000001", "rating": 4, "text": "Product ASIN"},
            {"asin": "custom", "id": "custom", "rating": 3, "text": "Explicit ID"},
        ]
    )
    assert [r.text for r in reviews] == ["Review ID", "Product ASIN", "Explicit ID"]


@pytest.mark.parametrize(
    "fields",
    [
        {"buybox": {"price": {"amount": 12, "currency": "EUR"}}},
        {"buybox_winner": {"extracted_price": 12, "currency": "EUR"}, "price": 12},
        {"price": {"amount": 12, "currency": "EUR"}, "extracted_price": 12},
        {"price": 12, "currency": "EUR"},
    ],
)
def test_product_rejects_foreign_currency(fields):
    (item,), _ = _searchapi_product(**fields)
    assert item.price is None


@pytest.mark.parametrize("content", ["false", {"has_a_plus": False, "title": "Old"}, [None, {}]])
def test_product_ignores_empty_listing_content(content):
    (item,), _ = _searchapi_product(
        feature_bullets=[None] * 5, images=[None] * 7, videos=[None], a_plus_content=content
    )
    assert (item.bullet_count, item.image_count) == (0, 0)
    assert not item.has_video and not item.has_a_plus


def test_product_counts_only_populated_listing_items():
    (item,), _ = _searchapi_product(
        price={"amount": 12, "currency": "USD"},
        feature_bullets=[" ", {}, "Bright"],
        images=[None, "", {}, {"link": " "}, {"link": "front"}, "back"],
        videos=[{}, {"link": "clip"}],
        a_plus_content=[{"title": "Details"}],
    )
    assert item.price == Money(1200, "USD")
    assert (item.bullet_count, item.image_count, item.image_url) == (1, 2, "front")
    assert item.has_video and item.has_a_plus


@patch.dict("jun_commerce.infrastructure.scrapers.http_scrapers._PRODUCTS", clear=True)
def test_product_batches_deduplicate_case_insensitive_asins():
    payload = """{"product":{"asin":"X2","title":"Lamp","feature_bullets_flat":["a"]},
        "buybox_winner":{"price":"$12.34"},
        "review_results":[{"asin":"R1","rating":5,"text":"Bright"}]}"""
    transport = Mock(side_effect=[(200, "[]"), (200, payload)])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    reviews, _, _ = provider.fetch_reviews(["X2", "x2"], US)
    assert [r.text for r in reviews] == ["Bright"]
    (item,), _, _ = provider.fetch_competitors("", US, ["x2", "X2"])
    assert (item.asin, item.price, item.bullet_count) == ("X2", Money(1234, "USD"), 1)
    assert transport.call_count == 2


@patch.dict("jun_commerce.infrastructure.scrapers.http_scrapers._PRODUCTS", clear=True)
def test_reviews_upgrade_direct_product():
    transport = Mock(side_effect=[(200, '{"title":"Basic"}'), (200, "[]"), (200, PRODUCT)])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    assert provider.fetch_competitors("", US, ["X2"])[0][0].title == "Basic"
    reviews, source, _ = provider.fetch_reviews(["x2"], US)
    assert reviews[0].text == "Bright"
    rows, origin, _ = provider.fetch_competitors("", US, ["X2"])
    assert source == origin == "SearchApi (Amazon Product)"
    item = rows[0]
    assert item.title == "Full" and item.price == Money(2205, "USD")
    assert (item.bsr, item.brand, item.rating, item.review_count) == (
        42,
        "Lamp",
        Decimal("4.7"),
        25,
    )
    assert item.has_video and item.has_a_plus and item.bullet_count == 2 and item.image_count == 1
    assert (item.image_url, item.product_url) == ("image", "url")
    assert transport.call_count == 3
    url, headers, _ = transport.call_args.args
    assert parse_qs(urlsplit(url).query) == dict(
        engine=["amazon_product"], asin=["X2"], amazon_domain=["amazon.com"]
    )
    assert headers["Authorization"] == "Bearer test"


@patch.dict("jun_commerce.infrastructure.scrapers.http_scrapers._PRODUCTS", clear=True)
def test_concurrent_product_fallback_and_market_isolation():
    transport = Mock(side_effect=[(403, ""), (200, PRODUCT), (200, '{"title":"UK"}')])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: provider.fetch_competitors("", US, ["X2"]), range(4)))
    assert all(result[0][0].title == "Full" for result in results)
    other = HttpResearchDataProvider(transport=transport, delay_seconds=0, searchapi_api_key="test")
    assert other.fetch_reviews(["X2"], US)[0][0].text == "Bright"
    assert transport.call_count == 2
    assert provider.fetch_competitors("", Marketplace.UK, ["X2"])[0][0].title == "UK"


def test_searchapi_suppliers():
    def serve(url, headers, timeout):
        if "searchapi.io" not in url:
            return 200, "[]"
        engine = parse_qs(urlsplit(url).query)["engine"][0]
        if engine == "search_1688":
            return (
                200,
                """{"organic_results":[{"supplier":{"name":"A"},"extracted_price":3.29,
            "extracted_minimum_order":10,"link":"https://example.org/a"}]}""",
            )
        return (
            200,
            """{"organic_results":[{"title":"B","price":"$2","minimum_order":"3 pieces",
        "link":"https://example.org/b","rating":4.5},{"title":"C","currency":"EUR",
        "price":"4.11","minimum_order":5,"link":"https://example.org/c"}]}""",
        )

    transport = Mock(side_effect=serve)
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    offers, source, _ = provider.fetch_suppliers("lamp")
    assert source == "SearchApi (1688 / Alibaba)"
    assert [o.unit_price for o in offers] == [
        Money(329, "CNY"),
        Money(200, "USD"),
        Money(411, "EUR"),
    ]
    assert offers[0].supplier_name == "A" and offers[0].moq == 10
    assert [
        parse_qs(urlsplit(c.args[0]).query)["engine"][0] for c in transport.call_args_list[2:]
    ] == ["search_1688", "alibaba_search"]
    assert provider.fetch_suppliers("lamp", max_price=Money(500, "USD"))[0] == offers[1:2]
    from jun_commerce.domain.shared.fx import ExchangeRate

    provider.fx_resolver = lambda day: ExchangeRate.create("7.20", day, "fixture")
    converted = provider.fetch_suppliers("lamp", max_price=Money(100, "USD"))[0]
    assert len(converted) == 1 and converted[0].converted_unit_price == Money(46, "USD")
    transport.side_effect = None
    transport.return_value = (
        200,
        '{"organic_results":[{"title":"bad","price":1,"minimum_order":1,"link":"/bad"}]}',
    )
    assert not provider.fetch_suppliers("lamp", platforms=["Alibaba"])[0]


def test_quarterly_timestamps_keep_dates():
    days = [datetime(2024, m, 1, tzinfo=UTC) for m in (1, 4, 7, 10)] + [
        datetime(2025, 1, 1, tzinfo=UTC)
    ]
    timeline = [{"time": timegm(day.utctimetuple()), "value": [10]} for day in days]
    transport = Mock(return_value=(200, json.dumps({"default": {"timelineData": timeline}})))
    provider = HttpResearchDataProvider(transport=transport, delay_seconds=0)
    assert [p.label for p in provider.fetch_trend_series("lamp", US)[0]] == [
        d.date().isoformat() for d in days
    ]


def test_trends_cookie_session_and_proxy():
    proxy = "http://localhost:1234"
    provider = build_research_data_provider(
        Settings(
            _env_file=None,
            research_data_mode="http",
            trends_proxy=proxy,
            scraper_delay_seconds=0,
            cache_ttl_hours=2,
        )
    )
    assert provider.product_cache_ttl_seconds == 7200
    opener = MagicMock()
    response = opener.open.return_value.__enter__.return_value
    response.status = 200
    response.read.side_effect = [
        b"home",
        b'{"default":{"timelineData":[{"time":"1704067200","value":[10]}]}}',
    ]
    with patch(
        "jun_commerce.infrastructure.scrapers.http_scrapers.build_opener", return_value=opener
    ) as build:
        assert provider.fetch_trend_series("lamp", US)[0][0].value == 10
    handler, cookies = build.call_args.args
    assert handler.proxies["https"] == proxy and cookies.cookiejar is not None
    assert [c.args[0].host for c in opener.open.call_args_list] == ["trends.google.com"] * 2
    assert opener.open.call_args_list[0].args[0].selector == "/trends/"
    assert opener.open.call_args_list[1].args[0].selector.startswith("/trends/api/explore?")


def test_trends_cookie_warmup_ignores_captcha_in_homepage_script():
    session = Mock(
        side_effect=[
            (200, '<html><script>const feature = "captcha";</script></html>'),
            (200, '{"widgets":[{"id":"TIMESERIES","request":{},"token":"test"}]}'),
            (200, '{"default":{"timelineData":[{"time":"1704067200","value":[50]}]}}'),
        ]
    )
    module = "jun_commerce.infrastructure.scrapers.http_scrapers"
    with (
        patch(f"{module}._transport") as fallback,
        patch(f"{module}._trends_session", return_value=session),
    ):
        provider = HttpResearchDataProvider(delay_seconds=0, searchapi_api_key="test")
        points, source, _ = provider.fetch_trend_series("lamp", US)
    fallback.assert_not_called()
    assert source == "Google Trends" and [point.value for point in points] == [50]
    root = "https://trends.google.com/trends/"
    assert [call.args[0].split("?")[0] for call in session.call_args_list] == [
        root,
        root + "api/explore",
        root + "api/widgetdata/multiline",
    ]


@patch.dict("jun_commerce.infrastructure.scrapers.http_scrapers._PRODUCTS", clear=True)
def test_product_failed_lookup_can_retry():
    transport = Mock(
        side_effect=[
            (200, "[]"),
            (503, ""),
            (200, "[]"),
            (200, PRODUCT.replace("top_reviews", "reviews")),
        ]
    )
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    assert not provider.fetch_reviews(["X2"], US)[0]
    assert provider.fetch_reviews(["X2"], US)[0][0].text == "Bright"
    assert provider.fetch_competitors("", US, ["X2"])[0][0].review_count == 25
    assert transport.call_count == 4


def test_trends_empty_native_fallback():
    body = '{"interest_over_time":{"timeline_data":[{"date":"2024-01","values":[{"value":10}]}]}}'
    transport = Mock(side_effect=[(200, '{"data":[]}'), (200, body)])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    points, source, _ = provider.fetch_trend_series("lamp", US)
    assert source == "SearchApi (Google Trends)" and points[0].value == 10
    assert transport.call_count == 2


_SCRAPER = "jun_commerce.infrastructure.scrapers.http_scrapers"


@pytest.mark.parametrize("reviews_first", [False, True])
@patch.dict(_SCRAPER + "._PRODUCTS", clear=True)
def test_partial_product_recovers_missing_half(reviews_first):
    details = '{"product":{"asin":"X2","title":"Original"}}'
    reviews = '{"top_reviews":[{"rating":4,"body":"Original review"}]}'
    transport = Mock(
        side_effect=[
            (200, "[]"),
            (200, reviews if reviews_first else details),
            (200, "[]"),
            (200, PRODUCT),
        ]
    )
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )

    def listing():
        return provider.fetch_competitors("", US, ["X2"])

    def comments():
        return provider.fetch_reviews(["X2"], US)

    first, second = (comments, listing) if reviews_first else (listing, comments)
    with patch(_SCRAPER + ".datetime", wraps=datetime) as clock:
        clock.now.return_value = datetime(2026, 1, 1, tzinfo=UTC)
        original = first()
        clock.now.return_value += timedelta(seconds=20)
        recovered = second()
        assert original[0] and recovered[0]
        assert first() == original and second() == recovered
        assert original[2] < recovered[2]
    assert transport.call_count == 4


@patch.dict(_SCRAPER + "._PRODUCTS", clear=True)
def test_product_cache_ttl_and_clear():
    transport = Mock(side_effect=[(200, "[]"), (200, PRODUCT)] * 3)
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test", product_cache_ttl_seconds=60
    )
    with patch(_SCRAPER + ".datetime", wraps=datetime) as clock:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        clock.now.return_value = start
        assert provider.fetch_reviews(["X2"], US)[2] == start
        clock.now.return_value = start + timedelta(seconds=59)
        assert provider.fetch_competitors("", US, ["X2"])[2] == start
        assert transport.call_count == 2
        clock.now.return_value = start + timedelta(seconds=60)
        assert provider.fetch_reviews(["X2"], US)[2] == clock.now.return_value
        assert transport.call_count == 4
        provider.clear_product_cache()
        assert provider.fetch_competitors("", US, ["X2"])[0]
        assert transport.call_count == 6


@patch.dict(_SCRAPER + "._PRODUCTS", clear=True)
def test_product_cache_evicts_oldest():
    transport = Mock(
        side_effect=lambda url, *_: (
            200,
            '{"product":{"title":"Lamp"}}' if "searchapi.io" in url else "[]",
        )
    )
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    with patch(_SCRAPER + "._PRODUCT_LIMIT", 2):
        for asin in ("A", "B", "C", "B", "A"):
            assert provider.fetch_competitors("", US, [asin])[0]
    assert transport.call_count == 8


@pytest.mark.parametrize("scheme", ["socks5", "socks5h", "https"])
def test_provider_rejects_unsupported_proxy(scheme):
    with pytest.raises(ValueError, match="http://") as error:
        HttpResearchDataProvider(trends_proxy=f"{scheme}://user:private-marker@localhost:7897")
    assert "private-marker" not in str(error.value)


@pytest.mark.parametrize(
    ("symbol", "currency"),
    [
        ("€", "EUR"),
        ("£", "GBP"),
        ("CA$", "CAD"),
        ("C$", "CAD"),
        ("¥", "CNY"),
        ("￥", "CNY"),
        ("US$", "USD"),
        ("$", "USD"),
    ],
)
def test_extracted_price_keeps_original_currency(symbol, currency):
    body = """{"organic_results":[{"title":"Lamp","price":"SYMBOL4.11","extracted_price":4.11,
    "minimum_order":2,"link":"https://example.org/lamp"}]}""".replace("SYMBOL", symbol)
    conflict = "EUR" if currency == "USD" else "USD"
    bad = body.replace('"title"', f'"currency":"{conflict}","title"')
    transport = Mock(side_effect=[(200, "[]"), (200, body)] * 2 + [(200, "[]"), (200, bad)])
    provider = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key="test"
    )
    rows = provider.fetch_suppliers("lamp", ["Alibaba"])[0]
    assert rows[0].unit_price == Money(411, currency)
    assert not provider.fetch_suppliers("lamp", ["Alibaba"], max_price=Money(500, conflict))[0]
    assert not provider.fetch_suppliers("lamp", ["Alibaba"])[0]


def _alibaba_price_provider(price, extracted, currency=None):
    item = dict(title="Lamp", price=price, minimum_order=2, link="https://example.org/lamp")
    if currency:
        item["currency"] = currency
    body = json.dumps({"organic_results": [item]})
    if extracted is not None:
        body = body.replace('"title"', f'"extracted_price":{extracted},"title"')

    def serve(url, headers, timeout):
        return (200, body) if "searchapi.io" in url else (200, "[]")

    return HttpResearchDataProvider(transport=serve, delay_seconds=0, searchapi_api_key="test")


@pytest.mark.parametrize(
    ("price", "extracted", "expected"),
    [
        ("4.11 €", "4.11", Money(411, "EUR")),
        ("4,11 €", "4.11", Money(411, "EUR")),
        ("4,11 €", None, Money(411, "EUR")),
        ("4.11 EUR", "4.11", Money(411, "EUR")),
        ("EUR 4.11", "4.11", Money(411, "EUR")),
        ("eur4.11", "4.11", Money(411, "EUR")),
        ("4.11gbp", "4.11", Money(411, "GBP")),
        ("11.80 ¥", "11.80", Money(1180, "CNY")),
        ("5.00 £", "5.00", Money(500, "GBP")),
        ("4.11元", "4.11", Money(411, "CNY")),
        ("4.11 rMb", "4.11", Money(411, "CNY")),
        ("4.11AU$", "4.11", Money(411, "AUD")),
        ("A$4.11", "4.11", Money(411, "AUD")),
        ("4.11 CA$", "4.11", Money(411, "CAD")),
        ("4.11 HKD", "4.11", Money(411, "HKD")),
        ("JPY411", "411", Money(41100, "JPY")),
        ("4.11 - 4.80", "4.11", Money(411, "USD")),
        ("4.11 – 4.80 €", "4.11", Money(411, "EUR")),
    ],
)
def test_alibaba_price_markers_and_usd_limit(price, extracted, expected):
    provider = _alibaba_price_provider(price, extracted)
    rows = provider.fetch_suppliers("lamp", ["Alibaba"])[0]
    assert [o.unit_price for o in rows] == [expected]
    limited = provider.fetch_suppliers("lamp", ["Alibaba"], max_price=Money(500, "USD"))[0]
    assert bool(limited) == (expected.currency == "USD" and expected.cents <= 500)


@pytest.mark.parametrize(
    ("price", "currency"),
    [
        ("4.11 kr", None),
        ("CHF 4.11", None),
        ("4.11 €", "USD"),
        ("4.11 EUR", "USD"),
        ("4.11 AU$", "USD"),
        ("€4.11 - 5.00 USD", None),
        ("4.11 - 5.00 kr", None),
    ],
)
def test_alibaba_rejects_unknown_or_conflicting_currency(price, currency):
    provider = _alibaba_price_provider(price, "4.11", currency)
    rows, source, _ = provider.fetch_suppliers("lamp", ["Alibaba"])
    assert not rows and "报价解析失败" in dict(rows.failures).values()


@pytest.mark.parametrize("currency", ["USD", "AUD", "CAD"])
def test_alibaba_explicit_dollar_currency(currency):
    provider = _alibaba_price_provider("4.11 $", "4.11", currency)
    rows = provider.fetch_suppliers("lamp", ["Alibaba"])[0]
    assert rows[0].unit_price == Money(411, currency)


@pytest.mark.parametrize("warm", [True, False])
@pytest.mark.parametrize("status", [200, 403, 503])
def test_trends_stops_on_first_challenge(warm, status):
    challenge = '<title>Robot Check</title><form action="/errors/validateCaptcha"></form>'
    session = Mock(
        side_effect=([] if warm else [(200, "<style>.captcha{}</style>")])
        + [(status, challenge if status != 403 else "")]
    )
    module = "jun_commerce.infrastructure.scrapers.http_scrapers"
    with patch(f"{module}._trends_session", return_value=session):
        provider = HttpResearchDataProvider(delay_seconds=0)
        assert not provider.fetch_trend_series("lamp", US)[0]
    root = "https://trends.google.com/trends/"
    assert [c.args[0].split("?")[0] for c in session.call_args_list] == (
        [root] if warm else [root, root + "api/explore"]
    )


@pytest.mark.parametrize("response", [(200, "<title>Robot Check</title>"), (403, "")])
def test_challenge_stops_only_affected_supplier_until_next_session(response):
    from jun_commerce.infrastructure.scrapers.http_scrapers import research_request

    transport = Mock(return_value=response)
    provider = HttpResearchDataProvider(transport=transport, delay_seconds=0)
    for _ in range(2):
        transport.reset_mock()
        with research_request():
            assert not provider.fetch_suppliers("lamp")[0]
            assert not provider.fetch_suppliers("lamp")[0]
        assert [urlsplit(c.args[0]).hostname for c in transport.call_args_list] == [
            "s.1688.com",
            "www.alibaba.com",
        ]
