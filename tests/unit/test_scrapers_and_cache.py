import json
from calendar import timegm
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from jun_commerce.application import ProductResearchService
from jun_commerce.config import Settings
from jun_commerce.domain.product_research.calculators import compute_trend_analysis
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

    provider = HttpResearchDataProvider(transport=serve, delay_seconds=0, timeout_seconds=4)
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
    assert offers[0].moq == 20 and offers[1].store_rating == Decimal("4.8")
    assert provider.fetch_category_tree()[0] and provider.get_keyword_fallbacks(US)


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
    transport = Mock(return_value=(200, body))
    provider._transport = transport
    points, source, _ = provider.fetch_trend_series("desk lamp", Marketplace.UK)
    assert source == ("SearchApi" if search else "SerpApi") + " (Google Trends)"
    assert points == (
        TrendPoint("2024-01-01", Decimal(0)),
        TrendPoint("2024-01-02", Decimal("42.75")),
    )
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
    assert not provider.fetch_suppliers("lamp")[0]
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
            row[missing] = day == 2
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
    assert transport.call_count == 5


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
