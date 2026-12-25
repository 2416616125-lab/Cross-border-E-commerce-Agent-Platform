import json
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import Mock

import pytest

from jun_commerce.config import Settings
from jun_commerce.domain.product_research.models import Marketplace, ToolResult, TrendPoint
from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.scrapers import (
    HttpResearchDataProvider,
    InMemoryResearchDataProvider,
    ResearchTTLCache,
    build_research_data_provider,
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
            return 200, '<span id="productTitle">Reading lamp</span>'
        if "/product-reviews/" in url:
            return (
                200,
                """<div data-hook="review"><span class="a-icon-alt">5 out of 5 stars</span>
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
