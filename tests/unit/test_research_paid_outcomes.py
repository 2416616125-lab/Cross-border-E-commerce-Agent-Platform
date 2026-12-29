"""All transports use local fixtures. No account or network access is required."""

from unittest.mock import Mock, patch

import pytest

from jun_commerce.domain.product_research.models import Marketplace
from jun_commerce.infrastructure.scrapers import HttpResearchDataProvider, http_scrapers
from jun_commerce.infrastructure.scrapers.http_scrapers import research_request

US = Marketplace.US
LISTING = '{"organic_results":[{"asin":"B001","title":"Lamp","price":"$12"}]}'


@pytest.mark.parametrize(
    "requested,expected", [(None, 4), (-1, 0), (0, 0), (1, 1), (4, 4), (8, 8), (12, 12), (99, 12)]
)
def test_elastic_request_limit(requested, expected):
    with research_request(requested) as budget:
        with research_request() as nested:
            assert budget is nested and nested.limit == expected
            with research_request(1), research_request(99):
                assert nested.limit == min(expected, 1)
            assert budget.limit == expected
        for _ in range(expected):
            budget.reserve("supplier")
        with pytest.raises(http_scrapers._LimitReachedError):
            budget.reserve("supplier")


def provider(transport, key="test-account", retries=0):
    return HttpResearchDataProvider(
        transport=transport,
        delay_seconds=0,
        max_retries=retries,
        sleep_fn=lambda _: None,
        searchapi_api_key=key,
    )


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (TimeoutError("private-marker"), "failed"),
        ((503, ""), "failed"),
        ((200, '{"error":"private-marker"}'), "failed"),
        ((200, '{"organic_results":{}}'), "failed"),
        ((200, "<html>Robot check</html>"), "failed"),
        ((200, '{"organic_results":[]}'), "empty"),
        ((200, LISTING.replace("$12", "€12")), "empty"),
        ((200, LISTING), "success"),
    ],
)
def test_retries_only_count_as_direct_and_outcomes_follow_parsing(reply, status, caplog):
    transport = Mock(side_effect=[(503, ""), (429, ""), (200, "[]"), reply])
    scraper = provider(transport, retries=2)
    with research_request(2) as budget:
        sample = scraper.fetch_market_listings("lamp", US)
        assert scraper.fetch_competitors("lamp", US) == sample
    assert budget.direct_attempts == 3 and transport.call_count == 4
    assert budget.cache_hits == 0
    assert budget.attempts == ["amazon_search"] and budget.outcomes == [status]
    assert "private-marker" not in str(sample) + caplog.text
    if status == "success":
        with research_request(0) as repeated:
            assert scraper.fetch_market_listings("lamp", US) == sample
            assert scraper.fetch_competitors("lamp", US) == sample
        assert repeated.cache_hits == 1
        assert repeated.direct_attempts == 0 and not repeated.attempts


def test_denied_backups_neither_connect_nor_mislabel_sources():
    transport = Mock(return_value=(200, "[]"))
    scraper = provider(transport)
    with research_request(0) as budget, research_request(4):
        for rows, source, _ in (
            scraper.fetch_market_listings("lamp", US),
            scraper.fetch_trend_series("lamp", US),
            scraper.fetch_suppliers("lamp"),
            scraper.fetch_reviews(["X1", "X2", "X3"], US),
        ):
            assert not rows
            assert "SearchApi" not in source and "golden" not in source
    assert budget.direct_attempts == transport.call_count == 5
    assert budget.limited and not budget.attempts and not budget.outcomes
    assert all("searchapi.io" not in call.args[0] for call in transport.call_args_list)


def test_valid_direct_json_skips_paid_queries_and_is_scoped_to_its_collector():
    pages = Mock(return_value=(200, '[{"asin":"X1","title":"Robot check toy","price":5}]'))
    first = provider(pages)
    second = provider(Mock(return_value=(200, "[]")), key="another-account")
    with research_request(3) as budget:
        rows, source, _ = first.fetch_market_listings("toy", US)
        assert rows[0].title == "Robot check toy" and source == "Amazon 搜索"
        with research_request(0):
            empty, _, _ = second.fetch_market_listings("toy", US)
            assert not empty
        assert budget.limit == 3 and budget.direct_attempts == 2 and not budget.attempts
        assert budget.cache_hits == 0
    with research_request(0) as later:
        assert first.fetch_market_listings("toy", US)[0] == rows
        assert later.cache_hits == 1 and later.direct_attempts == 0 and not later.attempts


@patch.dict(http_scrapers._PRODUCTS, clear=True)
def test_product_details_are_not_review_evidence_and_cache_is_account_scoped():
    transport = Mock(side_effect=[(403, ""), (200, '{"product":{"title":"Desk lamp"}}')])
    scraper = provider(transport)
    with research_request(1) as budget:
        assert not scraper.fetch_reviews(["X2"], US)[0]
    assert budget.attempts == ["amazon_product"] and budget.outcomes == ["empty"]
    with research_request(0) as later:
        assert scraper.fetch_competitors("", US, ["X2"])[0][0].title == "Desk lamp"
        assert later.direct_attempts == 0
        other = provider(Mock(return_value=(200, "[]")), key="another-account")
        assert not other.fetch_competitors("", US, ["X2"])[0]
    assert later.direct_attempts == 1 and not later.attempts
    assert later.cache_hits == 1


@patch.dict(http_scrapers._PRODUCTS, clear=True)
def test_only_historical_product_and_review_reads_count_as_cache_hits():
    product = """{"product":{"title":"Desk lamp"},"top_reviews":[{"rating":5,"body":"Bright"}]}"""
    transport = Mock(side_effect=[(403, ""), (200, product)])
    scraper = provider(transport)
    with research_request(1) as initial:
        assert scraper.fetch_competitors("", US, ["X2"])[0]
        assert scraper.fetch_reviews(["X2"], US)[0]
        assert initial.cache_hits == 0
    with research_request(0) as later:
        assert scraper.fetch_reviews(["X2"], US)[0]
        assert later.cache_hits == 1
        assert scraper.fetch_competitors("", US, ["X2"])[0]
        assert scraper.fetch_reviews(["X2"], US)[0]
        assert later.cache_hits == 2
        assert not later.direct_attempts and not later.attempts
    assert transport.call_count == 2


@pytest.mark.parametrize("key", ["synthetic-key", None])
def test_trends_backup_needs_enough_observations(key):
    body = '{"interest_over_time":{"timeline_data":[{"date":"2025-02","values":[{"value":3}]}]}}'
    transport = Mock(side_effect=[(403, ""), (200, body)])
    scraper = HttpResearchDataProvider(
        transport=transport, delay_seconds=0, searchapi_api_key=key, serpapi_api_key="test"
    )
    with research_request(1) as budget:
        assert len(scraper.fetch_trend_series("lamp", US)[0]) == 1
    assert budget.direct_attempts == 1 and budget.attempts == ["google_trends"]
    assert budget.outcomes == ["empty"]


@pytest.mark.parametrize("limit", [1, 2])
def test_supplier_platforms_match_their_own_attempts(limit):
    quote = """{"organic_results":[{"title":"A","extracted_price":3.29,
             "extracted_minimum_order":10,"link":"https://example.invalid/a"}]}"""
    transport = Mock(side_effect=[(200, "[]"), (200, "[]"), (200, quote), (200, LISTING)])
    with research_request(limit) as budget:
        rows, source, _ = provider(transport).fetch_suppliers("lamp")
    assert len(rows) == 1
    assert ("Alibaba" in source) == (limit == 2)
    assert budget.direct_attempts == 2
    assert budget.attempts == ["search_1688", "alibaba_search"][:limit]
    assert budget.outcomes == ["success", "empty"][:limit]
    assert budget.limited == (limit == 1)


@pytest.mark.parametrize(
    "raw", [True, False, None, "-1", "13", "1.0", "1e1", "１２", " 8", "true", "abc"]
)
def test_invalid_server_limit(raw):
    from jun_commerce.config import Settings

    settings = Settings(_env_file=None, research_data_mode="http")
    with pytest.raises(ValueError, match="Invalid RESEARCH_ELASTIC_MAX_PAID_REQUESTS"):
        http_scrapers.resolve_research_paid_limit(
            settings, env={"RESEARCH_ELASTIC_MAX_PAID_REQUESTS": raw}
        )


@pytest.mark.parametrize("limit", [0, 4, 8, 12])
def test_validated_budget_is_inherited(limit, monkeypatch):
    from jun_commerce.config import Settings

    settings = Settings(_env_file=None, research_data_mode="http", research_max_paid_requests=3)
    key = "RESEARCH_ELASTIC_MAX_PAID_REQUESTS"
    for env in ({}, {key: "  "}):
        assert http_scrapers.resolve_research_paid_limit(settings, env=env) == 3
    monkeypatch.setenv(key, str(limit))
    with (
        research_request(http_scrapers.resolve_research_paid_limit(settings)),
        research_request() as budget,
    ):
        assert budget.limit == limit
