from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TypeVar

from jun_commerce.domain.product_research.calculators import (
    compute_category_tree,
    compute_supplier_sourcing,
)
from jun_commerce.domain.product_research.intent import (
    is_invalid_zero_timeframe,
    normalize_timeframe,
)
from jun_commerce.domain.product_research.models import (
    CategoryNode,
    FeeSchedule,
    KeywordTemplate,
    MarketListingSample,
    Marketplace,
    ReviewSample,
    SupplierOffer,
    TrendPoint,
    check_count,
)
from jun_commerce.domain.product_research.ports import (
    CategoryDataPort,
    CompetitorDataPort,
    KeywordDataPort,
    MarketDataPort,
    ResearchFeeSchedulePort,
    ReviewDataPort,
    SupplierSourcingPort,
    TrendDataPort,
)
from jun_commerce.domain.shared.money import Money

from .parsers import normalize_utc, ordered_trend_points

T = TypeVar("T")
Key = tuple[str, Marketplace]
Sample = tuple[Sequence[T], str, datetime]


def _period_key(timeframe: str) -> str:
    if is_invalid_zero_timeframe(timeframe):
        raise ValueError("invalid zero timeframe")
    return normalize_timeframe(timeframe) or timeframe.strip().casefold()


def _key(keyword: str, marketplace: Marketplace) -> Key:
    return keyword.strip().casefold(), marketplace


class InMemoryResearchDataProvider(
    MarketDataPort,
    TrendDataPort,
    CompetitorDataPort,
    ResearchFeeSchedulePort,
    CategoryDataPort,
    ReviewDataPort,
    KeywordDataPort,
    SupplierSourcingPort,
):
    def __init__(self, updated_at: datetime | None = None) -> None:
        self.updated_at = normalize_utc(updated_at or datetime.now(UTC))
        self.categories: tuple[CategoryNode, ...] = ()
        self.reviews: list[ReviewSample] = []
        self.suggestions: dict[Key, tuple[KeywordTemplate, ...]] = {}
        self.fallbacks: dict[Marketplace, tuple[KeywordTemplate, ...]] = {}
        self.offers: dict[str, tuple[SupplierOffer, ...]] = {}
        self.market: dict[Key, Sample[MarketListingSample]] = {}
        self.trends: dict[tuple[str, Marketplace, str], Sample[TrendPoint]] = {}
        self.competitors: dict[Key, Sample[MarketListingSample]] = {}
        self.fees: dict[tuple[Marketplace, str], FeeSchedule] = {}
        self.errors: dict[str | tuple[str, str] | tuple[str, Marketplace, str], Exception] = {}

    def set_market_listings(
        self,
        keyword: str,
        marketplace: Marketplace,
        listings: Sequence[MarketListingSample],
        source: str = "memory.market",
        updated_at: datetime | None = None,
    ) -> None:
        self.market[_key(keyword, marketplace)] = (
            tuple(listings),
            source,
            normalize_utc(updated_at or self.updated_at),
        )

    def set_trend_series(
        self,
        keyword: str,
        marketplace: Marketplace,
        points: Sequence[TrendPoint],
        source: str = "memory.trends",
        updated_at: datetime | None = None,
        timeframe: str = "12m",
    ) -> None:
        self.trends[(*_key(keyword, marketplace), _period_key(timeframe))] = (
            ordered_trend_points(points),
            source,
            normalize_utc(updated_at or self.updated_at),
        )

    def set_competitors(
        self,
        keyword: str,
        marketplace: Marketplace,
        listings: Sequence[MarketListingSample],
        source: str = "memory.competitors",
        updated_at: datetime | None = None,
    ) -> None:
        self.competitors[_key(keyword, marketplace)] = (
            tuple(listings),
            source,
            normalize_utc(updated_at or self.updated_at),
        )

    def set_fee_schedule(self, schedule: FeeSchedule) -> None:
        self.fees[schedule.marketplace, schedule.version] = schedule

    def _check(self, name: str) -> None:
        if name in self.errors:
            raise self.errors[name]

    def fetch_market_listings(
        self, keyword: str, marketplace: Marketplace
    ) -> Sample[MarketListingSample]:
        self._check("market_overview")
        return self.market.get(_key(keyword, marketplace), ((), "memory.market", self.updated_at))

    def fetch_trend_series(
        self, keyword: str, marketplace: Marketplace, timeframe: str = "12m"
    ) -> Sample[TrendPoint]:
        period = _period_key(timeframe)
        key = (*_key(keyword, marketplace), period)
        if key in self.errors:
            raise self.errors[key]
        if ("trend", period) in self.errors:
            raise self.errors["trend", period]
        self._check("trend:" + period)
        self._check("trend")
        return self.trends.get(key, ((), "memory.trends", self.updated_at))

    def fetch_competitors(
        self, keyword: str, marketplace: Marketplace, asins: Sequence[str] = ()
    ) -> Sample[MarketListingSample]:
        self._check("competitor")
        targets = {a.strip().upper() for a in asins}
        key = _key(keyword, marketplace)
        if targets and (not key[0] or key not in self.competitors):
            hits: list[MarketListingSample] = []
            sources: dict[str, None] = {}
            stamps = []
            for (_, site), (bucket, label, time) in self.competitors.items():
                if site != marketplace:
                    continue
                for row in bucket:
                    if row.asin.strip().upper() in targets:
                        if row not in hits:
                            hits.append(row)
                        sources[label] = None
                        stamps.append(time)
            return (
                tuple(hits),
                ", ".join(sources) or "memory.competitors",
                min(stamps, default=self.updated_at),
            )
        rows, source, stamp = self.competitors.get(
            _key(keyword, marketplace), ((), "memory.competitors", self.updated_at)
        )
        return (
            tuple(r for r in rows if not targets or r.asin.strip().upper() in targets),
            source,
            stamp,
        )

    def get_fee_schedule(
        self, marketplace: Marketplace, version: str | None = None
    ) -> FeeSchedule | None:
        if version is not None and not version.strip():
            return None
        self._check("profit")
        if version is not None:
            return self.fees.get((marketplace, version))
        matches = [fee for (site, _), fee in self.fees.items() if site == marketplace]
        return matches[0] if len(matches) == 1 else None

    def fetch_category_tree(
        self, category_name: str | None = None, max_depth: int = 3
    ) -> Sample[CategoryNode]:
        self._check("category")
        result = compute_category_tree(
            self.categories,
            category_name=category_name,
            max_depth=max_depth,
            source="memory.categories",
            updated_at=self.updated_at,
        )
        return result.data.nodes, result.source, result.updated_at

    def fetch_reviews(
        self, asins: Sequence[str], marketplace: Marketplace, max_reviews: int = 100
    ) -> Sample[ReviewSample]:
        self._check("review")
        check_count(max_reviews, 1)
        targets = {a.strip().upper() for a in asins}
        rows = tuple(
            r
            for r in self.reviews
            if r.marketplace == marketplace and r.asin.strip().upper() in targets
        )
        return rows[:max_reviews], "memory.reviews", self.updated_at

    def fetch_keyword_suggestions(
        self, seed_keyword: str, marketplace: Marketplace, max_keywords: int = 20
    ) -> Sample[KeywordTemplate]:
        self._check("keyword")
        check_count(max_keywords, 1)
        rows = self.suggestions.get(_key(seed_keyword, marketplace), ())
        return rows[:max_keywords], "memory.suggestions", self.updated_at

    def get_keyword_fallbacks(self, marketplace: Marketplace) -> Sequence[KeywordTemplate]:
        return self.fallbacks.get(marketplace, ())

    def fetch_suppliers(
        self,
        product_name: str,
        platforms: Sequence[str] = ("1688", "Alibaba"),
        min_price: Money | None = None,
        max_price: Money | None = None,
        max_moq: int | None = None,
    ) -> Sample[SupplierOffer]:
        self._check("supplier")
        offers = self.offers.get(product_name.strip().casefold(), ())
        currencies = {o.unit_price.currency for o in offers}
        currencies.update(b.currency for b in (min_price, max_price) if b is not None)
        if len(currencies) > 1:
            if max_moq is not None:
                check_count(max_moq)
            rows = tuple(
                o
                for o in offers
                if o.platform in platforms
                and o.platform in ("1688", "Alibaba")
                and (max_moq is None or o.moq <= max_moq)
            )
            return rows, "memory.suppliers", self.updated_at
        result = compute_supplier_sourcing(
            product_name,
            offers,
            platforms=platforms,
            min_price=min_price,
            max_price=max_price,
            max_moq=max_moq,
            source="memory.suppliers",
            updated_at=self.updated_at,
        )
        return result.data.offers, result.source, result.updated_at
