from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TypeVar

from jun_commerce.domain.product_research.intent import (
    is_invalid_zero_timeframe,
    normalize_timeframe,
)
from jun_commerce.domain.product_research.models import (
    FeeSchedule,
    MarketListingSample,
    Marketplace,
    TrendPoint,
)
from jun_commerce.domain.product_research.ports import (
    CompetitorDataPort,
    MarketDataPort,
    ResearchFeeSchedulePort,
    TrendDataPort,
)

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
    MarketDataPort, TrendDataPort, CompetitorDataPort, ResearchFeeSchedulePort
):
    def __init__(self, updated_at: datetime | None = None) -> None:
        self.updated_at = normalize_utc(updated_at or datetime.now(UTC))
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
        rows, source, stamp = self.competitors.get(
            _key(keyword, marketplace), ((), "memory.competitors", self.updated_at)
        )
        return tuple(r for r in rows if not asins or r.asin.strip() in asins), source, stamp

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
