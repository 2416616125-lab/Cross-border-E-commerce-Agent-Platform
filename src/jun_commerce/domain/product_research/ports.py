from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, TypeVar

from jun_commerce.domain.shared.money import Money

from .models import (
    CategoryNode,
    FeeSchedule,
    KeywordTemplate,
    MarketListingSample,
    Marketplace,
    ParsedIntent,
    ReviewSample,
    SupplierOffer,
    ToolResult,
    TrendPoint,
)

T = TypeVar("T")


class MarketDataPort(Protocol):
    def fetch_market_listings(
        self, keyword: str, marketplace: Marketplace
    ) -> tuple[Sequence[MarketListingSample], str, datetime]: ...


class TrendDataPort(Protocol):
    def fetch_trend_series(
        self, keyword: str, marketplace: Marketplace, timeframe: str = "12m"
    ) -> tuple[Sequence[TrendPoint], str, datetime]:
        """返回趋势点、来源和更新时间。

        纯月份序列由领域引擎按年月升序排列，标签统一为 YYYY-MM。
        含非年月自定义标签时，适配器须按时间先后提供整个序列。
        """
        ...


class CompetitorDataPort(Protocol):
    def fetch_competitors(
        self, keyword: str, marketplace: Marketplace, asins: Sequence[str] = ()
    ) -> tuple[Sequence[MarketListingSample], str, datetime]: ...


class ResearchFeeSchedulePort(Protocol):
    def get_fee_schedule(
        self, marketplace: Marketplace, version: str | None = None
    ) -> FeeSchedule | None: ...


class ResearchToolPort(Protocol[T]):
    def run(self, request: ParsedIntent) -> ToolResult[T]: ...


class CategoryDataPort(Protocol):
    def fetch_category_tree(
        self, category_name: str | None = None, max_depth: int = 3
    ) -> tuple[Sequence[CategoryNode], str, datetime]: ...


class ReviewDataPort(Protocol):
    def fetch_reviews(
        self, asins: Sequence[str], marketplace: Marketplace, max_reviews: int = 100
    ) -> tuple[Sequence[ReviewSample], str, datetime]: ...


class KeywordDataPort(Protocol):
    def fetch_keyword_suggestions(
        self, seed_keyword: str, marketplace: Marketplace, max_keywords: int = 20
    ) -> tuple[Sequence[KeywordTemplate], str, datetime]: ...

    def get_keyword_fallbacks(self, marketplace: Marketplace) -> Sequence[KeywordTemplate]: ...


class SupplierSourcingPort(Protocol):
    def fetch_suppliers(
        self,
        product_name: str,
        platforms: Sequence[str] = ("1688", "Alibaba"),
        min_price: Money | None = None,
        max_price: Money | None = None,
        max_moq: int | None = None,
    ) -> tuple[Sequence[SupplierOffer], str, datetime]: ...
