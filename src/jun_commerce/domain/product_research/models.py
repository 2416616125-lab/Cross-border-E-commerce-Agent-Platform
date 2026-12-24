from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Generic, TypeVar

from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.money import CurrencyMismatchError, Money

T = TypeVar("T")


class DuplicateListingConflictError(ValueError):
    """同一 ASIN 的样本字段不一致。"""


class ResearchIntent(str, Enum):  # noqa: UP042
    FULL_PIPELINE = "full_pipeline"
    MARKET_OVERVIEW = "market_overview"
    TREND = "trend"
    COMPETITOR = "competitor"
    PROFIT = "profit"
    KEYWORD = "keyword"
    REVIEW = "review"
    SUPPLIER = "supplier"
    CATEGORY = "category"
    SCORE = "score"
    QNA = "qna"


class Marketplace(str, Enum):  # noqa: UP042
    US = "US"
    UK = "UK"
    DE = "DE"
    JP = "JP"
    CA = "CA"


def parse_marketplace(raw: str | None) -> Marketplace:
    return Marketplace((raw or "").strip().upper() or "US")


class TrendDirection(str, Enum):  # noqa: UP042
    UP = "up"
    STABLE = "stable"
    DOWN = "down"


class SizeTier(str, Enum):  # noqa: UP042
    SMALL_STANDARD = "small_standard"
    LARGE_STANDARD = "large_standard"
    OVERSIZE = "oversize"


def check_count(value: int, minimum: int = 0) -> None:
    if type(value) is not int:
        raise TypeError("integer required")
    if value < minimum:
        raise ValueError(f"expected at least {minimum}")


def _finite(value: Decimal) -> None:
    if not isinstance(value, Decimal):
        raise TypeError("Decimal required")
    if not value.is_finite():
        raise ValueError("finite value required")


def _decimal(value: Decimal, maximum: int | None = None) -> None:
    _finite(value)
    if value < 0 or (maximum is not None and value > maximum):
        raise ValueError("invalid decimal range")


def check_money(value: Money, currency: str | None = None) -> None:
    if not isinstance(value, Money):
        raise TypeError("Money required")
    if currency is not None and value.currency != currency:
        raise CurrencyMismatchError(f"{value.currency} != {currency}")


@dataclass(frozen=True, eq=False)
class _Params(Mapping[str, str]):
    entries: tuple[tuple[str, str], ...] = ()

    def __getitem__(self, key: str) -> str:
        for name, value in self.entries:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self.entries)

    def __len__(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class ParsedIntent:
    intent: ResearchIntent
    keyword: str
    marketplace: Marketplace = Marketplace.US
    additional_params: Mapping[str, str] = field(default_factory=_Params)

    def __post_init__(self) -> None:
        entries = tuple(self.additional_params.items())
        if any(not isinstance(s, str) for pair in entries for s in pair):
            raise TypeError("string parameters required")
        object.__setattr__(self, "additional_params", _Params(entries))


@dataclass(frozen=True)
class ToolResult(Generic[T]):
    tool_name: str
    data: T
    source: str
    evidence: str
    confidence: Confidence
    updated_at: datetime
    cached: bool = False
    error: str | None = None

    def __post_init__(self) -> None:
        if self.updated_at.utcoffset() != timedelta(0):
            raise ValueError("UTC timestamp required")


@dataclass(frozen=True)
class MarketListingSample:
    asin: str
    title: str
    price: Money | None
    rating: Decimal | None
    review_count: int | None
    brand: str | None = None
    is_new_product: bool = False
    bsr: int | None = None
    bullet_count: int = 0
    image_count: int = 0
    has_video: bool = False
    has_a_plus: bool = False
    image_url: str = ""
    product_url: str = ""

    def __post_init__(self) -> None:
        if self.price is not None:
            check_money(self.price)
            check_count(self.price.cents)
        if self.rating is not None:
            _decimal(self.rating, 5)
        if self.review_count is not None:
            check_count(self.review_count)
        if self.bsr is not None:
            check_count(self.bsr, 1)
        check_count(self.bullet_count)
        check_count(self.image_count)
        if not all(
            isinstance(v, bool) for v in (self.is_new_product, self.has_video, self.has_a_plus)
        ):
            raise TypeError("boolean flags required")


@dataclass(frozen=True)
class PriceStats:
    currency: str
    mean: Money
    median: Money
    minimum: Money
    maximum: Money
    std_dev: Money
    sample_count: int

    def __post_init__(self) -> None:
        for amount in (self.mean, self.median, self.minimum, self.maximum, self.std_dev):
            check_money(amount, self.currency)
        check_count(self.std_dev.cents)
        check_count(self.sample_count)


@dataclass(frozen=True)
class NumericStats:
    mean: Decimal
    median: Decimal
    minimum: Decimal
    maximum: Decimal
    sample_count: int

    def __post_init__(self) -> None:
        for value in (self.mean, self.median, self.minimum, self.maximum):
            _finite(value)
        check_count(self.sample_count)


@dataclass(frozen=True)
class BrandShare:
    brand: str
    product_count: int
    share: Decimal

    def __post_init__(self) -> None:
        check_count(self.product_count)
        _decimal(self.share, 1)


@dataclass(frozen=True)
class MarketOverview:
    keyword: str
    marketplace: Marketplace
    total_product_count: int
    price_stats: PriceStats | None
    rating_stats: NumericStats | None
    review_stats: NumericStats | None
    brand_count: int
    brand_concentration: Decimal | None
    top_brands: tuple[BrandShare, ...]
    new_product_count: int
    new_product_ratio: Decimal | None
    note: str | None = None

    def __post_init__(self) -> None:
        for ratio in (self.brand_concentration, self.new_product_ratio):
            if ratio is not None:
                _decimal(ratio, 1)


@dataclass(frozen=True)
class TrendPoint:
    label: str
    value: Decimal

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("missing trend label")
        _decimal(self.value)


@dataclass(frozen=True)
class PeakMonth:
    rank: int
    year: int
    month: int
    label: str
    value: Decimal

    def __post_init__(self) -> None:
        _decimal(self.value)


@dataclass(frozen=True)
class TrendEvidence:
    earlier_period: tuple[TrendPoint, ...]
    recent_period: tuple[TrendPoint, ...]
    earlier_avg: Decimal
    recent_avg: Decimal
    formula: str

    def __post_init__(self) -> None:
        _decimal(self.earlier_avg)
        _decimal(self.recent_avg)


@dataclass(frozen=True)
class TrendAnalysis:
    """growth_rate 比较前后半段均值，yoy_growth 比较所有上年同期配对月份的均值。"""

    keyword: str
    marketplace: Marketplace
    timeframe: str
    direction: TrendDirection
    growth_rate: Decimal | None
    yoy_growth: Decimal | None
    peak_months: tuple[PeakMonth, ...]
    trend_data: tuple[TrendPoint, ...]
    trend_evidence: TrendEvidence | None
    note: str | None = None

    def __post_init__(self) -> None:
        for rate in (self.growth_rate, self.yoy_growth):
            if rate is not None:
                _finite(rate)


@dataclass(frozen=True)
class CompetitorItem:
    asin: str
    title: str
    price: Money | None
    rating: Decimal | None
    review_count: int | None
    bsr: int | None
    estimated_monthly_sales: int | None
    brand: str | None
    listing_quality_score: int

    def __post_init__(self) -> None:
        if self.price is not None:
            check_money(self.price)
        if self.rating is not None:
            _decimal(self.rating, 5)
        if self.estimated_monthly_sales is not None:
            check_count(self.estimated_monthly_sales)
        check_count(self.listing_quality_score)
        if self.listing_quality_score > 100:
            raise ValueError("score exceeds 100")


@dataclass(frozen=True)
class CompetitorAnalysis:
    keyword: str
    marketplace: Marketplace
    competitors: tuple[CompetitorItem, ...]
    competitor_count: int
    price_min: Money | None
    price_max: Money | None
    avg_rating: Decimal | None
    asins: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.avg_rating is not None:
            _decimal(self.avg_rating, 5)
        if self.price_min is not None:
            check_money(self.price_min)
        if self.price_max is not None:
            check_money(self.price_max, self.price_min.currency if self.price_min else None)


@dataclass(frozen=True)
class FulfillmentTierFee:
    size_tier: SizeTier
    base_fee: Money
    per_unit_weight_fee: Money
    included_weight_grams: int
    monthly_storage_fee: Money

    def __post_init__(self) -> None:
        check_count(self.included_weight_grams)
        check_money(self.base_fee)
        for fee in (self.base_fee, self.per_unit_weight_fee, self.monthly_storage_fee):
            check_money(fee, self.base_fee.currency)
            check_count(fee.cents)


@dataclass(frozen=True)
class FeeSchedule:
    version: str
    marketplace: Marketplace
    currency: str
    default_referral_rate: Decimal
    category_referral_rates: tuple[tuple[str, Decimal], ...]
    min_referral_fee: Money
    tier_fees: tuple[FulfillmentTierFee, ...]

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("missing fee version")
        object.__setattr__(self, "currency", Money(0, self.currency).currency)
        _decimal(self.default_referral_rate, 1)
        check_money(self.min_referral_fee, self.currency)
        check_count(self.min_referral_fee.cents)
        rates = tuple((name.strip(), rate) for name, rate in self.category_referral_rates)
        if len(dict(rates)) != len(rates) or any(not name for name, _ in rates):
            raise ValueError("duplicate or empty category")
        for _, rate in rates:
            _decimal(rate, 1)
        object.__setattr__(self, "category_referral_rates", rates)
        tiers = tuple(self.tier_fees)
        if len({tier.size_tier for tier in tiers}) != len(tiers):
            raise ValueError("duplicate tier")
        for tier in tiers:
            check_money(tier.base_fee, self.currency)
        object.__setattr__(self, "tier_fees", tiers)

    def referral_rate_for(self, category: str | None) -> Decimal:
        return dict(self.category_referral_rates).get(
            (category or "").strip(), self.default_referral_rate
        )

    def tier_fee_for(self, size_tier: SizeTier) -> FulfillmentTierFee:
        for tier in self.tier_fees:
            if tier.size_tier == size_tier:
                return tier
        raise ValueError("missing fulfillment tier")


@dataclass(frozen=True)
class ProfitInput:
    selling_price: Money
    cost_price: Money
    weight_grams: int
    size_tier: SizeTier
    marketplace: Marketplace
    category: str | None = None
    shipping_fee: Money | None = None
    duty_rate: Decimal | None = None

    def __post_init__(self) -> None:
        check_count(self.weight_grams)
        if self.duty_rate is not None:
            _decimal(self.duty_rate, 1)
        check_money(self.selling_price)
        check_money(self.cost_price)
        check_count(self.cost_price.cents)
        if self.shipping_fee is not None:
            check_money(self.shipping_fee)
            check_count(self.shipping_fee.cents)


@dataclass(frozen=True)
class ProfitBreakdown:
    selling_price: Money
    cost_price: Money
    referral_fee: Money
    fba_fulfillment: Money
    storage_fee: Money
    shipping_fee: Money | None
    import_duty: Money | None
    total_fees: Money | None
    net_profit: Money | None
    profit_margin: Decimal | None
    profit_margin_pct: Decimal | None
    fee_schedule_version: str
    note: str | None = None

    def __post_init__(self) -> None:
        check_money(self.selling_price)
        for amount in (
            self.cost_price,
            self.referral_fee,
            self.fba_fulfillment,
            self.storage_fee,
        ):
            check_money(amount, self.selling_price.currency)
        check_count(self.cost_price.cents)
        if self.shipping_fee is not None:
            check_money(self.shipping_fee, self.selling_price.currency)
            check_count(self.shipping_fee.cents)
        if self.import_duty is not None:
            check_money(self.import_duty, self.selling_price.currency)
        if self.shipping_fee is None or self.import_duty is None:
            derived = (self.total_fees, self.net_profit, self.profit_margin, self.profit_margin_pct)
            if any(value is not None for value in derived) or not (self.note and self.note.strip()):
                raise ValueError("Missing costs require a reason and no profit estimates")
            return
        if self.total_fees is None or self.net_profit is None:
            raise ValueError("Known costs require total fees and net profit")
        check_money(self.total_fees, self.selling_price.currency)
        check_money(self.net_profit, self.selling_price.currency)
        for margin in (self.profit_margin, self.profit_margin_pct):
            if margin is not None:
                _finite(margin)
