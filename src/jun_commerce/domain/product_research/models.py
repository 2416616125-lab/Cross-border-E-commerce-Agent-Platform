from __future__ import annotations

from collections.abc import ItemsView, Iterator, Mapping, Sequence, ValuesView
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from enum import Enum
from math import isfinite
from typing import Generic, Literal, TypeVar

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


COST_KEYS = frozenset(
    {"selling_price", "cost_price", "shipping_fee", "duty_rate", "weight_grams", "size_tier"}
)
SCORE_DIMENSIONS = ("demand", "trend", "competition", "profit", "supply_chain")
RESEARCH_PARAM_KEYS = COST_KEYS | {
    "currency",
    "fee_schedule_version",
    "category",
    "timeframe",
    "asins",
    "category_name",
    "max_depth",
    "max_reviews",
    "max_keywords",
    "platforms",
    "min_price",
    "max_price",
    "max_moq",
    *SCORE_DIMENSIONS,
    *(name + "_score" for name in SCORE_DIMENSIONS),
}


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


K = TypeVar("K")


class _SnapshotItems(ItemsView[K, T]):
    def __init__(self, snapshot: _Snapshot[K, T]) -> None:
        super().__init__(snapshot)
        self._entries = snapshot.entries

    def __iter__(self) -> Iterator[tuple[K, T]]:
        return iter(self._entries)


class _SnapshotValues(ValuesView[T], Generic[K, T]):
    def __init__(self, snapshot: _Snapshot[K, T]) -> None:
        super().__init__(snapshot)
        self._entries = snapshot.entries

    def __iter__(self) -> Iterator[T]:
        return (value for _, value in self._entries)


@dataclass(frozen=True, eq=False)
class _Snapshot(Mapping[K, T]):
    entries: tuple[tuple[K, T], ...] = ()

    def __getitem__(self, key: K) -> T:
        for name, value in self.entries:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[K]:
        return (name for name, _ in self.entries)

    # 冻结可能让原本不同的键相等，遍历时不能再按键查值。
    def items(self) -> ItemsView[K, T]:
        return _SnapshotItems(self)

    def values(self) -> ValuesView[T]:
        return _SnapshotValues(self)

    def __len__(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class ParsedIntent:
    intent: ResearchIntent
    keyword: str
    marketplace: Marketplace = Marketplace.US
    additional_params: Mapping[str, str] = field(default_factory=_Snapshot)
    used_llm: bool = False

    def __post_init__(self) -> None:
        entries = tuple(self.additional_params.items())
        if any(not isinstance(s, str) for pair in entries for s in pair):
            raise TypeError("string parameters required")
        object.__setattr__(self, "additional_params", _Snapshot(entries))


class SnapshotLimit(Enum):
    UNSUPPORTED = "[unsupported]"
    CIRCULAR = "<circular>"
    TRUNCATED = "<truncated>"


@dataclass(frozen=True)
class _SetSnapshot:
    """保留冻结后不可哈希或彼此相等的集合成员。"""

    members: tuple[object, ...]


def _renderable_integer(value: int) -> bool:
    try:
        str(value)
    except ValueError:
        return False
    return True


def _immutable_enum_value(value: object, depth: int = 0) -> bool:
    if type(value) is int:
        return _renderable_integer(value)
    if type(value) is Decimal:
        return value.is_finite()
    if type(value) in (str, bool, bytes, type(None)):
        return True
    if depth >= 16 or not isinstance(value, (tuple, frozenset)):
        return False
    return all(_immutable_enum_value(item, depth + 1) for item in value)


def _freeze(value: object, active: set[int]) -> object:
    if id(value) in active:
        return SnapshotLimit.CIRCULAR
    if len(active) >= 16:
        return SnapshotLimit.TRUNCATED
    if isinstance(value, Enum):
        if _immutable_enum_value(value.value):
            return value
        return _freeze(value.value, active | {id(value)})
    if isinstance(value, Decimal):
        return value if value.is_finite() else SnapshotLimit.UNSUPPORTED
    if isinstance(value, int) and not isinstance(value, bool):
        return value if _renderable_integer(value) else SnapshotLimit.UNSUPPORTED
    if isinstance(value, (str, bool, datetime, Money)) or value is None:
        return value
    if isinstance(value, float):
        return Decimal(str(value)) if isfinite(value) else SnapshotLimit.UNSUPPORTED
    path = active | {id(value)}
    if isinstance(value, Mapping):
        return _Snapshot(tuple((_freeze(k, path), _freeze(v, path)) for k, v in value.items()))
    if isinstance(value, (set, frozenset)):
        members = tuple(_freeze(item, path) for item in value)
        try:
            frozen = frozenset(members)
        except TypeError:
            return _SetSnapshot(members)
        return frozen if len(frozen) == len(members) else _SetSnapshot(members)
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item, path) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        if type(value).__module__ == __name__:
            return value
        return _Snapshot(
            tuple((f.name, _freeze(getattr(value, f.name), path)) for f in fields(value))
        )
    return SnapshotLimit.UNSUPPORTED


def contains_unsupported(value: object) -> bool:
    """检查已冻结且有深度限制的扩展工具数据。"""
    if isinstance(value, Mapping):
        return any(contains_unsupported(k) or contains_unsupported(v) for k, v in value.items())
    if isinstance(value, _SetSnapshot):
        return contains_unsupported(value.members)
    if isinstance(value, (tuple, frozenset)):
        return any(contains_unsupported(item) for item in value)
    return isinstance(value, SnapshotLimit)


class IncompleteRows(tuple[T, ...]):
    """与采集端口的序列契约兼容，失败信息仅属于本次请求。"""

    failures: tuple[tuple[str, str], ...]

    def __new__(cls, rows: Sequence[T], failures: Mapping[str, str]) -> IncompleteRows[T]:
        sample = super().__new__(cls, rows)
        sample.failures = tuple(failures.items())
        return sample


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
    partial_failure: bool = False

    def __post_init__(self) -> None:
        if self.updated_at.utcoffset() != timedelta(0):
            raise ValueError("UTC timestamp required")
        object.__setattr__(self, "data", _freeze(self.data, set()))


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
        object.__setattr__(self, "top_brands", tuple(self.top_brands))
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
        object.__setattr__(self, "earlier_period", tuple(self.earlier_period))
        object.__setattr__(self, "recent_period", tuple(self.recent_period))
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
        object.__setattr__(self, "peak_months", tuple(self.peak_months))
        object.__setattr__(self, "trend_data", tuple(self.trend_data))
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
        object.__setattr__(self, "competitors", tuple(self.competitors))
        object.__setattr__(self, "asins", tuple(self.asins))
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


class AmbiguousReferralCategoryError(ValueError):
    def __init__(self) -> None:
        super().__init__("Missing or ambiguous referral fee category")


@dataclass(frozen=True)
class ReferralRate:
    rate: Decimal
    match_kind: Literal["exact", "normalized", "parent", "default", "default_fallback"]
    parent: str | None = None

    @property
    def estimated(self) -> bool:
        return self.match_kind in ("parent", "default_fallback")


def _category_key(name: str) -> str:
    return "_".join(name.lower().replace("&", " ").replace("-", " ").split())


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

    def resolve_referral_rate(
        self, category: str | None, category_nodes: Sequence[CategoryNode] = ()
    ) -> ReferralRate:
        if category is None:
            return ReferralRate(self.default_referral_rate, "default")
        name = category.strip()
        if not name:
            raise AmbiguousReferralCategoryError
        rates = dict(self.category_referral_rates)
        if name in rates:
            return ReferralRate(rates[name], "exact")
        key = _category_key(name)
        normalized = {_category_key(k): v for k, v in rates.items()}
        if len(normalized) != len(rates):
            raise AmbiguousReferralCategoryError
        if key in normalized:
            return ReferralRate(normalized[key], "normalized")

        matches: list[str | None] = []

        def visit(nodes: Sequence[CategoryNode], parent: str | None) -> None:
            for node in nodes:
                current = _category_key(node.name)
                if current == key:
                    matches.append(parent)
                visit(node.children, current if current in normalized else parent)

        visit(category_nodes, None)
        if len(matches) > 1:
            raise AmbiguousReferralCategoryError
        parent = matches[0] if matches else None
        if parent is not None:
            return ReferralRate(normalized[parent], "parent", parent)
        return ReferralRate(self.default_referral_rate, "default_fallback")

    def referral_rate_for(self, category: str | None) -> Decimal:
        return self.resolve_referral_rate(category).rate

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
    referral_rate_applied: Decimal | None = None
    referral_rate_basis: str | None = None
    referral_rate_estimated: bool = False

    def referral_estimate_note(self, en: bool = False) -> str:
        if not self.referral_rate_estimated or self.referral_rate_applied is None:
            return ""
        rate = f"{(self.referral_rate_applied * 100).normalize():f}%"
        if self.referral_rate_basis == "default_fallback":
            if en:
                return f"No category match. Estimated using the site default referral rate {rate}"
            return f"未精确命中类目，已采用站点默认佣金率 {rate} 估算"
        if en:
            return f"Estimated using parent category {self.referral_rate_basis} at {rate}"
        return f"按父类 {self.referral_rate_basis} 佣金率 {rate} 估算"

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


class PipelineStage(str, Enum):  # noqa: UP042
    MARKET_OVERVIEW = "market_overview"
    TREND = "trend"
    CATEGORY = "category"
    COMPETITOR = "competitor"
    REVIEW = "review"
    KEYWORD = "keyword"
    PROFIT = "profit"
    SUPPLIER = "supplier"
    SCORE = "score"


PIPELINE_STAGE_ORDER: tuple[PipelineStage, ...] = tuple(PipelineStage)


def validate_target(value: Decimal) -> Decimal:
    _decimal(value, 1)
    return value


@dataclass(frozen=True)
class EarlyStopDecision:
    stage: PipelineStage
    reason_code: str
    message: str
    recommendation: str
    target_profit_margin: Decimal | None = None


@dataclass(frozen=True)
class PipelineRunResult:
    keyword: str
    marketplace: Marketplace
    target_profit_margin: Decimal
    executed_stages: tuple[PipelineStage, ...]
    stage_results: Mapping[PipelineStage, ToolResult[object]]
    early_stop: EarlyStopDecision | None = None
    report_markdown: str = ""
    report_fallback_used: bool = False
    report_language: str = "zh"
    report_source: Literal["llm", "rules", "fallback"] = "rules"
    report_reason: str = "未启用报告模型，使用规则生成。"
    narrative_summary: str = ""
    narrative_action: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "executed_stages", tuple(self.executed_stages))
        validate_target(self.target_profit_margin)
        object.__setattr__(self, "stage_results", _Snapshot(tuple(self.stage_results.items())))


@dataclass(frozen=True)
class ResearchResponse:
    parsed_intent: ParsedIntent
    route: str
    pipeline_result: PipelineRunResult | None = None
    tool_result: ToolResult[object] | None = None
    answer: str = ""
    fallback_from: ResearchIntent | None = None
    fallback_reason: str | None = None


def _required(*values: str) -> None:
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("nonempty text required")


def _price(value: Money, currency: str | None = None) -> None:
    check_money(value, currency)
    check_count(value.cents)


def _items_of(values: tuple[T, ...], kind: type[T]) -> None:
    if not isinstance(values, tuple) or any(not isinstance(v, kind) for v in values):
        raise TypeError("typed tuple required")
    if kind is str:
        for value in values:
            if isinstance(value, str):
                _required(value)


@dataclass(frozen=True)
class CategoryNode:
    node_id: str
    name: str
    level: int
    bsr_baseline: int
    estimated_size: int
    children: tuple[CategoryNode, ...] = ()

    def __post_init__(self) -> None:
        _required(self.node_id, self.name)
        for n in (self.level, self.bsr_baseline, self.estimated_size):
            check_count(n)
        _items_of(self.children, CategoryNode)
        if any(c.level != self.level + 1 for c in self.children):
            raise ValueError("invalid category level")


@dataclass(frozen=True)
class CategoryTreeAnalysis:
    root_query: str | None
    max_depth: int
    nodes: tuple[CategoryNode, ...]
    is_estimated: bool = True

    def __post_init__(self) -> None:
        if self.root_query is not None:
            _required(self.root_query)
        check_count(self.max_depth, 1)
        _items_of(self.nodes, CategoryNode)
        if self.is_estimated is not True:
            raise ValueError("estimated category data required")


@dataclass(frozen=True)
class ReviewSample:
    asin: str
    rating: Decimal | None
    text: str
    marketplace: Marketplace
    sentiment: str | None = None
    aspect: str | None = None

    def __post_init__(self) -> None:
        _required(self.asin, self.text)
        if self.rating is not None:
            _decimal(self.rating, 5)
            if self.rating < 1 or self.rating != int(self.rating):
                raise ValueError("whole stars from 1 to 5 required")
        elif self.sentiment is None:
            raise ValueError("unrated reviews require sentiment")
        if self.sentiment is not None and self.sentiment not in ("positive", "negative", "mixed"):
            raise ValueError("invalid review sentiment")
        if self.aspect is not None:
            _required(self.aspect)
        if not isinstance(self.marketplace, Marketplace):
            raise TypeError("marketplace required")


@dataclass(frozen=True)
class ReviewAnalysis:
    asins: tuple[str, ...]
    total_reviews: int
    average_rating: Decimal | None
    rating_distribution: Mapping[int, int]
    positive_ratio: Decimal | None
    neutral_ratio: Decimal | None
    negative_ratio: Decimal | None
    praise_points: tuple[str, ...]
    pain_points: tuple[str, ...]
    improvement_suggestions: tuple[str, ...]
    insight_source: Literal["rules", "llm_assisted"] = "rules"

    def __post_init__(self) -> None:
        for values in (
            self.asins,
            self.praise_points,
            self.pain_points,
            self.improvement_suggestions,
        ):
            _items_of(values, str)
        check_count(self.total_reviews)
        counts = self.rating_distribution
        for star, count in counts.items():
            check_count(star, 1)
            check_count(count)
        rated_count = sum(counts.values())
        if set(counts) != set(range(1, 6)) or rated_count > self.total_reviews:
            raise ValueError("invalid rating distribution")
        object.__setattr__(self, "rating_distribution", _Snapshot(tuple(counts.items())))
        for value in (
            self.positive_ratio,
            self.neutral_ratio,
            self.negative_ratio,
            self.average_rating,
        ):
            if (value is None) != (rated_count == 0):
                raise ValueError("missing or unexpected review statistic")
        if self.average_rating is not None:
            _decimal(self.average_rating, 5)
            if self.average_rating < 1:
                raise ValueError("invalid average")
        for ratio in (self.positive_ratio, self.neutral_ratio, self.negative_ratio):
            if ratio is not None:
                _decimal(ratio, 1)


class KeywordCompetition(str, Enum):  # noqa: UP042
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class KeywordTemplate:
    text: str
    search_volume: int
    suggested_cpc: Money
    is_estimated: bool = False

    def __post_init__(self) -> None:
        _required(self.text)
        check_count(self.search_volume)
        _price(self.suggested_cpc)


@dataclass(frozen=True)
class KeywordMetric:
    keyword: str
    word_count: int
    search_volume: int
    competition: KeywordCompetition
    suggested_cpc: Money
    is_long_tail: bool
    metrics_estimated: bool = False

    def __post_init__(self) -> None:
        _required(self.keyword)
        check_count(self.word_count, 1)
        check_count(self.search_volume)
        _price(self.suggested_cpc)
        if (
            self.word_count != len(self.keyword.split())
            or not isinstance(self.competition, KeywordCompetition)
            or type(self.is_long_tail) is not bool
        ):
            raise ValueError("invalid keyword metric")


@dataclass(frozen=True)
class KeywordResearchAnalysis:
    seed_keyword: str
    marketplace: Marketplace
    keywords: tuple[KeywordMetric, ...]
    core_keywords: tuple[str, ...]
    long_tail_keywords: tuple[str, ...]
    low_competition_keywords: tuple[str, ...]
    used_fallback: bool = False
    metrics_estimated: bool = False
    estimation_note: str = ""

    def __post_init__(self) -> None:
        _required(self.seed_keyword)
        _items_of(self.keywords, KeywordMetric)
        for group in (self.core_keywords, self.long_tail_keywords, self.low_competition_keywords):
            _items_of(group, str)
        if not isinstance(self.marketplace, Marketplace) or type(self.used_fallback) is not bool:
            raise ValueError("invalid keyword analysis")


@dataclass(frozen=True)
class SupplierOffer:
    supplier_name: str
    platform: str
    unit_price: Money
    moq: int
    store_rating: Decimal
    revenue_estimate: Money
    contact_info: str
    url: str
    converted_unit_price: Money | None = None
    fx_rate: Decimal | None = None
    fx_source: str | None = None
    fx_date: str | None = None

    def __post_init__(self) -> None:
        _required(self.supplier_name, self.platform, self.contact_info, self.url)
        _price(self.unit_price)
        _price(self.revenue_estimate)
        check_count(self.moq, 1)
        _decimal(self.store_rating, 5)


@dataclass(frozen=True)
class SupplierSourcingAnalysis:
    product_name: str
    platforms: tuple[str, ...]
    offers: tuple[SupplierOffer, ...]
    min_price: Money | None
    max_price: Money | None
    target_currency: str | None = None
    fx_rate: Decimal | None = None
    fx_source: str | None = None
    fx_date: str | None = None
    fx_note: str | None = None
    unconverted_offers: tuple[SupplierOffer, ...] = ()

    def __post_init__(self) -> None:
        _required(self.product_name)
        _items_of(self.platforms, str)
        _items_of(self.offers, SupplierOffer)
        _items_of(self.unconverted_offers, SupplierOffer)
        currency = self.target_currency
        for offer in self.offers:
            price = offer.converted_unit_price or offer.unit_price
            _price(price, currency)
            currency = price.currency
        for bound in (self.min_price, self.max_price):
            if (bound is None) != (not self.offers):
                raise ValueError("inconsistent price bounds")
            if bound is not None:
                _price(bound, currency)
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.max_price < self.min_price
        ):
            raise ValueError("invalid price range")


class ScoreGrade(str, Enum):  # noqa: UP042
    A = "A"
    B = "B"
    C = "C"
    D = "D"


class RecommendationAction(str, Enum):  # noqa: UP042
    GO = "go"
    CAUTION = "caution"
    ABANDON = "abandon"


@dataclass(frozen=True)
class CompositeScoreInput:
    keyword: str
    demand_score: Decimal
    trend_score: Decimal
    competition_score: Decimal
    profit_score: Decimal
    supply_chain_score: Decimal

    @property
    def dimensions(self) -> dict[str, Decimal]:
        return {
            "demand": self.demand_score,
            "trend": self.trend_score,
            "competition": self.competition_score,
            "profit": self.profit_score,
            "supply_chain": self.supply_chain_score,
        }

    def __post_init__(self) -> None:
        _required(self.keyword)
        for value in self.dimensions.values():
            _decimal(value, 100)


@dataclass(frozen=True)
class CompositeScoreAnalysis:
    keyword: str
    total_score: Decimal
    dimension_scores: Mapping[str, Decimal]
    weights: Mapping[str, Decimal]
    grade: ScoreGrade
    recommended_action: RecommendationAction
    advice: str

    def __post_init__(self) -> None:
        _required(self.keyword, self.advice)
        _decimal(self.total_score, 100)
        if not isinstance(self.grade, ScoreGrade) or not isinstance(
            self.recommended_action, RecommendationAction
        ):
            raise ValueError("invalid recommendation")
        for name, values, limit in (
            ("dimension_scores", self.dimension_scores, 100),
            ("weights", self.weights, 1),
        ):
            if set(values) != {"demand", "trend", "competition", "profit", "supply_chain"}:
                raise ValueError("five dimensions required")
            for value in values.values():
                _decimal(value, limit)
            object.__setattr__(self, name, _Snapshot(tuple(values.items())))
        if sum(self.weights.values()) != 1:
            raise ValueError("invalid weights")
