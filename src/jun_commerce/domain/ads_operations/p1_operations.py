from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from .funnel_and_grouping import group_and_aggregate_funnel
from .models import (
    AdGroupKey,
    AdTrafficFact,
    FunnelAggregationResult,
    FunnelMetrics,
    _count,
    _date,
    _required,
)


class AdDimension(str, Enum):  # noqa: UP042
    KEYWORDS = "keywords"
    SEARCH_TERMS = "search-terms"
    PLACEMENT = "placement"


@dataclass(frozen=True)
class DrilldownFilter:
    store_id: str
    dimension: AdDimension
    start_date: date | None = None
    end_date: date | None = None
    campaign_id: str | None = None
    sku: str | None = None
    attribution_window_days: int | None = None
    currency: str | None = None

    def __post_init__(self) -> None:
        _required(store_id=self.store_id)
        object.__setattr__(self, "dimension", AdDimension(self.dimension))
        if self.start_date is not None:
            _date(self.start_date)
        if self.end_date is not None:
            _date(self.end_date)
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date must not exceed end_date")
        if self.campaign_id is not None:
            _required(campaign_id=self.campaign_id)
        if self.sku is not None:
            _required(sku=self.sku)
        if self.attribution_window_days is not None:
            _count(self.attribution_window_days, positive=True)
        if self.currency is not None:
            _required(currency=self.currency)
            object.__setattr__(self, "currency", self.currency.strip().upper())

    def matches_scope(self, fact: AdTrafficFact) -> bool:
        return (
            fact.store_id == self.store_id
            and (self.start_date is None or fact.business_date >= self.start_date)
            and (self.end_date is None or fact.business_date <= self.end_date)
            and (self.campaign_id is None or fact.campaign_id == self.campaign_id)
            and (self.sku is None or fact.sku == self.sku)
            and (
                self.attribution_window_days is None
                or fact.attribution_window_days == self.attribution_window_days
            )
            and (self.currency is None or fact.currency == self.currency)
        )


def _dimension_value(fact: AdTrafficFact, dimension: AdDimension) -> str | None:
    if dimension is AdDimension.KEYWORDS:
        return fact.keyword_text
    if dimension is AdDimension.SEARCH_TERMS:
        return fact.search_term
    return fact.placement


def filter_dimension_facts(
    facts: Sequence[AdTrafficFact], drill_filter: DrilldownFilter
) -> tuple[AdTrafficFact, ...]:
    if len({fact.fact_id for fact in facts}) != len(facts):
        raise ValueError("duplicate fact_id")
    dimension = drill_filter.dimension
    return tuple(
        fact
        for fact in facts
        if drill_filter.matches_scope(fact)
        and (dimension is AdDimension.KEYWORDS or _dimension_value(fact, dimension) is not None)
    )


@dataclass(frozen=True)
class DimensionBreakdownRow:
    dimension: AdDimension
    dimension_value: str | None
    display_label: str
    match_type: str | None
    metrics: FunnelMetrics


@dataclass(frozen=True)
class DrilldownResult:
    applied_filter: DrilldownFilter
    filter_preservation_note: str
    overall: FunnelAggregationResult
    breakdown_rows: tuple[DimensionBreakdownRow, ...]
    skipped_missing_dimension_count: int


def drilldown_anomaly(
    facts: Sequence[AdTrafficFact],
    *,
    drill_filter: DrilldownFilter,
    observation_cutoff: date,
    min_clicks_for_conclusion: int = 30,
) -> DrilldownResult:
    if not drill_filter.campaign_id:
        raise ValueError("drilldown requires campaign_id")
    selected = filter_dimension_facts(facts, drill_filter)
    dimension = drill_filter.dimension
    skipped = 0
    if dimension is not AdDimension.KEYWORDS:
        skipped = sum(drill_filter.matches_scope(fact) for fact in facts) - len(selected)

    def aggregate(rows: Sequence[AdTrafficFact]) -> FunnelAggregationResult:
        return group_and_aggregate_funnel(
            rows,
            observation_cutoff=observation_cutoff,
            min_clicks_for_conclusion=min_clicks_for_conclusion,
        )

    overall = aggregate(selected)
    blocked = {record.fact_id for record in overall.blocked_records}
    buckets: dict[tuple[str | None, str | None], list[AdTrafficFact]] = defaultdict(list)
    for fact in selected:
        if fact.fact_id not in blocked:
            match_type = fact.match_type if dimension is AdDimension.KEYWORDS else None
            buckets[_dimension_value(fact, dimension), match_type].append(fact)

    # 每个维度桶内继续按币种和归因窗口分组。
    breakdown = tuple(
        DimensionBreakdownRow(dimension, value, value or "自动投放（无关键词）", match, metrics)
        for value, match in sorted(buckets, key=lambda pair: (pair[0] or "", pair[1] or ""))
        for metrics in aggregate(buckets[value, match]).groups
    )
    note = (
        f"保持原筛选：店铺 store_id={drill_filter.store_id}，"
        f"活动 campaign_id={drill_filter.campaign_id}，"
        f"日期 {drill_filter.start_date or '不限'} 至 {drill_filter.end_date or '不限'}，"
        f"SKU={drill_filter.sku or '不限'}，"
        f"归因窗口（天）={drill_filter.attribution_window_days or '不限'}，"
        f"币种={drill_filter.currency or '不限'}"
    )
    return DrilldownResult(drill_filter, note, overall, breakdown, skipped)


class FunnelDiagnosticStage(str, Enum):  # noqa: UP042
    IMPRESSION_LOW = "impression_low"
    CLICK_LOW = "click_low"
    CONVERSION_LOW = "conversion_low"
    SAMPLE_OR_ATTRIBUTION_LIMITED = "sample_or_attribution_limited"
    HEALTHY_MONITOR = "healthy_monitor"


@dataclass(frozen=True)
class DiagnosticDirection:
    stage: FunnelDiagnosticStage
    summary: str
    investigation_directions: tuple[str, ...]
    next_data_checklist: tuple[str, ...]
    is_causal_conclusion: bool = False

    def __post_init__(self) -> None:
        if self.is_causal_conclusion is not False:
            raise ValueError("diagnosis cannot assert causality")


@dataclass(frozen=True)
class FunnelDiagnosis:
    group_key: AdGroupKey
    observation_cutoff: date
    directions: tuple[DiagnosticDirection, ...]
    caution_note: str
    low_sample_or_immature: bool


def diagnose_funnel(
    metrics: FunnelMetrics,
    *,
    min_impressions: int = 1000,
    min_ctr: Decimal = Decimal("0.005"),
    min_cvr: Decimal = Decimal("0.05"),
) -> FunnelDiagnosis:
    _count(min_impressions)
    for threshold in (min_ctr, min_cvr):
        if not isinstance(threshold, Decimal):
            raise TypeError("expected Decimal rate")
        if not threshold.is_finite() or threshold < 0:
            raise ValueError("invalid rate")
    directions = []
    if metrics.impressions < min_impressions:
        directions.append(
            DiagnosticDirection(
                FunnelDiagnosticStage.IMPRESSION_LOW,
                "曝光少",
                ("资格", "出价", "预算", "需求"),
                ("投放资格状态", "竞价记录", "分时预算消耗", "搜索量趋势"),
            )
        )
    if metrics.impressions > 0 and (
        metrics.clicks == 0 or (metrics.ctr is not None and metrics.ctr < min_ctr)
    ):
        directions.append(
            DiagnosticDirection(
                FunnelDiagnosticStage.CLICK_LOW,
                "有曝光无点击" if metrics.clicks == 0 else "点击率偏低",
                ("相关性", "创意", "广告位"),
                ("搜索词与投放目标", "素材版本", "各广告位曝光和点击量"),
            )
        )
    if metrics.clicks > 0 and (
        metrics.attributed_orders == 0 or (metrics.cvr is not None and metrics.cvr < min_cvr)
    ):
        directions.append(
            DiagnosticDirection(
                FunnelDiagnosticStage.CONVERSION_LOW,
                "有点击无转化" if metrics.attributed_orders == 0 else "转化率偏低",
                ("页面", "价格", "库存", "适配"),
                ("详情页版本", "同期到手价", "可售库存", "搜索词与商品规格"),
            )
        )
    limited = metrics.low_sample_warning is not None or not metrics.attribution_mature
    caution = "仅作调查方向，非因果结论"
    if limited:
        caution += "，当前样本或归因不足以武断定因"
        directions.append(
            DiagnosticDirection(
                FunnelDiagnosticStage.SAMPLE_OR_ATTRIBUTION_LIMITED,
                caution,
                ("核对样本量", "确认归因窗口是否成熟"),
                ("累计点击和订单量", "观察截点", "归因窗口结束后的订单回补"),
            )
        )
    if not directions:
        directions.append(
            DiagnosticDirection(
                FunnelDiagnosticStage.HEALTHY_MONITOR,
                "当前指标未触发预警，持续监控",
                ("跟踪同口径漏斗趋势",),
                ("下一观察期的曝光、点击与归因订单量",),
            )
        )
    return FunnelDiagnosis(
        metrics.group_key, metrics.observation_cutoff, tuple(directions), caution, limited
    )
