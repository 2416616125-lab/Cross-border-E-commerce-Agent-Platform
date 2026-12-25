from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from ..shared.control_plane import ActionIntent, ActionType, Role
from ..shared.evidence import StopReason
from ..shared.money import Money
from .funnel_and_grouping import group_and_aggregate_funnel
from .models import (
    AdAdjustmentType,
    AdGroupKey,
    AdTrafficFact,
    FunnelAggregationResult,
    FunnelMetrics,
    _amount,
    _count,
    _date,
    _require_proposer,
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


class BusinessModel(str, Enum):  # noqa: UP042
    DROPSHIPPING = "dropshipping"
    BOUTIQUE = "boutique"
    BRAND = "brand"


@dataclass(frozen=True)
class BusinessModelConstraints:
    pre_ad_contribution_margin: Decimal | None = None
    inventory_cover_days: int | None = None
    restock_eta_days: int | None = None
    brand_search_share: Decimal | None = None

    def __post_init__(self) -> None:
        for rate in (self.pre_ad_contribution_margin, self.brand_search_share):
            if rate is not None:
                if not isinstance(rate, Decimal):
                    raise TypeError("expected Decimal")
                if not rate.is_finite() or rate < 0:
                    raise ValueError("invalid rate")
        for days in (self.inventory_cover_days, self.restock_eta_days):
            if days is not None:
                _count(days)


@dataclass(frozen=True)
class BusinessModelDecision:
    business_model: BusinessModel
    group_key: AdGroupKey
    objective_summary: str
    goal_difference_explanation: str
    decision_framework: tuple[str, ...]
    recommended_actions: tuple[str, ...]
    cautions: tuple[str, ...]
    uses_uniform_acos_threshold: bool = False

    def __post_init__(self) -> None:
        if self.uses_uniform_acos_threshold is not False:
            raise ValueError("禁止统一 ACOS 阈值")


def recommend_by_business_model(
    business_model: BusinessModel,
    metrics: FunnelMetrics,
    *,
    constraints: BusinessModelConstraints | None = None,
) -> BusinessModelDecision:
    model = BusinessModel(business_model)
    limits = constraints or BusinessModelConstraints()
    cautions = []
    if model is BusinessModel.DROPSHIPPING:
        objective = "小额试投、快速测款，未达样本不急删品"
        difference = "优先提高测款效率，单品长期品牌溢价不是首要目标"
        framework = ("分批试投", "检查样本量与归因成熟度", "按测款成本复盘")
        actions = ["为每款设定试投预算上限，按相同归因窗口比较转化"]
        if (
            metrics.low_sample_warning
            or metrics.clicks < metrics.min_clicks_threshold
            or not metrics.attribution_mature
            or not metrics.attributed_orders
        ):
            cautions.append("样本不足、零订单或归因未成熟时按预算上限控险，不急删品")
    elif model is BusinessModel.BOUTIQUE:
        objective = "贡献利润、库存覆盖与词效率协同优化"
        difference = "平衡单品盈利与库存周转，避免放量侵蚀利润或造成缺货"
        framework = ("核算贡献利润", "比较库存覆盖与补货周期", "按词复核转化成本")
        actions = ["优先复核高花费低转化词，结合可售库存评估放量空间"]
        cover, eta = limits.inventory_cover_days, limits.restock_eta_days
        window = metrics.group_key.attribution_window_days
        if (cover is not None and cover <= max(window, eta or 0)) or (
            eta is not None and eta > window
        ):
            cautions.append("库存覆盖偏短或补货周期较长，放量前核实断货风险")
            actions.append("备选方案为控制流量，待补货到仓后复核")
        margin = limits.pre_ad_contribution_margin
        if margin is not None:
            cautions.append(f"广告前贡献率为 {margin}，不脱离贡献利润看 ACOS")
    else:
        objective = "品牌词、非品牌词与用户体验目标协同"
        difference = "兼顾拉新获客、品牌复购与用户体验"
        framework = ("品牌词看复购", "非品牌词看获客成本", "跟踪体验反馈")
        actions = ["分开复盘品牌词与非品牌词，结合退货与评价检查体验"]
        if limits.brand_search_share is not None:
            actions.append(f"结合品牌搜索占比 {limits.brand_search_share} 复核拉新来源")
        cautions.append("不能用同一 ACOS 目标衡量品牌词与非品牌词")
    return BusinessModelDecision(
        model, metrics.group_key, objective, difference, framework, tuple(actions), tuple(cautions)
    )


@dataclass(frozen=True)
class ExperimentDesignInput:
    experiment_id: str
    store_id: str
    campaign_id: str
    target_object: str
    start_date: date
    end_date: date
    traffic_or_audience_condition: str
    current_baseline: str
    primary_variables: tuple[str, ...]
    change_description: str
    primary_metric: str
    guardrail_metrics: tuple[str, ...]
    budget_cap: Money
    currency: str | None
    attribution_window_days: int | None
    stop_line: str
    owner: str
    rollback_action: str
    requested_by_role: Role
    adjustment_type: AdAdjustmentType = AdAdjustmentType.BID_CHANGE
    interference_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SingleVariableExperiment:
    experiment_id: str
    store_id: str
    campaign_id: str
    target_object: str
    start_date: date
    end_date: date
    traffic_or_audience_condition: str
    current_baseline: str
    primary_variable: str
    change_description: str
    primary_metric: str
    guardrail_metrics: tuple[str, ...]
    budget_cap: Money
    currency: str
    attribution_window_days: int
    stop_line: str
    owner: str
    rollback_action: str
    requested_by_role: Role
    adjustment_type: AdAdjustmentType
    observation_window_days: int
    interference_notes: tuple[str, ...]
    approval_required: bool = True
    execution_mode: str = "external_manual_after_approval"

    def __post_init__(self) -> None:
        _require_proposer(self.requested_by_role)
        if (
            self.approval_required is not True
            or self.execution_mode != "external_manual_after_approval"
        ):
            raise ValueError("审批后仅可在外部手动执行")
        if not isinstance(self.adjustment_type, AdAdjustmentType):
            raise TypeError("expected AdAdjustmentType")
        _required(
            experiment_id=self.experiment_id,
            store_id=self.store_id,
            campaign_id=self.campaign_id,
            target_object=self.target_object,
            traffic_or_audience_condition=self.traffic_or_audience_condition,
            current_baseline=self.current_baseline,
            primary_variable=self.primary_variable,
            change_description=self.change_description,
            primary_metric=self.primary_metric,
            stop_line=self.stop_line,
            owner=self.owner,
            rollback_action=self.rollback_action,
        )
        for items in (self.guardrail_metrics, self.interference_notes):
            if not isinstance(items, tuple) or not items:
                raise ValueError("nonempty metrics and observation notes required")
            for item in items:
                _required(item=item)
        _date(self.start_date)
        _date(self.end_date)
        _count(self.observation_window_days, positive=True)
        if self.observation_window_days != (self.end_date - self.start_date).days + 1:
            raise ValueError("invalid observation window")
        AdGroupKey(self.store_id, self.currency, self.attribution_window_days)
        if not isinstance(self.budget_cap, Money):
            raise ValueError("budget_cap required")
        _amount(self.budget_cap, self.currency)
        _count(self.budget_cap.cents, positive=True)


def validate_and_build_experiment(design: ExperimentDesignInput) -> SingleVariableExperiment:
    _require_proposer(design.requested_by_role)
    if (
        not isinstance(design.currency, str)
        or not design.currency.strip()
        or type(design.attribution_window_days) is not int
        or design.attribution_window_days <= 0
    ):
        raise ValueError(StopReason.MISSING_ATTRIBUTION_OR_CURRENCY.value)
    if not isinstance(design.primary_variables, tuple) or not all(
        isinstance(item, str) for item in design.primary_variables
    ):
        raise ValueError("single primary variable required")
    variables = [item.strip() for item in design.primary_variables if item.strip()]
    if len(variables) != 1:
        raise ValueError("single primary variable required")
    _date(design.start_date)
    _date(design.end_date)
    if not isinstance(design.interference_notes, tuple):
        raise ValueError("invalid interference notes")
    return SingleVariableExperiment(
        experiment_id=design.experiment_id,
        store_id=design.store_id,
        campaign_id=design.campaign_id,
        target_object=design.target_object,
        start_date=design.start_date,
        end_date=design.end_date,
        traffic_or_audience_condition=design.traffic_or_audience_condition,
        current_baseline=design.current_baseline,
        primary_variable=variables[0],
        change_description=design.change_description,
        primary_metric=design.primary_metric,
        guardrail_metrics=design.guardrail_metrics,
        budget_cap=design.budget_cap,
        currency=design.currency,
        attribution_window_days=design.attribution_window_days,
        stop_line=design.stop_line,
        owner=design.owner,
        rollback_action=design.rollback_action,
        requested_by_role=design.requested_by_role,
        adjustment_type=design.adjustment_type,
        observation_window_days=(design.end_date - design.start_date).days + 1,
        interference_notes=design.interference_notes
        + ("须关注大促、断货及竞品同步变动对实验的干扰，不伪造短期统计显著性",),
    )


def build_experiment_control_plane_intent(
    experiment: SingleVariableExperiment, *, idempotency_key: str
) -> ActionIntent:
    if not isinstance(experiment, SingleVariableExperiment):
        raise TypeError("expected SingleVariableExperiment")
    _required(idempotency_key=idempotency_key)
    return ActionIntent(
        intent_id=experiment.experiment_id,
        action_type=ActionType.AD_ADJUSTMENT,
        object_ref=f"{experiment.store_id}:{experiment.campaign_id}:{experiment.target_object}",
        amount=experiment.budget_cap,
        reversibility=True,
        idempotency_key=idempotency_key,
        actor_role=experiment.requested_by_role,
    )
