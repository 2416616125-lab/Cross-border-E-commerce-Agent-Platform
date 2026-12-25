from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

from ..shared.money import Money, format_percentage
from .models import FunnelMetrics, _amount, _count, _required

_SCOPE_WARNING = "口径尚未完整覆盖，真实决策需同口径补齐成本、费用、退款与增量评估"
_ACOS_WARNING = "非平台通用目标 ACOS，退款、归因与非广告销售差异会改变判断"


@dataclass(frozen=True)
class ProfitScopeNote:
    cogs_included: bool
    platform_fee_included: bool
    refund_included: bool
    attribution_note: str
    organic_overlap_note: str

    def __post_init__(self) -> None:
        _required(
            attribution_note=self.attribution_note, organic_overlap_note=self.organic_overlap_note
        )
        if any(type(flag) is not bool for flag in self.coverage):
            raise TypeError("expected boolean scope flags")

    @property
    def coverage(self) -> tuple[bool, bool, bool]:
        return self.cogs_included, self.platform_fee_included, self.refund_included


def _nonnegative(value: Decimal) -> None:
    if not isinstance(value, Decimal):
        raise TypeError("expected Decimal")
    if not value.is_finite() or value < 0:
        raise ValueError("expected finite nonnegative Decimal")


def _validate_budget(margin: Decimal, sales: Money, scope: ProfitScopeNote) -> None:
    _nonnegative(margin)
    if margin > 1:
        raise ValueError("contribution margin exceeds 1")
    if not isinstance(sales, Money) or not isinstance(scope, ProfitScopeNote):
        raise TypeError("expected Money and ProfitScopeNote")
    _count(sales.cents)


@dataclass(frozen=True)
class BreakevenBudgetEstimate:
    pre_ad_contribution_margin: Decimal
    attributed_sales: Money
    estimated_budget_cap: Money
    breakeven_acos: Decimal
    breakeven_acos_display: str
    profit_scope: ProfitScopeNote
    is_universal_target_acos: bool = False
    caveats: tuple[str, ...] = (_ACOS_WARNING,)

    def __post_init__(self) -> None:
        _validate_budget(self.pre_ad_contribution_margin, self.attributed_sales, self.profit_scope)
        _amount(self.estimated_budget_cap, self.attributed_sales.currency)
        if self.is_universal_target_acos is not False:
            raise ValueError("盈亏线不可作为通用目标 ACOS")
        if (
            not isinstance(self.breakeven_acos, Decimal)
            or self.breakeven_acos != self.pre_ad_contribution_margin
        ):
            raise ValueError("盈亏线须与广告前贡献率一致")


def estimate_ad_breakeven_budget(
    *, pre_ad_contribution_margin: Decimal, attributed_sales: Money, profit_scope: ProfitScopeNote
) -> BreakevenBudgetEstimate:
    margin = pre_ad_contribution_margin
    _validate_budget(margin, attributed_sales, profit_scope)
    display = format_percentage(margin)
    assert display is not None
    caveats = (_ACOS_WARNING,) if all(profit_scope.coverage) else (_ACOS_WARNING, _SCOPE_WARNING)
    return BreakevenBudgetEstimate(
        pre_ad_contribution_margin=margin,
        attributed_sales=attributed_sales,
        estimated_budget_cap=attributed_sales.multiply(margin),
        breakeven_acos=margin,
        breakeven_acos_display=display,
        profit_scope=profit_scope,
        caveats=caveats,
    )


class StockoutRiskLevel(str, Enum):  # noqa: UP042
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class DecisionCardOption:
    action_name: str
    impact_summary: str
    owner: str

    def __post_init__(self) -> None:
        _required(
            action_name=self.action_name, impact_summary=self.impact_summary, owner=self.owner
        )


@dataclass(frozen=True)
class InventoryAdsDecisionCard:
    sku: str
    store_id: str
    available_inventory: int
    cover_days: Decimal
    restock_eta_days: int
    stockout_risk: StockoutRiskLevel
    scale_up_requested: bool
    risk_warning: str
    options: tuple[DecisionCardOption, ...]
    auto_budget_reduced: bool = False

    def __post_init__(self) -> None:
        _required(sku=self.sku, store_id=self.store_id, risk_warning=self.risk_warning)
        _count(self.available_inventory)
        _count(self.restock_eta_days)
        _nonnegative(self.cover_days)
        if self.auto_budget_reduced is not False:
            raise ValueError("决策卡禁止自动调低预算")
        if not isinstance(self.options, tuple) or len(self.options) != 3:
            raise ValueError("须提供三项备选动作")
        for option in self.options:
            if not isinstance(option, DecisionCardOption):
                raise TypeError("expected DecisionCardOption")
            _required(owner=option.owner)


def build_inventory_ads_decision_card(
    *,
    sku: str,
    store_id: str,
    available_inventory: int,
    cover_days: Decimal,
    restock_eta_days: int,
    metrics: FunnelMetrics,
    scale_up_requested: bool = True,
    ads_owner: str = "广告运营",
    ops_owner: str = "商品运营",
    supply_owner: str = "供应链计划",
) -> InventoryAdsDecisionCard:
    _count(available_inventory)
    _count(restock_eta_days)
    _nonnegative(cover_days)
    if metrics.group_key.store_id != store_id:
        raise ValueError("广告指标与库存店铺不一致")
    if type(scale_up_requested) is not bool:
        raise TypeError("expected boolean scale_up_requested")

    if available_inventory == 0 or cover_days < restock_eta_days:
        risk = StockoutRiskLevel.HIGH
        warning = "断货风险高，建议暂缓盲目扩量" if scale_up_requested else "断货风险高，请核实补货"
    elif cover_days < restock_eta_days + 7:
        risk = StockoutRiskLevel.MEDIUM
        warning = "断货风险中等，预计到货时库存余量不足七天"
    else:
        risk = StockoutRiskLevel.LOW
        warning = "当前断货风险低，扩量后需重新估算可售天数"

    acos = metrics.acos_display or "未知"
    options = (
        DecisionCardOption(
            "控制流量", f"当前 ACOS 为{acos}，限制引流可减缓库存消耗，但可能减少订单", ads_owner
        ),
        DecisionCardOption("替代商品", "向有货商品分流可承接需求，但转化率可能变化", ops_owner),
        DecisionCardOption("到货核实", "确认入库日期可缩小断货窗口的估算误差", supply_owner),
    )
    return InventoryAdsDecisionCard(
        sku,
        store_id,
        available_inventory,
        cover_days,
        restock_eta_days,
        risk,
        scale_up_requested,
        warning,
        options,
    )


class InterferenceSeverity(str, Enum):  # noqa: UP042
    NONE = "none"
    CONFOUNDED_OBSERVE_WITH_CAUTION = "confounded_observe_with_caution"
    INVALIDATED_MULTI_VARIABLE = "invalidated_multi_variable"


@dataclass(frozen=True)
class ExperimentInterferenceInput:
    experiment_id: str
    primary_variable: str
    concurrent_changes: tuple[str, ...] = ()
    promotions: tuple[str, ...] = ()
    stockout_events: tuple[str, ...] = ()
    competitor_changes: tuple[str, ...] = ()
    observation_window_days: int = 7

    def __post_init__(self) -> None:
        _required(experiment_id=self.experiment_id, primary_variable=self.primary_variable)
        _count(self.observation_window_days, positive=True)
        for events in (
            self.concurrent_changes,
            self.promotions,
            self.stockout_events,
            self.competitor_changes,
        ):
            if not isinstance(events, tuple):
                raise TypeError("expected event tuple")
            for event in events:
                _required(event=event)


@dataclass(frozen=True)
class ExperimentInterferenceReport:
    experiment_id: str
    primary_variable: str
    severity: InterferenceSeverity
    interference_factors: tuple[str, ...]
    observation_limits: tuple[str, ...]
    causal_attribution_reliable: bool
    statistical_significance_claimed: bool = False
    recommendation: str = ""

    def __post_init__(self) -> None:
        if self.statistical_significance_claimed is not False:
            raise ValueError("不得声称统计显著性")


def assess_experiment_interference(
    item: ExperimentInterferenceInput,
) -> ExperimentInterferenceReport:
    factors: list[str] = []
    limits = [
        f"仅观察实验窗口内的 {item.observation_window_days} 天",
        "不要求短期证明统计显著性，交付可执行、可解释的实验设计而非伪造收益",
    ]
    for events, limitation in (
        (item.concurrent_changes, "同步改动使主变量影响无法单独识别"),
        (item.promotions, "促销可能改变购买意愿"),
        (item.stockout_events, "缺货期间订单不能反映实际需求"),
        (item.competitor_changes, "竞品变化可能影响流量与转化"),
    ):
        if events:
            factors.extend(events)
            limits.append(limitation)

    if item.concurrent_changes:
        severity = InterferenceSeverity.INVALIDATED_MULTI_VARIABLE
        recommendation = "同时改动多因素难以分清因果，建议固定单一主变量重设实验"
    elif factors:
        severity = InterferenceSeverity.CONFOUNDED_OBSERVE_WITH_CAUTION
        recommendation = "标注干扰时段，谨慎观察，待条件稳定后复测"
    else:
        severity = InterferenceSeverity.NONE
        recommendation = "保持单一主变量，按计划继续观察"
    return ExperimentInterferenceReport(
        experiment_id=item.experiment_id,
        primary_variable=item.primary_variable,
        severity=severity,
        interference_factors=tuple(factors),
        observation_limits=tuple(limits),
        causal_attribution_reliable=severity is InterferenceSeverity.NONE,
        recommendation=recommendation,
    )
