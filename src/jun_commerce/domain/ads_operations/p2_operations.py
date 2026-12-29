import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from ..shared.evidence import StopReason
from ..shared.money import Money, format_percentage
from ..shared.text import normalize_width
from .funnel_and_grouping import group_and_aggregate_funnel
from .models import (
    AdTrafficFact,
    BlockedAdRecord,
    FunnelAggregationResult,
    FunnelMetrics,
    _amount,
    _count,
    _date,
    _required,
)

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
    if metrics.attributed_sales.cents > 0 and metrics.spend.cents == 0:
        raise ValueError(
            "sales_without_spend_sync: 归因销售已更新但花费未同步，先核数据完整性再生成联合决策卡"
        )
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


def _check_fact_ids(facts: Sequence[AdTrafficFact]) -> None:
    if len({fact.fact_id for fact in facts}) != len(facts):
        raise ValueError("duplicate fact_id")


def _terms(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value.strip().lower() for value in values if value.strip()))


@dataclass(frozen=True)
class BrandSplitReport:
    brand_terms: tuple[str, ...]
    brand_funnel: FunnelAggregationResult
    non_brand_funnel: FunnelAggregationResult
    unclassified_fact_count: int
    brand_interpretation: str
    non_brand_interpretation: str
    incremental_evidence_needed: tuple[str, ...]
    same_acos_target_valid: bool = False
    incremental_lift_claimed: bool = False
    blocked_records: tuple[BlockedAdRecord, ...] = ()
    data_quality_alerts: tuple["DataQualityAlert", ...] = ()

    def __post_init__(self) -> None:
        if self.same_acos_target_valid is not False or self.incremental_lift_claimed is not False:
            raise ValueError("不得仅按词名统一 ACOS 目标或认定广告增量")


def separate_brand_and_non_brand(
    facts: Sequence[AdTrafficFact],
    *,
    brand_terms: Sequence[str],
    observation_cutoff: date,
    min_clicks_for_conclusion: int = 30,
) -> BrandSplitReport:
    terms = _terms(brand_terms)
    if not terms:
        raise ValueError("brand_terms required")
    quality = detect_ad_data_quality_issues(facts)
    _date(observation_cutoff)
    affected = {alert.issue_type: set(alert.affected_ids) for alert in quality.alerts}
    unsynced = affected.get(DataQualityIssueType.SALES_WITHOUT_SPEND_SYNC, set())
    invalid = affected.get(DataQualityIssueType.MISSING_ATTRIBUTION_OR_CURRENCY, set())
    blocked: dict[str, BlockedAdRecord] = {}
    unclassified_invalid: list[AdTrafficFact] = []
    brand: list[AdTrafficFact] = []
    non_brand: list[AdTrafficFact] = []
    unclassified = 0
    for fact in facts:
        missing = fact.fact_id in invalid
        late = fact.business_date > observation_cutoff
        if fact.fact_id in unsynced:
            reasons = ["归因销售已更新但花费未同步，先核完整性再谈效果"]
            if missing:
                reasons.append("币种缺失或归因窗口缺失、无效")
            if late:
                reasons.append("业务日期晚于观察截点")
            blocked[fact.fact_id] = BlockedAdRecord(
                fact.fact_id,
                fact.campaign_id,
                StopReason.SALES_WITHOUT_SPEND_SYNC,
                "；".join(reasons),
                observation_cutoff,
                "核对花费与归因销售同步时间，补齐数据后重新聚合",
            )
            continue
        text = fact.search_term or fact.keyword_text
        if not text:
            if missing or late:
                unclassified_invalid.append(fact)
            else:
                unclassified += 1
            continue
        normalized = text.lower()
        if any(term in normalized for term in terms):
            brand.append(fact)
        else:
            non_brand.append(fact)

    def aggregate(rows: Sequence[AdTrafficFact]) -> FunnelAggregationResult:
        return group_and_aggregate_funnel(
            rows,
            observation_cutoff=observation_cutoff,
            min_clicks_for_conclusion=min_clicks_for_conclusion,
        )

    brand_funnel = aggregate(brand)
    non_brand_funnel = aggregate(non_brand)
    for result in (brand_funnel, non_brand_funnel, aggregate(unclassified_invalid)):
        blocked.update((record.fact_id, record) for record in result.blocked_records)

    return BrandSplitReport(
        terms,
        brand_funnel,
        non_brand_funnel,
        unclassified,
        "品牌词可能承接已有需求，低 ACOS 不能证明增量。",
        "非品牌词承担获客探索，应单独评估获客成本。",
        ("自然流量", "复购", "搜索结构"),
        blocked_records=tuple(blocked[f.fact_id] for f in facts if f.fact_id in blocked),
        data_quality_alerts=quality.alerts,
    )


class SearchTermReviewStatus(str, Enum):  # noqa: UP042
    ALLOW_WITH_MONITOR = "allow_with_monitor"
    FLAG_TRADEMARK_OR_POLICY = "flag_trademark_or_policy"
    FIT_MISMATCH_REVIEW = "fit_mismatch_review"
    HANDOFF_NO_APPLICABLE_RULE = "handoff_no_applicable_rule"


@dataclass(frozen=True)
class SearchTermReviewPolicy:
    competitor_trademarks: tuple[str, ...] = ()
    prohibited_phrases: tuple[str, ...] = ()
    incompatible_attributes: tuple[str, ...] = ()
    policy_version: str = ""
    source: str = ""


@dataclass(frozen=True)
class SearchTermReviewItem:
    search_term: str
    status: SearchTermReviewStatus
    matched_signals: tuple[str, ...]
    reason: str
    handoff_required: bool
    legal_verdict_declared: bool = False
    auto_batch_negated: bool = False
    policy_version: str = ""
    source: str = ""
    matched_trademarks: tuple[str, ...] = ()
    matched_prohibited_phrases: tuple[str, ...] = ()
    matched_incompatible_attributes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.legal_verdict_declared is not False or self.auto_batch_negated is not False:
            raise ValueError("禁止自动下法律结论或批量否定搜索词")


def _review_text(value: str) -> str:
    return " ".join(normalize_width(value).casefold().split())


def _review_rules(values: Sequence[str]) -> dict[str, re.Pattern[str]]:
    # Match literal terms, including punctuation. Keep Chinese substring matching
    # while avoiding English false positives such as "rival" inside "arrival".
    rules = {}
    for value in values:
        term = _review_text(value)
        if not term or term in rules:
            continue
        left = r"(?<![a-z0-9])" if term[0].isascii() and term[0].isalnum() else ""
        right = r"(?![a-z0-9])" if term[-1].isascii() and term[-1].isalnum() else ""
        rules[term] = re.compile(left + re.escape(term) + right)
    return rules


def review_search_terms(
    search_terms: Sequence[str], *, policy: SearchTermReviewPolicy | None
) -> tuple[SearchTermReviewItem, ...]:
    version = policy.policy_version.strip() if policy else ""
    active = policy if version else None
    trademarks = _review_rules(active.competitor_trademarks if active else ())
    prohibited = _review_rules(active.prohibited_phrases if active else ())
    attributes = _review_rules(active.incompatible_attributes if active else ())
    items = []
    for term in search_terms:
        _required(search_term=term)
        text = _review_text(term)
        brands = tuple(rule for rule, pattern in trademarks.items() if pattern.search(text))
        phrases = tuple(rule for rule, pattern in prohibited.items() if pattern.search(text))
        mismatch = tuple(rule for rule, pattern in attributes.items() if pattern.search(text))
        if not (trademarks or prohibited or attributes):
            status = SearchTermReviewStatus.HANDOFF_NO_APPLICABLE_RULE
            reason = (
                "缺少规则版本，转人工审核。"
                if policy and not version
                else "无适用规则，转人工审核。"
            )
        elif brands or phrases:
            status = SearchTermReviewStatus.FLAG_TRADEMARK_OR_POLICY
            issues = [
                label for label, hits in (("竞品商标", brands), ("禁限用表述", phrases)) if hits
            ]
            reason = "请人工复核" + "、".join(issues) + ("，并核对商品适配。" if mismatch else "。")
        elif mismatch:
            status = SearchTermReviewStatus.FIT_MISMATCH_REVIEW
            reason = "语言相似不代表业务合适，请运营核对商品适配。"
        else:
            status = SearchTermReviewStatus.ALLOW_WITH_MONITOR
            reason = "未命中当前规则，继续监测。"
        items.append(
            SearchTermReviewItem(
                term,
                status,
                tuple(dict.fromkeys(brands + phrases + mismatch)),
                reason,
                handoff_required=status != SearchTermReviewStatus.ALLOW_WITH_MONITOR,
                policy_version=version,
                source=policy.source.strip() if policy else "",
                matched_trademarks=brands,
                matched_prohibited_phrases=phrases,
                matched_incompatible_attributes=mismatch,
            )
        )
    return tuple(items)


class DataQualityIssueType(str, Enum):  # noqa: UP042
    MISSING_HIGH_SPEND_CAMPAIGN = "missing_high_spend_campaign"
    SALES_WITHOUT_SPEND_SYNC = "sales_without_spend_sync"
    MISSING_ATTRIBUTION_OR_CURRENCY = "missing_attribution_or_currency"
    UNEXPECTED_FILTER_DROP = "unexpected_filter_drop"


@dataclass(frozen=True)
class DataQualityAlert:
    issue_type: DataQualityIssueType
    affected_ids: tuple[str, ...]
    detail: str
    verification_step: str


@dataclass(frozen=True)
class DataQualityAuditReport:
    ready_for_analysis: bool
    alerts: tuple[DataQualityAlert, ...]
    completeness_checklist: tuple[str, ...]
    summary: str


def detect_ad_data_quality_issues(
    facts: Sequence[AdTrafficFact],
    *,
    expected_campaign_ids: Sequence[str] = (),
    expected_currencies: Sequence[str] = (),
    expected_attribution_windows: Sequence[int] = (),
) -> DataQualityAuditReport:
    _check_fact_ids(facts)
    missing_campaigns = set(expected_campaign_ids).difference(f.campaign_id for f in facts)
    missing_currencies = {c.strip().upper() for c in expected_currencies}
    missing_windows = set(expected_attribution_windows)
    unsynced = []
    invalid = []
    for fact in facts:
        if fact.attributed_sales_cents > 0 and fact.spend_cents == 0:
            unsynced.append(fact.fact_id)
        if (
            fact.currency is None
            or not fact.attribution_window_days
            or fact.attribution_window_days < 0
        ):
            invalid.append(fact.fact_id)
        if fact.currency is not None:
            missing_currencies.discard(fact.currency)
        if fact.attribution_window_days is not None:
            missing_windows.discard(fact.attribution_window_days)

    dropped = sorted(missing_currencies) + [f"{days}天" for days in sorted(missing_windows)]
    checks = (
        DataQualityAlert(
            DataQualityIssueType.MISSING_HIGH_SPEND_CAMPAIGN,
            tuple(sorted(missing_campaigns)),
            "预期活动缺失，可能漏采高花费活动",
            "对照源报表核查活动清单及高花费活动覆盖",
        ),
        DataQualityAlert(
            DataQualityIssueType.SALES_WITHOUT_SPEND_SYNC,
            tuple(unsynced),
            "归因销售为正但花费为零",
            "核对花费与归因销售同步时间",
        ),
        DataQualityAlert(
            DataQualityIssueType.MISSING_ATTRIBUTION_OR_CURRENCY,
            tuple(invalid),
            "币种缺失或归因窗口无效",
            "逐行核实币种及有效归因窗口",
        ),
        DataQualityAlert(
            DataQualityIssueType.UNEXPECTED_FILTER_DROP,
            tuple(dropped),
            "预期币种或归因窗口缺失",
            "对比筛选前后的币种和归因窗口覆盖",
        ),
    )
    alerts = tuple(check for check in checks if check.affected_ids)
    ready = bool(facts) and not alerts
    return DataQualityAuditReport(
        ready,
        alerts,
        tuple(check.verification_step for check in checks),
        "当前检查通过，可按同口径分析。" if ready else "先核对数据完整性，再评估算法效果。",
    )
