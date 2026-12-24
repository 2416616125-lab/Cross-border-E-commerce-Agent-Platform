from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext

from ..shared.evidence import StopReason
from ..shared.money import CurrencyMismatchError, Money, format_percentage, safe_ratio
from .models import (
    AdGroupKey,
    AdTrafficFact,
    BlockedAdRecord,
    FunnelAggregationResult,
    FunnelMetrics,
    _count,
    _date,
)


def _display(value: Decimal | None) -> str | None:
    if value is None:
        return None
    with localcontext() as context:
        context.rounding = ROUND_HALF_UP
        return f"{value:.2f}"


def _aggregate(
    key: AdGroupKey, rows: list[AdTrafficFact], cutoff: date, min_clicks: int
) -> FunnelMetrics:
    impressions = sum(row.impressions for row in rows)
    clicks = sum(row.clicks for row in rows)
    orders = sum(row.attributed_orders for row in rows)
    spend = sum(row.spend_cents for row in rows)
    sales = sum(row.attributed_sales_cents for row in rows)
    ctr = safe_ratio(clicks, impressions)
    cpc = safe_ratio(spend, clicks * 100)
    cvr = safe_ratio(orders, clicks)
    acos = safe_ratio(spend, sales)
    roas = safe_ratio(sales, spend)

    # 行均值仅用于对照，零销售行的花费仍计入合计。
    ratios = [
        ratio
        for row in rows
        if (ratio := safe_ratio(row.spend_cents, row.attributed_sales_cents)) is not None
    ]
    with localcontext() as context:
        context.prec = (
            max((len(r.as_tuple().digits) for r in ratios), default=28) + len(str(len(rows))) + 28
        )
        naive = safe_ratio(sum(ratios, Decimal(0)), len(ratios))

    latest = max(row.business_date for row in rows)
    is_mature = (cutoff - latest).days >= key.attribution_window_days
    if not is_mature:
        note = f"归因窗口尚未完全成熟（观察截点 {cutoff}），请勿急下结论"
    else:
        note = "已过归因窗口，平台归因不等同于因果增量"
    warning = None
    if clicks < min_clicks or orders == 0:
        warning = "样本不足，可按预算上限控险，不可断言已证实无效"
    return FunnelMetrics(
        group_key=key,
        fact_count=len(rows),
        impressions=impressions,
        clicks=clicks,
        attributed_orders=orders,
        spend=Money(spend, key.currency),
        attributed_sales=Money(sales, key.currency),
        ctr=ctr,
        cpc=cpc,
        cvr=cvr,
        acos=acos,
        roas=roas,
        ctr_display=format_percentage(ctr),
        cpc_display=_display(cpc),
        cvr_display=format_percentage(cvr),
        acos_display=format_percentage(acos),
        roas_display=_display(roas),
        naive_row_avg_acos=naive,
        naive_row_avg_acos_display=format_percentage(naive),
        observation_cutoff=cutoff,
        attribution_maturity_note=note,
        low_sample_warning=warning,
        min_clicks_threshold=min_clicks,
        attribution_mature=is_mature,
    )


def group_and_aggregate_funnel(
    facts: Sequence[AdTrafficFact], *, observation_cutoff: date, min_clicks_for_conclusion: int = 30
) -> FunnelAggregationResult:
    _date(observation_cutoff)
    _count(min_clicks_for_conclusion, positive=True)
    if len({row.fact_id for row in facts}) != len(facts):
        raise ValueError("duplicate fact_id")
    groups: dict[AdGroupKey, list[AdTrafficFact]] = defaultdict(list)
    blocked = []
    for row in facts:
        window = row.attribution_window_days
        if row.currency is None or window is None or window <= 0:
            reason = "币种缺失或归因窗口缺失、无效"
            action = "补齐币种与有效归因窗口后重新聚合"
        elif row.business_date > observation_cutoff:
            reason = "业务日期晚于观察截点"
            action = "核对业务日期，待观察截点覆盖该日后再统计"
        else:
            groups[AdGroupKey(row.store_id, row.currency, window)].append(row)
            continue
        blocked.append(
            BlockedAdRecord(
                row.fact_id,
                row.campaign_id,
                StopReason.MISSING_ATTRIBUTION_OR_CURRENCY,
                reason,
                observation_cutoff,
                action,
            )
        )
    metrics = tuple(
        _aggregate(key, groups[key], observation_cutoff, min_clicks_for_conclusion)
        for key in sorted(groups)
    )
    return FunnelAggregationResult(observation_cutoff, metrics, tuple(blocked), bool(blocked))


def aggregate_single_group(
    facts: Sequence[AdTrafficFact], *, observation_cutoff: date, min_clicks_for_conclusion: int = 30
) -> FunnelMetrics:
    result = group_and_aggregate_funnel(
        facts,
        observation_cutoff=observation_cutoff,
        min_clicks_for_conclusion=min_clicks_for_conclusion,
    )
    if result.blocked_records:
        raise ValueError(result.blocked_records[0].reason)
    if len({g.group_key.currency for g in result.groups}) > 1:
        raise CurrencyMismatchError("禁止跨币种合计")
    if len(result.groups) != 1:
        raise ValueError("须提供同店铺、同归因窗口的非空记录")
    return result.groups[0]
