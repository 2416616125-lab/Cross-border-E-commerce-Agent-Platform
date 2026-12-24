from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal, localcontext
from math import gcd
from statistics import mean, median

from jun_commerce.domain.shared.money import Money, safe_ratio

from .models import (
    BrandShare,
    CompetitorAnalysis,
    CompetitorItem,
    DuplicateListingConflictError,
    EarlyStopDecision,
    FeeSchedule,
    MarketListingSample,
    MarketOverview,
    Marketplace,
    NumericStats,
    PeakMonth,
    PipelineStage,
    PriceStats,
    ProfitBreakdown,
    ProfitInput,
    TrendAnalysis,
    TrendDirection,
    TrendEvidence,
    TrendPoint,
    check_count,
    check_money,
)


def _unique(listings: Sequence[MarketListingSample]) -> tuple[MarketListingSample, ...]:
    seen: dict[str, MarketListingSample] = {}
    for item in listings:
        asin = item.asin.strip()
        if not asin:
            continue
        item = replace(item, asin=asin)
        if asin in seen:
            previous = seen[asin]
            # Money 跨币种比较会抛异常，先将同一商品的币种变化归为样本冲突。
            if (
                previous.price is not None
                and item.price is not None
                and previous.price.currency != item.price.currency
            ) or previous != item:
                raise DuplicateListingConflictError(f"Conflicting duplicate ASIN: {asin}")
        else:
            seen[asin] = item
    currency = None
    for item in seen.values():
        if item.price is not None:
            check_money(item.price, currency)
            currency = item.price.currency
    return tuple(seen.values())


def _numbers(values: list[Decimal]) -> NumericStats | None:
    if not values:
        return None
    return NumericStats(mean(values), median(values), min(values), max(values), len(values))


def _prices(prices: list[Money]) -> PriceStats | None:
    if not prices:
        return None
    currency = prices[0].currency
    values = [p.amount_decimal for p in prices]
    n = len(values)
    with localcontext() as ctx:
        ctx.prec = max(28, 2 * (max(len(v.as_tuple().digits) for v in values) + len(str(n))) + 6)
        avg = mean(values)
        variance = sum(((v - avg) ** 2 for v in values), Decimal(0)) / n
        return PriceStats(
            currency,
            Money.from_decimal(avg, currency),
            Money.from_decimal(median(values), currency),
            min(prices),
            max(prices),
            Money.from_decimal(variance.sqrt(), currency),
            n,
        )


def compute_market_overview(
    keyword: str,
    marketplace: Marketplace,
    listings: Sequence[MarketListingSample],
    *,
    top_brand_limit: int = 3,
) -> MarketOverview:
    check_count(top_brand_limit)
    items = _unique(listings)
    brands = Counter(name for item in items if (name := (item.brand or "").strip()))
    branded = sum(brands.values())
    leaders = sorted(brands.items(), key=lambda pair: (-pair[1], pair[0]))[:top_brand_limit]
    top = tuple(BrandShare(name, count, Decimal(count) / branded) for name, count in leaders)
    new = sum(1 for item in items if item.is_new_product)
    return MarketOverview(
        keyword,
        marketplace,
        len(items),
        _prices([i.price for i in items if i.price is not None]),
        _numbers([i.rating for i in items if i.rating is not None]),
        _numbers([Decimal(i.review_count) for i in items if i.review_count is not None]),
        len(brands),
        safe_ratio(sum(b.product_count for b in top), branded),
        top,
        new,
        safe_ratio(new, len(items)),
        None if items else "无有效商品样本",
    )


def _unique_periods(
    points: Sequence[TrendPoint],
) -> tuple[tuple[TrendPoint, ...], dict[tuple[int, int], TrendPoint]]:
    periods: dict[tuple[int, int] | str, TrendPoint] = {}
    for point in points:
        label = point.label.strip()
        match = re.fullmatch(r"((?!0000)[0-9]{4})-(0?[1-9]|1[0-2])", label)
        key = (int(match[1]), int(match[2])) if match else label.casefold()
        if periods.setdefault(key, point).value != point.value:
            raise ValueError("Conflicting duplicate trend period")
    months = {k: p for k, p in periods.items() if isinstance(k, tuple)}
    if len(months) == len(periods):
        ordered = {
            (year, month): TrendPoint(f"{year:04d}-{month:02d}", point.value)
            for (year, month), point in sorted(months.items())
        }
        return tuple(ordered.values()), ordered
    return tuple(periods.values()), months


def _peaks(months: dict[tuple[int, int], TrendPoint]) -> tuple[PeakMonth, ...]:
    if len(months) < 3:
        return ()
    leaders = sorted(months, key=lambda key: (months[key].value.copy_negate(), key))[:3]
    return tuple(
        PeakMonth(rank, key[0], key[1], months[key].label, months[key].value)
        for rank, key in enumerate(leaders, 1)
    )


def _exact_average(period: Sequence[TrendPoint]) -> tuple[int, int]:
    """用最小公分母累加精确分数，最后除以样本数并约分。"""
    numerator, denominator = 0, 1
    for point in period:
        num, den = point.value.as_integer_ratio()
        common = gcd(denominator, den)
        scale = den // common
        numerator = numerator * scale + num * (denominator // common)
        denominator *= scale
    denominator *= len(period)
    divisor = gcd(numerator, denominator)
    return numerator // divisor, denominator // divisor


def _growth_percent(baseline: int, current: int) -> Decimal | None:
    if not baseline:
        return None
    with localcontext() as ctx:
        ctx.prec = max(28, ctx.prec)
        return Decimal((current - baseline) * 100) / baseline


def _yoy_growth(months: dict[tuple[int, int], TrendPoint]) -> Decimal | None:
    previous: list[TrendPoint] = []
    current: list[TrendPoint] = []
    for (year, month), point in months.items():
        prior = months.get((year - 1, month))
        if prior is not None:
            previous.append(prior)
            current.append(point)
    if not previous:
        return None
    a, a_den = _exact_average(previous)
    b, b_den = _exact_average(current)
    return _growth_percent(a * b_den, b * a_den)


def compute_trend_analysis(
    keyword: str, marketplace: Marketplace, points: Sequence[TrendPoint], *, timeframe: str = "12m"
) -> TrendAnalysis:
    data, months = _unique_periods(points)
    half = len(data) // 2
    direction = TrendDirection.STABLE
    growth = None
    evidence = None
    note = "趋势数据不足" if not half else None
    if half:
        earlier, recent = data[:half], data[half:]
        first, first_den = _exact_average(earlier)
        last, last_den = _exact_average(recent)
        baseline = first * last_den
        current = last * first_den
        growth = _growth_percent(baseline, current)
        if baseline:
            if 10 * current > 11 * baseline:
                direction = TrendDirection.UP
            elif 10 * current < 9 * baseline:
                direction = TrendDirection.DOWN
        else:
            note = "前半段均值为零，增长率不可计算"
        # 仅在生成展示值时执行 Decimal 除法。
        with localcontext() as ctx:
            ctx.prec = max(28, ctx.prec)
            a = Decimal(first) / first_den
            b = Decimal(last) / last_den
        evidence = TrendEvidence(
            earlier, recent, a, b, "((recent_avg - earlier_avg) / earlier_avg) * 100"
        )
    return TrendAnalysis(
        keyword,
        marketplace,
        timeframe,
        direction,
        growth,
        _yoy_growth(months),
        _peaks(months),
        data,
        evidence,
        note,
    )


def compute_listing_quality_score(sample: MarketListingSample) -> int:
    length = len(sample.title)
    title = 25 if 80 <= length <= 200 else 15 if length >= 40 else 8 if length else 0
    bullets = sample.bullet_count
    images = sample.image_count
    return (
        title
        + (25 if bullets >= 5 else 15 if bullets >= 3 else 8 if bullets else 0)
        + (25 if images >= 7 else 18 if images >= 4 else 10 if images else 0)
        + (10 if sample.has_video else 0)
        + (15 if sample.has_a_plus else 0)
    )


def estimate_monthly_sales(bsr: int | None, review_count: int | None) -> int | None:
    """粗估月销量。排名前 100、千、万及其余档，缺排名时按评论数的一半向下取整。"""
    if review_count is not None:
        check_count(review_count)
    if bsr is None:
        return None if review_count is None else review_count // 2
    check_count(bsr, 1)
    if bsr <= 100:
        return 3000
    if bsr <= 1000:
        return 1000
    if bsr <= 10000:
        return 300
    return 50


def compute_competitor_analysis(
    keyword: str, marketplace: Marketplace, listings: Sequence[MarketListingSample]
) -> CompetitorAnalysis:
    items = _unique(listings)
    competitors = tuple(
        CompetitorItem(
            i.asin.strip(),
            i.title,
            i.price,
            i.rating,
            i.review_count,
            i.bsr,
            estimate_monthly_sales(i.bsr, i.review_count),
            i.brand,
            compute_listing_quality_score(i),
        )
        for i in items
    )
    prices = [i.price for i in items if i.price is not None]
    ratings = [i.rating for i in items if i.rating is not None]
    return CompetitorAnalysis(
        keyword,
        marketplace,
        competitors,
        len(items),
        min(prices, default=None),
        max(prices, default=None),
        mean(ratings) if ratings else None,
        tuple(c.asin for c in competitors),
    )


def compute_profit_breakdown(
    profit_input: ProfitInput, fee_schedule: FeeSchedule
) -> ProfitBreakdown:
    """每超出包含重量 100 克计一单位，不足 100 克按一单位计。"""
    if profit_input.marketplace != fee_schedule.marketplace:
        raise ValueError("marketplace mismatch")
    price, cost = profit_input.selling_price, profit_input.cost_price
    shipping = profit_input.shipping_fee
    for amount in (price, cost):
        check_money(amount, fee_schedule.currency)
    if shipping is not None:
        check_money(shipping, fee_schedule.currency)
    tier = fee_schedule.tier_fee_for(profit_input.size_tier)
    referral = max(
        price.multiply(fee_schedule.referral_rate_for(profit_input.category)),
        fee_schedule.min_referral_fee,
    )
    units = (max(0, profit_input.weight_grams - tier.included_weight_grams) + 99) // 100
    fulfillment = tier.base_fee + tier.per_unit_weight_fee.multiply(units)
    duty = cost.multiply(profit_input.duty_rate) if profit_input.duty_rate is not None else None
    total = None
    net = None
    margin = None
    note = None
    if shipping is None or duty is None:
        missing = []
        if shipping is None:
            missing.append("shipping fee")
        if duty is None:
            missing.append("duty rate")
        note = f"Missing {' and '.join(missing)}; unknown cost is not treated as zero"
    else:
        total = referral + fulfillment + tier.monthly_storage_fee + shipping + duty
        net = price - cost - total
        if price.cents > 0:
            margin = safe_ratio(net.cents, price.cents)
        else:
            note = "售价非正，利润率不可计算"
    percent = None
    if margin is not None:
        with localcontext() as ctx:
            ctx.prec = max(28, len(margin.as_tuple().digits) + 6)
            percent = (margin * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return ProfitBreakdown(
        price,
        cost,
        referral,
        fulfillment,
        tier.monthly_storage_fee,
        shipping,
        duty,
        total,
        net,
        margin,
        percent,
        fee_schedule.version,
        note,
    )


def evaluate_stage(
    stage: PipelineStage, data: object, target: Decimal, *, profit_requested: bool, failed: bool
) -> EarlyStopDecision | None:
    if (
        stage is PipelineStage.TREND
        and not failed
        and isinstance(data, TrendAnalysis)
        and data.direction is TrendDirection.DOWN
    ):
        return EarlyStopDecision(stage, "trend_down", "趋势下行", "建议放弃")
    if stage is PipelineStage.PROFIT and profit_requested:
        if failed or not isinstance(data, ProfitBreakdown) or data.profit_margin is None:
            return EarlyStopDecision(
                stage,
                "profit_indeterminate",
                "利润率无法确定",
                "补齐成本、售价与费率后重算",
                target_profit_margin=target,
            )
        if data.net_profit is None or data.selling_price.cents <= 0:
            return EarlyStopDecision(
                stage,
                "profit_indeterminate",
                "利润率无法确定",
                "核对净利润与售价",
                target_profit_margin=target,
            )
        numerator, denominator = target.as_integer_ratio()
        if data.net_profit.cents * denominator < numerator * data.selling_price.cents:
            return EarlyStopDecision(
                stage,
                "profit_below_target",
                f"利润率 {data.net_profit.cents}/{data.selling_price.cents} 低于目标 {target}",
                "建议调整定价或放弃",
                target_profit_margin=target,
            )
    return None
