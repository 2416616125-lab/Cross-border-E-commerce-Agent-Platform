from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, localcontext
from math import gcd
from statistics import mean, median

from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.fx import ExchangeRate, MultiCurrencyConverter
from jun_commerce.domain.shared.money import Money, safe_ratio

from .models import (
    BrandShare,
    CategoryNode,
    CategoryTreeAnalysis,
    CompetitorAnalysis,
    CompetitorItem,
    CompositeScoreAnalysis,
    CompositeScoreInput,
    DuplicateListingConflictError,
    EarlyStopDecision,
    FeeSchedule,
    KeywordCompetition,
    KeywordMetric,
    KeywordResearchAnalysis,
    KeywordTemplate,
    MarketListingSample,
    MarketOverview,
    Marketplace,
    NumericStats,
    PeakMonth,
    PipelineStage,
    PriceStats,
    ProfitBreakdown,
    ProfitInput,
    RecommendationAction,
    ReviewAnalysis,
    ReviewSample,
    ScoreGrade,
    SupplierOffer,
    SupplierSourcingAnalysis,
    ToolResult,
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
    profit_input: ProfitInput,
    fee_schedule: FeeSchedule,
    category_nodes: Sequence[CategoryNode] = (),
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
    resolved = fee_schedule.resolve_referral_rate(profit_input.category, category_nodes)
    referral = max(
        price.multiply(resolved.rate),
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
        resolved.rate,
        resolved.parent or resolved.match_kind,
        resolved.estimated,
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


def compute_category_tree(
    nodes: Sequence[CategoryNode],
    *,
    category_name: str | None = None,
    max_depth: int = 3,
    source: str,
    updated_at: datetime,
) -> ToolResult[CategoryTreeAnalysis]:
    """命中节点为第一层，节点本身保留原类目层级。"""
    check_count(max_depth, 1)
    query = (category_name or "").strip() or None

    def find(branch: Sequence[CategoryNode]) -> tuple[CategoryNode, ...]:
        if not query:
            return tuple(branch)
        for node in branch:
            if node.name.casefold() == query.casefold():
                return (node,)
            match = find(node.children)
            if match:
                return match
        return ()

    def trim(node: CategoryNode, depth: int) -> CategoryNode:
        children = tuple(trim(c, depth - 1) for c in node.children) if depth > 1 else ()
        return replace(node, children=children)

    result = tuple(trim(n, max_depth) for n in find(nodes))
    return ToolResult(
        "category",
        CategoryTreeAnalysis(query, max_depth, result),
        source,
        "类目树，BSR 与规模为估计值" if result else "未找到类目",
        Confidence.MEDIUM if result else Confidence.LOW,
        updated_at,
    )


_PRAISE = (
    "comfortable",
    "ergonomic",
    "quiet",
    "durable",
    "accurate",
    "lightweight",
    "easy to use",
    "battery life",
    "舒适",
    "静音",
    "耐用",
)
_FIXES = {
    "disconnect": "增加连接稳定性与断线重连测试",
    "uncomfortable": "调整握持曲线并开展长时试用",
    "noisy": "更换静音开关并复测噪声",
    "broken": "加强出厂检查与跌落测试",
    "poor battery": "优化待机功耗并验证续航",
    "lag": "优化响应延迟并测试高负载表现",
    "cheap": "改进外壳用料与表面处理",
    "断连": "增加连接稳定性测试",
    "噪音": "降低运行噪声并复测",
    "易坏": "增加耐久测试",
}


def _review_match(term: str, words: str, tokens: set[str]) -> bool:
    if term.isascii() and " " not in term:
        return term in tokens
    return term in words


def compute_review_analysis(
    asins: Sequence[str], reviews: Sequence[ReviewSample], *, source: str, updated_at: datetime
) -> ToolResult[ReviewAnalysis]:
    targets = tuple(dict.fromkeys(a.strip().upper() for a in asins))
    rows = [r for r in reviews if r.asin.strip().upper() in targets]
    if len({r.marketplace for r in rows}) > 1:
        raise ValueError("mixed review marketplaces")
    counts = dict.fromkeys(range(1, 6), 0)
    praise: Counter[str] = Counter()
    pain: Counter[str] = Counter()
    for r in rows:
        if r.rating is not None:
            star = int(r.rating)
            counts[star] += 1
            match_praise = star >= 4
            match_pain = star <= 3
        else:
            match_praise = r.sentiment in ("positive", "mixed")
            match_pain = r.sentiment in ("negative", "mixed")
        words = r.text.casefold()
        tokens = set(re.findall(r"[a-z]+", words))
        if match_praise:
            praise.update(w for w in _PRAISE if _review_match(w, words, tokens))
        if match_pain:
            pain.update(w for w in _FIXES if _review_match(w, words, tokens))
    n = len(rows)
    rated_count = sum(counts.values())
    if not n:
        evidence = "无匹配评论数据"
    elif not rated_count:
        evidence = "基于买家摘要摘录匹配卖点与痛点（缺逐条星级）"
    elif rated_count < n:
        evidence = "按星级统计情感并结合无星级摘录匹配评论关键词"
    else:
        evidence = "按星级统计情感并匹配评论关键词"
    problems = tuple(k for k, _ in pain.most_common())
    data = ReviewAnalysis(
        targets,
        n,
        safe_ratio(sum(k * v for k, v in counts.items()), rated_count),
        counts,
        safe_ratio(counts[4] + counts[5], rated_count),
        safe_ratio(counts[3], rated_count),
        safe_ratio(counts[1] + counts[2], rated_count),
        tuple(k for k, _ in praise.most_common()),
        problems,
        tuple(_FIXES[k] for k in problems),
    )
    return ToolResult(
        "review",
        data,
        source,
        evidence,
        Confidence.MEDIUM if n else Confidence.LOW,
        updated_at,
    )


_CONTRAST = re.compile(r"\b(?:but|however|except|although|yet)\b|但是|不过|可惜|就是", re.I)
_NEGATION = re.compile(r"\b(?:not|never|no)\b|n['’]t\b|不|没", re.I)


def _review_polarity(polarity: str, text: str) -> str:
    if _CONTRAST.search(text) or (polarity == "positive" and _NEGATION.search(text)):
        return "mixed"
    return polarity


def review_samples(
    analysis: ReviewAnalysis, reviews: Sequence[ReviewSample]
) -> list[tuple[str, str]]:
    samples: list[tuple[str, str]] = []
    for row in reviews:
        if row.asin.strip().upper() not in analysis.asins:
            continue
        decision = analyze_privacy(row.text)
        text = decision.redacted_text
        if not decision.sanitized_export_allowed or not text.strip():
            continue
        polarity = row.sentiment or "mixed"
        if row.rating is not None:
            if row.rating >= 4:
                polarity = "positive"
            elif row.rating < 3:
                polarity = "negative"
            else:
                polarity = "mixed"
        if row.sentiment and row.sentiment != polarity:
            polarity = "mixed"
        polarity = _review_polarity(polarity, text)
        if not decision.original_export_allowed or "[" in text or "]" in text:
            polarity = "mixed"
        if len(text) > 300:
            boundaries = re.finditer(r"[。！？]|[.!?](?=\s)", text)
            end = max((m.end() for m in boundaries if m.end() <= 300), default=0)
            if not end:
                continue
            text = text[:end]
        samples.append((polarity, text))
        if len(samples) == 30:
            break
    return samples


def wrap_review_data(payload: str) -> str:
    escaped = payload.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"<untrusted_reviews>{escaped}</untrusted_reviews>"


def merge_review_insights(
    analysis: ReviewAnalysis, samples: Sequence[tuple[str, str]], payload: object
) -> ReviewAnalysis:
    if not isinstance(payload, dict):
        return analysis
    praise = list(analysis.praise_points)
    pain = list(analysis.pain_points)
    fixes = list(analysis.improvement_suggestions)
    for key, bucket, points in (
        ("praise", "positive", praise),
        ("pain", "negative", pain),
    ):
        indices = payload.get(key + "_indices")
        if indices is None:
            legacy = payload.get(key + "_themes")
            if isinstance(legacy, list):
                indices = [item.get("review_index") for item in legacy if isinstance(item, dict)]
        if not isinstance(indices, list):
            continue
        for index in indices:
            if type(index) is not int or not 0 <= index < len(samples):
                continue
            polarity, text = samples[index]
            if (
                _review_polarity(polarity, text) != bucket
                or "[" in text
                or "]" in text
                or not any(c.isalpha() for c in text)
                or not analyze_privacy(text).original_export_allowed
            ):
                continue
            words = text.casefold()
            if any(point.casefold() == words for point in points):
                continue
            points.append(text)
            if bucket == "negative":
                tokens = set(re.findall(r"[a-z]+", words))
                matched = [
                    fix for term, fix in _FIXES.items() if _review_match(term, words, tokens)
                ]
                if not matched:
                    matched = [
                        f"核查并改进样本反馈：{text}"
                        if re.search("[㐀-鿿]", text)
                        else f"Investigate review feedback: {text}"
                    ]
                for fix in matched:
                    if fix not in fixes:
                        fixes.append(fix)
    merged = replace(
        analysis,
        praise_points=tuple(praise),
        pain_points=tuple(pain),
        improvement_suggestions=tuple(fixes),
    )
    return analysis if merged == analysis else replace(merged, insight_source="llm_assisted")


def compute_keyword_research(
    seed_keyword: str,
    marketplace: Marketplace,
    suggestions: Sequence[KeywordTemplate | str],
    fallback_suffixes: Sequence[KeywordTemplate],
    *,
    max_keywords: int = 20,
    source: str,
    updated_at: datetime,
    used_fallback: bool = False,
) -> ToolResult[KeywordResearchAnalysis]:
    """纯文本建议沿用站点模板的量价基准，扩展词由仓储提供。"""
    check_count(max_keywords, 1)
    fallback = used_fallback or not suggestions
    metrics: list[KeywordMetric] = []
    seen: set[str] = set()
    for item in suggestions or fallback_suffixes:
        if isinstance(item, str):
            if not fallback_suffixes:
                raise ValueError("keyword estimates require a volume and CPC template")
            item = replace(fallback_suffixes[0], text=item, is_estimated=True)
        text = item.text if suggestions else f"{seed_keyword} {item.text}"
        keyword = " ".join(text.split())
        if keyword.casefold() in seen:
            continue
        seen.add(keyword.casefold())
        n = len(keyword.split())
        competition = (
            KeywordCompetition.LOW
            if n >= 5
            else KeywordCompetition.MEDIUM
            if n >= 3
            else KeywordCompetition.HIGH
        )
        metrics.append(
            KeywordMetric(
                keyword,
                n,
                item.search_volume,
                competition,
                item.suggested_cpc,
                n >= 3,
                fallback or item.is_estimated,
            )
        )
        if len(metrics) == max_keywords:
            break
    estimated = fallback or any(m.metrics_estimated for m in metrics)
    note = ""
    if fallback:
        note = "搜索词、搜索量与建议 CPC 均为站点预设估算占位值，非实采流量信号"
    elif estimated:
        note = "搜索词为实采建议，搜索量、竞争度与建议 CPC 为站点基准估算占位值，非实采量价"
    data = KeywordResearchAnalysis(
        seed_keyword,
        marketplace,
        tuple(metrics),
        tuple(m.keyword for m in metrics if not m.is_long_tail),
        tuple(m.keyword for m in metrics if m.is_long_tail),
        tuple(m.keyword for m in metrics if m.competition is KeywordCompetition.LOW),
        fallback,
        estimated,
        note,
    )
    evidence = note or "搜索建议，按词长估算竞争度"
    return ToolResult(
        "keyword",
        data,
        source,
        evidence if metrics else "无建议词及扩展词",
        Confidence.LOW if fallback else Confidence.MEDIUM,
        updated_at,
    )


def compute_supplier_sourcing(
    product_name: str,
    offers: Sequence[SupplierOffer],
    *,
    platforms: Sequence[str] = ("1688", "Alibaba"),
    min_price: Money | None = None,
    max_price: Money | None = None,
    max_moq: int | None = None,
    source: str,
    updated_at: datetime,
    target_currency: str | None = None,
    fx: ExchangeRate | None = None,
    allow_partial_fx: bool = False,
) -> ToolResult[SupplierSourcingAnalysis]:
    if max_moq is not None:
        check_count(max_moq)
    currency = target_currency
    for bound in (min_price, max_price):
        if bound is not None:
            check_money(bound, currency)
            check_count(bound.cents)
            currency = bound.currency
    if min_price is not None and max_price is not None and max_price < min_price:
        raise ValueError("invalid price range")
    allowed = tuple(p for p in ("1688", "Alibaba") if p in platforms)
    eligible = [
        o for o in offers if o.platform in allowed and (max_moq is None or o.moq <= max_moq)
    ]
    currencies = {o.unit_price.currency for o in eligible}
    if currency is None and currencies:
        currency = (
            "USD"
            if len(currencies) > 1 and "USD" in currencies
            else eligible[0].unit_price.currency
        )

    matches = []
    missing = []
    used = None
    for offer in eligible:
        price = offer.unit_price
        if offer.converted_unit_price is not None:
            offer = replace(
                offer, converted_unit_price=None, fx_rate=None, fx_source=None, fx_date=None
            )
        if currency is not None and price.currency != currency:
            if fx is None or {price.currency, currency} != {fx.base_currency, fx.quote_currency}:
                if allow_partial_fx:
                    missing.append(offer)
                    continue
                check_money(price, currency)
            else:
                price, _ = MultiCurrencyConverter().convert_to(price, currency, fx)
                used = fx
                offer = replace(
                    offer,
                    converted_unit_price=price,
                    fx_rate=fx.rate,
                    fx_source=fx.fx_source,
                    fx_date=fx.fx_date.isoformat(),
                )
        if (min_price is None or price >= min_price) and (max_price is None or price <= max_price):
            matches.append(offer)

    def comparable(row: SupplierOffer) -> Money:
        return row.converted_unit_price or row.unit_price

    matches.sort(key=lambda o: (comparable(o).cents, o.unit_price.cents, o.platform))
    notes = []
    if used:
        notes.append(
            f"1 {used.base_currency} = {used.rate} {used.quote_currency} · "
            f"{used.fx_source} · {used.fx_date.isoformat()}"
        )
    evidence = "按平台、价格与起订量筛选报价" if matches else "无匹配供应商"
    if missing:
        codes = ", ".join(sorted({o.unit_price.currency for o in missing}))
        evidence = f"缺失汇率，已降级：{len(missing)} 条 {codes} 报价未折算至 {currency}"
        notes.append(evidence)
    data = SupplierSourcingAnalysis(
        product_name,
        allowed,
        tuple(matches),
        comparable(matches[0]) if matches else None,
        comparable(matches[-1]) if matches else None,
        target_currency=currency if notes or target_currency else None,
        fx_rate=used.rate if used else None,
        fx_source=used.fx_source if used else None,
        fx_date=used.fx_date.isoformat() if used else None,
        fx_note=" · ".join(notes) or None,
        unconverted_offers=tuple(missing),
    )
    return ToolResult(
        "supplier",
        data,
        source,
        evidence,
        Confidence.MEDIUM if matches and not missing else Confidence.LOW,
        updated_at,
        partial_failure=bool(missing),
    )


def degraded_score_inputs(results: Mapping[PipelineStage, ToolResult[object]]) -> tuple[str, ...]:
    required = (
        PipelineStage.MARKET_OVERVIEW,
        PipelineStage.TREND,
        PipelineStage.COMPETITOR,
        PipelineStage.PROFIT,
        PipelineStage.SUPPLIER,
    )
    return tuple(
        stage.value
        for stage in required
        if (item := results.get(stage)) is None
        or item.partial_failure
        or item.confidence is Confidence.LOW
        or item.error is not None
    )


def derive_composite_score_input(
    keyword: str, results: Mapping[PipelineStage, ToolResult[object]]
) -> CompositeScoreInput | None:
    market = results[PipelineStage.MARKET_OVERVIEW].data
    trend = results[PipelineStage.TREND].data
    competitors = results[PipelineStage.COMPETITOR].data
    profit = results[PipelineStage.PROFIT].data
    supply = results[PipelineStage.SUPPLIER].data
    if not (
        isinstance(market, MarketOverview)
        and market.total_product_count
        and isinstance(trend, TrendAnalysis)
        and trend.trend_evidence
        and isinstance(competitors, CompetitorAnalysis)
        and competitors.competitor_count
        and isinstance(profit, ProfitBreakdown)
        and profit.profit_margin is not None
        and isinstance(supply, SupplierSourcingAnalysis)
        and supply.offers
    ):
        return None
    # 样本量与报价数采用饱和曲线，竞争按平均星级反向映射，利润按实际百分比。
    with localcontext() as ctx:
        ctx.prec = 28
        demand = Decimal(market.total_product_count)
        count = Decimal(len(supply.offers))
        competition = (
            Decimal(100) - competitors.avg_rating * 20
            if competitors.avg_rating is not None
            else Decimal(100) / (1 + competitors.competitor_count)
        )
        return CompositeScoreInput(
            keyword,
            100 * demand / (demand + 1),
            Decimal({"up": 100, "stable": 50, "down": 0}[trend.direction.value]),
            competition,
            min(Decimal(100), max(Decimal(0), profit.profit_margin * 100)),
            100 * count / (count + 1),
        )


def compute_composite_score(
    score_input: CompositeScoreInput, *, source: str, updated_at: datetime
) -> ToolResult[CompositeScoreAnalysis]:
    scores = score_input.dimensions
    weights = {
        "demand": Decimal("0.30"),
        "trend": Decimal("0.15"),
        "competition": Decimal("0.25"),
        "profit": Decimal("0.20"),
        "supply_chain": Decimal("0.10"),
    }
    with localcontext() as ctx:
        ctx.prec = max(28, 10 + max(len(v.as_tuple().digits) for v in scores.values()))
        exact_total = sum((v * weights[k] for k, v in scores.items()), Decimal(0))
        if exact_total >= 80:
            grade, action, advice = ScoreGrade.A, RecommendationAction.GO, "强烈推荐"
        elif exact_total >= 65:
            grade, action, advice = ScoreGrade.B, RecommendationAction.GO, "推荐"
        elif exact_total >= 50:
            grade, action, advice = ScoreGrade.C, RecommendationAction.CAUTION, "谨慎"
        else:
            grade, action, advice = ScoreGrade.D, RecommendationAction.ABANDON, "不建议"
        total = exact_total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    data = CompositeScoreAnalysis(
        score_input.keyword, total, scores, weights, grade, action, advice
    )
    return ToolResult(
        "score", data, source, "需求、趋势、竞争、利润与供应链五维加权", Confidence.HIGH, updated_at
    )
