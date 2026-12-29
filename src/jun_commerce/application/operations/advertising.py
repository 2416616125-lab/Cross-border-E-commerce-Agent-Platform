"""Compare like-for-like advertising groups and prepare evidence for human decisions."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from pydantic import TypeAdapter

from jun_commerce.domain.ads_operations import (
    AdTrafficFact,
    BusinessModelConstraints,
    FunnelMetrics,
    ProfitScopeNote,
    SearchTermReviewItem,
    aggregate_single_group,
    build_inventory_ads_decision_card,
    detect_ad_data_quality_issues,
    diagnose_funnel,
    estimate_ad_breakeven_budget,
    group_and_aggregate_funnel,
    recommend_by_business_model,
    review_search_terms,
    separate_brand_and_non_brand,
)
from jun_commerce.domain.shared import safe_ratio

from .reporting import Period, ProductPlan, Row, Shop, Traffic, calculate, difference, totals_by_sku

_REVIEW = TypeAdapter(SearchTermReviewItem)


@dataclass(frozen=True)
class AdScope:
    period: Period
    currency: str
    window: int
    sku: str | None = None
    campaign: str | None = None

    def select(
        self, traffic: Traffic, period: Period, *, filtered: bool = True
    ) -> list[AdTrafficFact]:
        return [
            f
            for f in traffic.facts
            if period.includes(f.business_date)
            and (not filtered or not self.sku or f.sku == self.sku)
            and (not filtered or not self.campaign or f.campaign_id == self.campaign)
            and (not f.currency or f.currency == self.currency)
            and (
                not f.attribution_window_days
                or f.attribution_window_days < 0
                or f.attribution_window_days == self.window
            )
        ]


def _ratio(numerator: int, denominator: int) -> str | None:
    value = safe_ratio(numerator, denominator)
    return f"{value:.2f}" if value is not None else None


def _metrics(metrics: FunnelMetrics, end: date) -> Row:
    window = metrics.group_key.attribution_window_days
    return dict(
        spend=metrics.spend.cents,
        sales=metrics.attributed_sales.cents,
        currency=metrics.group_key.currency,
        window=window,
        clicks=metrics.clicks,
        impressions=metrics.impressions,
        orders=metrics.attributed_orders,
        ctr=metrics.ctr_display,
        cpc=metrics.cpc_display,
        cvr=metrics.cvr_display,
        acos=metrics.acos_display,
        roas=metrics.roas_display,
        naive=metrics.naive_row_avg_acos_display,
        cost_per_order=_ratio(metrics.spend.cents, metrics.attributed_orders * 100),
        ticket=_ratio(metrics.attributed_sales.cents, metrics.attributed_orders * 100),
        mature=(metrics.observation_cutoff - end).days >= window,
        low=metrics.low_sample_warning,
        ready_date=(end + timedelta(days=window)).isoformat(),
    )


def _rollup(facts: Sequence[AdTrafficFact], cutoff: date, end: date) -> Row:
    if not facts:
        return {}
    return _metrics(aggregate_single_group(facts, observation_cutoff=cutoff), end)


def _group(facts: list[AdTrafficFact], name: str, cutoff: date, end: date) -> list[Row]:
    buckets: dict[str, list[AdTrafficFact]] = defaultdict(list)
    for fact in facts:
        value = getattr(fact, name)
        key = value.isoformat() if isinstance(value, date) else value or "未标注"
        buckets[key].append(fact)
    rows = [dict(label=k, **_rollup(v, cutoff, end)) for k, v in buckets.items()]
    if name == "business_date":
        return sorted(rows, key=lambda x: x["label"])
    return sorted(rows, key=lambda x: -x["spend"])


def _audit(
    facts: list[AdTrafficFact], cutoff: date, expected: Sequence[str]
) -> tuple[list[AdTrafficFact], list[Row], list[Row]]:
    quality = detect_ad_data_quality_issues(facts, expected_campaign_ids=expected)
    alerts = [
        dict(detail=a.detail, ids=list(a.affected_ids), step=a.verification_step)
        for a in quality.alerts
    ]
    blocked = {
        r.fact_id: r.reason
        for r in group_and_aggregate_funnel(facts, observation_cutoff=cutoff).blocked_records
    }
    for f in facts:
        if not f.spend_cents and f.attributed_sales_cents:
            blocked[f.fact_id] = "归因销售已更新，花费未同步"
    return (
        [f for f in facts if f.fact_id not in blocked],
        alerts,
        [dict(id=k, reason=v) for k, v in blocked.items()],
    )


LiveInventory = Callable[[str], ProductPlan | None] | Mapping[str, ProductPlan] | None


def inventory_horizon(plan: ProductPlan, as_of: date) -> tuple[Decimal | None, int | None, int]:
    """Keep observed dates separate from the conservative risk scenario."""
    cover = Decimal(plan.inventory) / plan.daily_units if plan.daily_units else None
    eta = (plan.eta - as_of).days if plan.eta and plan.incoming else None
    # Without confirmed replenishment, stress-test a delay beyond current cover.
    risk_eta = eta if eta is not None and eta >= 0 else int(cover or 0) + 1
    return cover, eta, risk_eta


def _guardrails(
    shop: Shop,
    product: Row,
    sku: str,
    data: Traffic,
    metrics: FunnelMetrics,
    allocated: int,
    finance: bool,
    live_inventory: LiveInventory = None,
) -> Row:
    matched = bool(product and product["ad"] == allocated)
    margin = None
    result: Row = dict(
        margin=None, cap=None, stock=None, stock_note=None, plan=None, matched=matched
    )
    if finance:
        result.update(profit=product.get("profit"), net=product.get("net"))
    if matched and product["profit"] is not None and product["net"] > 0:
        margin = safe_ratio(product["profit"] + product["ad"], product["net"])
        if margin is not None and 0 <= margin <= 1:
            estimate = estimate_ad_breakeven_budget(
                pre_ad_contribution_margin=margin,
                attributed_sales=metrics.attributed_sales,
                profit_scope=ProfitScopeNote(
                    True, True, True, "已扣退款，按本期商品销售测算", "平台归因可能与自然销售重合"
                ),
            )
            result.update(
                margin=estimate.breakeven_acos_display, cap=estimate.estimated_budget_cap.cents
            )
    live = (
        live_inventory(sku)
        if callable(live_inventory)
        else (live_inventory.get(sku) if live_inventory is not None else None)
    )
    plan = live or data.plans.get(sku)
    if not plan:
        result["stock_note"] = "暂无采购计划与实时库存数据，仅支持止损/降预算安全降级建议。"
    if plan:
        cover, eta, risk_eta = inventory_horizon(plan, shop.as_of)
        if live or (cover is not None and eta is not None and eta >= 0):
            card = build_inventory_ads_decision_card(
                sku=sku,
                store_id=shop.store_id,
                available_inventory=plan.inventory,
                cover_days=cover or Decimal(0),
                restock_eta_days=risk_eta,
                metrics=metrics,
            )
            result["stock"] = dict(
                source="supply_chain_live" if live else "static_plan",
                cover=f"{cover:.1f}" if cover is not None else None,
                eta=eta,
                risk=card.stockout_risk.value,
                warning=card.risk_warning,
                available=plan.inventory,
                incoming=plan.incoming,
                eta_date=str(plan.eta) if plan.eta else None,
                options=[o.action_name for o in card.options],
            )
        if not result["stock"] or cover is None or eta is None or eta < 0:
            stock = f"可售 {plan.inventory} 件" if plan.inventory else "无可售库存"
            if cover is not None and plan.inventory:
                stock += f"，可售约 {cover:.1f} 天"
            if eta is None:
                arrival = "暂无确认到货安排"
            elif eta < 0:
                arrival = "预计到货日已过，请核对入库"
            else:
                arrival = f"日均销量不足以估算可售天数，预计 {eta} 天后到货"
            result["stock_note"] = f"{stock}，{arrival}。"
        decision = recommend_by_business_model(
            plan.mode,
            metrics,
            constraints=BusinessModelConstraints(
                pre_ad_contribution_margin=max(margin, Decimal(0)) if margin is not None else None,
                inventory_cover_days=int(cover) if cover is not None else None,
                restock_eta_days=eta if eta is not None and eta >= 0 else None,
            ),
        )
        result["plan"] = dict(
            mode=plan.mode.value,
            goal=plan.goal,
            objective=decision.objective_summary,
            recommendations=list(decision.recommended_actions),
            cautions=list(decision.cautions),
        )
    return result


def _details(
    row: Row,
    facts: list[AdTrafficFact],
    metrics: FunnelMetrics,
    data: Traffic,
    cutoff: date,
    end: date,
) -> None:
    terms = _group(facts, "search_term", cutoff, end)
    labeled = [t for t in terms if t["label"] != "未标注"]
    reviews = review_search_terms([t["label"] for t in labeled], policy=data.policy_for(row["sku"]))
    for term, check in zip(labeled, reviews, strict=True):
        term["review"] = check.reason
        # Use the same representation in live reports and stored approval evidence.
        term["review_detail"] = _REVIEW.dump_python(check, mode="json", exclude={"search_term"})
    row["terms_for_review"] = sum(check.handoff_required for check in reviews) if reviews else None
    row["terms"] = terms
    row["placements"] = _group(facts, "placement", cutoff, end)
    row["keywords"] = _group(facts, "keyword_text", cutoff, end)
    row["days"] = _group(facts, "business_date", cutoff, end)
    row["fact_ids"] = [f.fact_id for f in facts]
    diagnosis = diagnose_funnel(metrics)
    row["checks"] = [
        dict(
            summary=d.summary,
            evidence=list(d.next_data_checklist),
            directions=list(d.investigation_directions),
        )
        for d in diagnosis.directions
    ]
    if data.brand_terms:
        split = separate_brand_and_non_brand(
            facts, brand_terms=data.brand_terms, observation_cutoff=cutoff
        )
        row["brand_terms"] = list(data.brand_terms)
        row["unclassified"] = split.unclassified_fact_count
        for label, funnel in [("brand", split.brand_funnel), ("nonbrand", split.non_brand_funnel)]:
            row[label] = _metrics(funnel.groups[0], end) if funnel.groups else {}


def ad_report(
    shop: Shop,
    scope: AdScope,
    *,
    finance: bool,
    group: str = "campaign",
    details: bool = True,
    search_policy_meta: Row | None = None,
    live_inventory: LiveInventory = None,
) -> Row:
    data = shop.ads
    if data is None:
        raise ValueError("no advertising source")
    cutoff = shop.as_of
    period = scope.period
    full = scope.select(data, period, filtered=False)
    # Check completeness *before* applying a SKU or campaign filter. Otherwise
    # a drill-down could make an incomplete import look ready to approve.
    valid_all, alerts, blocked = _audit(full, cutoff, data.expected)
    spend: dict[str, int] = defaultdict(int)
    for fact in valid_all:
        spend[fact.sku] += fact.spend_cents

    def matches(fact: AdTrafficFact) -> bool:
        return (not scope.sku or fact.sku == scope.sku) and (
            not scope.campaign or fact.campaign_id == scope.campaign
        )

    cur = [f for f in valid_all if matches(f)]
    prior_full, prior_alerts, prior_blocked = _audit(
        scope.select(data, period.previous(), filtered=False), cutoff, data.expected
    )
    prior_incomplete = bool(not shop.covered(period.previous()) or prior_alerts or prior_blocked)
    prev = [] if prior_incomplete else [f for f in prior_full if matches(f)]
    shared = dict(
        total=_rollup(cur, cutoff, period.end),
        previous=_rollup(prev, cutoff, period.previous().end),
        alerts=alerts,
        blocked=blocked,
        prior_incomplete=prior_incomplete,
        trend=_group(cur, "business_date", cutoff, period.end),
        targets=data.goals,
    )

    def key(f: AdTrafficFact) -> tuple[str, str]:
        return f.sku, f.campaign_id if group == "campaign" else ""

    current: dict[tuple[str, str], list[AdTrafficFact]] = defaultdict(list)
    previous: dict[tuple[str, str], list[AdTrafficFact]] = defaultdict(list)
    for f in cur:
        current[key(f)].append(f)
    for f in prev:
        previous[key(f)].append(f)
    # One pass over order lines, even when many campaigns advertise the same product.
    skus = sorted({sku for sku, _ in current})
    products = (
        totals_by_sku(calculate(shop.select(period, skus)))
        if skus and scope.currency == shop.currency
        else {}
    )
    rows = []
    for (sku, campaign), facts in current.items():
        metrics = aggregate_single_group(facts, observation_cutoff=cutoff)
        row = _metrics(metrics, period.end)
        last = _rollup(previous[sku, campaign], cutoff, period.previous().end)
        row.update(
            sku=sku,
            name=shop.products.get(sku, sku),
            campaign=campaign,
            previous=last,
            spend_change=difference(row["spend"], last.get("spend")),
            campaigns=sorted({v.campaign_id for v in facts}),
        )
        row.update(
            _guardrails(
                shop, products.get(sku, {}), sku, data, metrics, spend[sku], finance, live_inventory
            )
        )
        row["ready"] = bool(
            row["mature"] and not row["low"] and not alerts and not blocked and shop.covered(period)
        )
        if alerts or blocked or not row["mature"] or row["low"]:
            row.update(cap=None, margin=None)
        row["over"] = None if row["cap"] is None else row["spend"] - row["cap"]
        row["target_gap"] = None
        if "acos_bps" in data.goals and metrics.acos is not None:
            row["target_gap"] = f"{metrics.acos * 100 - Decimal(data.goals['acos_bps']) / 100:+.2f}"
        if details:
            _details(row, facts, metrics, data, cutoff, period.end)
        rows.append(row)
    if search_policy_meta is not None:
        shared["search_policy"] = {
            key: search_policy_meta[key]
            for key in (
                "source",
                "policy_version",
                "linked_rule_ids",
                "active_linked_rules",
                "filtered_linked_rule_ids",
            )
        } | dict(external_write=False, auto_negative_keywords=False)
    return shared | dict(rows=sorted(rows, key=lambda r: -r["spend"]))
