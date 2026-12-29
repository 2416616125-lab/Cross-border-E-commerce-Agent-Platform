"""Read-only business overview and links to authorized work, calculated from the same data."""

from collections.abc import Mapping
from datetime import date
from decimal import Decimal

from jun_commerce.domain.ads_operations import group_and_aggregate_funnel

from .advertising import AdScope, LiveInventory, ad_report
from .reporting import ComputedLine, Period, Row, Shop, profit_report
from .statements import History, statement_report


def effects(current: Row, prior: Row | None) -> Row:
    """Signed impacts on contribution. Disappearing SKUs are handled separately."""
    if current.get("profit") is None or not prior or prior.get("profit") is None:
        return {}
    return dict(
        net=current["net"] - prior["net"],
        cost=prior["cost"] - current["cost"],
        fees=prior["platform"]
        + prior["fulfillment"]
        - current["platform"]
        - current["fulfillment"],
        ad=prior["ad"] - current["ad"],
    )


def _rate(row: Row | None) -> Decimal | None:
    if not row or not row.get("net") or row["profit"] is None:
        return None
    return Decimal(row["profit"]) * 100 / Decimal(row["net"])


def _points(rate: Decimal | None, reference: Decimal | None) -> str | None:
    return f"{rate - reference:+.2f}" if rate is not None and reference is not None else None


def management_report(
    shop: Shop,
    period: Period,
    window: int,
    history: History,
    tasks: list[Row],
    today: date,
    month_snapshots: Mapping[str, list[Row]] | None = None,
    live_inventory: LiveInventory = None,
) -> tuple[Row, list[ComputedLine]]:
    report, lines = profit_report(shop, period, month_snapshots=month_snapshots)
    total, previous = report["total"], report["previous"]
    current = _rate(total)
    cash = statement_report(shop, "", history, [], period=period)
    cash["overdue"] = sum(
        bool(
            i["due"] and i["due"] < today.isoformat() and i["status"] not in ("normal", "verified")
        )
        for i in cash["issues"]
    )
    ads = (
        ad_report(
            shop,
            AdScope(period, shop.currency, window),
            finance=True,
            live_inventory=live_inventory,
        )
        if shop.ads
        else {}
    )
    targets = shop.ads.goals if shop.ads else {}
    target = Decimal(targets["profit_rate_bps"]) / 100 if "profit_rate_bps" in targets else None
    for row in report["products"]:
        row["effects"] = effects(row, row["previous"])
    report.update(
        effects=effects(total, previous),
        rate_change=_points(current, _rate(previous)),
        target=f"{target:.2f}%" if target is not None else None,
        rate_gap=_points(current, target),
        ads=ads,
        cash=cash,
        tasks=tasks,
        due_reviews=sum(
            t["status"] == "observing" and t["due"] <= today.isoformat() for t in tasks
        ),
    )
    return report, lines


def inbox(
    shop: Shop,
    *,
    finance: bool,
    advertising: bool,
    history: History,
    tasks: list[Row],
    actor: str,
    today: date,
    live_inventory: LiveInventory = None,
) -> list[Row]:
    items: list[Row] = []
    dates = dict(start=shop.default.start.isoformat(), end=shop.default.end.isoformat())

    def add(kind: str, count: int, fields: Row, **details: object) -> None:
        if count:
            items.append(
                dict(
                    kind=kind,
                    count=count,
                    store=shop.name,
                    currency=shop.currency,
                    fields=dict(store_id=shop.store_id, **fields),
                    **details,
                )
            )

    if finance:
        profit, _ = profit_report(shop, shop.default)
        for kind in ("loss", "missing"):
            rows = [
                p
                for p in profit["products"]
                if (p["missing"] if kind == "missing" else (p["profit"] or 0) < 0)
            ]
            add(kind, len(rows), dict(**dates, filter=kind))
        for month in sorted({b.month for b in shop.batches}, reverse=True):
            cash = statement_report(shop, month, history, [])
            if cash["count"]:
                add(
                    "settlement",
                    cash["count"],
                    dict(month=month, issue=cash["issues"][0]["key"]),
                    amount=cash["unresolved"],
                    due=cash["due"],
                )
    if advertising:
        for kind, bucket, choices in (
            ("approval", "待我审批", [t for t in tasks if t["can_approve"]]),
            (
                "review",
                "到期复盘",
                [
                    t
                    for t in tasks
                    if t["owner"] == actor
                    and t["status"] == "observing"
                    and t["due"] <= today.isoformat()
                ],
            ),
            (
                "assigned",
                "我的任务",
                [
                    t
                    for t in tasks
                    if t["owner"] == actor and t["status"] in {"new", "approved", "rejected"}
                ],
            ),
        ):
            if choices:
                first = min(choices, key=lambda t: t["due"])
                add(kind, len(choices), dict(filter=bucket, task=first["key"]), due=first["due"])
        if shop.ads:
            groups = {
                (f.currency, f.attribution_window_days)
                for f in shop.ads.facts
                if f.currency and f.attribution_window_days and f.attribution_window_days > 0
            }
            for currency, window in sorted(groups):
                report = ad_report(
                    shop,
                    AdScope(shop.default, currency, window),
                    finance=False,
                    details=False,
                    live_inventory=live_inventory,
                )
                rows = [r for r in report["rows"] if r["ready"] and (r["over"] or 0) > 0]
                if rows:
                    add(
                        "spend",
                        len(rows),
                        dict(
                            **dates,
                            currency=currency,
                            window=window,
                            **(
                                {"sku": rows[0]["sku"], "campaign": rows[0]["campaign"]}
                                if len(rows) == 1
                                else {}
                            ),
                        ),
                    )
    return items


def portfolio_summary(
    shops: list[Shop],
    period: Period,
    *,
    histories: dict[str, History],
    tasks: dict[str, list[Row]],
    supply: dict[str, Row],
    research_summary: Row | None = None,
    service_summary: Row | None = None,
) -> Row:
    """Only project the caller's authorized stores, keeping all monetary groups separate."""
    stores: list[Row] = []
    for shop in shops:
        key = shop.store_id
        work = tasks.get(key, [])
        entry: Row = dict(
            store_id=key,
            name=shop.name,
            currency=shop.currency,
            pending_approvals=sum(t["status"] == "pending" for t in work),
            pending_reviews=sum(t["status"] == "observing" for t in work),
            supply_chain=supply[key],
        )
        stores.append(entry)
        if not shop.covered(period):
            entry["status"] = "outside_coverage"
            continue
        report, _ = profit_report(shop, period)
        cash = statement_report(shop, "", histories.get(key, {}), [], period=period)
        traffic = group_and_aggregate_funnel(
            [f for f in shop.ads.facts if f.store_id == key and period.includes(f.business_date)]
            if shop.ads
            else [],
            observation_cutoff=shop.as_of,
        )
        entry.update(
            status="connected",
            net=report["total"].get("net"),
            profit=report["total"].get("profit"),
            unresolved_count=cash["count"],
            blocked_ads=len(traffic.blocked_records),
            ads=[
                dict(
                    currency=m.group_key.currency,
                    window=m.group_key.attribution_window_days,
                    spend=m.spend.cents,
                    sales=m.attributed_sales.cents,
                    acos=m.acos_display,
                    roas=m.roas_display,
                )
                for m in traffic.groups
            ],
        )
    missing = dict(status="not_connected", note="数据源未接入")
    return dict(
        stores=stores,
        research=missing.copy() if research_summary is None else research_summary,
        service=missing.copy() if service_summary is None else service_summary,
    )
