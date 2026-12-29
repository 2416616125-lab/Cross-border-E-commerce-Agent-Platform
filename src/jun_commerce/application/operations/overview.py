"""Read-only business overview and links to authorized work, calculated from the same data."""

from collections.abc import Mapping
from datetime import date
from decimal import Decimal

from .advertising import AdScope, ad_report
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
    ads = ad_report(shop, AdScope(period, shop.currency, window), finance=True) if shop.ads else {}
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
                    shop, AdScope(shop.default, currency, window), finance=False, details=False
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
