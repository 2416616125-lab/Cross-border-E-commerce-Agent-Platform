"""Store-scoped contribution reporting. Money crosses this boundary in integer cents."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from jun_commerce.domain.ads_operations import AdTrafficFact, BusinessModel, SearchTermReviewPolicy
from jun_commerce.domain.profit_reconciliation import (
    OrderEconomicRecord,
    ProfitBridgeResult,
    ReconciliationFeeRatePort,
    ReconciliationLine,
    compute_multi_sku_contribution,
    compute_profit_bridge,
)
from jun_commerce.domain.shared import ExchangeRate, Money, format_percentage, safe_ratio

Row = dict[str, Any]


@dataclass(frozen=True)
class OrderLine:
    key: str
    quantity: int | None
    record: OrderEconomicRecord
    refund_evidence: Row | None = None
    allocations: tuple[Row, ...] = ()

    @property
    def sku(self) -> str:
        return self.record.sku_key


@dataclass(frozen=True)
class SharedFee:
    reference: str
    field: str
    amount: Money
    basis: str
    weights: dict[str, int]


def allocate(lines: list[OrderLine], fees: Sequence[SharedFee]) -> tuple[OrderLine, ...]:
    """Distribute whole cents before filtering. Equal remainders break by stable line ID."""
    originals = {line.key: line for line in lines}
    result = originals.copy()
    seen = set()
    for fee in fees:
        if fee.reference in seen or not fee.weights or fee.weights.keys() - originals.keys():
            raise ValueError("duplicate or unbound shared fee")
        seen.add(fee.reference)
        total = sum(fee.weights.values())
        parts = {key: divmod(fee.amount.cents * w, total) for key, w in fee.weights.items()}
        extra = fee.amount.cents - sum(cents for cents, _ in parts.values())
        for index, key in enumerate(sorted(parts, key=lambda k: (-parts[k][1], k))):
            if getattr(originals[key].record, fee.field) is not None:
                raise ValueError("already allocated by source")
            row = result[key]
            previous = getattr(row.record, fee.field)
            share = parts[key][0] + int(index < extra)
            value = Money(share + (previous.cents if previous else 0), fee.amount.currency)
            detail = dict(
                reference=fee.reference,
                basis=fee.basis,
                field=fee.field,
                amount=share,
                weight=fee.weights[key],
                total_weight=total,
                total=fee.amount.cents,
            )
            result[key] = replace(
                row,
                record=replace(
                    row.record,
                    ad_fee=value if fee.field == "ad_fee" else row.record.ad_fee,
                    platform_fee=value if fee.field == "platform_fee" else row.record.platform_fee,
                    fulfillment_fee=(
                        value if fee.field == "fulfillment_fee" else row.record.fulfillment_fee
                    ),
                ),
                allocations=(*row.allocations, detail),
            )
    return tuple(result.values())


@dataclass(frozen=True)
class Period:
    start: date
    end: date

    def __post_init__(self) -> None:
        if self.start > self.end or self.start.year < 2 or self.end.year > 9998:
            raise ValueError("invalid reporting period")

    def includes(self, day: date) -> bool:
        return self.start <= day <= self.end

    def previous(self) -> "Period":
        days = self.end - self.start + timedelta(days=1)
        return Period(self.start - days, self.end - days)


@dataclass(frozen=True)
class Settlement:
    key: str
    period: Period
    expected: tuple[ReconciliationLine, ...]
    actual: tuple[ReconciliationLine, ...]
    bank: tuple[tuple[str, date, int], ...]
    due: date | None
    deadlines: dict[str, date]

    @property
    def month(self) -> str:
        return self.period.end.strftime("%Y-%m")


@dataclass(frozen=True)
class ProductPlan:
    mode: BusinessModel
    goal: str
    inventory: int
    daily_units: Decimal
    incoming: int
    eta: date | None


@dataclass(frozen=True)
class Traffic:
    facts: tuple[AdTrafficFact, ...]
    brand_terms: tuple[str, ...]
    expected: tuple[str, ...]
    plans: dict[str, ProductPlan]
    goals: dict[str, int]
    policy: SearchTermReviewPolicy | None = None
    incompatible_attributes_by_sku: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def policy_for(self, sku: str) -> SearchTermReviewPolicy | None:
        attributes = self.incompatible_attributes_by_sku.get(sku, ())
        if not self.policy or not attributes:
            return self.policy
        return replace(
            self.policy, incompatible_attributes=self.policy.incompatible_attributes + attributes
        )


@dataclass(frozen=True)
class Shop:
    store_id: str
    name: str
    currency: str
    version: str
    as_of: date
    default: Period
    coverage: Period
    products: dict[str, str]
    lines: tuple[OrderLine, ...]
    access: tuple[str, ...]
    batches: tuple[Settlement, ...] = ()
    rates: ReconciliationFeeRatePort | None = None
    ads: Traffic | None = None
    approval_fx: ExchangeRate | None = None

    def covered(self, period: Period) -> bool:
        return self.coverage.includes(period.start) and self.coverage.includes(period.end)

    def select(
        self, period: Period, skus: Sequence[str] = (), orders: Sequence[str] = ()
    ) -> list[OrderLine]:
        sku_filter, order_filter = set(skus), set(orders)
        return [
            line
            for line in self.lines
            if period.includes(line.record.business_date)
            and (not sku_filter or line.sku in sku_filter)
            and (not order_filter or line.record.order_no in order_filter)
        ]


def cents(amount: Money | None) -> int | None:
    return amount.cents if amount is not None else None


def _sum(values: Sequence[Money | None]) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(value.cents for value in values if value is not None)


def difference(current: int | None, previous: int | None) -> int | None:
    return None if current is None or previous is None else current - previous


@dataclass(frozen=True)
class ComputedLine:
    line: OrderLine
    bridge: ProfitBridgeResult


def calculate(lines: Sequence[OrderLine]) -> list[ComputedLine]:
    return [ComputedLine(line, compute_profit_bridge(line.record)) for line in lines]


def totals(rows: Sequence[ComputedLine]) -> Row:
    if not rows:
        return {}
    bridges = [r.bridge for r in rows]
    result = compute_multi_sku_contribution(bridges)
    if not result.currency or not result.caliber_version:
        raise ValueError("incompatible portfolio")
    units = [r.line.quantity for r in rows]
    return {
        "orders": len({b.order_no for b in bridges}),
        "units": sum(n for n in units if n is not None) if None not in units else None,
        "net": cents(result.total_net_sales),
        "profit": cents(result.total_contribution_profit),
        "rate": result.contribution_rate_display if result.contribution_rate is not None else None,
        "gross": _sum([b.gross_sales for b in bridges]),
        "discount": _sum([b.discount for b in bridges]),
        "refund": _sum([b.refund for b in bridges]),
        "cost": cents(getattr(result, "cogs_converted", None) or getattr(result, "cogs_usd", None)),
        "platform": _sum([b.platform_fee for b in bridges]),
        "fulfillment": _sum([b.fulfillment_fee for b in bridges]),
        "ad": _sum([b.ad_fee for b in bridges]),
        "settled": _sum([r.line.record.settlement_amount for r in rows]),
        "covered_net": sum(b.net_sales.cents for b in bridges if b.contribution_profit is not None),
        "missing": sorted({b.order_no for b in bridges if b.contribution_profit is None}),
        "reason": result.missing_or_blocked_reason,
    }


def totals_by_sku(rows: Sequence[ComputedLine]) -> dict[str, Row]:
    groups: dict[str, list[ComputedLine]] = defaultdict(list)
    for row in rows:
        groups[row.line.sku].append(row)
    return {sku: totals(group) for sku, group in groups.items()}


def _sales_change(row: Row, prior: Row) -> Row | None:
    """Value the volume change at the previous gross unit price for the same SKU."""
    if not row.get("units") or not prior.get("units"):
        return None
    unit_delta = row["units"] - prior["units"]
    volume = Decimal(prior["gross"] * unit_delta) / prior["units"]
    units = int(volume.to_integral_value(rounding=ROUND_HALF_UP))
    # The residual includes the last cent of rounding, so the components always reconcile.
    return dict(
        units=units,
        price=row["gross"] - prior["gross"] - units,
        discount=prior["discount"] - row["discount"],
        refund=prior["refund"] - row["refund"],
    )


def _adjustments(
    period: Period, currency: str, total: Row, snapshots: Mapping[str, list[Row]]
) -> Row:
    items: list[Row] = []
    seen: set[str] = set()
    for month, events in sorted(snapshots.items()):
        overlaps = period.start.isoformat()[:7] <= month <= period.end.isoformat()[:7]
        events = [event for event in events if event.get("currency", "USD") == currency]
        locked = any(event["action"] == "lock" for event in events)
        for event in events:
            ref = event.get("reference")
            if (
                event["action"] not in ("save", "lock")
                or not event.get("delta")
                or not ref
                or ref in seen
            ):
                continue
            effective = event.get("effective")
            if not overlaps and not (effective and period.includes(date.fromisoformat(effective))):
                continue
            seen.add(ref)
            items.append(
                dict(
                    month=month,
                    reference=ref,
                    kind=event["kind"],
                    delta=event["delta"],
                    effective=effective,
                    locked=locked,
                )
            )
    delta = sum(item["delta"] for item in items)
    profit = total.get("profit")
    adjusted = profit + delta if profit is not None else None
    rate = total.get("rate")
    if delta and adjusted is not None and total["net"] > 0:
        rate = format_percentage(safe_ratio(adjusted, total["net"]), 2)
    return dict(delta=delta, adjusted_profit=adjusted, adjusted_rate=rate, items=items)


def profit_report(
    shop: Shop,
    period: Period,
    skus: Sequence[str] = (),
    orders: Sequence[str] = (),
    selection: str = "all",
    month_snapshots: Mapping[str, list[Row]] | None = None,
) -> tuple[Row, list[ComputedLine]]:
    current = calculate(shop.select(period, skus, orders))
    unmatched = sorted(set(orders) - {r.line.record.order_no for r in current})
    if unmatched:
        current = []
    products = totals_by_sku(current)
    if selection != "all":
        keep = {
            sku
            for sku, p in products.items()
            if (selection == "loss" and p["profit"] is not None and p["profit"] < 0)
            or (selection == "missing" and p["missing"])
        }
        current = [r for r in current if r.line.sku in keep]
        products = {k: v for k, v in products.items() if k in keep}
    compare = not orders and shop.covered(period) and shop.covered(period.previous())
    prior = calculate(shop.select(period.previous(), skus)) if compare else []
    if selection != "all":
        prior = [r for r in prior if r.line.sku in products]
    previous = totals(prior) or None
    baseline = totals_by_sku(prior)
    total = totals(current)
    adjustments = _adjustments(period, shop.currency, total, month_snapshots or {})
    if total:
        total.update(
            adjustment_delta=adjustments["delta"], adjusted_profit=adjustments["adjusted_profit"]
        )
        total["delta"] = difference(total["profit"], previous.get("profit") if previous else None)
    for sku, row in products.items():
        last = baseline.get(sku, {})
        row.update(
            sku=sku,
            name=shop.products.get(sku, sku),
            previous=last or None,
            sales_change=_sales_change(row, last),
            delta=difference(row["profit"], last.get("profit")),
        )
    return {
        "total": total,
        "month_end_adjustments": adjustments,
        "previous": previous,
        "products": list(products.values()),
        "prior_only": [dict(sku=k, **v) for k, v in baseline.items() if k not in products],
        "unmatched_orders": unmatched,
        "complete_period": shop.covered(period),
    }, current
