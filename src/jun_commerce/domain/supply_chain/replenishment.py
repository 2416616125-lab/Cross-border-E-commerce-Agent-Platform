from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from decimal import ROUND_CEILING, Context, Decimal, localcontext

from jun_commerce.domain.shared.evidence import StopReason
from jun_commerce.domain.shared.fx import ExchangeRate, MissingExchangeRateError, USDToCNYConverter
from jun_commerce.domain.shared.money import CurrencyMismatchError, Money

from .models import (
    ApprovalRoute,
    InTransitShipment,
    InventorySnapshot,
    OpenPurchase,
    ReplenishmentCalculation,
    ReplenishmentDecision,
    ReplenishmentDraft,
    ReplenishmentRule,
    ReplenishmentStatus,
    SalesWindow,
)


class InTransitConflictError(ValueError): ...


class NegativeInTransitError(ValueError): ...


def _natural_window(windows: Sequence[SalesWindow]) -> tuple[SalesWindow | None, str | None]:
    natural = [w for w in windows if not w.is_promo]
    if not natural:
        return None, "Missing natural sales window"
    if any(w.window_days <= 0 or min(w.qty_sold, w.qty_cancelled, w.net_qty) < 0 for w in natural):
        return None, "Invalid natural sales window"
    max_days = max(w.window_days for w in natural)
    longest = {w for w in natural if w.window_days == max_days}
    if len(longest) > 1:
        return None, "Conflicting longest natural sales windows"
    selected = longest.pop()
    if selected.net_qty == 0:
        return None, "Zero net sales in longest natural window"
    return selected, None


def _daily_avg(window: SalesWindow) -> Decimal:
    with localcontext(Context(prec=28)):
        return Decimal(window.net_qty) / Decimal(window.window_days)


def select_daily_avg(windows: Sequence[SalesWindow]) -> Decimal | None:
    window, _ = _natural_window(windows)
    return _daily_avg(window) if window is not None else None


def deduct_in_transit(
    shipments: Sequence[InTransitShipment], target_arrival_date: date
) -> tuple[int, tuple[str, ...]]:
    """Validate all records before applying confirmation and arrival filters."""
    if any(shipment.qty < 0 for shipment in shipments):
        raise NegativeInTransitError("Negative in-transit quantity")
    records: dict[str, tuple[int, date, bool]] = {}
    for shipment in shipments:
        record = (shipment.qty, shipment.eta_available, shipment.confirmed)
        if records.setdefault(shipment.shipment_id, record) != record:
            raise InTransitConflictError("Conflicting in-transit shipment records")
    deducted = {
        shipment_id: qty
        for shipment_id, (qty, eta, confirmed) in records.items()
        if confirmed is True and qty > 0 and eta <= target_arrival_date
    }
    return sum(deducted.values()), tuple(sorted(deducted))


def purchase_coverage(
    purchases: Sequence[OpenPurchase],
    deducted_shipments: Sequence[tuple[str, int]],
) -> tuple[int, int]:
    """Return outstanding units and the subset still awaiting approval."""
    # Only reconcile explicit PO references on shipments already deducted from stock.
    # Unrelated shipments can have identical amounts and dates.
    credited = dict(deducted_shipments)
    unique: dict[str, OpenPurchase] = {}
    for order in purchases:
        if unique.setdefault(order.po_id, order) != order:
            raise ValueError("Conflicting records for the same open PO")
    total = pending = 0
    for order in unique.values():
        qty = order.qty
        if order.erp_po_no:
            shipped = credited.pop(order.erp_po_no, 0) + credited.pop(order.po_id, 0)
            qty = max(0, qty - shipped)
        total += qty
        if order.pending_approval:
            pending += qty
    return total, pending


def replenishment_approval_route(
    cargo: Money, low: Decimal, high: Decimal, currency: str, fx: ExchangeRate | None
) -> ApprovalRoute:
    if not isinstance(low, Decimal) or not isinstance(high, Decimal):
        raise TypeError("Expected Decimal approval thresholds")
    if not low.is_finite() or not high.is_finite() or not 0 < low < high:
        raise ValueError("Invalid approval thresholds")
    value = cargo.amount_decimal
    if cargo.currency != currency:
        if {cargo.currency, currency} != {"USD", "CNY"}:
            raise CurrencyMismatchError("Unsupported currency pair")
        _, value = USDToCNYConverter().convert(cargo, fx)
    if value < low:
        return ApprovalRoute.AUTO
    if value <= high:
        return ApprovalRoute.APPROVAL
    return ApprovalRoute.MULTI_APPROVAL


def evaluate_replenishment(
    *,
    sku_key: str,
    as_of: date,
    idempotency_key: str,
    sales_windows: Sequence[SalesWindow],
    inventory: InventorySnapshot | None,
    rule: ReplenishmentRule | None,
    shipments: Sequence[InTransitShipment] = (),
    open_purchases: Sequence[OpenPurchase] = (),
    existing_draft: ReplenishmentDraft | None = None,
    low_threshold: Decimal = Decimal("10000"),
    high_threshold: Decimal = Decimal("500000"),
    policy_currency: str = "CNY",
    fx: ExchangeRate | None = None,
) -> ReplenishmentDecision:
    if type(as_of) is not date:
        raise TypeError("Expected plain date for as_of")
    if not sku_key.strip() or not idempotency_key.strip():
        raise ValueError("SKU and idempotency key required")
    ids: tuple[str, ...] = ()
    calculation: ReplenishmentCalculation | None = None

    def stop(reason: StopReason, message: str) -> ReplenishmentDecision:
        return ReplenishmentDecision(
            sku_key,
            as_of,
            idempotency_key,
            ReplenishmentStatus.STOP,
            inventory,
            calculation,
            None,
            stop_reason=reason,
            stop_message=message,
            deducted_shipment_ids=ids,
        )

    window, error = _natural_window(sales_windows)
    if window is None or rule is None:
        return stop(StopReason.MISSING_SALES, error or "Missing replenishment rule")
    if inventory is None or inventory.has_negative_inventory:
        return stop(StopReason.NEGATIVE_INVENTORY, "Missing or negative inventory")

    arrival = as_of + timedelta(days=rule.lead_time_days)
    try:
        transit, ids = deduct_in_transit(shipments, arrival)
    except NegativeInTransitError as exc:
        return stop(StopReason.NEGATIVE_INVENTORY, str(exc))
    except InTransitConflictError as exc:
        return stop(StopReason.RULE_CONFLICT, str(exc))

    # Multiply before dividing so a repeating daily average cannot add a spurious carton.
    demand = window.net_qty * (rule.lead_time_days + rule.safety_days)
    stock = inventory.on_hand + inventory.fba + transit
    days = window.window_days
    shortfall = max(0, demand - stock * days)
    matched = set(ids)
    open_qty, pending_qty = purchase_coverage(
        open_purchases, [(s.shipment_id, s.qty) for s in shipments if s.shipment_id in matched]
    )
    uncovered = max(0, shortfall - open_qty * days)
    if rule.carton <= 0:
        return stop(StopReason.INVALID_CARTON, "Carton size must be positive")

    daily_avg = _daily_avg(window)
    base = max(uncovered, rule.moq * days)
    with localcontext(Context(prec=max(28, len(str(max(demand, base))) + 2))):
        target = Decimal(demand) / Decimal(days)
        gap = Decimal(shortfall) / Decimal(days)
        qty = 0
        if uncovered:
            cartons = Decimal(base) / Decimal(days * rule.carton)
            qty = int(cartons.to_integral_value(rounding=ROUND_CEILING)) * rule.carton

    cargo = rule.unit_cost.multiply(qty)
    calculation = ReplenishmentCalculation(
        daily_avg, arrival, target, transit, gap, qty, cargo, open_qty, pending_qty
    )
    reused = False
    if existing_draft is not None and existing_draft.idempotency_key == idempotency_key:
        if not existing_draft.matches(sku_key, qty, cargo):
            return stop(
                StopReason.IDEMPOTENCY_CONFLICT, "Draft SKU, quantity or cargo value differs"
            )
        reused = True
    if cargo > rule.budget:
        return stop(StopReason.BUDGET_CONFLICT, "Cargo value exceeds budget")
    try:
        route = replenishment_approval_route(
            cargo, low_threshold, high_threshold, policy_currency, fx
        )
    except (MissingExchangeRateError, CurrencyMismatchError):
        return stop(StopReason.MISSING_FX, "Missing or unsupported policy exchange rate")
    return ReplenishmentDecision(
        sku_key,
        as_of,
        idempotency_key,
        ReplenishmentStatus.OK,
        inventory,
        calculation,
        route,
        reused_draft=reused,
        deducted_shipment_ids=ids,
    )
