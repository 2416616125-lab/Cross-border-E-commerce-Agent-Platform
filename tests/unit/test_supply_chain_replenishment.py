from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from itertools import permutations

import pytest

from jun_commerce.domain.shared import ExchangeRate, Money, PolicyVersion, RiskLevel, StopReason
from jun_commerce.domain.supply_chain import InTransitConflictError
from jun_commerce.domain.supply_chain.models import (
    ApprovalRoute,
    InTransitShipment,
    InventorySnapshot,
    OpenPurchase,
    ReplenishmentDraft,
    ReplenishmentRule,
    ReplenishmentStatus,
    SalesWindow,
    WarehouseStockBalance,
)
from jun_commerce.domain.supply_chain.replenishment import (
    NegativeInTransitError,
    deduct_in_transit,
    evaluate_replenishment,
    select_daily_avg,
)

AS_OF = date(2026, 3, 31)
SKU = "TEE-RD-S"
ARRIVAL = date(2026, 4, 20)
RULE = ReplenishmentRule(
    20, 14, 24, 24, Money.from_str("39", "CNY"), Money.from_str("10000", "CNY")
)
STOCK = InventorySnapshot(15, 70, 90, 114)


def decide(**changes):
    inputs = dict(
        sku_key=SKU,
        as_of=AS_OF,
        idempotency_key="key",
        sales_windows=[SalesWindow(30, 125, 5)],
        inventory=STOCK,
        rule=RULE,
    )
    return evaluate_replenishment(**(inputs | changes))


def assert_stop(result, reason):
    assert result.status is ReplenishmentStatus.STOP
    assert result.stop_reason is reason
    assert result.stop_message
    assert result.approval_route is None
    assert not result.reused_draft


def test_acc_011():
    result = decide(
        sales_windows=[SalesWindow(30, 300)],
        inventory=InventorySnapshot(70, 40),
        rule=replace(RULE, unit_cost=Money.from_str("20", "CNY")),
    )
    assert result.calculation.net_gap == 230
    assert result.calculation.suggested_qty == 240
    assert result.calculation.cargo_value == Money.from_str("4800", "CNY")
    assert result.approval_route is ApprovalRoute.AUTO


def test_tee_reconciliation():
    stock = InventorySnapshot.from_scope_balances(
        WarehouseStockBalance("local", 15, 55, 10, 14),
        WarehouseStockBalance("fba", 70, 120, 60, 30),
    )
    assert stock == STOCK
    result = decide(
        inventory=stock,
        sales_windows=[
            SalesWindow(14, 300),
            SalesWindow(30, 125, 5),
            SalesWindow(7, 140),
            SalesWindow(60, 3000, is_promo=True),
        ],
    )
    assert result.status is ReplenishmentStatus.OK
    assert result.approval_route is ApprovalRoute.AUTO
    calc = result.calculation
    assert calc.daily_avg == Decimal("4")
    assert calc.target_arrival_date == ARRIVAL
    assert calc.target_qty == 136
    assert calc.effective_in_transit == 0
    assert calc.net_gap == 51
    assert calc.suggested_qty == 72
    assert calc.cargo_value == Money.from_str("2808", "CNY")
    summary = result.to_summary_dict()
    assert summary["inventory"]["reserved"] == 90
    assert summary["inventory"]["unavailable"] == 114
    assert summary["calculation"]["cargo_value"] == {"cents": 280800, "currency": "CNY"}
    assert summary["approval_route"] == "auto"


@pytest.mark.parametrize(
    ("pending", "remaining", "suggested"), [(24, 27, 48), (48, 3, 24), (51, 0, 0), (72, 0, 0)]
)
def test_pending_purchases_reduce_demand_before_moq_and_carton(pending, remaining, suggested):
    calc = decide(open_purchases=[OpenPurchase("pending", pending, True)]).calculation
    assert calc.net_gap == 51 and calc.effective_in_transit == 0
    assert calc.open_purchase_qty == calc.pending_approval_qty == pending
    assert calc.remaining_gap == remaining and calc.suggested_qty == suggested
    assert calc.cargo_value == RULE.unit_cost.multiply(suggested)


def test_confirmed_shipment_and_its_order_do_not_cover_the_same_units_twice():
    shipment = InTransitShipment("ERP-1", 24, ARRIVAL, True)
    order = OpenPurchase("po", 24, False, "ERP-1")
    result = decide(shipments=[shipment, shipment], open_purchases=[order])
    calc = result.calculation
    assert calc.effective_in_transit == 24 and result.deducted_shipment_ids == ("ERP-1",)
    assert calc.open_purchase_qty == 0 and calc.remaining_gap == calc.net_gap == 27
    assert calc.suggested_qty == 48


def test_only_matched_receipts_offset_a_purchase_and_each_po_counts_once():
    order = OpenPurchase("po", 24, False, "ERP-1")
    approved = OpenPurchase("other", 5, False)
    pending = OpenPurchase("pending", 10, True)
    shipments = [
        InTransitShipment("ERP-1", 12, ARRIVAL, True),
        InTransitShipment("unrelated", 6, ARRIVAL, True),
    ]
    result = decide(shipments=shipments, open_purchases=[order, approved, pending, pending])
    calc = result.calculation
    assert calc.net_gap == 33 and calc.effective_in_transit == 18
    assert calc.open_purchase_qty == 27 and calc.pending_approval_qty == 10
    assert calc.remaining_gap == 6 and calc.suggested_qty == 24
    with pytest.raises(ValueError, match="same open PO"):
        decide(open_purchases=[pending, replace(pending, qty=20)])


def test_stock_fallback():
    local = WarehouseStockBalance("local", quantity=7)
    fba = WarehouseStockBalance("fba", available=0, quantity=9)
    assert InventorySnapshot.from_scope_balances(local, fba) == InventorySnapshot(7, 0, 9)
    with pytest.raises(ValueError):
        WarehouseStockBalance("local")
    with pytest.raises(ValueError):
        InventorySnapshot.from_scope_balances(fba, local)


@pytest.mark.parametrize(("stock", "expected"), [(136, 0), (200, 0), (135, 48)])
def test_moq_only_for_positive_gap(stock, expected):
    result = decide(inventory=InventorySnapshot(stock, 0), rule=replace(RULE, moq=25))
    assert result.calculation.net_gap == max(0, 136 - stock)
    assert result.calculation.suggested_qty == expected


@pytest.mark.parametrize(("sold", "days", "expected"), [(7, 10, 24), (71, 100, 48), (5, 3, 72)])
def test_fractional_daily_average(sold, days, expected):
    windows = [SalesWindow(days, sold)]
    result = decide(
        sales_windows=windows,
        inventory=InventorySnapshot(0, 0),
        rule=replace(RULE, moq=0),
    )
    assert result.calculation.daily_avg == select_daily_avg(windows) == Decimal(sold) / days
    assert result.calculation.suggested_qty == expected


def test_repeating_average_on_exact_carton_boundary():
    result = decide(
        sales_windows=[SalesWindow(3, 5)],
        inventory=InventorySnapshot(0, 0),
        rule=replace(RULE, safety_days=52),
    )
    assert result.calculation.target_qty == 120
    assert result.calculation.suggested_qty == 120


def assert_masked_negative(local, fba):
    stock = InventorySnapshot.from_scope_balances(local, fba)
    assert min(stock.on_hand, stock.fba, stock.reserved, stock.unavailable) >= 0
    assert stock.has_negative_source and stock.has_negative_inventory
    result = decide(inventory=stock)
    assert_stop(result, StopReason.NEGATIVE_INVENTORY)
    assert result.calculation is None
    assert set(result.to_summary_dict()["inventory"]) == {
        "on_hand",
        "fba",
        "reserved",
        "unavailable",
        "snapshot_at",
    }


def test_negative_quantity_masked_by_other_scope():
    assert_masked_negative(
        WarehouseStockBalance("local", available=0, quantity=-1),
        WarehouseStockBalance("fba", available=5, quantity=10),
    )


@pytest.mark.parametrize("field", ["defective", "unavailable_other"])
def test_negative_defective_masked_by_other_scope(field):
    assert_masked_negative(
        WarehouseStockBalance("local", quantity=5, defective=10),
        WarehouseStockBalance("fba", quantity=5, **{field: -1}),
    )


def test_available_exceeds_quantity_stops():
    assert_masked_negative(
        WarehouseStockBalance("local", available=5, quantity=10),
        WarehouseStockBalance("fba", available=6, quantity=5),
    )


def test_negative_source_flag_requires_bool():
    with pytest.raises(TypeError):
        replace(STOCK, has_negative_source=1)
    assert WarehouseStockBalance("local", available=-1).has_negative_values


def test_transit_cutoff_and_identical_duplicates():
    shipment = InTransitShipment("A", 10, ARRIVAL, True)
    result = decide(
        shipments=[
            InTransitShipment("D", 5, AS_OF, True),
            shipment,
            replace(shipment),
            InTransitShipment("B", 30, ARRIVAL, False),
            InTransitShipment("C", 40, ARRIVAL + timedelta(days=1), True),
            InTransitShipment("E", 0, ARRIVAL, True),
        ]
    )
    assert result.deducted_shipment_ids == ("A", "D")
    assert result.calculation.effective_in_transit == 15
    assert result.calculation.net_gap == 36


def assert_shipment_conflict(**changes):
    shipment = InTransitShipment("A", 10, ARRIVAL, True)
    records = (shipment, replace(shipment, **changes), replace(shipment, shipment_id="B"))
    expected = decide(shipments=records)
    assert_stop(expected, StopReason.RULE_CONFLICT)
    assert expected.stop_message == "Conflicting in-transit shipment records"
    assert expected.calculation is None and expected.deducted_shipment_ids == ()
    for order in permutations(records):
        with pytest.raises(InTransitConflictError):
            deduct_in_transit(order, ARRIVAL)
        assert decide(shipments=order) == expected


def test_conflicting_shipment_qty_permutation():
    assert_shipment_conflict(qty=40)


def test_conflicting_shipment_confirmation():
    assert_shipment_conflict(confirmed=False)


def test_conflicting_shipment_eta():
    assert_shipment_conflict(eta_available=ARRIVAL + timedelta(days=1))


def test_negative_transit_precedes_shipment_conflicts():
    shipment = InTransitShipment("A", 10, ARRIVAL, True)
    for order in permutations((shipment, replace(shipment, qty=11), replace(shipment, qty=-1))):
        with pytest.raises(NegativeInTransitError):
            deduct_in_transit(order, ARRIVAL)
        assert_stop(decide(shipments=order), StopReason.NEGATIVE_INVENTORY)


@pytest.mark.parametrize("other", [SalesWindow(30, 121), SalesWindow(30, 125, 5)])
def test_equal_length_conflicting_sales_windows(other):
    windows = (SalesWindow(30, 120), other, SalesWindow(7, 20))
    expected = decide(sales_windows=windows)
    assert_stop(expected, StopReason.MISSING_SALES)
    assert "Conflicting" in expected.stop_message
    for order in permutations(windows):
        assert select_daily_avg(order) is None
        assert decide(sales_windows=order) == expected


def test_sales_window_permutation_invariance():
    windows = (
        SalesWindow(7, 20),
        SalesWindow(7, 25),
        SalesWindow(30, 120),
        SalesWindow(60, 900, is_promo=True),
    )
    expected = decide()
    for order in permutations(windows):
        assert select_daily_avg(order) == Decimal(4)
        assert decide(sales_windows=order) == expected


def test_identical_sales_windows_deduplicate():
    window = SalesWindow(30, 125, 5)
    assert decide(sales_windows=[window, replace(window)]) == decide()


@pytest.mark.parametrize("short", [SalesWindow(7, 0), SalesWindow(7, 5, 5)])
def test_zero_short_window_does_not_block_valid_long_window(short):
    for order in permutations((short, SalesWindow(30, 120))):
        assert select_daily_avg(order) == Decimal(4)
        assert decide(sales_windows=order) == decide()


@pytest.mark.parametrize(
    "windows",
    [
        [],
        [SalesWindow(30, 1, is_promo=True)],
        [SalesWindow(0, 5)],
        [SalesWindow(-1, 5)],
        [SalesWindow(7, -1)],
        [SalesWindow(7, 5, -1)],
        [SalesWindow(7, 5, 5)],
        [SalesWindow(30, 0), SalesWindow(7, 20)],
        [SalesWindow(30, 120), SalesWindow(7, 2, 3)],
    ],
)
def test_missing_sales(windows):
    assert_stop(decide(sales_windows=windows), StopReason.MISSING_SALES)


def test_missing_inputs():
    assert_stop(decide(rule=None), StopReason.MISSING_SALES)
    assert_stop(decide(inventory=None), StopReason.NEGATIVE_INVENTORY)
    assert_stop(
        decide(shipments=[InTransitShipment("A", -1, ARRIVAL, False)]),
        StopReason.NEGATIVE_INVENTORY,
    )


@pytest.mark.parametrize("field", ["on_hand", "fba", "reserved", "unavailable"])
def test_negative_inventory(field):
    assert_stop(decide(inventory=replace(STOCK, **{field: -1})), StopReason.NEGATIVE_INVENTORY)


@pytest.mark.parametrize("carton", [0, -2])
@pytest.mark.parametrize("stock", [STOCK, InventorySnapshot(200, 0)])
def test_invalid_carton(carton, stock):
    result = decide(rule=replace(RULE, carton=carton), inventory=stock)
    assert_stop(result, StopReason.INVALID_CARTON)
    assert result.calculation is None


def test_budget_does_not_reduce_order():
    result = decide(rule=replace(RULE, budget=Money(280799, "CNY")))
    assert_stop(result, StopReason.BUDGET_CONFLICT)
    assert result.calculation.suggested_qty == 72
    assert result.calculation.cargo_value == Money(280800, "CNY")


def test_draft_identity():
    draft = ReplenishmentDraft("key", SKU, AS_OF, 72, Money(280800, "CNY"), ApprovalRoute.AUTO)
    result = decide(existing_draft=draft)
    assert result.reused_draft and result.status is ReplenishmentStatus.OK
    assert not decide(existing_draft=replace(draft, idempotency_key="other")).reused_draft
    for conflict in (replace(draft, suggested_qty=48), replace(draft, sku_key="other")):
        assert_stop(decide(existing_draft=conflict), StopReason.IDEMPOTENCY_CONFLICT)


def one_unit(cost, **kwargs):
    return decide(
        rule=ReplenishmentRule(1, 0, 1, 1, cost, cost),
        inventory=InventorySnapshot(0, 0),
        sales_windows=[SalesWindow(1, 1)],
        **kwargs,
    )


@pytest.mark.parametrize(
    ("amount", "route"),
    [
        ("9999.99", ApprovalRoute.AUTO),
        ("10000.00", ApprovalRoute.APPROVAL),
        ("500000.00", ApprovalRoute.APPROVAL),
        ("500000.01", ApprovalRoute.MULTI_APPROVAL),
    ],
)
def test_route_at_exact_budget(amount, route):
    assert one_unit(Money.from_str(amount, "CNY")).approval_route is route


def test_fx_before_rounding():
    cost = Money.from_str("1500", "USD")
    assert_stop(one_unit(cost), StopReason.MISSING_FX)
    fx = ExchangeRate.create("6.666666", AS_OF, "fixture")
    assert one_unit(cost, fx=fx).approval_route is ApprovalRoute.AUTO


@pytest.mark.parametrize("bad", [True, 1.0])
def test_numeric_types(bad):
    for factory in (
        lambda: SalesWindow(7, bad),
        lambda: InventorySnapshot(1, bad),
        lambda: WarehouseStockBalance("local", available=bad),
        lambda: InTransitShipment("A", bad, ARRIVAL, True),
        lambda: replace(RULE, carton=bad),
        lambda: replace(RULE, unit_cost=bad),
        lambda: decide(low_threshold=bad),
    ):
        with pytest.raises(TypeError):
            factory()


@pytest.mark.parametrize(
    "changes",
    [
        {"lead_time_days": -1},
        {"safety_days": -1},
        {"moq": -1},
        {"budget": Money(-1, "CNY")},
        {"unit_cost": Money(-1, "CNY")},
        {"budget": Money(5, "USD")},
    ],
)
def test_invalid_rule(changes):
    with pytest.raises(ValueError):
        replace(RULE, **changes)


@pytest.mark.parametrize(("low", "high"), [(0, 10), (10, 10), (11, 10)])
def test_invalid_approval_thresholds(low, high):
    with pytest.raises(ValueError):
        decide(low_threshold=Decimal(low), high_threshold=Decimal(high))


@pytest.mark.parametrize("cents", [99, 100, 200, 201])
def test_route_matches_policy(cents):
    policy = PolicyVersion("custom", Decimal(1), Decimal(2))
    cost = Money(cents, "CNY")
    result = one_unit(
        cost, low_threshold=policy.low_threshold, high_threshold=policy.high_threshold
    )
    routes = {
        RiskLevel.LOW: ApprovalRoute.AUTO,
        RiskLevel.MEDIUM: ApprovalRoute.APPROVAL,
        RiskLevel.HIGH: ApprovalRoute.MULTI_APPROVAL,
    }
    assert result.approval_route is routes[policy.assess_risk(cost)]


@pytest.mark.parametrize("bad", [datetime(2026, 3, 31), "2026-03-31", None])
def test_plain_dates_only(bad):
    with pytest.raises(TypeError, match="Expected plain date for as_of"):
        evaluate_replenishment(
            sku_key=SKU,
            as_of=bad,
            idempotency_key="key",
            sales_windows=(),
            inventory=None,
            rule=None,
        )
    with pytest.raises(TypeError):
        InTransitShipment("A", 1, bad, True)
    with pytest.raises(TypeError):
        ReplenishmentDraft("key", SKU, bad, 1, RULE.unit_cost, ApprovalRoute.AUTO)
    if bad is not None:
        with pytest.raises(TypeError):
            replace(RULE, season_end=bad)
    else:
        assert replace(RULE, season_end=None).season_end is None
