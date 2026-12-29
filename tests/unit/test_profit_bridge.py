from __future__ import annotations

from dataclasses import replace
from datetime import date
from decimal import Decimal
from unittest import TestCase

from jun_commerce.domain.profit_reconciliation import (
    CaliberType,
    DeductionScopeItem,
    DeductionScopeTable,
    DeductionStatus,
    OrderEconomicRecord,
    analyze_caliber_penetration,
    compute_multi_sku_contribution,
    compute_profit_bridge,
    convert_cny_cost_to_usd,
    meets_contribution_rate_threshold,
    summarize_four_calibers,
)
from jun_commerce.domain.shared import (
    CurrencyMismatchError,
    ExchangeRate,
    MissingExchangeRateError,
    Money,
    StopReason,
)

DAY = date(2026, 1, 1)
FX = ExchangeRate.create("7", DAY, "historical")
CNY = Money(140000, "CNY")


def usd(cents: int) -> Money:
    return Money(cents, "USD")


ORDER = OrderEconomicRecord(
    order_no="O1",
    store_id="S1",
    sku_key="SKU1",
    business_date=DAY,
    as_of=date(2026, 1, 31),
    caliber_version="v2",
    source_system="ledger",
    gross_sales=usd(100000),
    discount=usd(5000),
    refund=usd(10000),
    cogs_usd=usd(20000),
    platform_fee=usd(12000),
    fulfillment_fee=usd(8000),
    ad_fee=usd(15000),
    cash_received=usd(92000),
    settlement_amount=usd(61000),
)


class TestProfitBridge(TestCase):
    def test_local_cost_is_scoped_to_sales_currency(self):
        for invalid in (Money(1, "EUR"), usd(-1)):
            with self.assertRaises(ValueError):
                replace(ORDER, cogs_local=invalid)
        local = replace(ORDER, cogs_local=ORDER.cogs_usd, cogs_usd=None)
        bridge = compute_profit_bridge(local)
        self.assertEqual(bridge.cogs_converted, ORDER.cogs_usd)
        self.assertEqual(bridge.cogs_usd, ORDER.cogs_usd)
        summarize_four_calibers(local, bridge=bridge)

    def test_eur_exact_cost(self):
        zero = Money(0, "EUR")
        fx = ExchangeRate.create(3, DAY, "bank", "EUR", "CNY")
        order = OrderEconomicRecord(
            "O",
            "S",
            "A",
            DAY,
            DAY,
            Money(100, "EUR"),
            zero,
            zero,
            platform_fee=zero,
            fulfillment_fee=zero,
            ad_fee=zero,
            cogs_cny=Money(226, "CNY"),
            fx_rate=fx,
        )
        bridge = compute_profit_bridge(order)
        self.assertEqual(bridge.fx_metadata.direction, "1 EUR = 3 CNY")
        self.assertEqual(bridge.exact_cost_cents_ratio, (226, 3))
        self.assertEqual(bridge.cogs_converted, Money(75, "EUR"))
        self.assertIsNone(bridge.cogs_usd)
        self.assertFalse(meets_contribution_rate_threshold(bridge, Decimal("0.25")))
        other = compute_profit_bridge(replace(order, sku_key="B"))
        summary = compute_multi_sku_contribution([bridge, other])
        self.assertEqual(summary.cogs_converted, Money(151, "EUR"))
        self.assertIsNone(summary.cogs_usd)
        mixed = compute_multi_sku_contribution([bridge, compute_profit_bridge(ORDER)])
        self.assertIn("跨币种不可合并", mixed.missing_or_blocked_reason)
        with self.assertRaises(ValueError):
            compute_profit_bridge(replace(order, cogs_local=Money(76, "EUR")))
        future = replace(fx, fx_date=date(2026, 1, 2))
        stopped = compute_profit_bridge(replace(order, fx_rate=future))
        self.assertIs(stopped.stop_reason, StopReason.MISSING_FX)
        direct = ExchangeRate.create("0.25", DAY, "bank", "CNY", "EUR")
        self.assertEqual(
            compute_profit_bridge(replace(order, fx_rate=direct)).exact_cost_cents_ratio,
            (226, 4),
        )

    def test_penetration_rejects_stale_bridge(self):
        bridge = compute_profit_bridge(ORDER)
        for changed in (
            replace(ORDER, cogs_usd=None),
            replace(ORDER, settlement_amount=usd(61001)),
            replace(ORDER, gross_sales=usd(99999)),
        ):
            with self.assertRaisesRegex(ValueError, "利润桥快照与当前订单经济明细不一致"):
                analyze_caliber_penetration([changed], bridges=[bridge])

    def test_four_calibers(self):
        summaries = summarize_four_calibers(ORDER)
        self.assertEqual([s.caliber for s in summaries], list(CaliberType))
        self.assertEqual(
            [s.amount for s in summaries], [usd(100000), usd(82000), usd(30000), usd(61000)]
        )
        for summary in summaries:
            self.assertIn("ledger", summary.evidence_sources)
            self.assertTrue(summary.definition)
            self.assertEqual(summary.deduction_scope.caliber, summary.caliber)
            self.assertEqual(
                (summary.caliber_version, summary.business_date, summary.as_of),
                ("v2", DAY, ORDER.as_of),
            )
            self.assertEqual(
                {i.item_name for i in summary.deduction_scope.items},
                {"discount", "refund", "cogs_usd", "platform_fee", "fulfillment_fee", "ad_fee"},
            )
        gross, receipt, profit, settlement = (s.deduction_scope for s in summaries)
        self.assertTrue(all(i.status is DeductionStatus.EXCLUDED for i in gross.items))
        self.assertEqual(
            [i.item_name for i in receipt.items if i.status is DeductionStatus.INCLUDED], ["refund"]
        )
        self.assertTrue(all(i.status is DeductionStatus.INCLUDED for i in profit.items))
        self.assertEqual(settlement.unknown_items, settlement.items)
        self.assertTrue(all(i.amount is None for i in settlement.items))
        missing = summarize_four_calibers(
            replace(ORDER, cash_received=None, settlement_amount=None)
        )
        self.assertIsNone(missing[1].amount)
        self.assertIsNone(missing[3].amount)

    def test_bridge_snapshot(self):
        saved = replace(ORDER, cogs_usd=None, cogs_cny=CNY, fx_rate=FX)
        bridge = compute_profit_bridge(saved)
        self.assertEqual(summarize_four_calibers(saved, bridge=bridge)[2].amount, usd(30000))
        with self.assertRaises(ValueError):
            summarize_four_calibers(replace(saved, ad_fee=usd(0)), bridge=bridge)
        with self.assertRaises(ValueError):
            summarize_four_calibers(
                replace(saved, fx_rate=replace(FX, rate=Decimal("6.5"))), bridge=bridge
            )

    def test_scope_invariants(self):
        with self.assertRaises(ValueError):
            DeductionScopeItem("fee", DeductionStatus.UNKNOWN, usd(0))
        with self.assertRaises(ValueError):
            DeductionScopeItem(" ", DeductionStatus.UNKNOWN)
        item = DeductionScopeItem("fee", DeductionStatus.UNKNOWN)
        for items in ((), (item, item), [item]):
            with self.subTest(items=items), self.assertRaises(ValueError):
                DeductionScopeTable(CaliberType.SETTLEMENT, items)

    def test_bridge(self):
        result = compute_profit_bridge(ORDER)
        self.assertEqual(result.net_sales, usd(85000))
        self.assertEqual(result.contribution_profit, usd(30000))
        self.assertEqual(result.contribution_rate, Decimal(300) / Decimal(850))
        self.assertEqual(result.contribution_rate_display, "35.29%")
        self.assertIs(meets_contribution_rate_threshold(result, Decimal("0.3529")), True)
        self.assertFalse(result.deduction_scope.has_unknown)

    def test_missing_costs(self):
        for name in ("cogs_usd", "platform_fee", "fulfillment_fee", "ad_fee"):
            with self.subTest(name=name):
                result = compute_profit_bridge(replace(ORDER, **{name: None}))
                self.assertIsNone(result.contribution_profit)
                self.assertIsNone(result.contribution_rate)
                self.assertIsNone(result.contribution_rate_display)
                self.assertIsNone(meets_contribution_rate_threshold(result, Decimal("0")))
                self.assertIn(name, result.note)
                (item,) = result.deduction_scope.unknown_items
                self.assertEqual(item.item_name, name)
                self.assertIsNone(item.amount)
        self.assertEqual(
            compute_profit_bridge(replace(ORDER, ad_fee=usd(0))).contribution_profit, usd(45000)
        )

    def test_refund_does_not_reverse_cost(self):
        for extra in (0, 1):
            result = compute_profit_bridge(replace(ORDER, refund=usd(95000 + extra)))
            self.assertEqual(result.contribution_profit, usd(-55000 - extra))
            self.assertIsNone(result.contribution_rate)
            self.assertIsNone(result.contribution_rate_display)
            self.assertIn("净销售", result.note)
            self.assertIsNone(meets_contribution_rate_threshold(result, Decimal("0")))

    def test_fx_and_historical_lock(self):
        amount, exact, meta = convert_cny_cost_to_usd(CNY, FX)
        self.assertEqual((amount, exact), (usd(20000), Decimal("200")))
        self.assertEqual(
            (meta.direction, meta.fx_source, meta.fx_date), ("1 USD = 7 CNY", "historical", DAY)
        )
        later = ExchangeRate.create("6.5", ORDER.as_of, "later")
        saved = replace(ORDER, cogs_cny=CNY, cogs_usd=None, fx_rate=FX)
        locked = compute_profit_bridge(saved)
        self.assertEqual(locked, compute_profit_bridge(saved, fallback_fx_rate=later))
        self.assertEqual(locked.fx_metadata, meta)
        self.assertEqual(locked.contribution_profit, usd(30000))
        changed = compute_profit_bridge(replace(saved, fx_rate=None), fallback_fx_rate=later)
        self.assertEqual(changed.cogs_usd, usd(21538))
        self.assertEqual(changed.contribution_profit, usd(28462))
        self.assertEqual(locked.contribution_profit - changed.contribution_profit, usd(1538))

    def test_dual_costs(self):
        both = replace(ORDER, cogs_cny=CNY, fx_rate=FX)
        self.assertEqual(compute_profit_bridge(both).contribution_profit, usd(30000))
        with self.assertRaises(ValueError):
            compute_profit_bridge(replace(both, cogs_usd=usd(20001)))

    def test_missing_fx(self):
        for rate, day, source in ((None, DAY, "bank"), ("7", None, "bank"), ("7", DAY, " ")):
            with self.subTest(source=source), self.assertRaises(MissingExchangeRateError):
                ExchangeRate.create(rate, day, source)
        with self.assertRaises(MissingExchangeRateError):
            convert_cny_cost_to_usd(CNY, None)
        for cost in (None, usd(20000)):
            result = compute_profit_bridge(replace(ORDER, cogs_cny=CNY, cogs_usd=cost))
            self.assertIs(result.stop_reason, StopReason.MISSING_FX)
            self.assertIsNone(result.cogs_usd)
            self.assertIsNone(result.contribution_profit)
            self.assertIsNone(result.contribution_rate)
            self.assertIsNone(result.contribution_rate_display)
            self.assertEqual(result.deduction_scope.unknown_items[0].item_name, "cogs_usd")
            self.assertIn("fx_source", result.note)
            self.assertIn("fx_date", result.note)

    def test_fx_threshold_uses_unrounded_cost(self):
        order = replace(ORDER, cogs_usd=None, cogs_cny=Money(201251, "CNY"), fx_rate=FX)
        result = compute_profit_bridge(order)
        self.assertEqual(result.exact_profit_cents_ratio, (148749, 7))
        self.assertEqual(result.contribution_profit, usd(21250))
        self.assertEqual(result.contribution_rate_display, "25.00%")
        self.assertLess(result.contribution_rate, Decimal("0.25"))
        self.assertIs(meets_contribution_rate_threshold(result, Decimal("0.25")), False)

    def test_custom_converter_keeps_fractional_cents(self):
        class Converter:
            def convert(self, amount, fx):
                return usd(28750), Decimal("287.501")

        order = replace(ORDER, cogs_usd=None, cogs_cny=CNY, fx_rate=FX)
        result = compute_profit_bridge(order, converter=Converter())
        self.assertEqual(result.exact_profit_cents_ratio, (212499, 10))
        self.assertIs(meets_contribution_rate_threshold(result, Decimal("0.25")), False)

    def test_future_fx_blocks_saved_and_fallback_cost(self):
        future = replace(FX, fx_date=date(2026, 2, 1))
        for saved, fallback in ((future, FX), (None, future)):
            order = replace(ORDER, cogs_cny=CNY, fx_rate=saved)
            result = compute_profit_bridge(order, fallback_fx_rate=fallback)
            self.assertIs(result.stop_reason, StopReason.MISSING_FX)
            self.assertIsNone(result.fx_metadata)
            self.assertIsNone(result.cogs_usd)
            self.assertIsNone(result.contribution_rate)
            self.assertIsNone(result.contribution_profit)
            self.assertIn("as_of", result.note)
            self.assertEqual(result.deduction_scope.unknown_items[0].item_name, "cogs_usd")
            self.assertIsNone(summarize_four_calibers(order, bridge=result)[2].amount)

    def test_exact_threshold(self):
        result = compute_profit_bridge(replace(ORDER, gross_sales=usd(115000), ad_fee=usd(35001)))
        self.assertEqual(result.contribution_rate_display, "25.00%")
        self.assertIs(meets_contribution_rate_threshold(result, Decimal("0.25")), False)
        self.assertIs(meets_contribution_rate_threshold(result, Decimal("0.24999")), True)
        for bad in (Decimal("NaN"), Decimal("-Infinity"), Decimal("Infinity")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                meets_contribution_rate_threshold(result, bad)

    def test_reject_invalid_numbers(self):
        for value in (True, 0.25):
            with self.assertRaises(TypeError):
                usd(value)
            with self.assertRaises(TypeError):
                replace(ORDER, ad_fee=value)
            with self.assertRaises(TypeError):
                ExchangeRate.create(value, DAY, "bank")
            with self.assertRaises(TypeError):
                meets_contribution_rate_threshold(compute_profit_bridge(ORDER), value)

    def test_order_invariants(self):
        for name in ("order_no", "store_id", "sku_key", "caliber_version"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                replace(ORDER, **{name: " "})
        for name in (
            "gross_sales",
            "discount",
            "refund",
            "cogs_usd",
            "platform_fee",
            "fulfillment_fee",
            "ad_fee",
            "cash_received",
            "settlement_amount",
        ):
            with self.subTest(name=name), self.assertRaises(CurrencyMismatchError):
                replace(ORDER, **{name: CNY})
        with self.assertRaises(CurrencyMismatchError):
            replace(ORDER, cogs_cny=usd(1))
        with self.assertRaises(ValueError):
            replace(ORDER, platform_fee=usd(-1))
        with self.assertRaises(ValueError):
            replace(ORDER, cogs_cny=-CNY)


class TestMultiSkuContribution(TestCase):
    def test_acc_030_weighted_rate(self):
        a = replace(
            ORDER,
            sku_key="A",
            gross_sales=usd(10000),
            discount=usd(0),
            refund=usd(0),
            cogs_usd=usd(9000),
            platform_fee=usd(0),
            fulfillment_fee=usd(0),
            ad_fee=usd(0),
        )
        b = replace(a, sku_key="B", gross_sales=usd(100000), cogs_usd=usd(10000))
        result = compute_multi_sku_contribution(
            [compute_profit_bridge(a), compute_profit_bridge(b)]
        )
        self.assertEqual(result.sku_keys, ("A", "B"))
        self.assertEqual(result.total_net_sales, usd(110000))
        self.assertEqual(result.total_contribution_profit, usd(91000))
        self.assertEqual(result.contribution_rate, Decimal(910) / Decimal(1100))
        self.assertEqual(result.contribution_rate_display, "82.73%")
        self.assertTrue(result.deduction_scope)
        self.assertIsNone(result.missing_or_blocked_reason)

    def test_acc_030_round_only_after_aggregating_p2(self):
        order = replace(
            ORDER,
            order_no="P2",
            cogs_usd=None,
            cogs_cny=CNY,
            fx_rate=ExchangeRate.create("6.5", DAY, "historical"),
        )
        for count, cents in ((2, 56923), (100, 2846154)):
            bridges = [
                compute_profit_bridge(replace(order, sku_key=f"SKU{i}")) for i in range(count)
            ]
            result = compute_multi_sku_contribution(bridges)
            self.assertEqual(result.total_contribution_profit, usd(cents))
            self.assertEqual(result.contribution_rate, Decimal(370000) / Decimal(13 * 85000))

    def test_missing_inputs_and_scope(self):
        a = compute_profit_bridge(ORDER)
        b = compute_profit_bridge(replace(ORDER, sku_key="B", cogs_usd=None))
        c = compute_profit_bridge(replace(ORDER, sku_key="C", cogs_usd=None, cogs_cny=CNY))
        result = compute_multi_sku_contribution([a, b, c, b])
        self.assertEqual(result.incomplete_sku_keys, ("B", "C"))
        self.assertIsNone(result.total_contribution_profit)
        self.assertIsNone(result.contribution_rate)
        self.assertIsNone(result.contribution_rate_display)
        self.assertTrue(result.missing_or_blocked_reason)
        statuses = {i.item_name: i.status for i in result.deduction_scope}
        self.assertEqual(statuses["cogs_usd"], DeductionStatus.UNKNOWN)
        scope = replace(
            a.deduction_scope, items=(DeductionScopeItem("ad_fee", DeductionStatus.EXCLUDED),)
        )
        mixed = compute_multi_sku_contribution([a, replace(a, deduction_scope=scope)])
        statuses = {i.item_name: i.status for i in mixed.deduction_scope}
        self.assertEqual(statuses["ad_fee"], DeductionStatus.EXCLUDED)
        self.assertEqual(statuses["refund"], DeductionStatus.UNKNOWN)
        missing = compute_multi_sku_contribution([replace(a, net_sales=None)])
        self.assertIsNone(missing.total_net_sales)
        self.assertIsNone(missing.total_contribution_profit)
        self.assertEqual(missing.incomplete_sku_keys, ("SKU1",))

    def test_empty_and_mixed_inputs(self):
        with self.assertRaises(ValueError):
            compute_multi_sku_contribution([])
        a = compute_profit_bridge(ORDER)
        for b, reason in [
            (replace(a, currency="CNY"), "跨币种"),
            (replace(a, caliber_version="v3"), "跨口径"),
        ]:
            result = compute_multi_sku_contribution([a, b])
            self.assertIsNone(result.total_net_sales)
            self.assertIsNone(result.total_contribution_profit)
            self.assertIsNone(result.contribution_rate)
            self.assertIn(reason, result.missing_or_blocked_reason)
            self.assertTrue(result.deduction_scope)

    def test_nonpositive_total(self):
        for extra in (0, 1):
            negative = replace(ORDER, refund=usd(180000 + extra))
            result = compute_multi_sku_contribution(
                [compute_profit_bridge(ORDER), compute_profit_bridge(negative)]
            )
            self.assertEqual(result.total_net_sales, usd(-extra))
            self.assertEqual(result.total_contribution_profit, usd(-110000 - extra))
            self.assertIsNone(result.contribution_rate)
            self.assertIsNone(result.contribution_rate_display)
            self.assertIn("净销售", result.missing_or_blocked_reason)


class TestCaliberPenetration(TestCase):
    def test_acc_041_missing_details(self):
        missing = replace(ORDER, order_no="O3", cogs_usd=None)
        report = analyze_caliber_penetration(
            [
                ORDER,
                missing,
                replace(missing, order_no="O2", cogs_cny=CNY),
                replace(ORDER, order_no="O3"),
                missing,
                replace(ORDER, order_no="O4", settlement_amount=None),
                replace(ORDER, order_no="O5", ad_fee=None),
            ]
        )
        self.assertEqual((report.total_orders, report.complete_orders), (5, 1))
        self.assertEqual(report.missing_detail_count, 4)
        self.assertEqual(report.orders_requiring_backfill, ("O3", "O2", "O4", "O5"))
        self.assertFalse(report.complete_profit_available)
        self.assertIn("按 0", report.warning)
        for word in ("净结算", "历史汇率", "广告", "头程", "管理费", "不可直接对比"):
            self.assertIn(word, "".join(report.caliber_differences))
        self.assertTrue(report.deduction_scope)
        self.assertTrue(all(i.status == DeductionStatus.UNKNOWN for i in report.deduction_scope))
        with self.assertRaises(ValueError):
            replace(report, warning=None)
        with self.assertRaises(ValueError):
            replace(report, complete_profit_available=True)

    def test_complete_and_empty(self):
        report = analyze_caliber_penetration(
            [replace(ORDER, cogs_cny=CNY, fx_rate=FX)],
            report_caliber_name="线上",
            management_caliber_name="内部",
        )
        self.assertEqual(
            (report.report_caliber_name, report.management_caliber_name), ("线上", "内部")
        )
        self.assertTrue(report.complete_profit_available)
        self.assertEqual(report.missing_detail_count, 0)
        self.assertIsNone(report.warning)
        self.assertFalse(analyze_caliber_penetration([]).complete_profit_available)
