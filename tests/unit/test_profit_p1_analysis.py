from __future__ import annotations

from dataclasses import replace
from datetime import date
from unittest import TestCase
from unittest.mock import Mock

from jun_commerce.application.profit_reconciliation_service import ProfitReconciliationService
from jun_commerce.domain.profit_reconciliation import (
    CostReversalDecision,
    FeeDisputeInput,
    FeeDisputeStatus,
    OrderEconomicRecord,
    RefundCostReversalInput,
    RefundDisposalType,
    SensitivityFactor,
    compare_single_factor_sensitivities,
    compute_multi_sku_contribution,
    compute_profit_bridge,
    evaluate_fee_dispute,
    evaluate_refund_cost_reversal,
    run_single_factor_sensitivity,
)
from jun_commerce.domain.profit_reconciliation.ports import FeeScheduleScope
from jun_commerce.domain.shared import ExchangeRate, Money
from jun_commerce.infrastructure.repositories import (
    InMemoryExchangeRateRepository,
    InMemoryReconciliationFeeRatePort,
    build_profit_service_from_golden,
)

DAY = date(2026, 1, 1)


def usd(amount: int) -> Money:
    return Money(amount * 100, "USD")


FEE = FeeDisputeInput(
    "T1", "仓储", "US", DAY, "20cm 1kg", usd(10), usd(12), "v1", ("bill",), "财务"
)
RETURN = RefundCostReversalInput(
    "O1", "A", RefundDisposalType.RETURN_TO_SELLABLE, usd(200), "I1", "D1", "R1"
)
ORDER = OrderEconomicRecord(
    order_no="O1",
    sku_key="A",
    store_id="S",
    business_date=DAY,
    as_of=DAY,
    gross_sales=usd(1000),
    discount=usd(50),
    refund=usd(100),
    source_system="ledger",
    cogs_usd=usd(200),
    platform_fee=usd(120),
    fulfillment_fee=usd(80),
    ad_fee=usd(150),
    settlement_amount=usd(610),
)
BRIDGE = compute_profit_bridge(ORDER)


class TestFeeDispute(TestCase):
    def test_acc_041_missing_version(self):
        for version in (None, "", "  "):
            result = evaluate_fee_dispute(replace(FEE, fee_schedule_version=version))
            self.assertEqual(result.status, FeeDisputeStatus.PENDING_VERIFICATION)
            self.assertFalse(result.platform_overcharge_concluded)
            self.assertEqual(result.reason, "缺少适用费率版本，仅标记差异待核对")

    def test_unverified_schedule_cannot_establish_overcharge(self):
        service = ProfitReconciliationService(Mock(), Mock(), Mock())
        for result in (
            evaluate_fee_dispute(FEE),
            service.evaluate_dispute(replace(FEE, fee_schedule_version="old")),
            service.evaluate_dispute(FEE),
        ):
            self.assertEqual(result.status, FeeDisputeStatus.PENDING_VERIFICATION)
            self.assertFalse(result.platform_overcharge_concluded)
            self.assertIn("适用性", result.reason)

    def test_evidence_checklist(self):
        result = evaluate_fee_dispute(FEE, fee_schedule_verified=True)
        self.assertEqual(result.status, FeeDisputeStatus.DISPUTE_READY)
        self.assertTrue(result.platform_overcharge_concluded)
        self.assertEqual(result.transaction_id, "T1")
        self.assertEqual(result.fee_type, "仓储")
        self.assertEqual(
            (result.transaction_date, result.expected_amount, result.actual_amount),
            (DAY, usd(10), usd(12)),
        )
        self.assertEqual(result.region, "US")
        self.assertEqual(result.product_spec, "20cm 1kg")
        self.assertEqual(result.fee_schedule_version, "v1")
        self.assertEqual(result.difference, usd(2))
        self.assertEqual(result.attachments, ("bill",))
        self.assertEqual(result.owner, "财务")

    def test_unresolved_causes_and_evidence(self):
        for item, note in (
            (replace(FEE, attachments=()), "附件"),
            (replace(FEE, attachments=(" ",)), "附件"),
            (replace(FEE, owner=" "), "责任人"),
            (replace(FEE, cross_period_possible=True), "跨期"),
            (replace(FEE, spec_changed_possible=True), "尺寸重量"),
        ):
            result = evaluate_fee_dispute(item, fee_schedule_verified=True)
            self.assertEqual(result.status, FeeDisputeStatus.PENDING_VERIFICATION)
            self.assertFalse(result.platform_overcharge_concluded)
            self.assertIn(note, "".join(result.checklist_notes))

    def test_equal_and_lower(self):
        equal = evaluate_fee_dispute(replace(FEE, actual_amount=usd(10), fee_schedule_version=None))
        self.assertEqual(equal.status, FeeDisputeStatus.PENDING_VERIFICATION)
        verified = evaluate_fee_dispute(
            replace(FEE, actual_amount=usd(10)), fee_schedule_verified=True
        )
        self.assertEqual(verified.status, FeeDisputeStatus.NO_DISCREPANCY)
        self.assertFalse(equal.platform_overcharge_concluded)
        lower = evaluate_fee_dispute(replace(FEE, actual_amount=usd(8)))
        self.assertFalse(lower.platform_overcharge_concluded)
        self.assertEqual(lower.difference, usd(-2))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            replace(FEE, actual_amount=Money(1000, "CNY"))
        for key in ("transaction_id", "fee_type", "region", "product_spec"):
            with self.assertRaises(ValueError):
                replace(FEE, **{key: " "})


class TestRefundReversal(TestCase):
    def test_refund_only_and_damaged(self):
        for item in (
            RefundCostReversalInput("O1", "A", RefundDisposalType.REFUND_ONLY, usd(200)),
            replace(RETURN, refund_type=RefundDisposalType.DAMAGED, cost_reversal_evidence=None),
        ):
            result = evaluate_refund_cost_reversal(item)
            self.assertEqual(result.decision, CostReversalDecision.DO_NOT_REVERSE)
            self.assertFalse(result.auto_reversed)
            self.assertEqual(result.adjusted_net_cost, usd(200))
            self.assertFalse(result.missing_evidence)

    def test_each_required_record(self):
        for item in (RETURN, replace(RETURN, refund_type=RefundDisposalType.DAMAGED)):
            keys = ["inspection_record_id", "inventory_disposal_record_id"]
            if item is RETURN:
                keys.append("cost_reversal_evidence")
            for key in keys:
                for absent in (None, " "):
                    result = evaluate_refund_cost_reversal(replace(item, **{key: absent}))
                    self.assertEqual(result.decision, CostReversalDecision.EVIDENCE_REQUIRED)
                    self.assertEqual(result.missing_evidence, (key,))
                    self.assertFalse(result.auto_reversed)
                    self.assertEqual(result.adjusted_net_cost, usd(200))

    def test_manual_review(self):
        result = evaluate_refund_cost_reversal(RETURN)
        self.assertEqual(result.decision, CostReversalDecision.REVERSAL_SUPPORTED)
        self.assertFalse(result.auto_reversed)
        self.assertEqual(result.adjusted_net_cost, usd(200))
        for detail in ("I1", "D1", "R1", "人工核定"):
            self.assertIn(detail, result.basis)


class TestSensitivity(TestCase):
    def test_acc_032(self):
        scenarios = compare_single_factor_sensitivities(BRIDGE, usd(50))
        self.assertEqual([s.factor for s in scenarios], list(SensitivityFactor))
        self.assertEqual(len({s.owner_action for s in scenarios}), 3)
        for s in scenarios:
            self.assertEqual(s.baseline_profit, usd(300))
            self.assertEqual(s.baseline_net_sales, usd(850))
            self.assertEqual(s.baseline_rate_display, "35.29%")
            self.assertEqual(s.adjusted_profit, usd(250))
            self.assertEqual(s.profit_delta, usd(-50))
            self.assertFalse(s.cost_auto_reversed)
            self.assertEqual(s.deduction_scope, BRIDGE.deduction_scope.items)
            refund = s.factor is SensitivityFactor.REFUND
            self.assertEqual(s.adjusted_net_sales, usd(800 if refund else 850))
            self.assertEqual(s.adjusted_rate_display, "31.25%" if refund else "29.41%")

    def test_decrease_and_nonpositive_sales(self):
        for amount in (850, 851):
            result = run_single_factor_sensitivity(BRIDGE, SensitivityFactor.REFUND, usd(amount))
            self.assertIsNone(result.adjusted_rate_display)
        result = run_single_factor_sensitivity(BRIDGE, SensitivityFactor.AD_FEE, usd(-50))
        self.assertEqual(result.adjusted_profit, usd(350))
        self.assertEqual(result.adjusted_rate_display, "41.18%")

    def test_invalid_baseline_and_currency(self):
        for field in ("contribution_profit", "net_sales"):
            with self.assertRaises(ValueError):
                compare_single_factor_sensitivities(replace(BRIDGE, **{field: None}), usd(50))
        with self.assertRaises(ValueError):
            compare_single_factor_sensitivities(BRIDGE, Money(5000, "CNY"))


class TestProfitService(TestCase):
    def test_fee_version_must_apply_on_transaction_date(self):
        rates = Mock(spec=["is_valid"])
        service = ProfitReconciliationService(Mock(), Mock(), Mock(), rates)
        rates.is_valid.return_value = False
        result = service.evaluate_dispute(FEE)
        rates.is_valid.assert_called_once_with("v1", DAY)
        self.assertEqual(result.status, FeeDisputeStatus.PENDING_VERIFICATION)
        self.assertFalse(result.platform_overcharge_concluded)
        rates.is_valid.return_value = True
        self.assert_pending(service)
        legacy = Mock(spec=["is_applicable"])
        legacy.is_applicable.return_value = True
        self.assert_pending(ProfitReconciliationService(Mock(), Mock(), Mock(), legacy))

    def assert_pending(self, service: ProfitReconciliationService) -> None:
        result = service.evaluate_dispute(FEE)
        self.assertEqual(result.status, FeeDisputeStatus.PENDING_VERIFICATION)
        self.assertFalse(result.platform_overcharge_concluded)
        self.assertEqual(result.difference, usd(2))
        self.assertEqual(result.fee_schedule_version, "v1")
        self.assertTrue(result.reason)

    def test_incomplete_or_combined_scopes_are_insufficient(self):
        scope = FeeScheduleScope("v1", "US", "仓储", "20cm 1kg")
        for scopes in (
            (),
            (replace(scope, region=""),),
            (replace(scope, fee_type=""),),
            (replace(scope, size_weight_tier=""),),
            (replace(scope, region="CA"), replace(scope, fee_type="广告")),
            (replace(scope, version="v2"), replace(scope, fee_type="广告")),
        ):
            rates = InMemoryReconciliationFeeRatePort(
                {"v1": (DAY, None), "v2": (DAY, None)}, scopes=scopes
            )
            self.assert_pending(ProfitReconciliationService(Mock(), Mock(), Mock(), rates))

    def test_full_scope_includes_both_validity_boundaries(self):
        end = date(2026, 1, 31)
        rates = InMemoryReconciliationFeeRatePort(
            {"v1": (DAY, end)}, scopes=(FeeScheduleScope("v1", "US", "仓储", "20cm 1kg"),)
        )
        service = ProfitReconciliationService(Mock(), Mock(), Mock(), rates)
        for day in (DAY, end):
            result = service.evaluate_dispute(replace(FEE, transaction_date=day))
            self.assertEqual(result.status, FeeDisputeStatus.DISPUTE_READY)
            self.assertTrue(result.platform_overcharge_concluded)
        for day in (date(2025, 12, 31), date(2026, 2, 1)):
            result = service.evaluate_dispute(replace(FEE, transaction_date=day))
            self.assertEqual(result.status, FeeDisputeStatus.PENDING_VERIFICATION)
            self.assertFalse(result.platform_overcharge_concluded)

    def test_fee_scope_check_can_reject_valid_version(self):
        rates = Mock(spec=["is_valid", "matches_dispute_scope", "is_applicable"])
        rates.is_applicable.return_value = True
        rates.is_valid.return_value = True
        rates.matches_dispute_scope = Mock(return_value=False)
        service = ProfitReconciliationService(Mock(), Mock(), Mock(), rates)
        self.assert_pending(service)
        rates.matches_dispute_scope.assert_called_once_with("v1", DAY, "US", "仓储", "20cm 1kg")
        rates.is_valid.return_value = False
        rates.matches_dispute_scope.return_value = True
        self.assert_pending(service)

    def test_missing_orders_count_once_even_without_any_records(self):
        repo = Mock()
        repo.by_order_no.return_value = ()
        service = ProfitReconciliationService(repo, Mock(), Mock())
        report = service.analyze_order_caliber_penetration(["NO_DETAIL", "NO_DETAIL"])
        self.assertEqual(
            (report.total_orders, report.complete_orders, report.missing_detail_count), (1, 0, 1)
        )
        self.assertEqual(report.orders_requiring_backfill, ("NO_DETAIL",))
        self.assertFalse(report.complete_profit_available)
        self.assertIn("缺失", report.warning)

    def test_penetration_uses_historical_fx_like_bridge(self):
        day = date(2026, 1, 5)
        service = build_profit_service_from_golden()
        self.assertEqual(service.analyze_order_caliber_penetration(["P3"]).missing_detail_count, 1)
        service = replace(
            service,
            fx_repo=InMemoryExchangeRateRepository(
                {day: ExchangeRate.create("7", day, "historical")}
            ),
        )
        (bridge,) = service.compute_order_profit_bridge("P3")
        self.assertEqual((bridge.cogs_usd, bridge.contribution_profit), (usd(200), usd(300)))
        report = service.analyze_order_caliber_penetration(["P3"])
        self.assertEqual(report.missing_detail_count, 0)
        self.assertTrue(report.complete_profit_available)
        self.assertIsNone(report.warning)

    def test_sensitivity_preserves_fractional_cents(self):
        (bridge,) = build_profit_service_from_golden().compute_order_profit_bridge("P2")
        result = run_single_factor_sensitivity(bridge, SensitivityFactor.AD_FEE, Money(8, "USD"))
        self.assertEqual(result.adjusted_profit, Money(28454, "USD"))
        self.assertEqual(result.adjusted_rate_display, "33.47%")
        half = replace(bridge, exact_profit_cents_ratio=(1, 2), contribution_profit=Money(1, "USD"))
        crossed = run_single_factor_sensitivity(half, SensitivityFactor.AD_FEE, Money(1, "USD"))
        self.assertEqual(crossed.adjusted_profit, Money(-1, "USD"))
        whole = replace(bridge, sku_key="B", exact_profit_cents_ratio=None)
        summary = compute_multi_sku_contribution([half, whole])
        scenario = run_single_factor_sensitivity(
            summary, SensitivityFactor.AD_FEE, Money(28463, "USD")
        )
        self.assertEqual(scenario.adjusted_profit, Money(-1, "USD"))

    def test_order_use_cases(self):
        repo = Mock()
        repo.by_order_no.return_value = (ORDER, replace(ORDER, sku_key="B"))
        service = ProfitReconciliationService(repo, Mock(), Mock())
        summary = service.compute_multi_sku_profit(["O1", "O1"])
        self.assertEqual(summary.total_contribution_profit, usd(600))
        report = service.analyze_order_caliber_penetration(["O1"])
        self.assertEqual((report.total_orders, report.complete_orders), (1, 1))
        self.assertEqual(service.analyze_order_caliber_penetration().total_orders, 0)
        for s in service.analyze_order_sensitivity("O1", usd(50)):
            self.assertEqual(s.adjusted_profit, usd(550))
            self.assertEqual(s.deduction_scope, summary.deduction_scope)
        self.assertEqual(service.evaluate_dispute(FEE), evaluate_fee_dispute(FEE))
        self.assertEqual(
            service.evaluate_refund_reversal(RETURN), evaluate_refund_cost_reversal(RETURN)
        )
        repo.by_order_no.return_value = (ORDER,)
        self.assertEqual(
            service.analyze_order_sensitivity("O1", usd(50)),
            compare_single_factor_sensitivities(BRIDGE, usd(50)),
        )
        repo.by_order_no.return_value = ()
        with self.assertRaises(ValueError):
            service.compute_multi_sku_profit(["unknown"])
