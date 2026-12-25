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
    compute_profit_bridge,
    evaluate_fee_dispute,
    evaluate_refund_cost_reversal,
    run_single_factor_sensitivity,
)
from jun_commerce.domain.shared import Money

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

    def test_evidence_checklist(self):
        result = evaluate_fee_dispute(FEE)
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
            result = evaluate_fee_dispute(item)
            self.assertEqual(result.status, FeeDisputeStatus.PENDING_VERIFICATION)
            self.assertFalse(result.platform_overcharge_concluded)
            self.assertIn(note, "".join(result.checklist_notes))

    def test_equal_and_lower(self):
        equal = evaluate_fee_dispute(replace(FEE, actual_amount=usd(10), fee_schedule_version=None))
        self.assertEqual(equal.status, FeeDisputeStatus.NO_DISCREPANCY)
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
        rates = Mock()
        service = ProfitReconciliationService(Mock(), Mock(), Mock(), rates)
        rates.is_valid.return_value = False
        result = service.evaluate_dispute(FEE)
        rates.is_valid.assert_called_once_with("v1", DAY)
        self.assertEqual(result.status, FeeDisputeStatus.PENDING_VERIFICATION)
        self.assertFalse(result.platform_overcharge_concluded)
        rates.is_valid.return_value = True
        self.assertEqual(service.evaluate_dispute(FEE).status, FeeDisputeStatus.DISPUTE_READY)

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
