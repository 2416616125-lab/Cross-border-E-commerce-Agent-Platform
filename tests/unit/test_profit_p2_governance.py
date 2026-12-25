from __future__ import annotations

from dataclasses import replace
from datetime import date
from unittest import TestCase
from unittest.mock import patch

from jun_commerce.application import ProfitReconciliationService
from jun_commerce.domain.profit_reconciliation import (
    DiscrepancyItem,
    DiscrepancyStatus,
    EvidenceCompleteness,
    MonthEndAdjustment,
    MonthEndAdjustmentType,
    OrderEconomicRecord,
    ReportVersionSnapshot,
    build_evidence_backed_hypotheses,
    compute_multi_sku_contribution,
    compute_profit_bridge,
    refresh_month_end_profit,
    render_deterministic_financial_explanation,
    sanitize_unverified_causal_claims,
    verify_financial_explanation_grounding,
)
from jun_commerce.domain.shared import CurrencyMismatchError, Money
from jun_commerce.infrastructure.llm import StubLLMAdapter
from jun_commerce.infrastructure.repositories import (
    InMemoryExchangeRateRepository,
    InMemoryOrderEconomicsRepository,
    InMemorySettlementRepository,
    load_reconciliation_cases,
)

DAY = date(2026, 1, 1)
END = date(2026, 1, 31)


def usd(cents: int) -> Money:
    return Money(cents, "USD")


ORDER = OrderEconomicRecord(
    "O1",
    "S1",
    "K1",
    DAY,
    DAY,
    usd(100000),
    usd(5000),
    usd(10000),
    cogs_usd=usd(20000),
    platform_fee=usd(12000),
    fulfillment_fee=usd(8000),
    ad_fee=usd(15000),
    settlement_amount=usd(61000),
)
BRIDGE = compute_profit_bridge(ORDER)
PRIOR = ReportVersionSnapshot(
    "v1", DAY, DAY, "O1", BRIDGE.contribution_profit, BRIDGE.deduction_scope.items
)
REFUND = MonthEndAdjustment("R", MonthEndAdjustmentType.REFUND, usd(-123), "退款", END)
ITEM = DiscrepancyItem(
    source_order_no="O1",
    source_record_ids=("A",),
    expected=usd(400),
    actual=usd(500),
    difference=usd(100),
    unit="USD",
    fee_rate_version=None,
    evidence_sources=("流水",),
    confirmed_cause=None,
    hypothesis=None,
    next_evidence="核对费率版本",
    impact_amount=usd(100),
    evidence_completeness=EvidenceCompleteness.PARTIAL,
    resolution_deadline=None,
    confidence_basis="缺费率",
    status=DiscrepancyStatus.PENDING_VERIFICATION,
)


class TestMonthEnd(TestCase):
    def test_signed_adjustments_preserve_snapshot_and_cost(self):
        fee = MonthEndAdjustment("F", MonthEndAdjustmentType.FEE_ADJUSTMENT, usd(20), "返费", END)
        result = refresh_month_end_profit(
            PRIOR, [REFUND, fee], new_caliber_version="v2", new_as_of=END
        )
        self.assertIs(result.prior_snapshot, PRIOR)
        self.assertEqual(PRIOR.contribution_profit, usd(30000))
        self.assertEqual(result.refreshed_snapshot.contribution_profit, usd(29897))
        self.assertEqual(result.profit_delta, usd(-103))
        self.assertEqual(result.refreshed_snapshot.deduction_scope, PRIOR.deduction_scope)
        for text in ("v1", "v2", str(DAY), str(END), "退款不自动冲回已核定净成本"):
            self.assertIn(text, result.change_summary)
        for key in (
            "prior_snapshot_preserved",
            "silent_overwrite",
            "refund_auto_reversed_net_cost",
        ):
            with self.assertRaises(ValueError):
                replace(result, **{key: not getattr(result, key)})

    def test_invalid_refresh(self):
        for version, day, entries in (
            (" v1 ", END, [REFUND]),
            (" ", END, []),
            ("v2", date(2025, 12, 31), []),
            ("v2", END, [REFUND, REFUND]),
            ("v2", DAY, [REFUND]),
        ):
            with self.assertRaises(ValueError):
                refresh_month_end_profit(PRIOR, entries, new_caliber_version=version, new_as_of=day)
        with self.assertRaises(CurrencyMismatchError):
            refresh_month_end_profit(
                PRIOR,
                [replace(REFUND, amount_delta=Money(-10, "CNY"))],
                new_caliber_version="v2",
                new_as_of=END,
            )

    def test_unknown_profit(self):
        missing = compute_profit_bridge(replace(ORDER, cogs_usd=None))
        prior = replace(
            PRIOR, contribution_profit=None, deduction_scope=missing.deduction_scope.items
        )
        result = refresh_month_end_profit(prior, [REFUND], new_caliber_version="v2", new_as_of=END)
        self.assertIsNone(result.profit_delta)
        self.assertIsNone(result.refreshed_snapshot.contribution_profit)
        self.assertEqual(result.refreshed_snapshot.deduction_scope, prior.deduction_scope)


class TestFinancialExplanation(TestCase):
    def test_facts_and_missing_values(self):
        result = render_deterministic_financial_explanation(
            bridge=BRIDGE, discrepancies=[ITEM], evidence_refs=["流水"]
        )
        for fact in (
            "850.00 USD",
            "610.00 USD",
            "200.00 USD",
            "300.00 USD",
            "35.29%",
            "O1:A",
            "1.00 USD",
            ITEM.status.value,
        ):
            self.assertIn(fact, result.verified_facts)
        self.assertIn("扣费范围", result.summary)
        self.assertTrue(result.unverified_hypotheses)
        self.assertEqual(result.evidence_refs, ("流水",))
        missing = compute_profit_bridge(replace(ORDER, cogs_usd=None))
        for bridge in (missing, compute_multi_sku_contribution([missing])):
            text = render_deterministic_financial_explanation(bridge=bridge).summary
            self.assertIn("贡献利润：不可算", text)
            self.assertIn("贡献率：不可算", text)
            self.assertIn("cogs_usd=unknown", text)

    def test_multi_sku_amounts(self):
        other = compute_profit_bridge(replace(ORDER, sku_key="K2"))
        summary = compute_multi_sku_contribution([BRIDGE, other])
        text = render_deterministic_financial_explanation(bridge=summary).summary
        for fact in (
            "净销售：1700.00 USD",
            "净结算：1220.00 USD",
            "售出成本：400.00 USD",
            "贡献利润：600.00 USD",
            "贡献率：35.29%",
        ):
            self.assertIn(fact, text)

    def test_causal_claims(self):
        text, flags = sanitize_unverified_causal_claims("由于平台错误，平台多收费")
        self.assertEqual(flags, ("由于平台错误", "平台多收费"))
        self.assertEqual(text.count("存在待核对差异（待验证原因）"), 2)

    def test_full_coverage(self):
        result = render_deterministic_financial_explanation(bridge=BRIDGE, discrepancies=[ITEM])
        text = result.summary
        for candidate in (
            text,
            " 本次财务分析如下。" + text.replace("：", "为").replace("；", "，") + " ",
        ):
            self.assertEqual(
                verify_financial_explanation_grounding(candidate, result), (True, None)
            )
        for candidate, reason in (
            (" ", "empty_explanation"),
            (text + "平台乱收费", "unverified_causal_claim"),
            (text.replace("850.00", "950.00"), "missing_grounded_fact"),
            (text.replace("USD", "EUR"), "contradictory_currency"),
            (text + "1", "numeric_mismatch"),
            (text.replace("净销售", "净结算"), "numeric_mismatch"),
            (text + "应发起争议", "unsupported_claim"),
            ("已确认" + text, "unsupported_claim"),
            (text.replace("；", "；已审核；", 1), "unsupported_claim"),
            (text.replace("USD", "USD万元", 1), "unsupported_claim"),
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(
                    verify_financial_explanation_grounding(candidate, result), (False, reason)
                )


class TestHypotheses(TestCase):
    def test_rank_and_require_confirmation(self):
        large = replace(
            ITEM,
            source_record_ids=("B",),
            impact_amount=usd(500),
            actual=None,
            difference=None,
            next_evidence="补查流水",
        )
        pack = build_evidence_backed_hypotheses(
            subject_id="O1", as_of=END, discrepancies=[ITEM, large]
        )
        self.assertEqual(pack.ranked_discrepancy_ids, ("O1:B", "O1:A"))
        self.assertEqual(pack.hypotheses[0].impact_amount, usd(500))
        self.assertIn("结算明细", pack.hypotheses[0].hypothesis)
        for hypothesis, item in zip(pack.hypotheses, (large, ITEM), strict=True):
            self.assertIn(item.next_evidence, hypothesis.evidence_checklist)
            self.assertIn("确认", hypothesis.hypothesis)
            self.assertNotIn("平台错误", hypothesis.hypothesis)
            self.assertEqual(hypothesis.finance_owner, "财务负责人")
        for key in (
            "finance_confirmation_required",
            "dispute_auto_filed",
            "ledger_modified",
            "refund_altered",
        ):
            with self.assertRaises(ValueError):
                replace(pack, **{key: not getattr(pack, key)})


class TestProfitGovernanceService(TestCase):
    def setUp(self):
        self.service = ProfitReconciliationService(
            InMemoryOrderEconomicsRepository([ORDER]),
            InMemorySettlementRepository(),
            InMemoryExchangeRateRepository(),
        )

    def test_refresh_keeps_history(self):
        result = self.service.refresh_month_end_report(
            prior=PRIOR, adjustments=[REFUND], new_caliber_version="v2", new_as_of=END
        )
        self.assertIs(result.prior_snapshot, PRIOR)
        self.assertEqual(
            result.refreshed_snapshot,
            replace(
                PRIOR,
                caliber_version="v2",
                as_of=END,
                contribution_profit=usd(29877),
                note=result.change_summary,
            ),
        )

    def test_single_and_multi_line_baselines(self):
        det = self.service.explain_financial_result(order_nos=["O1"], evidence_refs=["流水"])
        self.assertEqual(
            det, render_deterministic_financial_explanation(bridge=BRIDGE, evidence_refs=["流水"])
        )
        for number in ("O1", "O2"):
            other = replace(ORDER, order_no=number, sku_key="K2")
            service = replace(
                self.service, order_repo=InMemoryOrderEconomicsRepository([ORDER, other])
            )
            result = service.explain_financial_result(order_nos=["O1", number])
            self.assertEqual(result.subject_id, "multi_sku")
            self.assertIn("贡献利润：600.00 USD", result.summary)

    def test_draft_priority_and_recovery(self):
        det = self.service.explain_financial_result(order_nos=["O1"])
        good = " 本次财务分析如下。" + det.summary.replace("：", "为") + " "
        bad = det.summary.replace("300.00 USD", "999.00 USD")
        llm = StubLLMAdapter(responses=[bad, det.summary + "由于平台错误", good])
        service = replace(self.service, llm=llm)
        for draft in (good, bad):
            result = service.explain_financial_result(order_nos=["O1"], candidate_text=draft)
            self.assertEqual(result.summary, good.strip() if draft == good else det.summary)
            self.assertEqual(result.used_fallback, draft == bad)
            self.assertFalse(result.used_llm)
        self.assertFalse(llm.calls)
        with patch.object(llm, "complete", side_effect=RuntimeError):
            failed = service.explain_financial_result(order_nos=["O1"])
            self.assertEqual(failed, replace(det, used_fallback=True, fallback_reason="llm_error"))
        for reason in ("missing_grounded_fact", "unverified_causal_claim"):
            result = service.explain_financial_result(order_nos=["O1"])
            self.assertEqual(result.summary, det.summary)
            self.assertTrue(result.used_fallback)
            self.assertEqual(result.fallback_reason, reason)
        recovered = service.explain_financial_result(order_nos=["O1"])
        self.assertEqual(recovered, replace(det, summary=good.strip(), used_llm=True))
        self.assertEqual([call.temperature for call in llm.calls], [0.0] * 3)

    def test_period_evidence_and_ranked_hypotheses(self):
        case = load_reconciliation_cases()["acc_041_missing_fee_rate_pending"]
        batch = (case.period, case.store_id)
        lines = [
            replace(
                case.expected_lines[0],
                order_no=key,
                record_id=key,
                amount=usd(amount),
                currency="USD",
            )
            for key, amount in (("small", 100), ("large", 500))
        ]
        service = replace(
            self.service, settlement_repo=InMemorySettlementRepository({batch: lines})
        )
        report = service.reconcile_period(*batch, as_of=case.as_of)
        result = service.explain_financial_result(
            order_nos=["O1"], period=case.period, store_id=case.store_id, as_of=case.as_of
        )
        self.assertEqual(
            result,
            render_deterministic_financial_explanation(
                bridge=BRIDGE, discrepancies=report.discrepancies
            ),
        )
        pack = service.propose_discrepancy_hypotheses(
            *batch, as_of=case.as_of, finance_owner="复核员"
        )
        self.assertEqual(pack.subject_id, f"{case.store_id}:{case.period}")
        self.assertEqual([h.impact_amount for h in pack.hypotheses], [usd(500), usd(100)])
        for hypothesis, item in zip(pack.hypotheses, report.discrepancies, strict=True):
            self.assertIn(item.next_evidence, hypothesis.evidence_checklist)
            self.assertEqual(hypothesis.finance_owner, "复核员")
