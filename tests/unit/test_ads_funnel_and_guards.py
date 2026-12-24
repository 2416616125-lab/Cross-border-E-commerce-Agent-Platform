from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime
from decimal import Decimal
from unittest import TestCase

from jun_commerce.domain.ads_operations import (
    AdAdjustmentType,
    AdGroupKey,
    AdTrafficFact,
    aggregate_single_group,
    build_control_plane_intent,
    create_ad_adjustment_proposal,
    evaluate_search_term_verdict,
    group_and_aggregate_funnel,
)
from jun_commerce.domain.shared.control_plane import (
    ActionType,
    ControlPlane,
    PermissionDenied,
    PolicyOutcome,
    PolicyRegistry,
    PolicyVersion,
    Role,
)
from jun_commerce.domain.shared.evidence import StopReason
from jun_commerce.domain.shared.money import CurrencyMismatchError, Money, safe_ratio

CUTOFF = date(2026, 1, 8)
ROW = AdTrafficFact(
    "f1", date(2026, 1, 1), "store", "campaign", "sku", " usd ", 7, 10000, 200, 20, 10000, 80000
)


class TestFunnel(TestCase):
    def test_acc_033_classroom(self):
        m = aggregate_single_group([ROW], observation_cutoff=CUTOFF)
        self.assertEqual(
            (m.ctr_display, m.cpc_display, m.cvr_display, m.acos_display, m.roas_display),
            ("2.00%", "0.50", "10.00%", "12.50%", "8.00"),
        )
        self.assertEqual(m.spend, Money(10000, "USD"))
        self.assertIn("平台归因不等同于因果增量", m.attribution_maturity_note)
        self.assertIsNone(m.low_sample_warning)
        self.assertTrue(evaluate_search_term_verdict(m).allowed)

    def test_acc_034_weighted(self):
        other = replace(ROW, fact_id="f2", spend_cents=2500, attributed_sales_cents=5000)
        m = aggregate_single_group([ROW, other], observation_cutoff=CUTOFF)
        self.assertEqual(m.acos, safe_ratio(12500, 85000))
        self.assertEqual(m.acos_display, "14.71%")
        self.assertEqual(m.naive_row_avg_acos_display, "31.25%")
        zero = replace(other, attributed_sales_cents=0)
        m = aggregate_single_group([ROW, zero], observation_cutoff=CUTOFF)
        self.assertEqual(m.acos, Decimal("0.15625"))
        self.assertEqual(m.naive_row_avg_acos, Decimal("0.125"))

    def test_acc_035_groups(self):
        cny = replace(ROW, fact_id="c", currency="CNY")
        long = replace(ROW, fact_id="w", attribution_window_days=14)
        store = replace(ROW, fact_id="s", store_id="z")
        result = group_and_aggregate_funnel([store, long, ROW, cny], observation_cutoff=CUTOFF)
        self.assertFalse(result.is_partial)
        self.assertEqual(
            [g.group_key for g in result.groups],
            [
                AdGroupKey("store", "CNY", 7),
                AdGroupKey("store", "USD", 7),
                AdGroupKey("store", "USD", 14),
                AdGroupKey("z", "USD", 7),
            ],
        )
        self.assertIn("尚未完全成熟", result.groups[2].attribution_maturity_note)
        with self.assertRaises(CurrencyMismatchError):
            aggregate_single_group([ROW, cny], observation_cutoff=CUTOFF)
        for rows in ([], [ROW, long], [ROW, store], [ROW, ROW]):
            with self.assertRaises(ValueError):
                aggregate_single_group(rows, observation_cutoff=CUTOFF)

    def test_acc_035_blocked(self):
        invalid = [
            replace(ROW, fact_id="a", currency="  "),
            replace(ROW, fact_id="b", currency=None),
            replace(ROW, fact_id="c", attribution_window_days=None),
            replace(ROW, fact_id="d", attribution_window_days=0),
            replace(ROW, fact_id="e", business_date=date(2026, 1, 9)),
        ]
        result = group_and_aggregate_funnel([ROW, *invalid], observation_cutoff=CUTOFF)
        self.assertTrue(result.is_partial)
        self.assertEqual(result.groups[0].fact_count, 1)
        self.assertEqual(len(result.blocked_records), len(invalid))
        for index, row in enumerate(invalid):
            block = result.blocked_records[index]
            self.assertEqual(block.fact_id, row.fact_id)
            self.assertIs(block.stop_reason, StopReason.MISSING_ATTRIBUTION_OR_CURRENCY)
            self.assertEqual(block.observation_cutoff, CUTOFF)
            self.assertTrue(block.alternative_action)
            with self.assertRaises(ValueError):
                aggregate_single_group([ROW, row], observation_cutoff=CUTOFF)
        self.assertIn("晚于", result.blocked_records[-1].reason)

    def test_acc_042_zero_denominators(self):
        empty = replace(
            ROW,
            impressions=0,
            clicks=0,
            attributed_orders=0,
            spend_cents=0,
            attributed_sales_cents=0,
        )
        m = aggregate_single_group([empty], observation_cutoff=CUTOFF)
        for name in ("ctr", "cpc", "cvr", "acos", "roas", "naive_row_avg_acos"):
            self.assertIsNone(getattr(m, name))
            self.assertIsNone(getattr(m, name + "_display"))
        m = aggregate_single_group([replace(ROW, spend_cents=0)], observation_cutoff=CUTOFF)
        self.assertEqual(m.acos_display, "0.00%")
        self.assertIsNone(m.roas)

    def test_latest_date_and_rounding(self):
        latest = replace(ROW, fact_id="new", business_date=CUTOFF, clicks=2, spend_cents=1)
        m = aggregate_single_group([latest, ROW], observation_cutoff=CUTOFF)
        self.assertIn(str(CUTOFF), m.attribution_maturity_note)
        m = aggregate_single_group([latest], observation_cutoff=CUTOFF)
        self.assertEqual(m.cpc, Decimal("0.005"))
        self.assertEqual(m.cpc_display, "0.01")

    def test_strict_inputs(self):
        for field in (
            "impressions",
            "clicks",
            "attributed_orders",
            "spend_cents",
            "attributed_sales_cents",
            "attribution_window_days",
        ):
            for bad in (True, 1.0):
                with self.assertRaises(TypeError):
                    replace(ROW, **{field: bad})
            if field != "attribution_window_days":
                with self.assertRaises(ValueError):
                    replace(ROW, **{field: -1})
        with self.assertRaises(TypeError):
            replace(ROW, business_date=datetime(2026, 1, 1))
        with self.assertRaises(ValueError):
            replace(ROW, sku=" ")
        with self.assertRaises(TypeError):
            group_and_aggregate_funnel(
                [], observation_cutoff=CUTOFF, min_clicks_for_conclusion=False
            )

    def test_guard_preserves_threshold_and_warning_independently(self):
        metrics = aggregate_single_group(
            [replace(ROW, clicks=30, attributed_orders=1)],
            observation_cutoff=CUTOFF,
            min_clicks_for_conclusion=31,
        )
        self.assertEqual(metrics.min_clicks_threshold, 31)
        self.assertIsNotNone(metrics.low_sample_warning)
        self.assertFalse(evaluate_search_term_verdict(metrics).allowed)
        for m in (
            replace(metrics, low_sample_warning=None),
            replace(metrics, min_clicks_threshold=30),
        ):
            self.assertFalse(evaluate_search_term_verdict(m, min_clicks=10).allowed)

    def test_guard_uses_latest_business_date(self):
        latest = replace(ROW, fact_id="latest", business_date=CUTOFF)
        metrics = aggregate_single_group([ROW, latest], observation_cutoff=CUTOFF)
        self.assertIs(metrics.attribution_mature, False)
        self.assertFalse(evaluate_search_term_verdict(metrics).allowed)

    def test_guard_input_validation(self):
        metrics = aggregate_single_group([ROW], observation_cutoff=ROW.business_date)
        with self.assertRaises(TypeError):
            replace(metrics, attribution_mature=1)
        for value, error in ((True, TypeError), (0, ValueError), (-1, ValueError)):
            with self.assertRaises(error):
                replace(metrics, min_clicks_threshold=value)
            with self.assertRaises(error):
                evaluate_search_term_verdict(metrics, min_clicks=value)
            with self.assertRaises(error):
                group_and_aggregate_funnel(
                    [], observation_cutoff=CUTOFF, min_clicks_for_conclusion=value
                )

    def test_fr_071_sample_guard(self):
        for clicks, orders in ((5, 0), (29, 1), (30, 0), (30, 1)):
            m = aggregate_single_group(
                [replace(ROW, clicks=clicks, attributed_orders=orders)], observation_cutoff=CUTOFF
            )
            decision = evaluate_search_term_verdict(m)
            self.assertEqual(decision.allowed, (clicks, orders) == (30, 1))
            self.assertEqual(decision.observation_cutoff, CUTOFF)
            if not decision.allowed:
                self.assertTrue(m.low_sample_warning)
                self.assertIn("预算上限", decision.alternative_suggestion)
                self.assertIsNone(decision.stop_reason)


class TestProposals(TestCase):
    def setUp(self):
        self.fields = dict(
            proposal_id="p",
            store_id="s",
            campaign_id="c",
            currency="USD",
            attribution_window_days=7,
            adjustment_type=AdAdjustmentType.BID_CHANGE,
            why_change="控制花费",
            what_to_change="降低竞价",
            observation_window_days=7,
            stop_or_rollback_evidence="超预算即停止并恢复原竞价",
            budget_cap=Money(10000, "USD"),
            owner="运营负责人",
            requested_by_role=Role.ADS_OPERATOR,
        )

    def test_fr_071_reject_unauthorized_or_missing_scope(self):
        for role in (Role.VIEWER, Role.BUYER, Role.CS_AGENT, "ads_operator"):
            with self.assertRaises(PermissionDenied):
                create_ad_adjustment_proposal(**(self.fields | {"requested_by_role": role}))
        for changes in (
            {"currency": " "},
            {"currency": None},
            {"attribution_window_days": None},
            {"attribution_window_days": 0},
            {"attribution_window_days": True},
        ):
            with self.assertRaisesRegex(
                ValueError, StopReason.MISSING_ATTRIBUTION_OR_CURRENCY.value
            ):
                create_ad_adjustment_proposal(**(self.fields | changes))

    def test_fr_072_direct_construction_guards(self):
        proposal = create_ad_adjustment_proposal(**self.fields)
        for changes in (
            {"why_change": " "},
            {"what_to_change": ""},
            {"observation_window_days": 0},
            {"stop_or_rollback_evidence": ""},
            {"owner": " "},
            {"approval_required": False},
            {"approval_required": 1},
            {"execution_mode": "auto"},
            {"budget_cap": Money(-1, "USD")},
            {"budget_cap": Money(0, "CNY")},
            {"adjustment_type": "bid_change"},
        ):
            with self.assertRaises((TypeError, ValueError)):
                replace(proposal, **changes)
        with self.assertRaises(PermissionDenied):
            replace(proposal, requested_by_role=Role.BUYER)
        with self.assertRaises(FrozenInstanceError):
            proposal.approval_required = False
        with self.assertRaises(ValueError):
            build_control_plane_intent(proposal, idempotency_key=" ")

    def test_ads_003_requires_approval(self):
        registry = PolicyRegistry()
        registry.register(PolicyVersion("v1", currency="USD"))
        plane = ControlPlane(registry)
        for role in (Role.ADS_OPERATOR, Role.PLANNER, Role.ADMIN):
            proposal = create_ad_adjustment_proposal(**(self.fields | {"requested_by_role": role}))
            self.assertIs(proposal.approval_required, True)
            self.assertEqual(proposal.execution_mode, "external_manual_after_approval")
            intent = build_control_plane_intent(proposal, idempotency_key=role.value)
            self.assertIs(intent.action_type, ActionType.AD_ADJUSTMENT)
            self.assertEqual(intent.amount, proposal.budget_cap)
            self.assertIs(intent.actor_role, role)
            self.assertTrue(intent.reversibility)
            self.assertEqual(intent.idempotency_key, role.value)
            self.assertIs(plane.evaluate(intent).outcome, PolicyOutcome.APPROVAL)
