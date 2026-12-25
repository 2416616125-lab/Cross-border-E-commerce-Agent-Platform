from dataclasses import replace
from datetime import date
from decimal import Decimal
from unittest import TestCase

from jun_commerce.domain.ads_operations import (
    AdTrafficFact,
    ExperimentInterferenceInput,
    InterferenceSeverity,
    ProfitScopeNote,
    StockoutRiskLevel,
    aggregate_single_group,
    assess_experiment_interference,
    build_inventory_ads_decision_card,
    estimate_ad_breakeven_budget,
)
from jun_commerce.domain.shared.money import Money

SCOPE = ProfitScopeNote(True, True, True, "点击后七天", "自然成交可能重叠")
EXPERIMENT = ExperimentInterferenceInput("e1", "竞价")


def estimate(margin=Decimal("0.30"), cents=100_000, scope=SCOPE):
    return estimate_ad_breakeven_budget(
        pre_ad_contribution_margin=margin, attributed_sales=Money(cents, "USD"), profit_scope=scope
    )


class TestBudget(TestCase):
    def test_cap_and_scope(self):
        result = estimate()
        self.assertEqual(result.estimated_budget_cap, Money(30_000, "USD"))
        self.assertEqual(result.breakeven_acos, Decimal("0.30"))
        self.assertEqual(result.breakeven_acos_display, "30.00%")
        self.assertEqual(
            result.caveats, ("非平台通用目标 ACOS，退款、归因与非广告销售差异会改变判断",)
        )
        self.assertIs(result.is_universal_target_acos, False)
        with self.assertRaises(ValueError):
            replace(result, is_universal_target_acos=True)
        with self.assertRaises(ValueError):
            replace(result, estimated_budget_cap=Money(30_000, "CNY"))

    def test_scope_gaps(self):
        for field in ("cogs_included", "platform_fee_included", "refund_included"):
            result = estimate(scope=replace(SCOPE, **{field: False}))
            self.assertIn(
                "口径尚未完整覆盖，真实决策需同口径补齐成本、费用、退款与增量评估", result.caveats
            )
            self.assertIn(estimate().caveats[0], result.caveats)
        for field in ("attribution_note", "organic_overlap_note"):
            with self.assertRaises(ValueError):
                replace(SCOPE, **{field: " "})

    def test_rounding_and_bounds(self):
        for margin, expected in (("0", 0), ("0.49999", 0), ("0.5", 1), ("1", 1)):
            self.assertEqual(estimate(Decimal(margin), 1).estimated_budget_cap.cents, expected)
        self.assertEqual(estimate(cents=0).estimated_budget_cap.cents, 0)
        with self.assertRaises(TypeError):
            estimate(0.3)
        for ratio in ("-0.01", "1.01", "NaN", "Infinity"):
            with self.assertRaises(ValueError):
                estimate(Decimal(ratio))
        with self.assertRaises(ValueError):
            estimate(cents=-1)


def card(days="5", inventory=50, **kwargs):
    fact = AdTrafficFact("a", date(2026, 1, 1), "shop", "c", "s", "USD", 7, 100, 40, 0, 100, 0)
    metrics = aggregate_single_group([fact], observation_cutoff=date(2026, 1, 20))
    return build_inventory_ads_decision_card(
        sku="s",
        store_id="shop",
        available_inventory=inventory,
        cover_days=Decimal(days),
        restock_eta_days=15,
        metrics=metrics,
        **kwargs,
    )


class TestInventoryCard(TestCase):
    def test_shortage_options(self):
        result = card()
        self.assertEqual(result.stockout_risk, StockoutRiskLevel.HIGH)
        self.assertIn("断货风险", result.risk_warning)
        self.assertIn("暂缓盲目扩量", result.risk_warning)
        self.assertEqual(
            [(o.action_name, o.owner) for o in result.options],
            [("控制流量", "广告运营"), ("替代商品", "商品运营"), ("到货核实", "供应链计划")],
        )
        self.assertTrue(all(o.impact_summary for o in result.options))
        self.assertIn("未知", result.options[0].impact_summary)
        self.assertIs(result.auto_budget_reduced, False)
        with self.assertRaises(ValueError):
            replace(result, auto_budget_reduced=True)
        with self.assertRaises(ValueError):
            card(ads_owner=" ")

    def test_boundaries(self):
        self.assertEqual(card("22", 0).stockout_risk, StockoutRiskLevel.HIGH)
        for days in ("15", "21.99"):
            self.assertEqual(card(days).stockout_risk, StockoutRiskLevel.MEDIUM)
        self.assertEqual(card("22").stockout_risk, StockoutRiskLevel.LOW)
        with self.assertRaises(ValueError):
            card("-1")
        with self.assertRaises(ValueError):
            card(inventory=-1)
        with self.assertRaises(ValueError):
            replace(card(), restock_eta_days=-1)


class TestInterference(TestCase):
    def test_multiple_changes_take_priority(self):
        item = replace(EXPERIMENT, concurrent_changes=("改价", "改图"), promotions=("大促",))
        report = assess_experiment_interference(item)
        self.assertEqual(report.severity, InterferenceSeverity.INVALIDATED_MULTI_VARIABLE)
        self.assertEqual(report.interference_factors, ("改价", "改图", "大促"))
        self.assertFalse(report.causal_attribution_reliable)
        self.assertIn("固定单一主变量重设实验", report.recommendation)

    def test_external_factors(self):
        item = replace(
            EXPERIMENT,
            promotions=("优惠券",),
            stockout_events=("售罄",),
            competitor_changes=("对手降价",),
            observation_window_days=14,
        )
        report = assess_experiment_interference(item)
        self.assertEqual(report.severity, InterferenceSeverity.CONFOUNDED_OBSERVE_WITH_CAUTION)
        self.assertFalse(report.causal_attribution_reliable)
        self.assertEqual(report.interference_factors, ("优惠券", "售罄", "对手降价"))
        for term in ("促销", "缺货", "竞品", "14 天"):
            self.assertIn(term, "".join(report.observation_limits))

    def test_clean_window(self):
        report = assess_experiment_interference(EXPERIMENT)
        self.assertEqual(report.severity, InterferenceSeverity.NONE)
        self.assertTrue(report.causal_attribution_reliable)
        self.assertFalse(report.statistical_significance_claimed)
        self.assertIn("不要求短期证明统计显著性", "".join(report.observation_limits))
        with self.assertRaises(ValueError):
            replace(report, statistical_significance_claimed=True)
