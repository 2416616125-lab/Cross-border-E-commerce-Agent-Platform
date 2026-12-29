from dataclasses import replace
from datetime import date
from decimal import Decimal
from unittest import TestCase

import pytest

from jun_commerce.application import AdsOperationsService
from jun_commerce.domain.ads_operations import (
    AdTrafficFact,
    DataQualityIssueType,
    ExperimentInterferenceInput,
    InterferenceSeverity,
    ProfitScopeNote,
    SearchTermReviewPolicy,
    SearchTermReviewStatus,
    StockoutRiskLevel,
    aggregate_single_group,
    assess_experiment_interference,
    build_inventory_ads_decision_card,
    detect_ad_data_quality_issues,
    estimate_ad_breakeven_budget,
    review_search_terms,
    separate_brand_and_non_brand,
)
from jun_commerce.domain.shared.evidence import StopReason
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.repositories import InMemoryAdTrafficRepository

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


DAY = date(2026, 1, 1)
ROW = AdTrafficFact(
    "a", DAY, "shop", "brand", "s", "USD", 7, 100, 40, 1, 100, 200, keyword_text="Brand case"
)
GENERIC = replace(ROW, fact_id="b", search_term="case")
LAG = replace(ROW, fact_id="lag", spend_cents=0, attributed_sales_cents=500)


def test_inventory_card_blocks_unsynced_sales():
    metrics = aggregate_single_group([LAG], observation_cutoff=DAY)
    with pytest.raises(ValueError, match="^sales_without_spend_sync:"):
        build_inventory_ads_decision_card(
            sku=LAG.sku,
            store_id=LAG.store_id,
            available_inventory=50,
            cover_days=Decimal("5"),
            restock_eta_days=15,
            metrics=metrics,
        )


def split(*rows):
    return separate_brand_and_non_brand(rows, brand_terms=(" BRAND ", ""), observation_cutoff=DAY)


def test_brand_weighting_and_search_priority():
    report = split(
        ROW,
        replace(ROW, fact_id="c", spend_cents=150, attributed_sales_cents=800),
        GENERIC,
        replace(GENERIC, fact_id="d", spend_cents=300, attributed_sales_cents=1800),
        replace(ROW, fact_id="e", keyword_text=None),
    )
    assert report.brand_terms == ("brand",)
    assert report.unclassified_fact_count == 1
    assert report.brand_funnel.groups[0].acos == Decimal("0.25")
    assert report.non_brand_funnel.groups[0].acos == Decimal("0.2")
    assert not report.same_acos_target_valid and not report.incremental_lift_claimed
    assert {"自然流量", "复购", "搜索结构"} <= set(report.incremental_evidence_needed)


def test_brand_split_blocks_unsynced_sales_before_aggregation():
    service = AdsOperationsService(InMemoryAdTrafficRepository([replace(ROW, spend_cents=0)]))
    report = service.analyze_brand_split("shop", brand_terms=["brand"], observation_cutoff=DAY)
    assert report.brand_funnel.groups == ()
    (blocked,) = report.blocked_records
    assert blocked.fact_id == ROW.fact_id
    assert blocked.stop_reason is StopReason.SALES_WITHOUT_SPEND_SYNC
    assert blocked.reason == "归因销售已更新但花费未同步，先核完整性再谈效果"
    (alert,) = report.data_quality_alerts
    assert alert.issue_type == DataQualityIssueType.SALES_WITHOUT_SPEND_SYNC
    (lag_blocked,) = split(LAG).blocked_records
    assert lag_blocked.stop_reason is StopReason.SALES_WITHOUT_SPEND_SYNC


def test_split_counts_only_valid_unclassified_rows():
    blank = replace(ROW, keyword_text=None)
    report = split(
        blank,
        replace(blank, fact_id="late", business_date=date(2026, 1, 2)),
        replace(blank, fact_id="both", currency=None, spend_cents=0),
        replace(blank, fact_id="window", attribution_window_days=0),
        replace(GENERIC, spend_cents=0),
    )
    assert report.unclassified_fact_count == 1
    assert report.non_brand_funnel.groups == ()
    assert [row.fact_id for row in report.blocked_records] == ["late", "both", "window", "b"]
    assert "观察截点" in report.blocked_records[0].reason
    assert "币种" in report.blocked_records[1].reason


def test_split_preserves_grouping_and_blocks():
    report = split(
        ROW,
        replace(ROW, fact_id="c", currency="CNY"),
        replace(ROW, fact_id="d", attribution_window_days=14),
        replace(ROW, fact_id="e", currency=None),
        replace(GENERIC, attribution_window_days=None),
        replace(GENERIC, fact_id="f", attributed_sales_cents=0),
    )
    assert len(report.brand_funnel.groups) == 3
    assert [row.fact_id for row in report.blocked_records] == ["e", "b"]
    assert report.brand_funnel.blocked_records[0].fact_id == "e"
    assert report.non_brand_funnel.blocked_records[0].fact_id == "b"
    assert report.non_brand_funnel.groups[0].acos is None


def test_invalid_input():
    duplicate = replace(GENERIC, fact_id="a")
    with pytest.raises(ValueError, match="duplicate"):
        split(ROW, duplicate)
    with pytest.raises(ValueError, match="duplicate"):
        detect_ad_data_quality_issues([ROW, duplicate])
    with pytest.raises(ValueError):
        separate_brand_and_non_brand([ROW], brand_terms=[" "], observation_cutoff=DAY)
    with pytest.raises(ValueError):
        review_search_terms(["ok", " "], policy=None)


@pytest.mark.parametrize(
    "policy",
    [
        None,
        SearchTermReviewPolicy(("brand",), policy_version=" "),
        SearchTermReviewPolicy(policy_version="v1"),
        SearchTermReviewPolicy((" ",), policy_version="v1"),
    ],
)
def test_no_applicable_policy(policy):
    for item in review_search_terms(["brand", "case"], policy=policy):
        assert item.status == SearchTermReviewStatus.HANDOFF_NO_APPLICABLE_RULE
        assert item.handoff_required and not item.auto_batch_negated


def test_review_priority_and_monitoring():
    policy = SearchTermReviewPolicy(("Rival",), ("禁限词",), ("宽版",), "v1")
    items = review_search_terms(["RIVAL 宽版", "禁限词", "宽版", "普通"], policy=policy)
    assert [item.status for item in items] == [
        SearchTermReviewStatus.FLAG_TRADEMARK_OR_POLICY,
        SearchTermReviewStatus.FLAG_TRADEMARK_OR_POLICY,
        SearchTermReviewStatus.FIT_MISMATCH_REVIEW,
        SearchTermReviewStatus.ALLOW_WITH_MONITOR,
    ]
    assert items[0].matched_signals == ("rival", "宽版")
    assert [item.handoff_required for item in items] == [True, True, True, False]
    assert all(not item.legal_verdict_declared and not item.auto_batch_negated for item in items)


def test_review_preserves_combined_evidence_and_matches_literal_terms():
    policy = SearchTermReviewPolicy(
        ("Rival", "ＲＩＶＡＬ", "A+B"),
        ("包治", "100% guaranteed"),
        ("红色", "red"),
        "v3",
        "示例店政策",
    )
    raw = "ＲＩＶＡＬ 红色包治近视 100%   GUARANTEED"
    combined, clean, literal = review_search_terms(
        [raw, "arrival of one hundred AAB lights", "A+B-light"], policy=policy
    )
    assert combined.search_term == raw
    assert (combined.policy_version, combined.source) == ("v3", "示例店政策")
    assert combined.matched_trademarks == ("rival",)
    assert combined.matched_prohibited_phrases == ("包治", "100% guaranteed")
    assert combined.matched_incompatible_attributes == ("红色",)
    assert combined.handoff_required and "商品适配" in combined.reason
    assert not clean.matched_signals and not clean.handoff_required
    assert literal.matched_trademarks == ("a+b",)


@pytest.mark.parametrize(
    ("row", "expected", "issue"),
    [
        (
            ROW,
            {"expected_campaign_ids": ["lost"]},
            DataQualityIssueType.MISSING_HIGH_SPEND_CAMPAIGN,
        ),
        (replace(ROW, spend_cents=0), {}, DataQualityIssueType.SALES_WITHOUT_SPEND_SYNC),
        (replace(ROW, currency=None), {}, DataQualityIssueType.MISSING_ATTRIBUTION_OR_CURRENCY),
        (
            replace(ROW, attribution_window_days=0),
            {},
            DataQualityIssueType.MISSING_ATTRIBUTION_OR_CURRENCY,
        ),
        (ROW, {"expected_currencies": ["CNY"]}, DataQualityIssueType.UNEXPECTED_FILTER_DROP),
        (ROW, {"expected_attribution_windows": [14]}, DataQualityIssueType.UNEXPECTED_FILTER_DROP),
    ],
)
def test_quality_blocks(row, expected, issue):
    report = detect_ad_data_quality_issues([row], **expected)
    assert not report.ready_for_analysis
    (alert,) = report.alerts
    assert alert.issue_type == issue and alert.affected_ids
    assert alert.verification_step in report.completeness_checklist


def test_read_only_service():
    other = replace(GENERIC, sku="other", spend_cents=0)
    service = AdsOperationsService(InMemoryAdTrafficRepository([ROW, other]))
    filters = dict(
        sku="s", campaign_id="brand", attribution_window_days=7, start_date=DAY, end_date=DAY
    )
    report = service.analyze_brand_split(
        "shop", brand_terms=["brand"], observation_cutoff=DAY, **filters
    )
    assert report == split(ROW)
    audit = service.audit_data_quality(
        "shop",
        expected_currencies=["USD"],
        expected_campaign_ids=["brand"],
        expected_attribution_windows=[7],
        **filters,
    )
    assert audit.ready_for_analysis and not audit.alerts
    assert not service.audit_data_quality("shop").ready_for_analysis
    assert (
        service.estimate_breakeven_budget(
            pre_ad_contribution_margin=Decimal("0.30"),
            attributed_sales=Money(100_000, "USD"),
            profit_scope=SCOPE,
        )
        == estimate()
    )
    decision = service.build_inventory_decision_card(
        sku="s",
        store_id="shop",
        available_inventory=50,
        cover_days=Decimal("5"),
        restock_eta_days=15,
        metrics=report.brand_funnel.groups[0],
    )
    assert not decision.auto_budget_reduced
    assert service.assess_experiment_interference(EXPERIMENT) == assess_experiment_interference(
        EXPERIMENT
    )
    assert service.review_search_terms(["case"], policy=None)[0].handoff_required


def test_empty_data_and_overlapping_quality_issues():
    assert not detect_ad_data_quality_issues([]).ready_for_analysis
    report = detect_ad_data_quality_issues(
        [replace(ROW, currency=None, spend_cents=0)],
        expected_campaign_ids=["missing"],
        expected_currencies=["USD"],
    )
    assert {alert.issue_type for alert in report.alerts} == set(DataQualityIssueType)
    assert not report.ready_for_analysis
