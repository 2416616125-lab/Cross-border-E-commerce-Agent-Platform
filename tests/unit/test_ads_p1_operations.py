from dataclasses import replace
from datetime import date
from decimal import Decimal
from unittest import TestCase

from jun_commerce.domain.ads_operations import (
    AdDimension,
    AdTrafficFact,
    DrilldownFilter,
    FunnelDiagnosticStage,
    aggregate_single_group,
    diagnose_funnel,
    drilldown_anomaly,
    filter_dimension_facts,
)
from jun_commerce.infrastructure.repositories.ads_operations_memory import (
    InMemoryAdTrafficRepository,
)

DAY = date(2026, 1, 2)
CUTOFF = date(2026, 1, 20)
FACT = AdTrafficFact(
    "f1",
    DAY,
    "shop",
    "campaign",
    "sku1",
    "USD",
    7,
    10000,
    200,
    20,
    10000,
    80000,
    "shoes",
    "exact",
    "blue shoes",
    "top",
)
FILTER = DrilldownFilter("shop", AdDimension.KEYWORDS, campaign_id="campaign")


class TestDimensionRead(TestCase):
    def test_repository_optional_filters(self):
        other = replace(FACT, fact_id="other", sku="sku2")
        long = replace(FACT, fact_id="long", attribution_window_days=14)
        repo = InMemoryAdTrafficRepository([FACT, other, long])
        self.assertEqual(repo.list_facts("shop"), (FACT, other, long))
        self.assertEqual(repo.list_facts("shop", sku="sku1"), (FACT, long))
        self.assertEqual(repo.list_facts("shop", attribution_window_days=7), (FACT, other))
        self.assertEqual(repo.list_facts("shop", sku="sku1", attribution_window_days=7), (FACT,))

    def test_dimensions_and_missing_fields(self):
        auto = replace(FACT, fact_id="auto", keyword_text=None, match_type=None, search_term=None)
        term = replace(FACT, fact_id="term", placement=None, match_type="broad")
        facts = (FACT, auto, term, replace(auto, fact_id="out", store_id="other"))
        self.assertEqual(filter_dimension_facts(facts, FILTER), facts[:3])
        result = drilldown_anomaly(facts, drill_filter=FILTER, observation_cutoff=CUTOFF)
        first, broad, exact = result.breakdown_rows
        self.assertIsNone(first.dimension_value)
        self.assertEqual(first.display_label, "自动投放（无关键词）")
        self.assertEqual((broad.match_type, exact.match_type), ("broad", "exact"))
        self.assertEqual(exact.dimension_value, "shoes")
        self.assertEqual(result.skipped_missing_dimension_count, 0)
        for dimension, expected, label in (
            (AdDimension.SEARCH_TERMS, (FACT, term), "blue shoes"),
            (AdDimension.PLACEMENT, (FACT, auto), "top"),
        ):
            scope = replace(FILTER, dimension=dimension)
            self.assertEqual(filter_dimension_facts(facts, scope), expected)
            result = drilldown_anomaly(facts, drill_filter=scope, observation_cutoff=CUTOFF)
            self.assertEqual(result.skipped_missing_dimension_count, 1)
            (row,) = result.breakdown_rows
            self.assertEqual((row.dimension_value, row.display_label), (label, label))
            self.assertIsNone(row.match_type)
            self.assertEqual(row.metrics.fact_count, 2)

    def test_invalid_scope(self):
        for change in (
            {"store_id": " "},
            {"campaign_id": ""},
            {"sku": " "},
            {"start_date": CUTOFF, "end_date": DAY},
            {"attribution_window_days": 0},
            {"attribution_window_days": True},
        ):
            with self.subTest(change=change), self.assertRaises((TypeError, ValueError)):
                replace(FILTER, **change)


class TestDrilldown(TestCase):
    def test_preserves_scope_and_inclusive_dates(self):
        scope = replace(
            FILTER,
            start_date=DAY,
            end_date=DAY,
            sku="sku1",
            currency=" usd ",
            attribution_window_days=7,
        )
        changes = (
            {"store_id": "other"},
            {"campaign_id": "other"},
            {"sku": "other"},
            {"currency": "CNY"},
            {"attribution_window_days": 14},
            {"business_date": date(2026, 1, 1)},
            {"business_date": date(2026, 1, 3)},
        )
        facts = [FACT, *(replace(FACT, fact_id=str(i), **c) for i, c in enumerate(changes))]
        result = drilldown_anomaly(facts, drill_filter=scope, observation_cutoff=CUTOFF)
        self.assertEqual(result.applied_filter, scope)
        self.assertEqual(scope.currency, "USD")
        for token in ("shop", "campaign", "sku1", "USD", "7", DAY.isoformat()):
            self.assertIn(token, result.filter_preservation_note)
        self.assertEqual(
            result.overall.groups, (aggregate_single_group([FACT], observation_cutoff=CUTOFF),)
        )
        self.assertEqual(result.breakdown_rows[0].metrics, result.overall.groups[0])

    def test_requires_campaign_and_unique_input(self):
        with self.assertRaisesRegex(ValueError, "drilldown requires campaign_id"):
            drilldown_anomaly(
                [FACT], drill_filter=replace(FILTER, campaign_id=None), observation_cutoff=CUTOFF
            )
        duplicates = [FACT, replace(FACT, store_id="other")]
        with self.assertRaisesRegex(ValueError, "duplicate fact_id"):
            filter_dimension_facts(duplicates, FILTER)
        with self.assertRaisesRegex(ValueError, "duplicate fact_id"):
            drilldown_anomaly(duplicates, drill_filter=FILTER, observation_cutoff=CUTOFF)

    def test_acc_035_and_042(self):
        zero = replace(
            FACT,
            impressions=0,
            clicks=0,
            attributed_orders=0,
            spend_cents=0,
            attributed_sales_cents=0,
        )
        facts = [
            zero,
            replace(FACT, fact_id="long", attribution_window_days=14),
            replace(FACT, fact_id="cn", currency="CNY"),
            replace(FACT, fact_id="currency", currency=None),
            replace(FACT, fact_id="window", attribution_window_days=None),
            replace(FACT, fact_id="future", business_date=date(2026, 1, 21)),
        ]
        result = drilldown_anomaly(facts, drill_filter=FILTER, observation_cutoff=CUTOFF)
        self.assertTrue(result.overall.is_partial)
        self.assertEqual(
            {r.fact_id for r in result.overall.blocked_records}, {"currency", "window", "future"}
        )
        metrics = tuple(row.metrics for row in result.breakdown_rows)
        self.assertEqual(metrics, result.overall.groups)
        self.assertEqual(
            [(m.group_key.currency, m.group_key.attribution_window_days) for m in metrics],
            [("CNY", 7), ("USD", 7), ("USD", 14)],
        )
        m = metrics[1]
        self.assertEqual((m.ctr, m.cpc, m.cvr, m.acos, m.roas), (None,) * 5)

    def test_weighted_breakdown_and_sample_threshold(self):
        second = replace(FACT, fact_id="second", spend_cents=10000, attributed_sales_cents=20000)
        result = drilldown_anomaly(
            [FACT, second],
            drill_filter=FILTER,
            observation_cutoff=CUTOFF,
            min_clicks_for_conclusion=401,
        )
        (row,) = result.breakdown_rows
        self.assertEqual(row.metrics.acos, Decimal("0.2"))
        self.assertIsNotNone(row.metrics.low_sample_warning)
        self.assertEqual(result.overall.groups, (row.metrics,))


class TestDiagnosis(TestCase):
    def test_stages_and_evidence(self):
        stage = FunnelDiagnosticStage
        limited = stage.SAMPLE_OR_ATTRIBUTION_LIMITED
        for impressions, clicks, orders, cutoff, expected in (
            (0, 0, 0, CUTOFF, (stage.IMPRESSION_LOW, limited)),
            (1000, 0, 0, CUTOFF, (stage.CLICK_LOW, limited)),
            (10000, 49, 3, CUTOFF, (stage.CLICK_LOW,)),
            (1000, 40, 0, CUTOFF, (stage.CONVERSION_LOW, limited)),
            (1000, 40, 1, CUTOFF, (stage.CONVERSION_LOW,)),
            (1000, 20, 1, CUTOFF, (limited,)),
            (1000, 40, 2, DAY, (limited,)),
            (8000, 40, 2, CUTOFF, (stage.HEALTHY_MONITOR,)),
        ):
            with self.subTest(expected=expected, clicks=clicks):
                fact = replace(
                    FACT, impressions=impressions, clicks=clicks, attributed_orders=orders
                )
                metrics = aggregate_single_group([fact], observation_cutoff=cutoff)
                result = diagnose_funnel(metrics)
                self.assertEqual(tuple(d.stage for d in result.directions), expected)
                self.assertEqual(result.low_sample_or_immature, limited in expected)
                self.assertEqual(result.group_key, metrics.group_key)
                self.assertEqual(result.observation_cutoff, cutoff)
                self.assertIn("非因果结论", result.caution_note)
                for direction in result.directions:
                    self.assertTrue(direction.investigation_directions)
                    self.assertTrue(direction.next_data_checklist)
                    self.assertIs(direction.is_causal_conclusion, False)
                    with self.assertRaises(ValueError):
                        replace(direction, is_causal_conclusion=True)
