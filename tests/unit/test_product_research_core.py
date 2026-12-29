from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Any
from unittest import TestCase

from jun_commerce.domain.product_research import (
    CompositeScoreInput,
    DuplicateListingConflictError,
    KeywordCompetition,
    PipelineStage,
    RecommendationAction,
    ReviewSample,
    ScoreGrade,
    compute_category_tree,
    compute_composite_score,
    compute_keyword_research,
    compute_review_analysis,
    compute_supplier_sourcing,
)
from jun_commerce.domain.product_research.calculators import (
    compute_competitor_analysis,
    compute_listing_quality_score,
    compute_market_overview,
    compute_profit_breakdown,
    compute_trend_analysis,
    estimate_monthly_sales,
)
from jun_commerce.domain.product_research.models import (
    FeeSchedule,
    FulfillmentTierFee,
    MarketListingSample,
    Marketplace,
    NumericStats,
    ParsedIntent,
    PriceStats,
    ProfitInput,
    ResearchIntent,
    SizeTier,
    ToolResult,
    TrendDirection,
    TrendPoint,
    parse_marketplace,
)
from jun_commerce.domain.product_research.report import render_research_report
from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.money import CurrencyMismatchError, Money
from jun_commerce.infrastructure.scrapers import load_golden_research_provider

US = Marketplace.US
EMPTY = MarketListingSample("a", "", None, None, None)
SMALL = SizeTier.SMALL_STANDARD


def usd(cents: int) -> Money:
    return Money(cents, "USD")


def schedule() -> FeeSchedule:
    tiers = tuple(
        FulfillmentTierFee(size, usd(base), usd(20), 200, usd(50))
        for size, base in (
            (SizeTier.SMALL_STANDARD, 300),
            (SizeTier.LARGE_STANDARD, 400),
            (SizeTier.OVERSIZE, 700),
        )
    )
    return FeeSchedule(
        "v1", US, "USD", Decimal(".15"), (("special", Decimal(".1")),), usd(30), tiers
    )


def points(*values: int) -> tuple[TrendPoint, ...]:
    return tuple(TrendPoint(f"2026-{i:02}", Decimal(v)) for i, v in enumerate(values, 1))


class ModelTests(TestCase):
    def test_marketplaces(self) -> None:
        self.assertEqual(len(ResearchIntent), 11)
        for name in ("US", "CA", "JP", "DE", "UK"):
            self.assertEqual(parse_marketplace(f" {name.lower()} ").value, name)
        for raw in (None, "", "  "):
            self.assertIs(parse_marketplace(raw), US)
        with self.assertRaises(ValueError):
            parse_marketplace("FR")

    def test_snapshot_and_utc(self) -> None:
        params = {"x": "1"}
        request = ParsedIntent(ResearchIntent.PROFIT, "key", additional_params=params)
        params["x"] = "2"
        self.assertEqual(request.additional_params, {"x": "1"})
        with self.assertRaises(FrozenInstanceError):
            request.keyword = "changed"  # type: ignore[misc]
        result = ToolResult(
            "trend", (), "source", "evidence", Confidence.LOW, datetime(2026, 1, 1, tzinfo=UTC)
        )
        for zone in (None, timezone(timedelta(hours=8))):
            with self.assertRaises(ValueError):
                replace(result, updated_at=datetime(2026, 1, 1, tzinfo=zone))

    def test_invalid_inputs(self) -> None:
        invalid: tuple[Any, ...] = (True, 0.1, Decimal("NaN"), Decimal("Infinity"), Decimal("-1"))
        for value in invalid:
            with self.subTest(value=value):
                for build in (
                    lambda value=value: TrendPoint("x", value),
                    lambda value=value: replace(EMPTY, rating=value),
                    lambda value=value: replace(schedule(), default_referral_rate=value),
                    lambda value=value: ProfitInput(usd(1), usd(0), 1, SMALL, US, duty_rate=value),
                    lambda value=value: replace(EMPTY, review_count=value),
                    lambda value=value: ProfitInput(usd(1), usd(0), value, SMALL, US),
                    lambda value=value: ProfitInput(value, usd(0), 1, SMALL, US),
                ):
                    with self.assertRaises((ValueError, TypeError)):
                        build()
        with self.assertRaises(ValueError):
            replace(EMPTY, rating=Decimal("5.01"))
        with self.assertRaises(ValueError):
            replace(EMPTY, bsr=0)
        with self.assertRaises(ValueError):
            TrendPoint(" ", Decimal(0))


class MarketTests(TestCase):
    def test_market_conflicting_asin_order_independent(self) -> None:
        a = replace(EMPTY, price=usd(100))
        for price in (usd(101), Money(100, "CAD")):
            b = replace(a, price=price)
            for rows in ((a, b), (b, a)):
                with self.assertRaises(DuplicateListingConflictError):
                    compute_market_overview("x", US, rows)

    def test_competitor_conflicting_asin_order_independent(self) -> None:
        other = replace(EMPTY, asin="b")
        for changed in (replace(EMPTY, title="new"), replace(EMPTY, bsr=10)):
            for rows in ((EMPTY, other, changed), (changed, other, EMPTY)):
                with self.assertRaises(DuplicateListingConflictError):
                    compute_competitor_analysis("x", US, rows)

    def test_duplicate_asin_whitespace(self) -> None:
        a = replace(EMPTY, asin=" B001 ", price=usd(100))
        b = replace(a, asin="B001")
        for rows in ((a, b), (b, a)):
            self.assertEqual(compute_market_overview("x", US, rows).total_product_count, 1)
            self.assertEqual(compute_competitor_analysis("x", US, rows).asins, ("B001",))
        for conflict in (replace(b, title="other"), replace(b, price=Money(100, "GBP"))):
            with self.assertRaises(DuplicateListingConflictError):
                compute_market_overview("x", US, (a, conflict))

    def test_duplicate_asin_missing_price_conflict(self) -> None:
        priced = replace(EMPTY, price=usd(0))
        for compute in (compute_market_overview, compute_competitor_analysis):
            for rows in ((EMPTY, priced), (priced, EMPTY)):
                with self.assertRaises(DuplicateListingConflictError):
                    compute("x", US, rows)

    def test_duplicate_asin_conflicting_brand_and_rating(self) -> None:
        a = replace(EMPTY, brand="A", rating=Decimal(4))
        for b in (replace(a, brand="B"), replace(a, rating=Decimal(5))):
            for compute in (compute_market_overview, compute_competitor_analysis):
                for rows in ((a, b), (b, a)):
                    with self.assertRaises(DuplicateListingConflictError):
                        compute("x", US, rows)

    def test_overview(self) -> None:
        a = replace(
            EMPTY,
            price=usd(100),
            rating=Decimal(4),
            review_count=0,
            brand=" B ",
            is_new_product=True,
        )
        b = replace(a, asin="b", price=usd(201), rating=Decimal(5), review_count=9, brand="A")
        c = replace(EMPTY, asin="c", brand="B")
        result = compute_market_overview(
            "x", US, [a, a, b, c, replace(EMPTY, asin="d")], top_brand_limit=1
        )
        self.assertEqual(result.total_product_count, 4)
        self.assertEqual(
            result.price_stats,
            PriceStats("USD", usd(151), usd(151), usd(100), usd(201), usd(51), 2),
        )
        self.assertEqual(
            result.rating_stats,
            NumericStats(Decimal("4.5"), Decimal("4.5"), Decimal(4), Decimal(5), 2),
        )
        self.assertEqual(
            result.review_stats,
            NumericStats(Decimal("4.5"), Decimal("4.5"), Decimal(0), Decimal(9), 2),
        )
        self.assertEqual(result.brand_count, 2)
        self.assertEqual(result.brand_concentration, Decimal(2) / 3)
        self.assertEqual(result.top_brands[0].brand, "B")
        self.assertEqual(result.new_product_count, 2)
        self.assertEqual(result.new_product_ratio, Decimal(".5"))

    def test_population_and_brand_ties(self) -> None:
        rows = [
            replace(EMPTY, asin=name, brand=name, price=usd(v))
            for name, v in (("D", 100), ("C", 200), ("B", 300), ("A", 600))
        ]
        result = compute_market_overview("x", US, rows)
        self.assertEqual(
            result.price_stats,
            PriceStats("USD", usd(300), usd(250), usd(100), usd(600), usd(187), 4),
        )
        self.assertEqual([b.brand for b in result.top_brands], ["A", "B", "C"])
        self.assertEqual(result.brand_concentration, Decimal(".75"))

    def test_missing(self) -> None:
        result = compute_market_overview("x", US, [])
        self.assertTrue(result.note)
        self.assertEqual(result.total_product_count, 0)
        self.assertIsNone(result.new_product_ratio)
        result = compute_market_overview("x", US, [replace(EMPTY, brand=" ")])
        self.assertIsNone(result.brand_concentration)
        self.assertIsNone(result.price_stats)
        self.assertIsNone(result.review_stats)
        self.assertIsNone(result.rating_stats)

    def test_currency(self) -> None:
        for compute in (compute_market_overview, compute_competitor_analysis):
            with self.assertRaises(CurrencyMismatchError):
                compute(
                    "x",
                    US,
                    [replace(EMPTY, price=usd(1)), replace(EMPTY, asin="b", price=Money(2, "CAD"))],
                )

    def test_quality(self) -> None:
        for length, bullets, images, expected in (
            (0, 0, 0, 0),
            (39, 2, 3, 26),
            (40, 3, 4, 48),
            (79, 4, 6, 48),
            (80, 5, 7, 75),
            (200, 5, 7, 75),
            (201, 0, 0, 15),
        ):
            row = replace(EMPTY, title="a" * length, bullet_count=bullets, image_count=images)
            self.assertEqual(compute_listing_quality_score(row), expected)
            self.assertEqual(
                compute_listing_quality_score(replace(row, has_video=True)), expected + 10
            )
            self.assertEqual(
                compute_listing_quality_score(replace(row, has_video=True, has_a_plus=True)),
                expected + 25,
            )

    def test_sales(self) -> None:
        self.assertIsNone(estimate_monthly_sales(None, None))
        self.assertEqual(estimate_monthly_sales(None, 11), 5)
        for rank, expected in (
            (100, 3000),
            (101, 1000),
            (1000, 1000),
            (1001, 300),
            (10000, 300),
            (10001, 50),
        ):
            self.assertEqual(estimate_monthly_sales(rank, 11), expected)
        with self.assertRaises(ValueError):
            estimate_monthly_sales(0, 4)

    def test_competitors(self) -> None:
        b = replace(EMPTY, asin="b", price=usd(500), rating=Decimal(3), bsr=1)
        a = replace(EMPTY, price=usd(100), rating=Decimal(4))
        result = compute_competitor_analysis("x", US, [b, a, b, replace(EMPTY, asin=" ")])
        self.assertEqual(result.asins, ("b", "a"))
        self.assertEqual(result.competitor_count, 2)
        self.assertEqual(result.competitors[0].estimated_monthly_sales, 3000)
        self.assertEqual((result.price_min, result.price_max), (usd(100), usd(500)))
        self.assertEqual(result.avg_rating, Decimal("3.5"))
        self.assertIsNone(compute_competitor_analysis("x", US, [EMPTY]).avg_rating)


class TrendTests(TestCase):
    def test_out_of_order_duplicate_month_cannot_mask_downtrend(self) -> None:
        jan, feb = points(10, 8)
        duplicate_2026_2 = replace(feb, label="2026-2")
        for data in ((feb, jan), (duplicate_2026_2, jan, feb)):
            with self.subTest(data=data):
                result = compute_trend_analysis("x", US, data)
                self.assertIs(result.direction, TrendDirection.DOWN)
                self.assertEqual(result.growth_rate, Decimal(-20))
                self.assertEqual(result.trend_data, (jan, feb))
                self.assertEqual([p.label for p in result.trend_data], ["2026-01", "2026-02"])
                evidence = result.trend_evidence
                assert evidence is not None
                self.assertEqual(evidence.earlier_avg, Decimal(10))
                self.assertEqual(evidence.recent_avg, Decimal(8))

    def test_mixed_periods_preserve_adapter_order(self) -> None:
        jan, feb = points(10, 8)
        data = (feb, TrendPoint("week A", Decimal(9)), jan)
        self.assertEqual(compute_trend_analysis("x", US, data).trend_data, data)

    def test_duplicate_month_does_not_mask_downtrend(self) -> None:
        jan, feb = points(10, 8)
        for duplicate in (jan, replace(jan, label="2026-1")):
            result = compute_trend_analysis("x", US, (jan, duplicate, feb))
            self.assertIs(result.direction, TrendDirection.DOWN)
            self.assertEqual(result.growth_rate, Decimal(-20))
            self.assertIsNone(result.yoy_growth)
            self.assertEqual(result.trend_data, (jan, feb))

    def test_duplicate_month_does_not_change_growth_rate(self) -> None:
        data = points(10, 20, 30, 40)
        expected = compute_trend_analysis("x", US, data)
        for point in data:
            self.assertEqual(compute_trend_analysis("x", US, (*data, point)), expected)

    def test_duplicate_month_evidence_consistency(self) -> None:
        jan, feb, mar = points(10, 8, 6)
        result = compute_trend_analysis("x", US, (replace(jan, label="2026-1"), feb, jan, mar, feb))
        evidence = result.trend_evidence
        assert evidence is not None
        self.assertEqual(evidence.earlier_period, (jan,))
        self.assertEqual(evidence.recent_period, (feb, mar))
        self.assertEqual(evidence.earlier_period + evidence.recent_period, result.trend_data)
        self.assertEqual((evidence.earlier_avg, evidence.recent_avg), (Decimal(10), Decimal(7)))
        self.assertEqual([p.month for p in result.peak_months], [1, 2, 3])

    def test_normalized_period_conflicts(self) -> None:
        for first, second, expected in (
            ("2026-1", "2026-01", "2026-01"),
            (" Week A ", "week a", " Week A "),
        ):
            a, b = TrendPoint(first, Decimal(1)), TrendPoint(second, Decimal(2))
            for data in ((a, b), (b, a)):
                with self.assertRaisesRegex(ValueError, "^Conflicting duplicate trend period$"):
                    compute_trend_analysis("x", US, data)
            result = compute_trend_analysis("x", US, (a, replace(b, value=a.value)))
            self.assertEqual(result.trend_data, (replace(a, label=expected),))
            self.assertIsNone(result.growth_rate)

    def test_yoy_growth_uses_only_matched_months(self) -> None:
        prior = (TrendPoint("2025-1", Decimal(10)), TrendPoint("2025-02", Decimal(30)))
        current = points(20, 40, 90)
        result = compute_trend_analysis("x", US, (*prior, *current, current[0]))
        self.assertEqual(compute_trend_analysis("x", US, (*current, *prior)), result)
        self.assertEqual(result.growth_rate, Decimal(150))
        self.assertEqual(result.yoy_growth, Decimal(50))
        self.assertEqual(
            compute_trend_analysis("x", US, (*prior, *current[:2])).yoy_growth, Decimal(50)
        )

    def test_yoy_requires_positive_prior_average_and_matching_month(self) -> None:
        jan = points(10)[0]
        for prior in (TrendPoint("2025-01", Decimal(0)), TrendPoint("2025-02", Decimal(5))):
            self.assertIsNone(compute_trend_analysis("x", US, (prior, jan)).yoy_growth)
        data = (TrendPoint("2024-01", Decimal(5)), TrendPoint("2025-01", Decimal(15)), jan)
        self.assertEqual(compute_trend_analysis("x", US, data).yoy_growth, Decimal(25))

    def test_down_threshold_with_mixed_decimal_exponents(self) -> None:
        data = tuple(
            TrendPoint(str(i), Decimal(v)) for i, v in enumerate(("10", "1e-30", "9", "0"))
        )
        self.assertIs(compute_trend_analysis("x", US, data).direction, TrendDirection.DOWN)

    def test_up_threshold_with_mixed_decimal_exponents(self) -> None:
        data = tuple(
            TrendPoint(str(i), Decimal(v)) for i, v in enumerate(("10", "0", "11", "1e-30"))
        )
        self.assertIs(compute_trend_analysis("x", US, data).direction, TrendDirection.UP)

    def test_trend_direction_independent_of_decimal_context(self) -> None:
        for precision in (6, 28, 60):
            with localcontext() as ctx:
                ctx.prec = precision
                for values, direction in (
                    (("1e500", "1e-500", "9e499", "0"), TrendDirection.DOWN),
                    (("1e500", "0", "1.1e500", "1e-500"), TrendDirection.UP),
                    (("1e500", "0", "1.1e500", "0"), TrendDirection.STABLE),
                ):
                    data = tuple(TrendPoint(str(i), Decimal(v)) for i, v in enumerate(values))
                    self.assertIs(compute_trend_analysis("x", US, data).direction, direction)
                data = points(10, 0, 10) + (TrendPoint("2026-04", Decimal("1e-30")),)
                self.assertEqual(
                    compute_trend_analysis("x", US, data).growth_rate, Decimal("1e-29")
                )

    def test_peaks_requires_three_valid_months(self) -> None:
        invalid = tuple(
            TrendPoint(label, Decimal(99)) for label in ("bad", "2026-00", "2026-13", "0000-01")
        )
        self.assertEqual(compute_trend_analysis("x", US, points(1, 2) + invalid).peak_months, ())

    def test_peaks_requires_three_distinct_months(self) -> None:
        a, b = points(1, 2)
        self.assertEqual(compute_trend_analysis("x", US, (a, b, a, b)).peak_months, ())

    def test_peaks_never_returns_duplicate_months(self) -> None:
        a, b, c = points(5, 5, 1)
        earlier = TrendPoint("2025-12", Decimal(5))
        peaks = compute_trend_analysis("x", US, (b, a, a, c, earlier, b)).peak_months
        self.assertEqual(
            [(p.rank, p.label) for p in peaks], [(1, "2025-12"), (2, "2026-01"), (3, "2026-02")]
        )

    def test_conflicting_month_rejected_before_minimum_count(self) -> None:
        a = points(1)[0]
        b = replace(a, value=Decimal(2))
        for data in ((a, b), (b, a)):
            with self.assertRaisesRegex(ValueError, "^Conflicting duplicate trend period$"):
                compute_trend_analysis("x", US, data)

    def test_repeating_average_boundary(self) -> None:
        result = compute_trend_analysis("x", US, points(3, 3, 4, 3, 4, 4))
        self.assertIs(result.direction, TrendDirection.STABLE)
        self.assertEqual(result.growth_rate, Decimal(10))

    def test_boundaries(self) -> None:
        for recent, direction in ((15, "up"), (11, "stable"), (9, "stable"), (8, "down")):
            result = compute_trend_analysis("x", US, points(9, 11, recent, recent))
            self.assertIs(result.direction, TrendDirection(direction))
            self.assertEqual(result.growth_rate, Decimal((recent - 10) * 10))
            self.assertIsNone(result.yoy_growth)

    def test_peaks_and_evidence(self) -> None:
        data = points(1, 3, 7, 7) + (TrendPoint("2026-13", Decimal(99)),)
        result = compute_trend_analysis("x", US, data, timeframe="5m")
        self.assertEqual([(m.rank, m.month) for m in result.peak_months], [(1, 3), (2, 4), (3, 2)])
        evidence = result.trend_evidence
        assert evidence
        self.assertEqual(evidence.earlier_period, data[:2])
        self.assertEqual(evidence.recent_period, data[2:])
        self.assertEqual(evidence.recent_avg, Decimal(113) / 3)
        self.assertEqual(result.timeframe, "5m")

    def test_short_and_zero(self) -> None:
        for data in ((), points(1), points(0, 8), points(0, 8, 8), points(0, 0, 1, 2)):
            result = compute_trend_analysis("x", US, data)
            self.assertTrue(result.note)
            self.assertIs(result.direction, TrendDirection.STABLE)
            self.assertIsNone(result.growth_rate)
            self.assertIsNone(result.yoy_growth)
            if len(data) < 2:
                self.assertIsNone(result.trend_evidence)
                self.assertEqual(result.peak_months, ())

    def test_short_trend_direction_and_growth(self) -> None:
        for values, direction, growth in (
            ((10, 8), TrendDirection.DOWN, -20),
            ((10, 8, 8), TrendDirection.DOWN, -20),
            ((10, 12), TrendDirection.UP, 20),
            ((10, 12, 12), TrendDirection.UP, 20),
            ((10, 9), TrendDirection.STABLE, -10),
            ((10, 11), TrendDirection.STABLE, 10),
            ((2, 4), TrendDirection.UP, 100),
            ((2, 3, 5), TrendDirection.UP, 100),
        ):
            with self.subTest(values=values):
                result = compute_trend_analysis("x", US, points(*values), timeframe="3m")
                self.assertIs(result.direction, direction)
                self.assertEqual(result.growth_rate, Decimal(growth))
                self.assertIsNone(result.yoy_growth)
                self.assertIsNone(result.note)


class ProfitTests(TestCase):
    def test_output_validation(self) -> None:
        result = compute_profit_breakdown(self.order, schedule())
        invalid: tuple[Any, ...] = (False, 0.25, Decimal("NaN"), Decimal("-Infinity"))
        for value in invalid:
            with self.assertRaises((TypeError, ValueError)):
                replace(result, profit_margin=value)
        with self.assertRaises(CurrencyMismatchError):
            replace(result, total_fees=Money(1, "CAD"))

    order = ProfitInput(
        usd(2000), usd(800), 200, SMALL, US, shipping_fee=usd(0), duty_rate=Decimal("0")
    )

    def test_missing_duty_rate_blocks_profit(self) -> None:
        for shipping in (None, usd(0), usd(100)):
            order = ProfitInput(usd(2000), usd(800), 200, SMALL, US, shipping_fee=shipping)
            result = compute_profit_breakdown(order, schedule())
            self.assertIsNone(result.import_duty)
            self.assertEqual(result.shipping_fee, shipping)
            self.assertEqual(result.referral_fee, usd(300))
            self.assertEqual(result.fba_fulfillment, usd(300))
            self.assertEqual(result.storage_fee, usd(50))
            self.assertIsNone(result.total_fees)
            self.assertIsNone(result.net_profit)
            self.assertIsNone(result.profit_margin)
            self.assertIsNone(result.profit_margin_pct)
            assert result.note
            self.assertIn("duty rate", result.note)
            self.assertEqual("shipping fee" in result.note, shipping is None)
            with self.assertRaises(ValueError):
                replace(result, note="  ")
            with self.assertRaises(ValueError):
                replace(result, profit_margin=Decimal(".275"))
            with self.assertRaises(ValueError):
                replace(result, total_fees=usd(650))
            with self.assertRaises(ValueError):
                replace(result, net_profit=usd(550))
            with self.assertRaises(ValueError):
                replace(result, profit_margin_pct=Decimal("27.50"))

    def test_explicit_zero_duty_rate(self) -> None:
        result = compute_profit_breakdown(self.order, schedule())
        self.assertEqual(result.import_duty, usd(0))
        self.assertEqual(result.net_profit, usd(550))
        self.assertEqual(result.profit_margin, Decimal(".275"))
        self.assertIsNone(result.note)

    def test_duty_rate_changes_margin_threshold(self) -> None:
        for rate, expected in (("0.0625", "0.25"), ("0.10", "0.235")):
            result = compute_profit_breakdown(
                replace(self.order, duty_rate=Decimal(rate)), schedule()
            )
            self.assertEqual(result.profit_margin, Decimal(expected))
            assert result.profit_margin is not None
            self.assertEqual(result.profit_margin < Decimal(".25"), rate == "0.10")

    def test_missing_shipping_preserves_only_known_fees(self) -> None:
        order = replace(self.order, shipping_fee=None, duty_rate=Decimal(".05"))
        result = compute_profit_breakdown(order, schedule())
        self.assertEqual(result.referral_fee, usd(300))
        self.assertEqual(result.fba_fulfillment, usd(300))
        self.assertEqual(result.storage_fee, usd(50))
        self.assertEqual(result.import_duty, usd(40))
        self.assertEqual(result.fee_schedule_version, "v1")
        self.assertIsNone(result.shipping_fee)
        self.assertIsNone(result.total_fees)
        self.assertIsNone(result.net_profit)
        self.assertIsNone(result.profit_margin)
        self.assertIsNone(result.profit_margin_pct)
        self.assertEqual(result.note, "Missing shipping fee; unknown cost is not treated as zero")
        with self.assertRaises(ValueError):
            replace(result, profit_margin=Decimal(".275"))

    def test_calculator_uses_default_rate_outside_listed_categories(self) -> None:
        for category, cents in (("special", 200), ("unlisted", 300), (None, 300)):
            result = compute_profit_breakdown(replace(self.order, category=category), schedule())
            self.assertEqual(result.referral_fee, usd(cents))
            self.assertEqual(result.referral_rate_estimated, category == "unlisted")

    def test_explicit_free_shipping(self) -> None:
        result = compute_profit_breakdown(self.order, schedule())
        self.assertEqual(result.shipping_fee, usd(0))
        self.assertEqual(result.total_fees, usd(650))
        self.assertEqual(result.net_profit, usd(550))
        self.assertEqual(result.profit_margin, Decimal(".275"))
        self.assertEqual(str(result.profit_margin_pct), "27.50")
        self.assertIsNone(result.note)

    def test_paid_shipping_below_margin_threshold(self) -> None:
        result = compute_profit_breakdown(replace(self.order, shipping_fee=usd(100)), schedule())
        self.assertEqual(result.shipping_fee, usd(100))
        self.assertEqual(result.total_fees, usd(750))
        self.assertEqual(result.net_profit, usd(450))
        self.assertEqual(result.profit_margin, Decimal(".225"))
        self.assertEqual(str(result.profit_margin_pct), "22.50")
        assert result.profit_margin is not None
        self.assertLess(result.profit_margin, Decimal(".25"))
        self.assertIsNone(result.note)

    def test_negative_cost_rejected(self) -> None:
        for rate in (None, Decimal("0"), Decimal("0.05")):
            with self.subTest(duty_rate=rate), self.assertRaises(ValueError):
                replace(self.order, cost_price=usd(-1), duty_rate=rate)

        order = replace(self.order, cost_price=usd(0), duty_rate=Decimal("0.05"))
        result = compute_profit_breakdown(order, schedule())
        self.assertEqual(result.import_duty, usd(0))
        self.assertEqual(result.net_profit, usd(1350))
        self.assertEqual(result.profit_margin, Decimal("0.675"))
        with self.assertRaises(ValueError):
            replace(result, cost_price=usd(-1))
        with self.assertRaises(ValueError):
            replace(EMPTY, price=usd(-1))

    def test_negative_shipping_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replace(self.order, shipping_fee=usd(-1))

    def test_fees(self) -> None:
        order = replace(self.order, shipping_fee=usd(100), duty_rate=Decimal(".05"))
        result = compute_profit_breakdown(order, schedule())
        self.assertEqual(result.referral_fee, usd(300))
        self.assertEqual(result.fba_fulfillment, usd(300))
        self.assertEqual(result.storage_fee, usd(50))
        self.assertEqual(result.import_duty, usd(40))
        self.assertEqual(result.total_fees, usd(790))
        self.assertEqual(result.net_profit, usd(410))
        self.assertEqual(result.profit_margin, Decimal(".205"))
        self.assertEqual(result.fee_schedule_version, "v1")
        special = compute_profit_breakdown(replace(order, category="special"), schedule())
        self.assertEqual(special.referral_fee, usd(200))

    def test_weight(self) -> None:
        for tier, base in (
            (SizeTier.SMALL_STANDARD, 300),
            (SizeTier.LARGE_STANDARD, 400),
            (SizeTier.OVERSIZE, 700),
        ):
            for grams, extra in ((0, 0), (200, 0), (201, 20), (300, 20), (301, 40)):
                order = replace(self.order, size_tier=tier, weight_grams=grams)
                self.assertEqual(
                    compute_profit_breakdown(order, schedule()).fba_fulfillment, usd(base + extra)
                )

    def test_loss(self) -> None:
        for cents in (100, 0, -1):
            result = compute_profit_breakdown(
                replace(self.order, selling_price=usd(cents)), schedule()
            )
            self.assertEqual(result.referral_fee, usd(30))
            self.assertEqual(result.shipping_fee, usd(0))
            assert result.net_profit is not None
            self.assertLess(result.net_profit, usd(0))
            if cents <= 0:
                self.assertIsNone(result.profit_margin)
                self.assertIsNone(result.profit_margin_pct)
                self.assertTrue(result.note)

    def test_threshold(self) -> None:
        order = replace(self.order, selling_price=usd(100000), cost_price=usd(59651))
        result = compute_profit_breakdown(order, schedule())
        self.assertEqual(result.profit_margin, Decimal(".24999"))
        assert result.profit_margin is not None
        self.assertLess(result.profit_margin, Decimal(".25"))
        self.assertEqual(str(result.profit_margin_pct), "25.00")

    def test_validation(self) -> None:
        fees = schedule()
        tier = fees.tier_fees[0]
        cad = Money(1, "CAD")
        for order in (
            replace(self.order, selling_price=cad),
            replace(self.order, cost_price=cad),
            replace(self.order, shipping_fee=cad),
        ):
            with self.assertRaises(CurrencyMismatchError):
                compute_profit_breakdown(order, fees)
        with self.assertRaises(ValueError):
            compute_profit_breakdown(replace(self.order, marketplace=Marketplace.CA), fees)
        with self.assertRaises(ValueError):
            replace(fees, tier_fees=(tier, tier))
        with self.assertRaises(ValueError):
            replace(fees, version=" ")
        with self.assertRaises(ValueError):
            replace(fees, category_referral_rates=(("x", Decimal("1.01")),))
        with self.assertRaises(ValueError):
            replace(self.order, duty_rate=Decimal("2"))
        with self.assertRaises(ValueError):
            replace(tier, base_fee=usd(-1))
        with self.assertRaises(CurrencyMismatchError):
            replace(tier, monthly_storage_fee=cad)
        with self.assertRaises(CurrencyMismatchError):
            replace(fees, min_referral_fee=cad)
        with self.assertRaises(ValueError):
            compute_profit_breakdown(self.order, replace(fees, tier_fees=()))


class ProductResearchP1Tests(TestCase):
    def setUp(self) -> None:
        self.provider = load_golden_research_provider()
        self.seed = "ergonomic wireless mouse"
        self.ids = ("B0GOLD0000", "B0GOLD0001")
        self.stamp = self.provider.updated_at

    def test_category_depth_and_missing(self) -> None:
        roots, source, stamp = self.provider.fetch_category_tree()
        full = compute_category_tree(roots, source=source, updated_at=stamp).data
        self.assertGreater(len(full.nodes), 1)
        self.assertTrue(full.is_estimated)
        self.assertEqual(full.nodes[0].children[0].children[0].name, "Mice")
        for depth in (1, 2):
            tree = compute_category_tree(
                roots,
                category_name="computers & accessories",
                max_depth=depth,
                source=source,
                updated_at=stamp,
            ).data
            self.assertEqual(
                tree.nodes, self.provider.fetch_category_tree("Computers & Accessories", depth)[0]
            )
            self.assertEqual(
                [c.name for c in tree.nodes[0].children],
                [] if depth == 1 else ["Mice", "Keyboards"],
            )
        missing = compute_category_tree(
            roots, category_name="absent", source=source, updated_at=stamp
        )
        self.assertEqual((missing.data.nodes, missing.confidence), ((), Confidence.LOW))

    def test_review_evidence_only(self) -> None:
        from jun_commerce.domain.product_research.calculators import merge_review_insights

        sample = "Quiet clicks [email] broken hinge 123 !!! user@example.com " + "x" * 81
        rows = [ReviewSample("x", None, sample, US, "mixed")]
        rules = compute_review_analysis(["x"], rows, source="reviews", updated_at=self.stamp).data
        samples = [("mixed", sample)]
        for quote in ("Quiet clicks broken", "[email]", "123", "!!!", "user@example.com", "x" * 81):
            result = merge_review_insights(
                rules, samples, {"praise_themes": [dict(review_index=0, quote=quote)]}
            )
            self.assertIs(result, rules)
            self.assertEqual(result.insight_source, "rules")
        result = merge_review_insights(
            rules,
            samples,
            {
                "praise_themes": [dict(review_index=0, quote="Quiet clicks", theme="Five stars")],
                "pain_themes": [
                    dict(review_index=0, quote="broken hinge", suggestion="Waterproof housing")
                ],
            },
        )
        self.assertIs(result, rules)
        samples = [
            ("positive", "Quiet clicks and smooth scrolling"),
            ("negative", "broken hinge"),
            ("mixed", "Great fit"),
            ("positive", "Great fit but not waterproof"),
            ("positive", "Private user@example.com"),
            ("positive", "Private [email]"),
        ]
        for invalid in (False, True, -1, 6, 0.0, "0", 1, 2, 3, 4, 5):
            result = merge_review_insights(rules, samples, {"praise_indices": [invalid]})
            self.assertIs(result, rules)
        result = merge_review_insights(
            rules, samples, {"praise_indices": [0, 0], "pain_indices": [0, 1, 2]}
        )
        self.assertEqual(result.praise_points, ("quiet", samples[0][1]))
        self.assertEqual(result.pain_points, ("broken", "broken hinge"))
        self.assertEqual(result.improvement_suggestions, rules.improvement_suggestions)
        self.assertEqual(result.insight_source, "llm_assisted")

    def test_unrated_review_validation(self) -> None:
        sample = ReviewSample("x", None, "durable", US, sentiment="positive", aspect="Build")
        for sentiment in (None, "neutral", "Positive"):
            with self.assertRaises(ValueError):
                replace(sample, sentiment=sentiment)
        with self.assertRaises(ValueError):
            replace(sample, rating=Decimal(4), sentiment="invalid")
        with self.assertRaises(ValueError):
            replace(sample, aspect="  ")
        with self.assertRaises(ValueError):
            replace(sample, rating=Decimal("4.5"))

    def test_unrated_and_mixed_review_analysis(self) -> None:
        rows = [
            ReviewSample("x", None, "durable cheap", US, "positive"),
            ReviewSample("x", None, "accurate noisy", US, "negative"),
            ReviewSample("x", None, "lightweight but broken", US, "mixed"),
        ]
        result = compute_review_analysis(["x"], rows, source="summary", updated_at=self.stamp)
        self.assertEqual(result.evidence, "基于买家摘要摘录匹配卖点与痛点（缺逐条星级）")
        self.assertEqual(result.confidence, Confidence.MEDIUM)
        data = result.data
        self.assertEqual(data.total_reviews, 3)
        self.assertEqual(dict(data.rating_distribution), dict.fromkeys(range(1, 6), 0))
        self.assertIsNone(data.average_rating)
        self.assertIsNone(data.positive_ratio)
        self.assertIsNone(data.neutral_ratio)
        self.assertIsNone(data.negative_ratio)
        self.assertEqual(data.praise_points, ("durable", "lightweight"))
        self.assertEqual(data.pain_points, ("noisy", "broken"))
        self.assertEqual(
            data.improvement_suggestions, ("更换静音开关并复测噪声", "加强出厂检查与跌落测试")
        )
        with self.assertRaises(ValueError):
            replace(data, negative_ratio=Decimal(0))

        rows.extend(
            [
                ReviewSample("x", Decimal(5), "accurate", US, "negative"),
                ReviewSample("x", Decimal(3), "cheap", US),
            ]
        )
        result = compute_review_analysis(["x"], rows, source="mixed", updated_at=self.stamp)
        self.assertEqual(result.evidence, "按星级统计情感并结合无星级摘录匹配评论关键词")
        self.assertEqual(result.confidence, Confidence.MEDIUM)
        data = result.data
        self.assertEqual(data.total_reviews, 5)
        self.assertEqual(dict(data.rating_distribution), {1: 0, 2: 0, 3: 1, 4: 0, 5: 1})
        self.assertEqual(data.average_rating, Decimal(4))
        self.assertEqual(
            (data.positive_ratio, data.neutral_ratio, data.negative_ratio),
            (Decimal("0.5"), Decimal("0.5"), Decimal(0)),
        )
        self.assertEqual(data.praise_points, ("durable", "lightweight", "accurate"))
        self.assertEqual(data.pain_points, ("noisy", "broken", "cheap"))
        with self.assertRaises(ValueError):
            replace(data, total_reviews=1)
        with self.assertRaises(ValueError):
            replace(data, average_rating=None)

    def test_reviews(self) -> None:
        rows, source, stamp = self.provider.fetch_reviews(self.ids, US)
        data = compute_review_analysis(self.ids, rows, source=source, updated_at=stamp).data
        self.assertEqual(data.total_reviews, 5)
        self.assertEqual(dict(data.rating_distribution), dict.fromkeys(range(1, 6), 1))
        self.assertEqual(data.average_rating, Decimal(3))
        self.assertEqual(
            (data.positive_ratio, data.neutral_ratio, data.negative_ratio),
            (Decimal("0.4"), Decimal("0.2"), Decimal("0.4")),
        )
        self.assertEqual(data.praise_points[0], "comfortable")
        self.assertEqual(data.pain_points[0], "disconnect")
        self.assertIn("重连", data.improvement_suggestions[0])
        self.assertEqual(len(self.provider.fetch_reviews(self.ids, US, 1)[0]), 1)
        empty = compute_review_analysis(
            self.ids,
            self.provider.fetch_reviews(self.ids, Marketplace.UK)[0],
            source=source,
            updated_at=stamp,
        )
        self.assertEqual(empty.confidence, Confidence.LOW)
        self.assertIn("无匹配", empty.evidence)
        self.assertIsNone(empty.data.average_rating)
        self.assertIsNone(empty.data.positive_ratio)

    def test_keyword_groups_and_fallback(self) -> None:
        suggestions, source, stamp = self.provider.fetch_keyword_suggestions(self.seed, US)
        suffixes = self.provider.get_keyword_fallbacks(US)
        data = compute_keyword_research(
            self.seed, US, suggestions, suffixes, source=source, updated_at=stamp
        ).data
        self.assertEqual([m.word_count for m in data.keywords], [2, 3, 5])
        self.assertEqual(
            [m.competition for m in data.keywords],
            [KeywordCompetition.HIGH, KeywordCompetition.MEDIUM, KeywordCompetition.LOW],
        )
        self.assertEqual(data.core_keywords, ("wireless mouse",))
        self.assertEqual(data.long_tail_keywords, (self.seed, self.seed + " for laptop"))
        self.assertEqual(data.low_competition_keywords, (self.seed + " for laptop",))
        self.assertFalse(data.used_fallback)
        self.assertFalse(data.metrics_estimated)
        self.assertTrue(all(not m.metrics_estimated for m in data.keywords))
        self.assertTrue(all(m.is_estimated for m in suffixes))
        live = compute_keyword_research(
            self.seed, US, suffixes, (), source=source, updated_at=stamp
        )
        self.assertEqual(live.confidence, Confidence.MEDIUM)
        self.assertTrue(live.data.metrics_estimated)
        self.assertIn("非实采量价", live.evidence)
        result = compute_keyword_research(
            "desk", US, (), suffixes, max_keywords=1, source=source, updated_at=stamp
        )
        self.assertTrue(result.data.used_fallback)
        self.assertTrue(result.data.metrics_estimated)
        self.assertIn("非实采流量信号", result.evidence)
        self.assertEqual(result.confidence, Confidence.LOW)
        self.assertEqual(result.data.long_tail_keywords, ("desk for office",))
        self.assertEqual(result.data.keywords[0].suggested_cpc, usd(65))
        self.assertEqual(result.data.keywords[0].search_volume, 1200)

    def test_keyword_text_and_missing_templates(self) -> None:
        p = self.provider
        data = compute_keyword_research(
            "desk",
            Marketplace.JP,
            ("desk fan", "Desk  Fan"),
            p.get_keyword_fallbacks(Marketplace.JP),
            source="text",
            updated_at=self.stamp,
        ).data
        self.assertTrue(data.keywords[0].metrics_estimated)
        self.assertIn("非实采量价", data.estimation_note)
        self.assertEqual(data.core_keywords, ("desk fan",))
        self.assertEqual(data.keywords[0].suggested_cpc, Money(8000, "JPY"))
        missing = compute_keyword_research("desk", US, (), (), source="text", updated_at=self.stamp)
        self.assertEqual(missing.confidence, Confidence.LOW)
        self.assertEqual(missing.data.keywords, ())

    def test_supplier_fx(self) -> None:
        from jun_commerce.domain.shared.fx import ExchangeRate

        rows, source, stamp = self.provider.fetch_suppliers(self.seed)
        cny = replace(rows[0], unit_price=Money(5883, "CNY"))
        usd_offer = replace(rows[-1], unit_price=usd(820))
        fx = ExchangeRate.create("7.20", stamp.date(), "fixture")
        mixed = (usd_offer, cny)
        result = compute_supplier_sourcing(
            self.seed, mixed, source=source, updated_at=stamp, fx=fx
        ).data
        self.assertEqual((result.min_price, result.max_price), (usd(817), usd(820)))
        first = result.offers[0]
        self.assertEqual(first.unit_price, cny.unit_price)
        self.assertEqual(first.converted_unit_price, usd(817))
        self.assertEqual(first.fx_rate, Decimal("7.20"))
        self.assertEqual(first.fx_date, stamp.date().isoformat())
        self.assertIn("1 USD = 7.20 CNY", result.fx_note or "")
        filtered = compute_supplier_sourcing(
            self.seed,
            mixed,
            source=source,
            updated_at=stamp,
            fx=fx,
            min_price=Money(5904, "CNY"),
            max_price=Money(5904, "CNY"),
        ).data
        self.assertEqual(len(filtered.offers), 1)
        self.assertEqual(filtered.min_price, Money(5904, "CNY"))
        for rate in (None, ExchangeRate.create("0.91", stamp.date(), "other", "USD", "EUR")):
            with self.assertRaises(CurrencyMismatchError):
                compute_supplier_sourcing(
                    self.seed, mixed, source=source, updated_at=stamp, fx=rate
                )
            partial = compute_supplier_sourcing(
                self.seed, mixed, source=source, updated_at=stamp, fx=rate, allow_partial_fx=True
            )
            self.assertTrue(partial.partial_failure)
            self.assertEqual(partial.confidence, Confidence.LOW)
            self.assertEqual(partial.data.offers, (usd_offer,))
            self.assertEqual(partial.data.unconverted_offers, (cny,))
            self.assertIn("缺失汇率", partial.evidence)
            self.assertIn("CNY", partial.data.fx_note or "")

    def test_supplier_filters(self) -> None:
        rows, source, stamp = self.provider.fetch_suppliers(self.seed)
        self.assertEqual([o.unit_price.cents for o in rows], [520, 630, 850])
        data = compute_supplier_sourcing(
            self.seed,
            (*reversed(rows), replace(rows[0], platform="other")),
            source=source,
            updated_at=stamp,
        ).data
        self.assertEqual(data.offers, rows)
        self.assertEqual((data.min_price, data.max_price), (usd(520), usd(850)))
        self.assertEqual(self.provider.fetch_suppliers(self.seed, ("Alibaba",))[0], rows[2:])
        self.assertEqual(
            self.provider.fetch_suppliers(self.seed, ("1688",), usd(520), usd(630), 100)[0],
            rows[1:2],
        )
        empty = compute_supplier_sourcing(
            self.seed, rows, max_price=usd(519), source=source, updated_at=stamp
        )
        self.assertEqual(
            (empty.data.offers, empty.data.min_price, empty.confidence), ((), None, Confidence.LOW)
        )
        with self.assertRaises(CurrencyMismatchError):
            compute_supplier_sourcing(
                self.seed, rows, max_price=Money(900, "EUR"), source=source, updated_at=stamp
            )

    def test_acc_006_score(self) -> None:
        scores = CompositeScoreInput(
            self.seed, Decimal(90), Decimal(80), Decimal(70), Decimal(60), Decimal(50)
        )
        data = compute_composite_score(scores, source="scores", updated_at=self.stamp).data
        self.assertEqual(data.total_score, Decimal("73.50"))
        self.assertEqual(data.weights["competition"], Decimal("0.25"))
        for value, grade, action in (
            ("80", ScoreGrade.A, RecommendationAction.GO),
            ("65", ScoreGrade.B, RecommendationAction.GO),
            ("50", ScoreGrade.C, RecommendationAction.CAUTION),
            ("49.99", ScoreGrade.D, RecommendationAction.ABANDON),
            ("79.995", ScoreGrade.B, RecommendationAction.GO),
            ("64.996", ScoreGrade.C, RecommendationAction.CAUTION),
            ("49.996", ScoreGrade.D, RecommendationAction.ABANDON),
        ):
            with self.subTest(value=value):
                uniform = CompositeScoreInput(self.seed, *([Decimal(value)] * 5))
                data = compute_composite_score(uniform, source="scores", updated_at=self.stamp).data
                self.assertEqual((data.grade, data.recommended_action), (grade, action))
                self.assertEqual(
                    data.total_score,
                    Decimal(value).quantize(Decimal(".01"), rounding=ROUND_HALF_UP),
                )

    def test_invalid_inputs(self) -> None:
        for value in ("-1", "101", "NaN", "Infinity"):
            with self.assertRaises(ValueError):
                CompositeScoreInput(self.seed, *([Decimal(value)] * 5))
        with self.assertRaises(ValueError):
            ReviewSample("x", Decimal("5.1"), "bad", US)
        with self.assertRaises(ValueError):
            self.provider.fetch_category_tree(max_depth=0)
        with self.assertRaises(ValueError):
            self.provider.fetch_suppliers(self.seed, min_price=usd(200), max_price=usd(100))
        with self.assertRaises(ValueError):
            replace(self.provider.categories[0], estimated_size=-1)

    def test_f0004_asins_across_buckets(self) -> None:
        ids = (self.ids[0], "B0GOLD0031")
        self.provider.set_competitors("foreign", Marketplace.CA, [replace(EMPTY, asin=ids[0])])
        for keyword in ("", "unmapped"):
            rows, source, stamp = self.provider.fetch_competitors(keyword, US, ids)
            self.assertEqual(tuple(r.asin for r in rows), ids)
            self.assertEqual((source, stamp), ("golden.competitors", self.stamp))
        self.assertEqual(len(self.provider.fetch_competitors(self.seed, US, ids)[0]), 1)

    def test_f0004_duplicate_source_and_oldest_stamp(self) -> None:
        p = self.provider
        rows, _, _ = p.fetch_competitors(self.seed, US)
        earlier = self.stamp - timedelta(days=2)
        p.set_competitors("alternate", US, rows, "alternate", earlier)
        hits, source, stamp = p.fetch_competitors("", US, self.ids)
        self.assertEqual(hits, rows)
        self.assertEqual(source, "golden.competitors, alternate")
        self.assertEqual(stamp, earlier)

    def test_report_p1_evidence(self) -> None:
        p = self.provider
        results = {
            PipelineStage.CATEGORY: compute_category_tree(
                p.categories, source="tree", updated_at=self.stamp
            ),
            PipelineStage.REVIEW: compute_review_analysis(
                self.ids, p.reviews, source="reviews", updated_at=self.stamp
            ),
            PipelineStage.KEYWORD: compute_keyword_research(
                self.seed,
                US,
                (),
                p.get_keyword_fallbacks(US),
                source="fallback",
                updated_at=self.stamp,
            ),
            PipelineStage.SUPPLIER: compute_supplier_sourcing(
                self.seed, p.offers[self.seed], source="offers", updated_at=self.stamp
            ),
            PipelineStage.SCORE: compute_composite_score(
                CompositeScoreInput(self.seed, *([Decimal(80)] * 5)),
                source="scores",
                updated_at=self.stamp,
            ),
        }
        report = render_research_report(self.seed, US, results)
        for title, content, source in (
            ("类目穿透", "Mice", "tree"),
            ("评论洞察", "comfortable", "reviews"),
            ("关键词策略", "0.65", "fallback"),
            ("供应商信息", "MOQ", "offers"),
            ("综合评分与建议", "强烈推荐", "scores"),
        ):
            section = report.split("## " + title, 1)[1].split("## ", 1)[0]
            for token in (
                content,
                "| 来源 | 证据 | 置信度 | 数据更新时间 |",
                "| " + source + " |",
                self.stamp.isoformat(),
            ):
                self.assertIn(token, section)

    def test_partial_score_is_not_a_recommendation(self) -> None:
        score = compute_composite_score(
            CompositeScoreInput(self.seed, *([Decimal(80)] * 5)),
            source="scores",
            updated_at=self.stamp,
        )
        result = replace(score, confidence=Confidence.LOW, partial_failure=True)
        report = render_research_report(self.seed, US, {PipelineStage.SCORE: result})
        self.assertIn("暂缓选品判断", report)
        self.assertIn("分数仅供参考", report)
        self.assertNotIn("强烈推荐", report)
