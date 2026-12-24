from decimal import Decimal
from pathlib import Path

import pytest

from jun_commerce.domain.ads_operations import AdGroupKey
from jun_commerce.domain.shared.evidence import StopReason
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.repositories import (
    DEFAULT_ADS_OPERATIONS_GOLDEN_DIR,
    build_ads_service_from_golden,
    load_ad_traffic_cases,
)


def _analyze(case_id):
    case = load_ad_traffic_cases()[case_id]
    service = build_ads_service_from_golden(case_id=case_id)
    result = service.analyze_funnel(case.store_id, observation_cutoff=case.observation_cutoff)
    assert result.observation_cutoff == case.observation_cutoff
    assert result.is_partial is bool(case.blocked_records)
    assert len(result.blocked_records) == len(case.blocked_records)
    assert {r.fact_id: r.stop_reason for r in result.blocked_records} == case.blocked_records
    actual = {group.group_key: group for group in result.groups}
    assert len(actual) == len(result.groups) == len(case.expected_groups)
    for expected in case.expected_groups:
        metrics = actual[expected.group_key]
        assert metrics.spend == Money(expected.spend_cents, expected.group_key.currency)
        assert metrics.attributed_sales == Money(
            expected.attributed_sales_cents, expected.group_key.currency
        )
        assert metrics.ctr_display == expected.ctr_display
        assert metrics.cpc_display == expected.cpc_display
        assert metrics.cvr_display == expected.cvr_display
        assert metrics.acos_display == expected.acos_display
        assert metrics.roas_display == expected.roas_display
        assert metrics.naive_row_avg_acos_display == expected.naive_row_avg_acos_display
    return case, service, result


def test_acc_033_classroom_funnel():
    case, _, result = _analyze("acc_033_classroom_funnel")
    (group,) = result.groups
    assert group.group_key == AdGroupKey(case.store_id, "USD", 7)
    assert (group.impressions, group.clicks, group.attributed_orders) == (10000, 200, 20)
    assert (group.ctr, group.cpc, group.cvr, group.acos, group.roas) == (
        Decimal("0.02"),
        Decimal("0.50"),
        Decimal("0.10"),
        Decimal("0.125"),
        Decimal("8"),
    )


def test_acc_034_weighted_vs_row_avg():
    _, _, result = _analyze("acc_034_weighted_vs_row_avg")
    (group,) = result.groups
    assert group.fact_count == 2
    assert (group.spend.cents, group.attributed_sales.cents) == (12500, 85000)
    assert group.acos == Decimal(125) / 850
    assert group.acos_display == "14.71%"
    assert group.naive_row_avg_acos_display == "31.25%"


def test_acc_035_grouping_and_blocking():
    case, _, result = _analyze("acc_035_grouping_and_blocking")
    assert {g.group_key for g in result.groups} == {
        AdGroupKey(case.store_id, "USD", 7),
        AdGroupKey(case.store_id, "USD", 14),
        AdGroupKey(case.store_id, "CNY", 7),
    }
    assert all(g.fact_count == 1 for g in result.groups)
    assert len(result.blocked_records) == 2
    for record in result.blocked_records:
        assert record.stop_reason is StopReason.MISSING_ATTRIBUTION_OR_CURRENCY
        assert record.observation_cutoff == case.observation_cutoff


def test_acc_042_zero_denominators():
    case, service, result = _analyze("acc_042_zero_denominators")
    single = service.analyze_funnel(
        case.store_id,
        observation_cutoff=case.observation_cutoff,
        campaign_id=case.facts[0].campaign_id,
    )
    for output, count in ((result, 2), (single, 1)):
        (group,) = output.groups
        assert group.fact_count == count
        for field in ("ctr", "cpc", "cvr", "acos", "roas", "naive_row_avg_acos"):
            assert getattr(group, field) is None
            assert getattr(group, f"{field}_display") is None


def test_fr_071_low_sample_zero_orders():
    case, service, result = _analyze("fr_071_low_sample_zero_orders")
    (group,) = result.groups
    assert (group.clicks, group.attributed_orders, group.spend.cents) == (5, 0, 1000)
    assert group.low_sample_warning
    assert group.acos is None
    assert group.roas == 0
    decision = service.evaluate_search_term_guard(group)
    assert decision.allowed is case.guard_allowed is False
    assert decision.observation_cutoff == case.observation_cutoff
    assert "预算上限" in decision.alternative_suggestion


@pytest.mark.parametrize(
    ("original", "invalid", "message"),
    [
        ('"clicks": 200', '"clicks": 2e2', "Unexpected JSON number"),
        ('"clicks": 200', '"clicks": NaN', "Unexpected JSON number"),
        ('"clicks": 200', '"clicks": 200, "clicks": 1', "Duplicate JSON key"),
        ('"spend_cents": 10000', '"spend_cents": true', "Expected nonnegative integer"),
        (
            '"attribution_window_days": 7',
            '"attribution_window_days": false',
            "Expected nonnegative integer",
        ),
        ("2026-01-01", "20260101", "Expected YYYY-MM-DD"),
        ("2026-01-16", "2026-02-30", "Expected YYYY-MM-DD"),
    ],
)
def test_invalid_golden_data(monkeypatch, original, invalid, message):
    path = DEFAULT_ADS_OPERATIONS_GOLDEN_DIR / "ad_traffic_cases.json"
    source = path.read_text(encoding="utf-8")
    assert original in source
    corrupted = source.replace(original, invalid, 1)
    monkeypatch.setattr(Path, "read_text", lambda self, encoding: corrupted)
    with pytest.raises(ValueError, match=message):
        load_ad_traffic_cases()
