from decimal import Decimal
from pathlib import Path

import pytest

from jun_commerce.domain.profit_reconciliation import (
    CaliberType,
    DeductionStatus,
    DiscrepancyStatus,
    meets_contribution_rate_threshold,
)
from jun_commerce.domain.shared import Money, StopReason
from jun_commerce.infrastructure.repositories import (
    DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR,
    build_profit_service_from_golden,
    load_profit_bridge_cases,
    load_reconciliation_cases,
)

BASE = "acc_028_classroom_baseline"
SHIFT = "acc_029_fx_shift_6_5"


@pytest.mark.parametrize(
    "name",
    [
        BASE,
        SHIFT,
        "acc_040_missing_fx",
        "acc_041_missing_cost",
        "nonpositive_net_sales",
        "precision_threshold_boundary",
    ],
)
def test_bridge_snapshot(name: str) -> None:
    case = load_profit_bridge_cases()[name]
    service = build_profit_service_from_golden()
    (result,) = service.compute_order_profit_bridge(case.order.order_no)
    assert result.net_sales == case.net_sales
    assert result.cogs_usd == case.cogs_usd
    assert result.contribution_profit == case.contribution_profit
    assert result.contribution_rate_display == case.contribution_rate_display
    assert result.stop_reason is case.stop_reason
    assert result.deduction_scope.has_unknown is bool(case.unknown_items)
    assert tuple(i.item_name for i in result.deduction_scope.unknown_items) == case.unknown_items
    if case.contribution_rate_display is None:
        assert result.contribution_rate is None
        assert result.note
    if name == "acc_040_missing_fx":
        assert result.stop_reason is StopReason.MISSING_FX
        assert result.fx_metadata is result.cogs_usd is result.contribution_profit is None
    elif name == "acc_041_missing_cost":
        (item,) = result.deduction_scope.unknown_items
        assert item.item_name == "ad_fee" and item.amount is None
        assert result.contribution_profit is None
    elif name == "precision_threshold_boundary":
        assert result.contribution_rate == Decimal("0.24999")
        assert result.contribution_rate_display == "25.00%"
        assert meets_contribution_rate_threshold(result, Decimal("0.25")) is False


def test_acc_027_028_calibers_and_scopes() -> None:
    case = load_profit_bridge_cases()[BASE]
    (summaries,) = build_profit_service_from_golden().summarize_order_calibers(case.order.order_no)
    assert {s.caliber: s.amount for s in summaries} == case.calibers
    assert len({id(s.deduction_scope) for s in summaries}) == 4
    assert {s.caliber for s in summaries} == set(CaliberType)
    for summary in summaries:
        scope = summary.deduction_scope
        assert scope.caliber is summary.caliber
        assert summary.evidence_sources
        assert {i.item_name for i in scope.items} == {
            "discount",
            "refund",
            "cogs_usd",
            "platform_fee",
            "fulfillment_fee",
            "ad_fee",
        }
        for item in scope.items:
            expected = DeductionStatus.EXCLUDED
            if summary.caliber is CaliberType.SETTLEMENT:
                expected = DeductionStatus.UNKNOWN
            elif summary.caliber is CaliberType.CONTRIBUTION_PROFIT or (
                summary.caliber is CaliberType.NET_RECEIPT and item.item_name == "refund"
            ):
                expected = DeductionStatus.INCLUDED
            assert item.status is expected


def test_acc_029_fx_shift() -> None:
    cases = load_profit_bridge_cases()
    service = build_profit_service_from_golden()
    (base,) = service.compute_order_profit_bridge(cases[BASE].order.order_no)
    (shifted,) = service.compute_order_profit_bridge(cases[SHIFT].order.order_no)
    assert base.fx_metadata and shifted.fx_metadata
    assert base.fx_metadata.direction == "1 USD = 7 CNY"
    assert shifted.fx_metadata.direction == "1 USD = 6.5 CNY"
    assert base.fx_metadata.fx_date == cases[BASE].order.business_date
    assert base.fx_metadata.fx_source == "historical"
    assert base.contribution_profit and shifted.contribution_profit
    assert base.contribution_profit - shifted.contribution_profit == Money(1538, "USD")


@pytest.mark.parametrize(
    "name",
    [
        "acc_031_multi_settlement_row_expansion",
        "acc_041_missing_fee_rate_pending",
        "fr_050_impact_and_actionability_ranking",
        "sign_semantics_conflict",
    ],
)
def test_reconciliation(name: str) -> None:
    case = load_reconciliation_cases()[name]
    report = build_profit_service_from_golden().reconcile_period(
        case.period,
        case.store_id,
        as_of=case.as_of,
        resolution_deadlines=case.resolution_deadlines,
    )
    assert report.pending_verification_count == len(case.ranked_differences)
    for item, expected in zip(report.discrepancies, case.ranked_differences, strict=True):
        assert item.source_order_no == expected.order_no
        assert item.difference == expected.difference
        assert item.evidence_completeness is expected.evidence
        assert item.status is DiscrepancyStatus.PENDING_VERIFICATION
        assert item.confirmed_cause is None
        assert item.hypothesis and item.next_evidence
        lines = [
            line
            for line in case.expected_lines + case.actual_lines
            if line.order_no == item.source_order_no
        ]
        assert item.source_record_ids == tuple(line.record_id for line in lines)
        assert lines and all(line.evidence_ref in item.evidence_sources for line in lines)
    if name.startswith("acc_031"):
        assert report.row_expansion_count == 2
        split = [m for m in report.matches if m.key.order_no == "split"]
        assert len(split) == 2
        for match in split:
            assert match.row_expansion_flag and match.difference == Money(0, "USD")
            cents = {"sale": 10000, "refund": 1000}[match.key.transaction_type]
            assert match.expected_amount == match.actual_amount == Money(cents, "USD")
        assert report.discrepancies[1].actual is None
    elif name.startswith("acc_041"):
        assert report.missing_fee_rate_count == 2
        assert all("missing_fee_rate" in i.next_evidence for i in report.discrepancies)
    elif name.startswith("fr_050"):
        large, urgent, later, partial, missing = report.discrepancies
        assert large.impact_amount == Money(1000000, "USD")
        assert all(i.impact_amount == Money(100, "USD") for i in (urgent, later, partial, missing))
        assert urgent.resolution_deadline and later.resolution_deadline
        assert urgent.resolution_deadline < later.resolution_deadline
    else:
        assert all(m.difference is None for m in report.matches)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ('"1000.00"', "1000.0"),
        ('"1000.00"', "1000"),
        ('"1000.00"', "true"),
        ('"1000.00"', "NaN"),
        ('"gross_sales":', '"gross_sales":"1.00","gross_sales":'),
        ('"2026-01-05"', '"2026-02-30"'),
        ('"7"', "false"),
    ],
)
def test_reject_invalid_snapshot(
    monkeypatch: pytest.MonkeyPatch, original: str, replacement: str
) -> None:
    path = DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR / "profit_bridge_cases.json"
    raw = path.read_text(encoding="utf-8")
    assert original in raw
    monkeypatch.setattr(
        Path, "read_text", lambda *args, **kwargs: raw.replace(original, replacement, 1)
    )
    with pytest.raises(ValueError):
        load_profit_bridge_cases()
