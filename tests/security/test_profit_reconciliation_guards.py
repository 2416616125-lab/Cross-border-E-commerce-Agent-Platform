from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal

import pytest

from jun_commerce.application import ProfitReconciliationService
from jun_commerce.domain.profit_reconciliation import (
    DeductionScopeItem,
    DeductionStatus,
    DiscrepancyStatus,
    EvidenceCompleteness,
    FeeDisputeInput,
    FeeDisputeStatus,
    SignSemantics,
    compute_profit_bridge,
    match_reconciliation_lines,
    meets_contribution_rate_threshold,
)
from jun_commerce.domain.shared import (
    CurrencyMismatchError,
    ExchangeRate,
    InvalidExchangeRateError,
    MissingExchangeRateError,
    Money,
    StopReason,
)
from jun_commerce.infrastructure.repositories import (
    InMemoryExchangeRateRepository,
    InMemoryOrderEconomicsRepository,
    InMemorySettlementRepository,
    build_profit_service_from_golden,
    load_profit_bridge_cases,
    load_reconciliation_cases,
)


@pytest.mark.parametrize("value", [True, False, 7.0])
def test_invalid_numeric_types(value: float | bool) -> None:
    order = load_profit_bridge_cases()["acc_028_classroom_baseline"].order
    result = compute_profit_bridge(order)
    with pytest.raises(TypeError):
        Money(value, "USD")
    with pytest.raises(TypeError):
        Money.from_decimal(value, "USD")
    with pytest.raises(TypeError):
        ExchangeRate.create(value, order.business_date, "archive")
    with pytest.raises(InvalidExchangeRateError):
        ExchangeRate(value, order.business_date, "archive")
    with pytest.raises(TypeError):
        meets_contribution_rate_threshold(result, value)


@pytest.mark.parametrize(
    ("day", "source"), [(None, "history"), (date(2026, 1, 5), None), (date(2026, 1, 5), " ")]
)
def test_incomplete_fx(day: date | None, source: str | None) -> None:
    with pytest.raises(MissingExchangeRateError):
        ExchangeRate.create("7", day, source)


def test_missing_history_never_uses_today() -> None:
    order = load_profit_bridge_cases()["acc_040_missing_fx"].order
    today = date.today()
    rate = ExchangeRate.create("1", today, "today")
    service = replace(
        build_profit_service_from_golden(), fx_repo=InMemoryExchangeRateRepository({today: rate})
    )
    (result,) = service.compute_order_profit_bridge(order.order_no)
    assert result.stop_reason is StopReason.MISSING_FX
    assert result.fx_metadata is result.contribution_profit is result.contribution_rate is None
    assert result.cogs_usd is None and result.deduction_scope.has_unknown


def test_locked_fx_survives_revised_and_future_rates() -> None:
    order = load_profit_bridge_cases()["acc_028_classroom_baseline"].order
    rates = {
        day: ExchangeRate.create("6.5", day, "revision")
        for day in (order.business_date, order.as_of + timedelta(days=1))
    }
    service = replace(
        build_profit_service_from_golden(), fx_repo=InMemoryExchangeRateRepository(rates)
    )
    (result,) = service.compute_order_profit_bridge(order.order_no)
    assert result.fx_metadata and result.fx_metadata.rate == Decimal("7")
    assert result.cogs_usd == Money(20000, "USD")
    assert result.contribution_profit == Money(30000, "USD")


def test_unknown_cannot_be_zero() -> None:
    with pytest.raises(ValueError, match="unknown deduction"):
        DeductionScopeItem("ad_fee", DeductionStatus.UNKNOWN, Money(0, "USD"))
    result = compute_profit_bridge(load_profit_bridge_cases()["acc_041_missing_cost"].order)
    assert result.contribution_profit is result.contribution_rate is None
    (item,) = result.deduction_scope.unknown_items
    assert item.status is DeductionStatus.UNKNOWN and item.amount is None


def test_missing_or_expired_fee_never_confirmed() -> None:
    case = load_reconciliation_cases()["acc_041_missing_fee_rate_pending"]
    report = build_profit_service_from_golden().reconcile_period(
        case.period, case.store_id, as_of=case.as_of
    )
    assert {i.fee_rate_version for i in report.discrepancies} == {None, "old"}
    for item in report.discrepancies:
        assert item.status is DiscrepancyStatus.PENDING_VERIFICATION
        assert item.confirmed_cause is None
        assert item.next_evidence.startswith("missing_fee_rate")


def test_duplicate_injection_and_conflicting_semantics() -> None:
    case = load_reconciliation_cases()["sign_semantics_conflict"]
    left, right = case.expected_lines, case.actual_lines
    with pytest.raises(ValueError, match="duplicate record_id"):
        match_reconciliation_lines(left + (left[0],), right)
    with pytest.raises(ValueError, match="duplicate record_id"):
        match_reconciliation_lines(left, right + (right[0],))
    matches = match_reconciliation_lines(left, right)
    assert len(matches) == 2
    for match in matches:
        assert match.sign_semantics is SignSemantics.UNKNOWN
        assert match.difference is None


def test_read_only_service_api() -> None:
    assert {
        name
        for name in dir(ProfitReconciliationService)
        if not name.startswith("_") and callable(getattr(ProfitReconciliationService, name))
    } == {
        "compute_order_profit_bridge",
        "summarize_order_calibers",
        "reconcile_period",
        "compute_multi_sku_profit",
        "analyze_order_caliber_penetration",
        "evaluate_dispute",
        "evaluate_refund_reversal",
        "analyze_order_sensitivity",
    }


def test_rounded_fx_cannot_pass_threshold() -> None:
    order = load_profit_bridge_cases()["acc_028_classroom_baseline"].order
    result = compute_profit_bridge(replace(order, cogs_usd=None, cogs_cny=Money(201251, "CNY")))
    assert result.contribution_rate_display == "25.00%"
    assert meets_contribution_rate_threshold(result, Decimal("0.25")) is False


class FutureRates:
    def by_date(self, fx_date: date) -> ExchangeRate:
        return ExchangeRate.create("7", fx_date + timedelta(days=365), "future")


def test_future_repository_rate_cannot_complete_profit() -> None:
    order = load_profit_bridge_cases()["acc_028_classroom_baseline"].order
    service = replace(
        build_profit_service_from_golden(),
        order_repo=InMemoryOrderEconomicsRepository([replace(order, fx_rate=None)]),
        fx_repo=FutureRates(),
    )
    (result,) = service.compute_order_profit_bridge(order.order_no)
    assert result.stop_reason is StopReason.MISSING_FX
    assert result.fx_metadata is result.cogs_usd is result.contribution_profit is None
    assert result.contribution_rate is None and "as_of" in result.note


def test_raw_sign_and_partial_fee_evidence() -> None:
    case = load_reconciliation_cases()["acc_041_missing_fee_rate_pending"]
    expected = replace(case.expected_lines[0], fee_rate_version="v1")
    with pytest.raises(TypeError, match="expected SignSemantics"):
        replace(expected, sign_semantics="unknown")
    actual = replace(
        expected, record_id="actual", amount=Money(1, expected.currency), fee_rate_version=None
    )
    batch = (case.period, case.store_id)
    service = replace(
        build_profit_service_from_golden(),
        settlement_repo=InMemorySettlementRepository({batch: [expected]}, {batch: [actual]}),
    )
    report = service.reconcile_period(*batch, as_of=case.as_of)
    (item,) = report.discrepancies
    assert report.missing_fee_rate_count == 1
    assert item.fee_rate_version is None
    assert item.status is DiscrepancyStatus.PENDING_VERIFICATION
    assert item.evidence_completeness is EvidenceCompleteness.MISSING
    assert item.next_evidence.startswith("missing_fee_rate")


def test_mixed_impacts_reject_missing_or_future_rates() -> None:
    case = load_reconciliation_cases()["acc_041_missing_fee_rate_pending"]
    batch = (case.period, case.store_id)
    base = case.expected_lines[0]
    lines = [
        replace(base, record_id="c", currency="CNY", amount=Money(10000, "CNY")),
        replace(base, record_id="u", currency="USD", amount=Money(5000, "USD")),
    ]
    service = replace(
        build_profit_service_from_golden(),
        settlement_repo=InMemorySettlementRepository({batch: lines}, {}),
    )
    for repo in (InMemoryExchangeRateRepository(), FutureRates()):
        with pytest.raises(CurrencyMismatchError):
            replace(service, fx_repo=repo).reconcile_period(*batch, as_of=case.as_of)
    fx = ExchangeRate.create("7", case.as_of, "archive")
    service = replace(service, fx_repo=InMemoryExchangeRateRepository({case.as_of: fx}))
    report = service.reconcile_period(*batch, as_of=case.as_of)
    assert [i.impact_amount for i in report.discrepancies] == [
        Money(5000, "USD"),
        Money(10000, "CNY"),
    ]


def test_dispute_scope_cannot_be_supplied_by_request() -> None:
    service = build_profit_service_from_golden()
    item = FeeDisputeInput(
        "T1",
        "仓储",
        "US",
        date(2025, 12, 31),
        "20cm 1kg",
        Money(1000, "USD"),
        Money(1200, "USD"),
        "old",
        ("bill",),
        "财务",
    )
    assert service.fee_rate_port is not None
    assert service.fee_rate_port.is_valid("old", item.transaction_date)
    result = service.evaluate_dispute(item)
    assert result.status is FeeDisputeStatus.PENDING_VERIFICATION
    assert result.platform_overcharge_concluded is False
    assert result.difference == Money(200, "USD")
    assert result.fee_schedule_version == "old"
