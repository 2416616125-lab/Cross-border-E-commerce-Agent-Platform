from __future__ import annotations

from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from jun_commerce.application import ProfitReconciliationService, ReconciliationReport
from jun_commerce.domain.profit_reconciliation import (
    CaliberType,
    DiscrepancyStatus,
    EvidenceCompleteness,
    OrderEconomicRecord,
    ReconciliationLine,
    SignSemantics,
    build_discrepancy_table,
    match_reconciliation_lines,
    rank_discrepancies,
)
from jun_commerce.domain.shared import CurrencyMismatchError, ExchangeRate, Money, StopReason
from jun_commerce.infrastructure.repositories import (
    InMemoryExchangeRateRepository,
    InMemoryOrderEconomicsRepository,
    InMemoryReconciliationFeeRatePort,
    InMemorySettlementRepository,
)

DAY = date(2025, 1, 10)
END = date(2025, 1, 31)
PERIOD = "2025-01"


def usd(cents):
    return Money(cents, "USD")


def line(identifier, cents, order="A", version="v1"):
    return ReconciliationLine(
        identifier, order, "sale", "USD", PERIOD, usd(cents), SignSemantics.RECEIVABLE, version
    )


def test_split_settlements_and_refunds_are_aggregated_independently():
    def refund(identifier, cents):
        return replace(
            line(identifier, cents),
            transaction_type="refund",
            sign_semantics=SignSemantics.DEDUCTION,
        )

    expected = [line("e2", 40), refund("r", 30), line("e1", 60)]
    actual = [
        line("a2", 50),
        refund("r1", 10),
        refund("r2", 20),
        replace(line("a1", 45), source_system="ledger", evidence_ref="ref1"),
    ]
    matches = match_reconciliation_lines(expected, actual)
    assert matches == match_reconciliation_lines(expected[::-1], actual[::-1])
    refund_match, sale = matches
    assert refund_match.row_expansion_flag and sale.row_expansion_flag
    assert refund_match.difference == usd(0)
    assert (sale.expected_amount, sale.actual_amount, sale.difference) == (
        usd(100),
        usd(95),
        usd(-5),
    )
    (item,) = build_discrepancy_table(matches, as_of=END)
    assert item.source_record_ids == ("e1", "e2", "a1", "a2")
    assert {"ledger", "ref1"} <= set(item.evidence_sources)
    assert item.impact_amount == usd(5) and "拆分" in item.hypothesis
    assert item.evidence_completeness is EvidenceCompleteness.COMPLETE


def test_duplicate_ids_rejected_per_side_even_across_keys():
    rows = [line("same", 10), line("same", 20, "B")]
    for left, right in [(rows, []), ([], rows)]:
        with pytest.raises(ValueError, match="record_id"):
            match_reconciliation_lines(left, right)
    assert match_reconciliation_lines(rows[:1], rows[:1])[0].difference == usd(0)


@pytest.mark.parametrize("sign", [SignSemantics.UNKNOWN, SignSemantics.DEDUCTION])
def test_sign_blocks_subtraction(sign):
    right = replace(line("a", -200), sign_semantics=sign)
    (match,) = match_reconciliation_lines([line("e", 100)], [right])
    assert match.sign_semantics is SignSemantics.UNKNOWN and match.difference is None
    (item,) = build_discrepancy_table([match], as_of=DAY)
    assert item.impact_amount == usd(200)
    assert item.status is DiscrepancyStatus.PENDING_VERIFICATION
    assert item.confirmed_cause is None and "符号" in item.next_evidence
    assert item.evidence_completeness is EvidenceCompleteness.MISSING


def test_currency_and_period_split_keys_and_same_side_conflict_blocks_difference():
    expected = [
        line("e1", 10),
        replace(line("e2", 20), sign_semantics=SignSemantics.DEDUCTION),
    ]
    actual = [
        replace(line("a1", 30), currency="CNY", amount=Money(30, "CNY")),
        replace(line("a2", 30), period="2025-02"),
    ]
    cny, current, following = match_reconciliation_lines(expected, actual)
    assert cny.difference == Money(30, "CNY")
    assert current.row_expansion_flag and current.difference is None
    assert current.sign_semantics is SignSemantics.UNKNOWN
    assert following.expected_amount is None and following.difference == usd(30)


def test_unmatched_rows_retain_query_and_missing_side():
    matches = match_reconciliation_lines([line("x", 20)], [line("y", 10, "B")])
    left, right = build_discrepancy_table(matches, as_of=END)
    assert left.actual is None and left.difference == usd(-20)
    assert right.expected is None and right.difference == usd(10)
    assert left.hypothesis == "缺结算明细" and right.hypothesis == "缺订单预期记录"
    for item, order, identifier in [(left, "A", "x"), (right, "B", "y")]:
        assert item.source_record_ids == (identifier,)
        assert f"key:{order}|sale|USD|{PERIOD}" in item.evidence_sources
        assert order in item.next_evidence and PERIOD in item.next_evidence
        assert item.evidence_completeness is EvidenceCompleteness.PARTIAL


@pytest.mark.parametrize(
    ("v1", "v2", "merged"),
    [(None, None, None), ("v1", "v2", None), ("v1", None, None), (" ", "v1", None)],
)
def test_missing_conflicting_or_expired_fee_is_unconfirmed(v1, v2, merged):
    port = InMemoryReconciliationFeeRatePort({"v1": (DAY, DAY)}, {"v1": {"fee": Decimal("0.1")}})
    assert port.rates("v1") == {"fee": Decimal("0.1")}
    assert port.is_valid("v1", DAY)
    matches = match_reconciliation_lines([line("x", 1, version=v1)], [line("y", 2, version=v2)])
    (item,) = build_discrepancy_table(matches, as_of=END, fee_rate_port=port)
    assert item.fee_rate_version == merged
    assert item.status is DiscrepancyStatus.PENDING_VERIFICATION
    assert item.confirmed_cause is None and "missing_fee_rate" in item.next_evidence
    assert item.evidence_completeness is EvidenceCompleteness.MISSING
    assert "暂无法认定" in item.hypothesis and item.confidence_basis


def test_rank_by_individual_impact_then_evidence_deadline_and_keys():
    matches = match_reconciliation_lines([line("x", 200)], [line("y", 100)])
    (base,) = build_discrepancy_table(matches, as_of=DAY)
    small = [replace(base, source_order_no=str(i)) for i in range(1000)]
    missing = replace(base, evidence_completeness=EvidenceCompleteness.MISSING)
    large = replace(missing, impact_amount=usd(1_000_000))
    assert rank_discrepancies([*small, large])[0] == large
    partial = replace(base, evidence_completeness=EvidenceCompleteness.PARTIAL)
    early = replace(base, resolution_deadline=DAY)
    late = replace(base, resolution_deadline=END)
    unknown = replace(base, impact_amount=None)
    assert rank_discrepancies([unknown, missing, partial, base, late, early]) == (
        early,
        late,
        base,
        partial,
        missing,
        unknown,
    )
    assert rank_discrepancies(small) == rank_discrepancies(small[::-1])


def test_service_historical_rates_calibers_and_period_report():
    locked = ExchangeRate(Decimal("7"), DAY, "saved")
    record = OrderEconomicRecord(
        "A",
        "shop",
        "sku",
        DAY,
        END,
        usd(100000),
        usd(5000),
        usd(10000),
        cogs_cny=Money(140000, "CNY"),
        fx_rate=locked,
        platform_fee=usd(15000),
        fulfillment_fee=usd(10000),
        ad_fee=usd(10000),
    )
    orders = InMemoryOrderEconomicsRepository(
        [
            record,
            replace(record, sku_key="second", fx_rate=None),
            replace(record, sku_key="third", business_date=END, fx_rate=None),
        ]
    )
    assert len(orders.by_period(PERIOD, "shop")) == 3
    batch = (PERIOD, "shop")
    settlements = InMemorySettlementRepository(
        {batch: [line("x", 100), line("y", 200, "B"), line("z", 0, "C")]},
        {batch: [line("a", 40), line("b", 50), line("c", 100, "B", None)]},
    )
    service = ProfitReconciliationService(
        orders,
        settlements,
        InMemoryExchangeRateRepository({DAY: ExchangeRate(Decimal("8"), DAY, "history")}),
        InMemoryReconciliationFeeRatePort({"v1": (DAY, END)}),
    )
    saved, historical, missing = service.compute_order_profit_bridge("A")
    assert saved.cogs_usd == usd(20000) and saved.contribution_profit == usd(30000)
    assert historical.cogs_usd == usd(17500) and historical.fx_metadata.fx_source == "history"
    assert missing.stop_reason is StopReason.MISSING_FX and missing.contribution_profit is None
    summaries = service.summarize_order_calibers("A")
    assert [s.caliber for s in summaries[0]] == list(CaliberType)
    assert all(s.deduction_scope.items for group in summaries for s in group)
    assert [group[2].amount for group in summaries] == [usd(30000), usd(32500), None]
    report = service.reconcile_period(*batch, as_of=END, resolution_deadlines={"B": END})
    assert isinstance(report, ReconciliationReport)
    assert len(report.matches) == 3 and report.row_expansion_count == 1
    assert report.pending_verification_count == 3 and report.missing_fee_rate_count == 1
    assert [i.source_order_no for i in report.discrepancies] == ["B", "A", "C"]
    assert report.discrepancies[0].resolution_deadline == END
    assert not service.reconcile_period(PERIOD, "other", as_of=END).matches


def test_raw_sign_rejected_on_lines_and_matches():
    expected = line("e", 100)
    (match,) = match_reconciliation_lines([expected], [line("a", 90)])
    for record in (expected, match):
        with pytest.raises(TypeError, match="expected SignSemantics"):
            replace(record, sign_semantics="unknown")


def test_mixed_currency_ranking_requires_dated_fx():
    batch = (PERIOD, "shop")
    cny = replace(line("c", 0, "C"), currency="CNY", amount=Money(10000, "CNY"))
    orders = [cny, line("u", 5000, "U")]
    service = ProfitReconciliationService(
        InMemoryOrderEconomicsRepository([]),
        InMemorySettlementRepository({batch: orders}, {}),
        InMemoryExchangeRateRepository(),
    )
    with pytest.raises(CurrencyMismatchError):
        service.reconcile_period(*batch, as_of=END)
    fx = ExchangeRate.create("7", END, "history")
    service = replace(service, fx_repo=InMemoryExchangeRateRepository({END: fx}))
    report = service.reconcile_period(*batch, as_of=END)
    usd_item, cny_item = report.discrepancies
    assert [usd_item.impact_amount, cny_item.impact_amount] == [usd(5000), Money(10000, "CNY")]
    with pytest.raises(CurrencyMismatchError):
        rank_discrepancies(report.discrepancies)
    with pytest.raises(CurrencyMismatchError):
        rank_discrepancies([usd_item, replace(cny_item, impact_amount=Money(1, "EUR"))], fx_rate=fx)
    larger = replace(cny_item, impact_amount=Money(35001, "CNY"), source_order_no="Z")
    assert rank_discrepancies([usd_item, larger], fx_rate=fx)[0] == larger


@pytest.mark.parametrize(
    "field", ["record_id", "order_no", "transaction_type", "currency", "period"]
)
@pytest.mark.parametrize("value", ["", "   ", "\t\n", None, 123])
def test_reconciliation_identifiers_required(field, value):
    with pytest.raises(ValueError, match=field):
        replace(line("valid", 100), **{field: value})
