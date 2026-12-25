import json
from copy import deepcopy
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from jun_commerce.domain.profit_reconciliation import (
    CaliberType,
    DeductionScopeItem,
    DeductionStatus,
    DiscrepancyStatus,
    FeeDisputeInput,
    GroundedFinancialExplanation,
    OrderEconomicRecord,
    ReconciliationLine,
    RefundCostReversalInput,
    RefundDisposalType,
    compute_multi_sku_contribution,
    compute_profit_bridge,
    meets_contribution_rate_threshold,
)
from jun_commerce.domain.shared import CurrencyMismatchError, ExchangeRate, Money, StopReason
from jun_commerce.infrastructure.repositories import (
    DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR,
    build_profit_service_from_golden,
    load_profit_bridge_cases,
    load_reconciliation_cases,
)
from jun_commerce.infrastructure.repositories.profit_reconciliation_golden import (
    load_profit_p2_cases,
)
from jun_commerce.infrastructure.repositories.profit_reconciliation_memory import (
    InMemoryExchangeRateRepository,
    InMemorySettlementRepository,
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


P1_CASES = json.loads(
    (DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR / "p1_cases.json").read_text(encoding="utf-8")
)


def test_acc_030_multi_sku() -> None:
    case = P1_CASES["acc_030_multi_sku"]
    currency = case["currency"]
    zero = Money(0, currency)
    day = date(2026, 1, 5)
    bridges = []
    for row in case["rows"]:
        order = OrderEconomicRecord(
            order_no=row["sku_key"],
            sku_key=row["sku_key"],
            store_id="US",
            business_date=day,
            as_of=day,
            source_system="orders",
            gross_sales=Money.from_str(row["net_sales"], currency),
            discount=zero,
            refund=zero,
            cogs_usd=Money.from_str(row["cogs"], currency),
            platform_fee=zero,
            fulfillment_fee=zero,
            ad_fee=zero,
        )
        bridge = compute_profit_bridge(order)
        assert bridge.contribution_profit == Money.from_str(row["contribution_profit"], currency)
        assert bridge.contribution_rate_display == row["rate"]
        bridges.append(bridge)

    result = compute_multi_sku_contribution(bridges)
    expected = case["expected"]
    assert result.sku_keys == ("SKU-A", "SKU-B")
    assert result.total_net_sales == Money.from_str(expected["total_net_sales"], currency)
    assert result.total_contribution_profit == Money.from_str(
        expected["total_contribution_profit"], currency
    )
    assert result.contribution_rate_display == expected["contribution_rate_display"] == "82.73%"
    assert result.contribution_rate_display != "50.00%"
    assert result.deduction_scope and not result.incomplete_sku_keys


def test_acc_041_dispute_scope_is_checked_per_request() -> None:
    service = build_profit_service_from_golden()
    item = FeeDisputeInput(
        "T1",
        "仓储",
        "US",
        date(2026, 1, 5),
        "20cm 1kg",
        Money(1000, "USD"),
        Money(1200, "USD"),
        "v1",
        ("bill",),
        "财务",
    )
    for request, ready in (
        (item, True),
        (replace(item, region="CA"), False),
        (item, True),
        (replace(item, fee_type="广告"), False),
        (replace(item, product_spec="2kg"), False),
        (replace(item, fee_schedule_version=None), False),
        (replace(item, fee_schedule_version="unknown"), False),
        (replace(item, fee_schedule_version="old"), False),
        (replace(item, transaction_date=date(2025, 12, 31)), False),
        (replace(item, transaction_date=date(2026, 1, 1)), True),
    ):
        result = service.evaluate_dispute(request)
        assert result.status.value == ("dispute_ready" if ready else "pending_verification")
        assert result.platform_overcharge_concluded is ready
        assert result.difference == Money(200, "USD")
        assert result.fee_schedule_version == request.fee_schedule_version
        assert result.reason


def test_acc_041_expired_schedule_and_missing_order() -> None:
    service = build_profit_service_from_golden()
    item = FeeDisputeInput(
        "T1",
        "仓储",
        "US",
        date(2026, 1, 1),
        "20cm 1kg",
        Money(1000, "USD"),
        Money(1200, "USD"),
        "old",
        ("bill",),
        "财务",
    )
    for candidate in (service, replace(service, fee_rate_port=None)):
        dispute = candidate.evaluate_dispute(item)
        assert dispute.status.value == "pending_verification"
        assert dispute.platform_overcharge_concluded is False
        assert dispute.fee_schedule_version == "old"
    assert service.evaluate_dispute(
        replace(item, fee_schedule_version="v1")
    ).platform_overcharge_concluded
    report = service.analyze_order_caliber_penetration(["P1", "NO_DETAIL"])
    assert (report.total_orders, report.complete_orders, report.missing_detail_count) == (2, 1, 1)
    assert report.orders_requiring_backfill == ("NO_DETAIL",)
    assert not report.complete_profit_available
    assert report.warning and "缺失" in report.warning


def test_acc_032_sensitivity() -> None:
    case = P1_CASES["acc_032_sensitivity"]
    delta = Money.from_str(case["delta"], case["currency"])
    service = build_profit_service_from_golden()
    scenarios = service.analyze_order_sensitivity(case["order_no"], delta)
    (baseline,) = service.compute_order_profit_bridge(case["order_no"])
    assert {s.factor.value for s in scenarios} == case["scenarios"].keys()
    assert len(scenarios) == len({s.owner_action for s in scenarios}) == 3
    for item in scenarios:
        expected = case["scenarios"][item.factor.value]
        assert item.delta == delta
        assert item.baseline_net_sales.to_display_str() == case["baseline_net_sales"]
        assert item.baseline_profit.to_display_str() == case["baseline_profit"]
        assert item.adjusted_profit.to_display_str() == case["adjusted_profit"]
        assert item.profit_delta == Money(-delta.cents, delta.currency)
        assert item.adjusted_net_sales.to_display_str() == expected["adjusted_net_sales"]
        assert item.adjusted_rate_display == expected["adjusted_rate_display"]
        assert item.cost_auto_reversed is case["cost_auto_reversed"] is False
        assert item.owner_action and item.deduction_scope == baseline.deduction_scope.items


def test_acc_041_missing_rate_and_detail() -> None:
    case = P1_CASES["acc_041_missing_rate_and_detail"]
    expected = case["expected"]
    service = build_profit_service_from_golden()
    fee = case["dispute"]
    dispute = service.evaluate_dispute(
        FeeDisputeInput(
            transaction_id=fee["transaction_id"],
            fee_type=fee["fee_type"],
            region=fee["region"],
            transaction_date=date.fromisoformat(fee["transaction_date"]),
            product_spec=fee["product_spec"],
            expected_amount=Money.from_str(fee["expected_amount"], fee["currency"]),
            actual_amount=Money.from_str(fee["actual_amount"], fee["currency"]),
            fee_schedule_version=fee["fee_schedule_version"],
            attachments=tuple(fee["attachments"]),
            owner=fee["owner"],
        )
    )
    assert dispute.status.value == expected["status"]
    assert (
        dispute.platform_overcharge_concluded is expected["platform_overcharge_concluded"] is False
    )
    assert dispute.difference == Money(200, "USD")
    report = service.analyze_order_caliber_penetration(case["order_nos"])
    assert report.complete_profit_available is expected["complete_profit_available"] is False
    assert report.missing_detail_count == expected["missing_detail_count"] > 0
    assert list(report.orders_requiring_backfill) == expected["orders_requiring_backfill"]
    assert report.caliber_differences and report.deduction_scope
    assert report.warning and "禁止将缺失成本按 0" in report.warning
    with pytest.raises(ValueError):
        replace(report, warning=None)


def test_fr_052_refund_reversal() -> None:
    case = P1_CASES["fr_052_refund_reversal"]
    service = build_profit_service_from_golden()
    cost = Money.from_str(case["original_net_cost"], case["currency"])
    assert {row["refund_type"] for row in case["cases"]} == {t.value for t in RefundDisposalType}
    for row in case["cases"]:
        result = service.evaluate_refund_reversal(
            RefundCostReversalInput(
                order_no=case["order_no"],
                sku_key=case["sku_key"],
                refund_type=RefundDisposalType(row["refund_type"]),
                original_net_cost=cost,
                **row["records"],
            )
        )
        assert result.decision.value == row["decision"]
        assert result.auto_reversed is case["auto_reversed"] is False
        assert result.adjusted_net_cost == cost
        assert result.basis
        if row["refund_type"] == "damaged":
            assert result.missing_evidence == ("inspection_record_id",)


def test_fr_054_month_end_refresh() -> None:
    case = load_profit_p2_cases().month_end_refresh_case
    original = deepcopy(case.prior)
    result = build_profit_service_from_golden().refresh_month_end_report(
        prior=case.prior,
        adjustments=case.adjustments,
        new_caliber_version=case.new_caliber_version,
        new_as_of=case.new_as_of,
    )
    assert result.prior_snapshot == original == case.prior
    assert result.adjustments == case.adjustments
    assert result.profit_delta == case.expected_delta
    assert result.refreshed_snapshot == replace(
        original,
        caliber_version=case.new_caliber_version,
        as_of=case.new_as_of,
        contribution_profit=case.expected_profit,
        deduction_scope=original.deduction_scope
        + (
            DeductionScopeItem(
                "adjustment:R1:refund",
                DeductionStatus.INCLUDED,
                Money(-2051, "USD"),
                note="跨月退款",
            ),
            DeductionScopeItem(
                "adjustment:F1:fee_adjustment",
                DeductionStatus.INCLUDED,
                Money(-350, "USD"),
                note="补扣履约费",
            ),
        ),
        note=result.change_summary,
    )
    assert result.prior_snapshot_preserved and not result.silent_overwrite
    assert not result.refund_auto_reversed_net_cost
    assert "退款不自动冲回已核定净成本" in result.change_summary


def test_fr_055_grounded_explanation() -> None:
    case = load_profit_p2_cases().financial_explanation_case
    service = build_profit_service_from_golden()

    def explain(candidate: str | None = None) -> GroundedFinancialExplanation:
        return service.explain_financial_result(
            order_nos=[case.order_no],
            period=case.period,
            store_id=case.store_id,
            as_of=case.as_of,
            evidence_refs=case.evidence_refs,
            candidate_text=candidate,
        )

    with pytest.raises(ValueError, match="所选订单与对账店铺不一致"):
        service.explain_financial_result(
            order_nos=[case.order_no], period=case.period, store_id="S2", as_of=case.as_of
        )
    baseline = explain()
    assert case.profit_fact in baseline.summary and case.top_fact in baseline.summary
    assert "扣费范围：" in baseline.summary and not baseline.unverified_hypotheses
    assert baseline.evidence_refs == case.evidence_refs
    rewrite = case.valid_prefix + baseline.summary
    accepted = explain(rewrite)
    assert accepted.summary == rewrite and not accepted.used_fallback
    causal = explain(case.causal_phrase + baseline.summary)
    assert causal.flagged_causal_phrases == (case.causal_phrase,)
    assert causal.fallback_reason == "unverified_causal_claim"
    altered = explain(baseline.summary.replace(case.profit_fact, case.tampered_profit))
    for rejected in (causal, altered):
        assert rejected.used_fallback and rejected.summary == baseline.summary
        assert rejected.verified_facts == baseline.verified_facts


def test_fr_055_mixed_currency_explanation_uses_report_rate() -> None:
    case = load_profit_p2_cases().financial_explanation_case
    key = (case.period, case.store_id)
    service = build_profit_service_from_golden()

    def mixed(lines: tuple[ReconciliationLine, ...]) -> tuple[ReconciliationLine, ...]:
        usd, cny = lines
        return replace(usd, order_no=case.order_no), replace(
            cny, order_no=case.order_no, currency="CNY", amount=Money(cny.amount.cents, "CNY")
        )

    fixture = load_reconciliation_cases()["acc_041_missing_fee_rate_pending"]
    repo = InMemorySettlementRepository(
        {key: mixed(tuple(fixture.expected_lines))},
        {key: mixed(tuple(fixture.actual_lines))},
    )
    service = replace(service, settlement_repo=repo)
    with pytest.raises(CurrencyMismatchError):
        service.explain_financial_result(
            order_nos=[case.order_no], period=case.period, store_id=case.store_id, as_of=case.as_of
        )
    rate = ExchangeRate(Decimal("7"), case.as_of, "historical")
    service = replace(service, fx_repo=InMemoryExchangeRateRepository({case.as_of: rate}))
    result = service.explain_financial_result(
        order_nos=[case.order_no], period=case.period, store_id=case.store_id, as_of=case.as_of
    )
    assert "Top差异编号：P1:e1:a1" in result.summary
    assert "差异金额：2.00 USD" in result.summary


def test_fr_056_finance_confirmation() -> None:
    case = load_profit_p2_cases().evidence_hypotheses_case
    result = build_profit_service_from_golden().propose_discrepancy_hypotheses(
        case.period,
        case.store_id,
        as_of=case.as_of,
        finance_owner=case.finance_owner,
    )
    assert result.ranked_discrepancy_ids == case.ranked_discrepancy_ids
    assert tuple(h.discrepancy_id for h in result.hypotheses) == case.ranked_discrepancy_ids
    for item in result.hypotheses:
        assert item.evidence_checklist == case.evidence_checklist
        assert item.finance_owner == case.finance_owner and "待验证" in item.hypothesis
    assert result.finance_confirmation_required
    assert not (result.dispute_auto_filed or result.ledger_modified or result.refund_altered)


def test_profit_p2_rejects_unknown_nested_field(tmp_path: Path) -> None:
    path = DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR / "p2_cases.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["month_end_refresh_case"]["prior"]["silent_overwrite"] = True
    (tmp_path / path.name).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected object"):
        load_profit_p2_cases(tmp_path)
