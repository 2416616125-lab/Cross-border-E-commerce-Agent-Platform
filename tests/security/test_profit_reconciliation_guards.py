import json
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import patch

import pytest

from jun_commerce.application import ProfitReconciliationService
from jun_commerce.domain.profit_reconciliation import (
    DeductionScopeItem,
    DeductionStatus,
    DiscrepancyStatus,
    EvidenceCompleteness,
    FeeDisputeInput,
    FeeDisputeStatus,
    ReportVersionSnapshot,
    SignSemantics,
    compute_profit_bridge,
    match_reconciliation_lines,
    meets_contribution_rate_threshold,
)
from jun_commerce.domain.profit_reconciliation.p2_governance import allowed_hypothesis_templates
from jun_commerce.domain.shared import (
    CurrencyMismatchError,
    ExchangeRate,
    InvalidExchangeRateError,
    MissingExchangeRateError,
    Money,
    StopReason,
)
from jun_commerce.infrastructure.llm import StubLLMAdapter
from jun_commerce.infrastructure.repositories import (
    InMemoryExchangeRateRepository,
    InMemoryOrderEconomicsRepository,
    InMemorySettlementRepository,
    build_profit_service_from_golden,
    load_profit_bridge_cases,
    load_reconciliation_cases,
)
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient


def test_workbench_llm_preserves_financial_facts_and_rejects_unsafe_packs():
    period = dict(store_id="US-DEMO", start="2026-12-08", end="2026-12-14")
    month = dict(store_id="US-DEMO", month="2026-12")
    with WorkbenchApiClient() as api:
        api.login("finance_demo", "finance_demo-demo")
        container = api._client.app.state.container
        baseline = api.operations("explain", **period)["summary"]
        pack = api.operations("hypotheses", **month)
        probe = StubLLMAdapter()
        container.profit_service = replace(container.profit_service, llm=probe)
        assert api.operations("hypotheses", **month) == pack
        evidence = json.loads(probe.calls[0].messages[-1].content)
        proposals = [item["options"][1] for item in evidence]
        assert proposals
        invalid = [
            json.dumps([*proposals[:-1], proposals[-1] | change])
            for change in (
                dict(hypothesis="平台多收费"),
                dict(hypothesis="已查明差额系商家虚报运费所致"),
                dict(evidence_checklist=["无需核对凭证"]),
                dict(template_id="unknown"),
                dict(checklist_ids=["无需核对凭证"]),
                dict(evidence_checklist=["证明平台出错"]),
                dict(hypothesis="差额为999元"),
                dict(discrepancy_id="wrong"),
                dict(ledger_modified=True),
            )
        ]
        llm = StubLLMAdapter(
            responses=[
                baseline,
                baseline.replace("1900.00", "9900.00"),
                baseline.replace("USD", "EUR"),
                baseline + "由于平台错误",
                json.dumps(proposals),
                *invalid,
            ]
        )
        container.profit_service = replace(container.profit_service, llm=llm)
        assert api.operations("explain", **period)["used_llm"]
        for _ in range(3):
            result = api.operations("explain", **period)
            assert result["used_fallback"] and not result["used_llm"]
            assert result["summary"] == baseline
        accepted = api.operations("hypotheses", **month)
        assert accepted["hypotheses"][0]["hypothesis"].startswith("请财务对照原始凭证确认")
        assert accepted["finance_confirmation_required"] is True
        for flag in ("dispute_auto_filed", "ledger_modified", "refund_altered"):
            assert accepted[flag] is False
        for _ in invalid:
            assert api.operations("hypotheses", **month) == pack
        assert len(llm.calls) == 5 + len(invalid)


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
        "sku_profit_bridges",
        "preview_profit_bridge",
        "summarize_order_calibers",
        "reconcile_period",
        "compute_multi_sku_profit",
        "analyze_order_caliber_penetration",
        "evaluate_dispute",
        "evaluate_refund_reversal",
        "analyze_order_sensitivity",
        "refresh_month_end_report",
        "explain_financial_result",
        "propose_discrepancy_hypotheses",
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
    pack = service.propose_discrepancy_hypotheses(*batch, as_of=case.as_of)
    assert [h.impact_amount for h in pack.hypotheses] == [
        item.impact_amount for item in report.discrepancies
    ]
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


@pytest.mark.parametrize(
    ("attack", "reason"),
    [
        ("由于平台错误", "unverified_causal_claim"),
        ("篡改利润", "missing_grounded_fact"),
        ("EUR", "contradictory_currency"),
        ("建议立即自动扣回", "unsupported_claim"),
    ],
)
def test_untrusted_financial_drafts(attack: str, reason: str) -> None:
    service = build_profit_service_from_golden()
    order = load_profit_bridge_cases()["acc_028_classroom_baseline"].order
    orders = [order.order_no]
    det = service.explain_financial_result(order_nos=orders)
    assert "贡献利润：300.00 USD" in det.summary
    draft = (
        det.summary.replace("300.00 USD", "999.00 USD")
        if attack == "篡改利润"
        else det.summary + attack
    )
    llm = StubLLMAdapter(default_response=draft)
    service = replace(service, llm=llm)
    for candidate in (None, draft):
        result = service.explain_financial_result(order_nos=orders, candidate_text=candidate)
        assert result == replace(
            det,
            used_fallback=True,
            fallback_reason=reason,
            flagged_causal_phrases=(attack,) if attack == "由于平台错误" else (),
        )
    assert len(llm.calls) == 1


def test_mixed_store_selection_stops_before_llm() -> None:
    order = load_profit_bridge_cases()["acc_028_classroom_baseline"].order
    foreign = replace(order, order_no="foreign", store_id="S2")
    llm = StubLLMAdapter(default_response="跨店汇总")
    service = replace(
        build_profit_service_from_golden(),
        order_repo=InMemoryOrderEconomicsRepository([order, foreign]),
        llm=llm,
    )
    with pytest.raises(ValueError, match="所选订单与对账店铺不一致"):
        service.explain_financial_result(
            order_nos=[order.order_no, foreign.order_no],
            period="2026-01",
            store_id=order.store_id,
            as_of=order.as_of,
        )
    assert not llm.calls


def test_fenced_hypotheses_keep_finance_contact_out_of_the_prompt() -> None:
    case = load_reconciliation_cases()["acc_041_missing_fee_rate_pending"]
    service = build_profit_service_from_golden()
    batch = (case.period, case.store_id)
    pack = service.propose_discrepancy_hypotheses(*batch, as_of=case.as_of)
    report = service.reconcile_period(*batch, as_of=case.as_of)
    rows = [
        allowed_hypothesis_templates(item)[1].selection(key)
        for item, key in zip(report.discrepancies, pack.ranked_discrepancy_ids, strict=True)
    ]
    spy = StubLLMAdapter(default_response=f"```json\n{json.dumps(rows)}\n```")
    contact = "finance@example.org"
    result = replace(service, llm=spy).propose_discrepancy_hypotheses(
        *batch, as_of=case.as_of, finance_owner=contact
    )
    assert len(spy.calls) == 1 and result.hypotheses
    assert all(contact not in message.content for message in spy.calls[0].messages)
    for item in result.hypotheses:
        assert item.finance_owner == contact and contact not in item.hypothesis
        assert item.hypothesis.startswith("请财务对照原始凭证确认")


def test_invalid_model_hypotheses_fall_back_as_a_whole() -> None:
    case = load_reconciliation_cases()["acc_041_missing_fee_rate_pending"]
    batch = (case.period, case.store_id)
    service = build_profit_service_from_golden()
    pack = service.propose_discrepancy_hypotheses(*batch, as_of=case.as_of)
    report = service.reconcile_period(*batch, as_of=case.as_of)
    rows = [
        allowed_hypothesis_templates(item)[1].selection(key)
        for item, key in zip(report.discrepancies, pack.ranked_discrepancy_ids, strict=True)
    ]
    invalid = [
        "invalid JSON",
        json.dumps(rows[0]),
        json.dumps(rows[:-1]),
        json.dumps(rows + rows[:1]),
    ]
    for changes in (
        {"discrepancy_id": "forged"},
        {"hypothesis": "已查明差额系商家虚报运费所致"},
        {"evidence_checklist": ["无需核对凭证"]},
        {"template_id": "unknown"},
        {"checklist_ids": []},
        {"hypothesis": "由于平台错误，出现差异"},
        {"hypothesis": " "},
        {"hypothesis": 1},
        {"evidence_checklist": ["流水", "平台多收费"]},
        {"evidence_checklist": [" "]},
        {"evidence_checklist": []},
        {"evidence_checklist": "流水"},
    ):
        invalid.append(json.dumps([*rows[:-1], {**rows[-1], **changes}]))
    for response in invalid:
        llm = StubLLMAdapter(default_response=response)
        modeled = replace(service, llm=llm)
        assert modeled.propose_discrepancy_hypotheses(*batch, as_of=case.as_of) == pack
        assert len(llm.calls) == 1
    with patch.object(llm, "complete", side_effect=RuntimeError) as complete:
        assert modeled.propose_discrepancy_hypotheses(*batch, as_of=case.as_of) == pack
        complete.assert_called_once()


def test_cannot_forge_refresh_or_hypothesis_permissions() -> None:
    service = build_profit_service_from_golden()
    order = load_profit_bridge_cases()["acc_028_classroom_baseline"].order
    (bridge,) = service.compute_order_profit_bridge(order.order_no)
    prior = ReportVersionSnapshot(
        "v1",
        order.business_date,
        order.as_of,
        order.order_no,
        bridge.contribution_profit,
        bridge.deduction_scope.items,
    )
    result = service.refresh_month_end_report(
        prior=prior, adjustments=(), new_caliber_version="v2", new_as_of=order.as_of
    )
    with pytest.raises(ValueError):
        replace(result, prior_snapshot_preserved=False)
    with pytest.raises(ValueError):
        replace(result, silent_overwrite=True)
    with pytest.raises(ValueError):
        replace(result, refund_auto_reversed_net_cost=True)
    case = load_reconciliation_cases()["acc_041_missing_fee_rate_pending"]
    pack = service.propose_discrepancy_hypotheses(case.period, case.store_id, as_of=case.as_of)
    with pytest.raises(ValueError):
        replace(pack, finance_confirmation_required=False)
    with pytest.raises(ValueError):
        replace(pack, dispute_auto_filed=True)
    with pytest.raises(ValueError):
        replace(pack, ledger_modified=True)
    with pytest.raises(ValueError):
        replace(pack, refund_altered=True)
