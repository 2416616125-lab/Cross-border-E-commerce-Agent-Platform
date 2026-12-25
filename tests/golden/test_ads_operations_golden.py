from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from jun_commerce.domain.ads_operations import (
    AdDimension,
    AdGroupKey,
    BusinessModel,
    DrilldownFilter,
    assess_experiment_interference,
    build_inventory_ads_decision_card,
    detect_ad_data_quality_issues,
    estimate_ad_breakeven_budget,
    review_search_terms,
    separate_brand_and_non_brand,
)
from jun_commerce.domain.shared.control_plane import (
    ApprovalState,
    ControlPlane,
    PolicyRegistry,
    PolicyVersion,
)
from jun_commerce.domain.shared.evidence import StopReason
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.repositories import (
    DEFAULT_ADS_OPERATIONS_GOLDEN_DIR,
    build_ads_service_from_golden,
    load_ad_traffic_cases,
)
from jun_commerce.infrastructure.repositories.ads_operations_golden import (
    build_ads_p1_service_from_golden,
    load_ads_p1_cases,
    load_ads_p2_cases,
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


def test_fr_060_061_dimension_scope_and_groups():
    case = load_ads_p1_cases().drilldown_anomaly_case
    service = build_ads_p1_service_from_golden()
    day = date(2026, 1, 2)
    scope = dict(
        campaign_id="campaign-A",
        start_date=day,
        end_date=day,
        sku="SKU-A",
        attribution_window_days=7,
        currency="USD",
    )
    for dim in AdDimension:
        facts = service.read_dimension_facts(case.store_id, dimension=dim, **scope)
        assert {f.fact_id for f in facts} == {"manual", "auto"}
        result = service.drilldown_anomaly(
            case.store_id, observation_cutoff=case.observation_cutoff, dimension=dim, **scope
        )
        assert result.applied_filter == DrilldownFilter(case.store_id, dim, **scope)
        assert all(str(v) in result.filter_preservation_note for v in scope.values())
        (group,) = result.overall.groups
        assert group.fact_count == 2 and group.spend == Money(600, "USD")
        assert not result.overall.blocked_records
        assert {r.dimension_value for r in result.breakdown_rows} == {
            AdDimension.KEYWORDS: {None, "desk lamp"},
            AdDimension.SEARCH_TERMS: {"led desk lamp", "reading light"},
            AdDimension.PLACEMENT: {"top", "detail"},
        }[dim]

    result = service.drilldown_anomaly(
        case.store_id,
        campaign_id="campaign-A",
        dimension=AdDimension.KEYWORDS,
        observation_cutoff=case.observation_cutoff,
    )
    groups = {
        (g.group_key.currency, g.group_key.attribution_window_days): g
        for g in result.overall.groups
    }
    assert set(groups) == {("USD", 7), ("USD", 14), ("CNY", 7)}
    assert groups["USD", 7].fact_count == 4
    zero = groups["CNY", 7]
    assert zero.ctr is zero.cpc is zero.cvr is zero.acos is zero.roas is None
    assert result.overall.is_partial
    assert {r.fact_id: r.stop_reason for r in result.overall.blocked_records} == {
        name: StopReason.MISSING_ATTRIBUTION_OR_CURRENCY for name in ("no-window", "no-currency")
    }


def test_fr_062_diagnosis_evidence():
    for name, case in load_ads_p1_cases().diagnosis_cases.items():
        service = build_ads_p1_service_from_golden(name)
        (metrics,) = service.analyze_funnel(
            case.store_id, observation_cutoff=case.observation_cutoff
        ).groups
        diagnosis = service.diagnose_funnel(metrics)
        assert case.expected_stage in {d.stage for d in diagnosis.directions}
        for direction in diagnosis.directions:
            assert direction.investigation_directions and direction.next_data_checklist
            assert direction.is_causal_conclusion is False
        if name == "immature":
            assert diagnosis.low_sample_or_immature and not metrics.attribution_mature


def test_fr_065_business_constraints():
    cases = load_ads_p1_cases()
    case = cases.diagnosis_cases["immature"]
    service = build_ads_p1_service_from_golden("immature")
    (metrics,) = service.analyze_funnel(
        case.store_id, observation_cutoff=case.observation_cutoff
    ).groups
    decisions = {
        model: service.recommend_by_business_model(model, metrics, constraints=limits)
        for model, limits in cases.business_model_cases.items()
    }
    assert all(d.uses_uniform_acos_threshold is False for d in decisions.values())
    assert "不急删品" in "".join(decisions[BusinessModel.DROPSHIPPING].cautions)
    boutique = "".join(decisions[BusinessModel.BOUTIQUE].cautions)
    assert "断货" in boutique and "0.28" in boutique
    assert "0.37" in "".join(decisions[BusinessModel.BRAND].recommended_actions)


def test_acc_036_fr_066_single_variable_experiment():
    case = load_ads_p1_cases().acc_036_single_variable_experiment
    registry = PolicyRegistry()
    registry.register(PolicyVersion("acc-036"))
    plane = ControlPlane(registry)
    service = build_ads_p1_service_from_golden(control_plane=plane)
    design = case.design
    with pytest.raises(ValueError, match="single primary variable"):
        service.design_experiment(
            replace(design, primary_variables=case.invalid_primary_variables),
            idempotency_key=case.idempotency_key,
        )
    assert len(plane.ledger) == 0
    created = service.design_experiment(design, idempotency_key=case.idempotency_key)
    assert created.approval_id and created.approval_state is ApprovalState.PENDING
    item = created.experiment
    assert item.primary_variable == "竞价" and item.primary_metric == "ACOS"
    assert item.guardrail_metrics == ("CVR", "订单量") and item.budget_cap == Money(10000, "CNY")
    assert item.stop_line and item.owner and item.rollback_action and item.approval_required
    assert all(word in "".join(item.interference_notes) for word in ("大促", "断货"))
    replay = service.design_experiment(design, idempotency_key=case.idempotency_key)
    assert replay.idempotent_replay and replay.approval_id == created.approval_id
    assert created.executed_externally is replay.executed_externally is False
    with pytest.raises(ValueError, match="idempotency_conflict"):
        service.design_experiment(
            replace(design, budget_cap=Money(10100, "CNY")), idempotency_key=case.idempotency_key
        )
    assert len(plane.ledger) == 1


@pytest.mark.parametrize(
    ("original", "invalid"),
    [
        ('"fact_id": "auto"', '"fact_id": "manual"'),
        ('"spend_cents": 500', '"spend_cents": 5e2'),
        ('"cents": 10000', '"cents": true'),
        ('"experiment_id": "exp-036"', '"executed_externally": true, "experiment_id": "exp-036"'),
    ],
)
def test_p1_rejects_corrupted_golden_data(monkeypatch, original, invalid):
    source = (DEFAULT_ADS_OPERATIONS_GOLDEN_DIR / "p1_cases.json").read_text(encoding="utf-8")
    assert original in source
    monkeypatch.setattr(
        Path, "read_text", lambda self, encoding: source.replace(original, invalid, 1)
    )
    with pytest.raises(ValueError):
        load_ads_p1_cases()


def test_fr_063_breakeven():
    case = load_ads_p2_cases().breakeven_case
    result = estimate_ad_breakeven_budget(
        pre_ad_contribution_margin=case.pre_ad_contribution_margin,
        attributed_sales=case.attributed_sales,
        profit_scope=case.profit_scope,
    )
    assert result.estimated_budget_cap == case.estimated_budget_cap == Money(30000, "USD")
    assert result.breakeven_acos_display == case.breakeven_acos_display
    assert result.is_universal_target_acos is case.is_universal_target_acos is False
    assert result.profit_scope == case.profit_scope and result.caveats


def test_fr_064_inventory_card():
    case = load_ads_p2_cases().inventory_card_case
    traffic, _, result = _analyze(case.case_id)
    card = build_inventory_ads_decision_card(
        sku=case.sku,
        store_id=traffic.store_id,
        available_inventory=case.available_inventory,
        cover_days=case.cover_days,
        restock_eta_days=case.restock_eta_days,
        metrics=result.groups[0],
    )
    assert card.stockout_risk == case.stockout_risk
    assert tuple(option.owner for option in card.options) == case.owners
    assert len({option.action_name for option in card.options}) == 3
    assert card.auto_budget_reduced is case.auto_budget_reduced is False


def test_fr_067_interference():
    for case in load_ads_p2_cases().experiment_interference_cases:
        report = assess_experiment_interference(case.item)
        assert report.severity == case.severity
        assert report.interference_factors and report.observation_limits
        assert (
            not report.causal_attribution_reliable and not report.statistical_significance_claimed
        )


def test_fr_068_brand_split():
    case = load_ads_p2_cases().brand_split_case
    report = separate_brand_and_non_brand(
        case.facts, brand_terms=case.brand_terms, observation_cutoff=case.observation_cutoff
    )
    (brand,) = report.brand_funnel.groups
    (generic,) = report.non_brand_funnel.groups
    assert brand.fact_count == generic.fact_count == 2
    assert brand.acos_display == case.brand_acos_display != brand.naive_row_avg_acos_display
    assert generic.acos_display == case.non_brand_acos_display != generic.naive_row_avg_acos_display
    assert report.unclassified_fact_count == case.unclassified_fact_count
    assert not report.same_acos_target_valid and not report.incremental_lift_claimed


def test_fr_069_search_review():
    case = load_ads_p2_cases().search_term_review_case
    flagged = review_search_terms(case.search_terms, policy=case.policy)
    assert tuple(item.status for item in flagged) == case.statuses
    missing = review_search_terms(case.search_terms, policy=None)
    assert len(missing) == len(flagged)
    assert all(item.status == case.no_rule_status for item in missing)
    for item in flagged + missing:
        assert item.handoff_required and not item.legal_verdict_declared
        assert item.auto_batch_negated is False


def test_fr_070_quality():
    for case in load_ads_p2_cases().data_quality_cases:
        report = detect_ad_data_quality_issues(
            case.facts,
            expected_campaign_ids=case.expected_campaign_ids,
            expected_currencies=case.expected_currencies,
            expected_attribution_windows=case.expected_attribution_windows,
        )
        assert not report.ready_for_analysis and report.completeness_checklist
        (alert,) = report.alerts
        assert alert.issue_type == case.issue_type
        assert alert.affected_ids == case.affected_ids


@pytest.mark.parametrize(
    ("filename", "loader", "marker"),
    [
        ("p1_cases.json", load_ads_p1_cases, "{"),
        ("p2_cases.json", load_ads_p2_cases, "{"),
        ("p2_cases.json", load_ads_p2_cases, '"profit_scope": {'),
    ],
)
def test_ads_golden_rejects_extra_keys(monkeypatch, filename, loader, marker):
    source = (DEFAULT_ADS_OPERATIONS_GOLDEN_DIR / filename).read_text(encoding="utf-8")
    assert marker in source
    invalid = source.replace(marker, marker + '"unknown": true,', 1)
    monkeypatch.setattr(Path, "read_text", lambda self, encoding: invalid)
    with pytest.raises(ValueError):
        loader()
