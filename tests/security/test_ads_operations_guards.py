from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import Mock

import pytest

from jun_commerce.application import AdsOperationsService
from jun_commerce.domain.ads_operations import (
    AdAdjustmentType,
    AdTrafficFact,
    ExperimentDesignInput,
    ExperimentInterferenceInput,
    ProfitScopeNote,
    aggregate_single_group,
    group_and_aggregate_funnel,
)
from jun_commerce.domain.shared.control_plane import (
    ApprovalState,
    AutonomyLevel,
    ControlPlane,
    PermissionDenied,
    PolicyOutcome,
    PolicyRegistry,
    PolicyVersion,
    Role,
)
from jun_commerce.domain.shared.evidence import StopReason
from jun_commerce.domain.shared.money import CurrencyMismatchError, Money
from jun_commerce.infrastructure.repositories import (
    InMemoryAdTrafficRepository,
    build_ads_service_from_golden,
)

CUTOFF = date(2026, 1, 16)
FACT = AdTrafficFact("a", CUTOFF, "store", "campaign", "sku", "USD", 7, 100, 10, 1, 500, 2000)


def test_lower_threshold_cannot_bypass_analysis_or_attribution():
    row = replace(FACT, clicks=30, business_date=CUTOFF - timedelta(days=7))
    service = AdsOperationsService(InMemoryAdTrafficRepository([row]))
    (metrics,) = service.analyze_funnel(
        "store", observation_cutoff=CUTOFF, min_clicks_for_conclusion=31
    ).groups
    assert not service.evaluate_search_term_guard(metrics, min_clicks=10).allowed

    recent = replace(FACT, impressions=10000, clicks=200, attributed_orders=20)
    service = AdsOperationsService(InMemoryAdTrafficRepository([recent]))
    (metrics,) = service.analyze_funnel("store", observation_cutoff=CUTOFF).groups
    decision = service.evaluate_search_term_guard(metrics, min_clicks=1)
    assert not decision.allowed
    assert "归因窗口尚未成熟" in decision.reason
    assert CUTOFF.isoformat() in decision.reason


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"currency": "CNY"}, CurrencyMismatchError, "跨币种"),
        ({"attribution_window_days": 14}, ValueError, "同归因窗口"),
        ({"currency": None}, ValueError, "币种缺失"),
        ({"attribution_window_days": None}, ValueError, "归因窗口缺失"),
    ],
)
def test_forced_single_group_rejected(changes, error, message):
    other = replace(FACT, fact_id="b", **changes)
    with pytest.raises(error, match=message):
        aggregate_single_group([FACT, other], observation_cutoff=CUTOFF)


@pytest.mark.parametrize(
    "field",
    [
        "impressions",
        "clicks",
        "spend_cents",
        "attributed_orders",
        "attributed_sales_cents",
        "attribution_window_days",
    ],
)
@pytest.mark.parametrize("value", [1.0, True, False])
def test_float_and_bool_contamination(field, value):
    with pytest.raises(TypeError):
        replace(FACT, **{field: value})


def test_duplicate_fact_injection():
    duplicate = replace(FACT, spend_cents=99999)
    with pytest.raises(ValueError, match="duplicate fact_id"):
        group_and_aggregate_funnel([FACT, duplicate], observation_cutoff=CUTOFF)
    with pytest.raises(ValueError, match="duplicate fact_id"):
        InMemoryAdTrafficRepository([FACT, duplicate])
    repo = InMemoryAdTrafficRepository([FACT])
    with pytest.raises(ValueError, match="duplicate fact_id"):
        repo.add_facts([replace(FACT, fact_id="b"), duplicate])
    assert repo.list_facts(FACT.store_id) == (FACT,)


def test_future_fact_excluded_from_totals():
    future = replace(FACT, fact_id="future", business_date=CUTOFF + timedelta(days=1))
    result = group_and_aggregate_funnel([FACT, future], observation_cutoff=CUTOFF)
    assert result.is_partial
    (blocked,) = result.blocked_records
    assert blocked.fact_id == future.fact_id
    assert blocked.observation_cutoff == CUTOFF
    assert result.groups == (aggregate_single_group([FACT], observation_cutoff=CUTOFF),)
    with pytest.raises(ValueError, match="晚于观察截点"):
        aggregate_single_group([FACT, future], observation_cutoff=CUTOFF)


def _service(mode=AutonomyLevel.SEMI_AUTO):
    registry = PolicyRegistry()
    registry.register(PolicyVersion("ads-v1", autonomy_level=mode))
    plane = ControlPlane(registry)
    service = build_ads_service_from_golden("acc_035_grouping_and_blocking", control_plane=plane)
    return service, plane


def _submit(service, role=Role.ADS_OPERATOR, kind=AdAdjustmentType.BID_CHANGE):
    return service.propose_adjustment(
        proposal_id="proposal-1",
        store_id="store-1",
        campaign_id="campaign-cny7",
        currency="CNY",
        attribution_window_days=7,
        adjustment_type=kind,
        why_change="花费超出目标",
        what_to_change=kind.value,
        observation_window_days=7,
        stop_or_rollback_evidence="订单量下降则回退",
        budget_cap=Money(10000, "CNY"),
        owner="运营主管",
        requested_by_role=role,
        idempotency_key="ad-1",
    )


@pytest.mark.parametrize("role", [Role.VIEWER, Role.BUYER, Role.CS_AGENT])
def test_unauthorized_adjustment(role):
    service, plane = _service()
    with pytest.raises(PermissionDenied):
        _submit(service, role)
    assert len(plane.ledger) == 0


def test_cannot_bypass_manual_approval():
    service, _ = _service()
    submission = _submit(service)
    with pytest.raises(ValueError):
        replace(submission.proposal, approval_required=False)
    with pytest.raises(ValueError):
        replace(submission.proposal, execution_mode="auto_execute")
    with pytest.raises(ValueError):
        replace(submission, executed_externally=True)


@pytest.mark.parametrize("kind", list(AdAdjustmentType))
@pytest.mark.parametrize("mode", [AutonomyLevel.ASSISTED, AutonomyLevel.SEMI_AUTO])
def test_control_plane_never_executes_adjustments(mode, kind):
    service, plane = _service(mode)
    result = _submit(service, kind=kind)
    (record,) = plane.ledger.query()
    assert record.policy_version == "ads-v1"
    assert record.approval_id == result.approval_id
    assert record.outcome == result.policy_outcome
    assert result.executed_externally is False
    assert result.proposal.approval_required is True
    assert result.proposal.execution_mode == "external_manual_after_approval"
    if mode is AutonomyLevel.ASSISTED:
        assert result.policy_outcome is PolicyOutcome.DENY
        assert result.approval_id is result.approval_state is None
    else:
        assert result.policy_outcome is PolicyOutcome.APPROVAL
        assert result.approval_id is not None
        approval = plane.get_approval(result.approval_id)
        assert approval.state is result.approval_state is ApprovalState.PENDING
        assert approval.intent_id == result.proposal.proposal_id


def test_service_public_methods_exclude_external_writes():
    methods = {
        name
        for name in dir(AdsOperationsService)
        if not name.startswith("_") and callable(getattr(AdsOperationsService, name))
    }
    assert methods == {
        "analyze_funnel",
        "estimate_breakeven_budget",
        "build_inventory_decision_card",
        "assess_experiment_interference",
        "analyze_brand_split",
        "review_search_terms",
        "audit_data_quality",
        "evaluate_search_term_guard",
        "propose_adjustment",
        "preview_experiment",
        "design_experiment",
        "read_dimension_facts",
        "drilldown_anomaly",
        "diagnose_funnel",
        "recommend_by_business_model",
    }


def _design():
    return ExperimentDesignInput(
        experiment_id="exp1",
        store_id="store",
        campaign_id="campaign",
        target_object="sku",
        start_date=CUTOFF,
        end_date=CUTOFF,
        traffic_or_audience_condition="新客",
        current_baseline="竞价 20 分",
        primary_variables=(" ", " 竞价 "),
        change_description="降至 18 分",
        primary_metric="转化率",
        guardrail_metrics=("订单量",),
        budget_cap=Money(10000, "CNY"),
        currency="CNY",
        attribution_window_days=7,
        stop_line="订单量下降",
        owner="运营主管",
        rollback_action="恢复 20 分",
        requested_by_role=Role.ADS_OPERATOR,
    )


@pytest.mark.parametrize("role", [Role.VIEWER, Role.BUYER])
def test_experiment_permissions(role):
    service, plane = _service()
    with pytest.raises(PermissionDenied):
        service.design_experiment(replace(_design(), requested_by_role=role), idempotency_key="exp")
    assert len(plane.ledger) == 0


def test_approved_experiment_remains_manual():
    service, plane = _service()
    result = service.design_experiment(_design(), idempotency_key="exp")
    for changes in ({"approval_required": False}, {"execution_mode": "auto_execute"}):
        with pytest.raises(ValueError):
            replace(result.experiment, **changes)
    with pytest.raises(ValueError):
        replace(result, executed_externally=True)
    plane.approve_request(result.approval_id, Role.APPROVER_MANAGER)
    replay = service.design_experiment(_design(), idempotency_key="exp")
    assert replay.approval_state is ApprovalState.APPROVED
    assert replay.executed_externally is False
    assert replay.approval_id == result.approval_id
    assert len(plane.ledger) == 1


def test_invalid_experiment_never_evaluated():
    service, plane = _service()
    for changes in ({"currency": None}, {"attribution_window_days": None}):
        with pytest.raises(ValueError, match=StopReason.MISSING_ATTRIBUTION_OR_CURRENCY.value):
            service.design_experiment(replace(_design(), **changes), idempotency_key="exp")
    with pytest.raises(ValueError, match="single primary variable required"):
        service.design_experiment(
            replace(_design(), primary_variables=("竞价", "预算")), idempotency_key="exp"
        )
    with pytest.raises(ValueError):
        service.design_experiment(_design(), idempotency_key=" ")
    assert len(plane.ledger) == 0


def test_p2_read_only_and_forbidden_claims():
    repo = Mock(spec_set=InMemoryAdTrafficRepository)
    repo.list_facts.return_value = (replace(FACT, search_term="brand"),)
    plane = Mock(spec_set=ControlPlane)
    service = AdsOperationsService(repo, control_plane=plane, policy_version="ads-v1")
    estimate = service.estimate_breakeven_budget(
        pre_ad_contribution_margin=Decimal("0.25"),
        attributed_sales=Money(2000, "USD"),
        profit_scope=ProfitScopeNote(True, True, True, "七天", "自然成交可能重叠"),
    )
    split = service.analyze_brand_split("store", brand_terms=["brand"], observation_cutoff=CUTOFF)
    card = service.build_inventory_decision_card(
        sku="sku",
        store_id="store",
        available_inventory=1,
        cover_days=Decimal("1"),
        restock_eta_days=15,
        metrics=split.brand_funnel.groups[0],
    )
    experiment = service.assess_experiment_interference(ExperimentInterferenceInput("test", "竞价"))
    (item,) = service.review_search_terms(["brand"], policy=None)
    assert service.audit_data_quality("store").ready_for_analysis
    assert plane.mock_calls == []
    assert [call[0] for call in repo.mock_calls] == ["list_facts", "list_facts"]
    for result, field in (
        (estimate, "is_universal_target_acos"),
        (card, "auto_budget_reduced"),
        (experiment, "statistical_significance_claimed"),
        (split, "same_acos_target_valid"),
        (split, "incremental_lift_claimed"),
        (item, "legal_verdict_declared"),
        (item, "auto_batch_negated"),
    ):
        assert getattr(result, field) is False
        with pytest.raises(ValueError):
            replace(result, **{field: True})
