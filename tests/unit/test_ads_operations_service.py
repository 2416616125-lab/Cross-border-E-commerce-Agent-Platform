from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from threading import Barrier
from unittest.mock import patch

import pytest

from jun_commerce.application import AdProposalSubmission, AdsOperationsService
from jun_commerce.domain.ads_operations import (
    AdAdjustmentType,
    AdDimension,
    AdGroupKey,
    AdTrafficFact,
    BusinessModel,
    ExperimentDesignInput,
)
from jun_commerce.domain.shared.control_plane import (
    ActionType,
    ApprovalState,
    AutonomyLevel,
    ControlPlane,
    PermissionDenied,
    PolicyOutcome,
    PolicyRegistry,
    PolicyVersion,
    Role,
)
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import CurrencyMismatchError, Money
from jun_commerce.infrastructure.repositories import InMemoryAdTrafficRepository

DAY = date(2026, 1, 2)
CUTOFF = date(2026, 1, 20)
ROW = AdTrafficFact("a", DAY, "store", "campaign", "sku", "USD", 7, 10000, 200, 20, 10000, 80000)


def test_duplicate_fact_rejects_entire_batch():
    repo = InMemoryAdTrafficRepository([ROW])
    other = replace(ROW, fact_id="b")
    for duplicate in (ROW, other):
        with pytest.raises(ValueError, match="duplicate fact_id"):
            repo.add_facts([other, duplicate])
        assert repo.list_facts("store") == (ROW,)


def test_filtered_weighted_funnel():
    repo = InMemoryAdTrafficRepository(
        [
            ROW,
            replace(ROW, fact_id="b", spend_cents=2500, attributed_sales_cents=5000),
            replace(ROW, fact_id="c", currency="CNY"),
            replace(ROW, fact_id="d", attribution_window_days=14),
            replace(ROW, fact_id="early", business_date=date(2026, 1, 1)),
            replace(ROW, fact_id="late", business_date=date(2026, 1, 3)),
            replace(ROW, fact_id="other", store_id="other"),
            replace(ROW, fact_id="excluded", campaign_id="other"),
        ]
    )
    result = AdsOperationsService(repo).analyze_funnel(
        "store", start_date=DAY, end_date=DAY, campaign_id="campaign", observation_cutoff=CUTOFF
    )
    assert not result.is_partial
    groups = {m.group_key: m for m in result.groups}
    assert len(groups) == 3
    weighted = groups[AdGroupKey("store", "USD", 7)]
    assert weighted.fact_count == 2
    assert weighted.acos_display == "14.71%"
    assert weighted.naive_row_avg_acos_display == "31.25%"
    assert groups[AdGroupKey("store", "CNY", 7)].fact_count == 1
    single = groups[AdGroupKey("store", "USD", 14)]
    assert (single.ctr, single.cpc, single.cvr, single.acos, single.roas) == (
        Decimal("0.02"),
        Decimal("0.5"),
        Decimal("0.1"),
        Decimal("0.125"),
        Decimal("8"),
    )


def test_partial_funnel_and_zero_denominators():
    repo = InMemoryAdTrafficRepository(
        [
            replace(ROW, fact_id="window", attribution_window_days=None),
            replace(ROW, fact_id="currency", currency=None),
            replace(ROW, fact_id="future", business_date=date(2026, 1, 21)),
            AdTrafficFact("zero", DAY, "store", "campaign", "sku", "USD", 7, 0, 0, 0, 0, 0),
        ]
    )
    result = AdsOperationsService(repo).analyze_funnel("store", observation_cutoff=CUTOFF)
    assert result.is_partial
    assert {r.fact_id for r in result.blocked_records} == {"window", "currency", "future"}
    (m,) = result.groups
    assert m.fact_count == 1
    assert (m.ctr, m.cpc, m.cvr, m.acos, m.roas) == (None,) * 5


@pytest.mark.parametrize(
    ("clicks", "orders", "allowed"), [(29, 1, False), (30, 0, False), (30, 1, True)]
)
def test_search_term_guard(clicks, orders, allowed):
    repo = InMemoryAdTrafficRepository([replace(ROW, clicks=clicks, attributed_orders=orders)])
    service = AdsOperationsService(repo)
    (metrics,) = service.analyze_funnel("store", observation_cutoff=CUTOFF).groups
    decision = service.evaluate_search_term_guard(metrics)
    assert decision.allowed is allowed
    if not allowed:
        assert "预算上限" in decision.alternative_suggestion
    assert not service.evaluate_search_term_guard(metrics, min_clicks=31).allowed


def test_guard_inherits_analysis_threshold():
    row = replace(ROW, clicks=30, attributed_orders=1)
    service = AdsOperationsService(InMemoryAdTrafficRepository([row]))
    (metrics,) = service.analyze_funnel(
        "store", observation_cutoff=CUTOFF, min_clicks_for_conclusion=31
    ).groups
    assert metrics.attribution_mature is True
    assert metrics.low_sample_warning is not None
    decision = service.evaluate_search_term_guard(metrics)
    assert decision.allowed is False
    assert "预算上限" in decision.alternative_suggestion
    assert not service.evaluate_search_term_guard(metrics, min_clicks=10).allowed


@pytest.mark.parametrize("days", [0, 6, 7, 8])
def test_guard_waits_for_attribution_window(days):
    service = AdsOperationsService(InMemoryAdTrafficRepository([ROW]))
    cutoff = DAY + timedelta(days=days)
    (metrics,) = service.analyze_funnel("store", observation_cutoff=cutoff).groups
    decision = service.evaluate_search_term_guard(metrics)
    assert metrics.attribution_mature is (days >= 7)
    assert decision.allowed is (days >= 7)
    if days < 7:
        assert decision.stop_reason is None
        assert decision.observation_cutoff == cutoff
        assert f"归因窗口尚未成熟（观察截点 {cutoff.isoformat()}）" in decision.reason
        assert "预算上限" in decision.alternative_suggestion


def make_plane(mode=AutonomyLevel.SEMI_AUTO):
    registry = PolicyRegistry()
    registry.register(PolicyVersion("v1", autonomy_level=mode))
    return ControlPlane(registry)


def submit(service, **changes) -> AdProposalSubmission:
    params = {
        "proposal_id": "p1",
        "store_id": "store",
        "campaign_id": "campaign",
        "currency": "CNY",
        "attribution_window_days": 7,
        "adjustment_type": AdAdjustmentType.BID_CHANGE,
        "why_change": "花费超出目标",
        "what_to_change": "降低竞价",
        "observation_window_days": 7,
        "stop_or_rollback_evidence": "订单量下降则恢复原竞价",
        "budget_cap": Money(10000, "CNY"),
        "owner": "运营主管",
        "requested_by_role": Role.ADS_OPERATOR,
        "idempotency_key": "ad-key",
    }
    return service.propose_adjustment(**(params | changes))


@pytest.mark.parametrize("mode", [AutonomyLevel.SEMI_AUTO, AutonomyLevel.AUTONOMOUS])
@pytest.mark.parametrize("role", [Role.ADS_OPERATOR, Role.PLANNER, Role.ADMIN])
@pytest.mark.parametrize("kind", list(AdAdjustmentType))
def test_l2_requires_approval(mode, role, kind):
    plane = make_plane(mode)
    service = AdsOperationsService(InMemoryAdTrafficRepository(), plane, "v1")
    result = submit(service, requested_by_role=role, adjustment_type=kind)
    assert result.policy_outcome == PolicyOutcome.APPROVAL
    assert result.executed_externally is False
    assert result.approval_id is not None
    snapshot = plane.get_approval(result.approval_id)
    assert snapshot.state == result.approval_state == ApprovalState.PENDING
    assert snapshot.intent_id == result.proposal.proposal_id
    (record,) = plane.ledger.query()
    assert record.action_type == ActionType.AD_ADJUSTMENT
    assert record.policy_version == "v1"
    assert record.approval_id == result.approval_id
    assert record.idempotency_key == "ad-key"


def test_foreign_budget_requires_historical_rate_and_triggers_multi_approval():
    plane = make_plane()
    service = AdsOperationsService(InMemoryAdTrafficRepository(), plane)
    budget = Money(10000000, "USD")
    with pytest.raises(CurrencyMismatchError):
        submit(service, currency="USD", budget_cap=budget)
    assert len(plane.ledger) == 0
    result = submit(
        service,
        currency="USD",
        budget_cap=budget,
        fx_rate=ExchangeRate(Decimal("7"), DAY, "historical"),
    )
    assert result.policy_outcome == PolicyOutcome.MULTI_APPROVAL
    assert result.approval_state == ApprovalState.PENDING
    assert result.executed_externally is False


def test_assisted_denial_is_recorded():
    plane = make_plane(AutonomyLevel.ASSISTED)
    result = submit(AdsOperationsService(InMemoryAdTrafficRepository(), plane))
    (record,) = plane.ledger.query()
    assert result.policy_outcome == record.outcome == PolicyOutcome.DENY
    assert result.approval_id is result.approval_state is None
    assert result.executed_externally is False


@pytest.mark.parametrize("role", [Role.VIEWER, Role.BUYER])
def test_unauthorized_proposer(role):
    plane = make_plane()
    with pytest.raises(PermissionDenied):
        submit(AdsOperationsService(InMemoryAdTrafficRepository(), plane), requested_by_role=role)
    assert len(plane.ledger) == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"currency": None},
        {"attribution_window_days": None},
        {"why_change": ""},
        {"what_to_change": " "},
        {"observation_window_days": 0},
        {"stop_or_rollback_evidence": ""},
        {"owner": ""},
        {"idempotency_key": ""},
    ],
)
def test_invalid_proposal_never_submitted(changes):
    plane = make_plane()
    with pytest.raises(ValueError):
        submit(AdsOperationsService(InMemoryAdTrafficRepository(), plane), **changes)
    assert len(plane.ledger) == 0


def test_stale_version_cannot_override_active_policy():
    plane = make_plane()
    plane.policy_registry.register(PolicyVersion("v2", autonomy_level=AutonomyLevel.ASSISTED))
    plane.policy_registry.activate("v2")
    with pytest.raises(ValueError, match="策略版本"):
        submit(AdsOperationsService(InMemoryAdTrafficRepository(), plane, "v1"))
    assert len(plane.ledger) == 0


def test_offline_draft_forbids_external_execution():
    result = submit(AdsOperationsService(InMemoryAdTrafficRepository()))
    assert result.policy_outcome == PolicyOutcome.APPROVAL
    assert result.approval_id is None
    assert result.approval_state == ApprovalState.DRAFT
    assert result.executed_externally is False
    assert result.status_note == "仅生成待审批建议单，未执行外部广告修改"
    with pytest.raises(ValueError):
        replace(result, executed_externally=True)


def _design():
    return ExperimentDesignInput(
        experiment_id="exp1",
        store_id="store",
        campaign_id="campaign",
        target_object="sku",
        start_date=DAY,
        end_date=DAY,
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


def test_dimension_to_business_decision():
    row = replace(ROW, search_term="shoes")
    service = AdsOperationsService(
        InMemoryAdTrafficRepository(
            [row, replace(row, fact_id="b", currency="CNY"), replace(row, fact_id="c", sku="other")]
        )
    )
    scope = dict(
        dimension=AdDimension.SEARCH_TERMS,
        campaign_id="campaign",
        sku="sku",
        start_date=DAY,
        end_date=DAY,
        currency="USD",
        attribution_window_days=7,
    )
    assert service.read_dimension_facts("store", **scope) == (row,)
    result = service.drilldown_anomaly(
        "store", observation_cutoff=CUTOFF, min_clicks_for_conclusion=250, **scope
    )
    (metrics,) = result.overall.groups
    assert metrics.fact_count == 1
    assert result.breakdown_rows[0].dimension_value == "shoes"
    assert service.diagnose_funnel(metrics).low_sample_or_immature
    assert (
        "测款"
        in service.recommend_by_business_model(
            BusinessModel.DROPSHIPPING, metrics
        ).objective_summary
    )


def test_experiment_replay_and_conflicts():
    plane = make_plane()
    first, second = [AdsOperationsService(InMemoryAdTrafficRepository(), plane) for _ in range(2)]
    original = first.design_experiment(_design(), idempotency_key="ad-key")
    assert original.approval_state is ApprovalState.PENDING
    assert original.policy_outcome is PolicyOutcome.APPROVAL
    assert not original.executed_externally and not original.idempotent_replay
    assert plane.get_approval(original.approval_id).intent_id == "exp1"
    for changes in (
        {"budget_cap": Money(2, "CNY")},
        {"primary_variables": ("预算",)},
        {"target_object": "other"},
        {"traffic_or_audience_condition": "老客"},
        {"current_baseline": "竞价 22 分"},
        {"interference_notes": ("同期大促",)},
        {"currency": "USD", "budget_cap": Money(10000, "USD")},
    ):
        with pytest.raises(ValueError, match="idempotency_conflict"):
            second.design_experiment(replace(_design(), **changes), idempotency_key="ad-key")
    with pytest.raises(ValueError, match="idempotency_conflict"):
        submit(second)
    for service in (first, second):
        replay = service.design_experiment(_design(), idempotency_key="ad-key")
        assert replay == replace(original, idempotent_replay=True)
    assert len(plane.ledger) == len(plane._approvals) == 1
    other = AdsOperationsService(first.traffic_repo, make_plane())
    proposal = submit(other)
    assert submit(other) == proposal
    with pytest.raises(ValueError, match="idempotency_conflict"):
        other.design_experiment(_design(), idempotency_key="ad-key")
    assert len(other.control_plane.ledger) == 1


def test_approval_lookup_failure_replays_original_experiment():
    plane = make_plane()
    service = AdsOperationsService(InMemoryAdTrafficRepository(), plane)
    design = _design()
    with patch.object(ControlPlane, "evaluate", wraps=plane.evaluate) as evaluate:
        with (
            patch.object(ControlPlane, "get_approval", side_effect=RuntimeError("lookup failed")),
            pytest.raises(RuntimeError, match="lookup failed"),
        ):
            service.design_experiment(design, idempotency_key="retry")

        (record,) = plane.ledger.query()
        plane.reject_request(record.approval_id, Role.APPROVER_MANAGER)
        replay = service.design_experiment(design, idempotency_key="retry")
        evaluate.assert_called_once()

    assert len(plane.ledger) == len(plane._approvals) == 1
    assert replay.idempotent_replay
    assert replay.approval_id == record.approval_id
    assert replay.approval_state is ApprovalState.REJECTED


def test_failed_evaluation_can_retry():
    plane = make_plane()
    service = AdsOperationsService(InMemoryAdTrafficRepository(), plane)
    design = replace(_design(), currency="USD", budget_cap=Money(100, "USD"))
    with pytest.raises(CurrencyMismatchError):
        service.design_experiment(design, idempotency_key="retry")
    assert len(plane.ledger) == len(plane._approvals) == 0
    result = service.design_experiment(
        design, idempotency_key="retry", fx_rate=ExchangeRate(Decimal("7"), DAY, "historical")
    )
    assert result.approval_state is ApprovalState.PENDING
    assert not result.idempotent_replay
    assert len(plane.ledger) == len(plane._approvals) == 1


def test_concurrent_experiment():
    plane = make_plane()
    barrier = Barrier(8, timeout=5)

    def worker():
        service = AdsOperationsService(InMemoryAdTrafficRepository(), plane)
        barrier.wait()
        return service.design_experiment(_design(), idempotency_key="race")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker) for _ in range(8)]
        results = [f.result(timeout=10) for f in futures]
    assert sum(not r.idempotent_replay for r in results) == 1
    assert {r.approval_id for r in results} == {plane.ledger.query()[0].approval_id}
    assert len(plane.ledger) == len(plane._approvals) == 1
