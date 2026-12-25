from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from jun_commerce.domain.shared import (
    ActionIntent,
    ActionType,
    AutonomyLevel,
    ControlPlane,
    Money,
    PermissionDenied,
    PolicyNotFoundError,
    PolicyOutcome,
    PolicyRegistry,
    PolicyVersion,
    RiskLevel,
    Role,
    StopReason,
)
from jun_commerce.domain.supply_chain import (
    ArrivalTracking,
    CheckpointStatus,
    PurchasePlan,
    RunCheckpoint,
    render_deterministic_explanation,
    verify_explanation_grounding,
)
from jun_commerce.domain.supply_chain.models import (
    ReplenishmentCalculation,
    ReplenishmentDecision,
    ReplenishmentStatus,
)

DAY = date(2026, 6, 1)
NOW = datetime(2026, 6, 1, tzinfo=UTC)
DRAFT = ActionIntent("i", ActionType.DRAFT, "sku", Money(12345, "CNY"), True, "key", Role.BUYER)
V2 = PolicyVersion("v2", low_threshold=Decimal("100"), autonomy_level=AutonomyLevel.ASSISTED)


def plane() -> ControlPlane:
    registry = PolicyRegistry()
    registry.register(PolicyVersion("v1"))
    return ControlPlane(registry)


@pytest.mark.parametrize("role", [Role.ADMIN, Role.PLANNER])
def test_autonomy_matrix(role: Role) -> None:
    control = plane()
    for level, expected in (
        (AutonomyLevel.ASSISTED, PolicyOutcome.DENY),
        (AutonomyLevel.SEMI_AUTO, PolicyOutcome.APPROVAL),
        (AutonomyLevel.AUTONOMOUS, PolicyOutcome.AUTO),
    ):
        assert control.set_autonomy_level(level, actor_role=role) is level
        assert control.evaluate(DRAFT).outcome is expected
        payment = replace(DRAFT, action_type=ActionType.PAYMENT)
        assert control.evaluate(payment).outcome is PolicyOutcome.DENY
    po = replace(DRAFT, action_type=ActionType.PURCHASE_ORDER, reversibility=False)
    assert control.evaluate(po).outcome is PolicyOutcome.APPROVAL
    with pytest.raises(TypeError):
        control.set_autonomy_level("autonomous", actor_role=role)  # type: ignore[arg-type]
    assert control.autonomy_level is AutonomyLevel.AUTONOMOUS


@pytest.mark.parametrize("role", [r for r in Role if r not in (Role.ADMIN, Role.PLANNER)])
def test_configuration_denied(role: Role) -> None:
    control = plane()
    with pytest.raises(PermissionDenied):
        control.set_autonomy_level(AutonomyLevel.AUTONOMOUS, actor_role=role)
    with pytest.raises(PermissionDenied):
        control.register_policy(V2, actor_role=role, activate=True)
    with pytest.raises(PermissionDenied):
        control.rollback_policy("unknown", actor_role=role)
    assert control.policy_registry.list_versions() == ("v1",)
    assert control.autonomy_level is AutonomyLevel.SEMI_AUTO


def test_acc_018_replay_and_rollback() -> None:
    control = plane()
    assert control.evaluate(DRAFT).risk_level is RiskLevel.LOW
    assert control.register_policy(V2, actor_role=Role.ADMIN, activate=True) is V2
    assert control.evaluate(DRAFT).risk_level is RiskLevel.MEDIUM
    control.set_autonomy_level(AutonomyLevel.AUTONOMOUS, actor_role=Role.PLANNER)
    versions = control.policy_registry.list_versions()
    assert versions == ("v1", "v2")
    before = control.ledger.query()
    approvals = len(control._approvals)
    results = control.replay_across_versions(DRAFT, versions)
    assert [(r.policy_version, r.risk_level, r.outcome) for r in results] == [
        ("v1", RiskLevel.LOW, PolicyOutcome.AUTO),
        ("v2", RiskLevel.MEDIUM, PolicyOutcome.APPROVAL),
    ]
    assert control.replay(DRAFT, "v2").outcome is PolicyOutcome.DENY
    for invalid in ((), ("v1", "unknown")):
        with pytest.raises(PolicyNotFoundError):
            control.replay_across_versions(DRAFT, invalid)
    assert control.ledger.query() == before
    assert len(control._approvals) == approvals
    assert control.policy_registry.active is V2
    assert control.rollback_policy("v1", actor_role=Role.PLANNER).version == "v1"
    assert control.evaluate(DRAFT).risk_level is RiskLevel.LOW
    assert [r.policy_version for r in control.ledger.query()] == ["v1", "v2", "v1"]


def test_acc_019_dashboard() -> None:
    control = plane()
    ledger = control.ledger
    control.evaluate(DRAFT, now=NOW)
    first = ledger.query()[0]
    ledger.append(replace(first, record_id="legacy", created_at=None))
    control.register_policy(V2, actor_role=Role.PLANNER, activate=True)
    later = NOW + timedelta(days=1)
    control.evaluate(replace(DRAFT, action_type=ActionType.PAYMENT, object_ref="other"), now=later)
    report = ledger.build_dashboard()
    assert report.total_count == 3
    assert report.by_policy_version == (("v1", 2), ("v2", 1))
    assert report.by_risk_level == (("low", 2), ("medium", 1))
    assert report.by_outcome == (("approval", 2), ("deny", 1))
    assert ledger.query(None, None, None, None, NOW, NOW) == [first]
    assert ledger.build_dashboard(start_at=NOW).total_count == 2
    assert ledger.build_dashboard(end_at=NOW).records == (first,)
    filtered = ledger.build_dashboard(
        action_type=ActionType.DRAFT,
        risk_level=RiskLevel.LOW,
        outcome=PolicyOutcome.APPROVAL,
        object_ref="sku",
        policy_version="v1",
        start_at=NOW.replace(tzinfo=None),
        end_at=NOW,
    )
    assert filtered.records == (first,)
    assert filtered.by_policy_version == (("v1", 1),)
    assert ledger.query(policy_version="v") == []
    assert ledger.query(action_type=ActionType.DRAFT, policy_version="v2") == []
    assert ledger.query(risk_level=RiskLevel.LOW, object_ref="other") == []
    assert ledger.query(outcome=PolicyOutcome.DENY, object_ref="sku") == []
    with pytest.raises(ValueError):
        ledger.build_dashboard(start_at=later, end_at=NOW)


def test_replenishment_and_stop() -> None:
    calc = ReplenishmentCalculation(
        Decimal(2), DAY, Decimal(12), 0, Decimal("11.5"), 12, DRAFT.amount
    )
    decision = ReplenishmentDecision("SKU-A", DAY, "k", ReplenishmentStatus.OK, None, calc, None)
    result = render_deterministic_explanation(decision)
    assert result.subject_type == "replenishment"
    assert {"SKU-A", "2026-06-01", "ok", "11.5", "12", "123.45", "CNY"} <= set(
        result.grounded_facts
    )
    assert verify_explanation_grounding(result.summary, result) == (True, None)
    assert not verify_explanation_grounding(result.summary.replace("12", "120"), result)[0]
    stopped = render_deterministic_explanation(
        replace(
            decision,
            status=ReplenishmentStatus.STOP,
            calculation=None,
            stop_reason=StopReason.MISSING_SALES,
        )
    )
    assert "建议补货数量" not in stopped.summary
    assert verify_explanation_grounding(stopped.summary, stopped) == (True, None)
    assert verify_explanation_grounding(stopped.summary.replace("missing_sales", ""), stopped) == (
        False,
        "missing_grounded_fact",
    )


def test_purchase_plan_numbers() -> None:
    plan = PurchasePlan("SKU-A", 12, "S1", "甲厂", DRAFT.amount, 7, "合规", ("S2",))
    result = render_deterministic_explanation(plan)
    assert result.subject_type == "purchase_plan"
    assert {"12", "S1", "甲厂", "123.45", "CNY", "7", "合规", "S2"} <= set(result.grounded_facts)
    assert verify_explanation_grounding("本次" + result.summary, result) == (True, None)
    for text in (
        " ",
        result.summary + "实际为 15",
        result.summary.replace("123.45", "123.46"),
        result.summary.replace("CNY", "USD"),
        result.summary.replace("数量 12", "数量 -12"),
        result.summary.replace("123.45", "123.450"),
        result.summary + "另需 12",
        result.summary.replace("S1", "S10"),
    ):
        assert text != result.summary
        assert not verify_explanation_grounding(text, result)[0]


def test_run_checkpoint() -> None:
    tracking = ArrivalTracking("PO-3", "ERP-4", "sku", "S1", 12, DAY, 7, DAY + timedelta(days=7))
    checkpoint = RunCheckpoint(
        "run-2",
        "sku",
        DAY,
        "key",
        CheckpointStatus.COMPLETED,
        Role.PLANNER,
        stage="tracking",
        po_id="PO-3",
        erp_po_no="ERP-4",
        arrival_tracking=tracking,
    )
    result = render_deterministic_explanation(checkpoint)
    assert result.subject_type == "run_checkpoint"
    assert {"run-2", "tracking", "completed", "PO-3", "ERP-4", "scheduled"} <= set(
        result.grounded_facts
    )
    assert verify_explanation_grounding(result.summary, result) == (True, None)
    assert not verify_explanation_grounding(result.summary.replace("scheduled", "arrived"), result)[
        0
    ]
