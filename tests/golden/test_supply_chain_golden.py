from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from jun_commerce.domain.shared import (
    ApprovalState,
    AutonomyLevel,
    Money,
    PermissionDenied,
    PolicyOutcome,
    Role,
    StopReason,
)
from jun_commerce.domain.shared.control_plane import ActionIntent, ActionLedgerRecord, ActionType
from jun_commerce.domain.supply_chain import (
    ERPReceiptStatus,
    PurchaseOrderStateError,
    PurchaseOrderStatus,
    evaluate_replenishment,
)
from jun_commerce.domain.supply_chain.models import (
    ApprovalRoute,
    CheckpointStatus,
    ReplenishmentDecision,
    ReplenishmentStatus,
    WorkflowCheckpoint,
)
from jun_commerce.domain.supply_chain.supplier_scoring import select_supplier
from jun_commerce.infrastructure.erp import ERPStubAdapter
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.infrastructure.repositories import (
    GoldenMainScenario,
    GoldenPOERPCase,
    GoldenStopCase,
    build_service_from_golden,
    load_main_scenarios,
    load_po_erp_cases,
    load_stop_cases,
)
from jun_commerce.infrastructure.repositories.supply_chain_golden import (
    DEFAULT_DIR,
    load_supplier_cases,
    load_supply_chain_p2_cases,
)
from jun_commerce.interfaces.api.deps import build_default_container

MAIN = load_main_scenarios()
STOPS = load_stop_cases()
ORDERS = load_po_erp_cases()


def test_acc_013_compliance_before_scoring() -> None:
    cases = {case.id: case for case in load_supplier_cases()}
    result = select_supplier(cases["ACC-013"].candidates)
    assert result.excluded_supplier_ids == ("SUP-C",)
    winner, runner_up = result.rankings
    assert winner == result.selected and winner.supplier_id == "SUP-B"
    assert runner_up.supplier_id == "SUP-A"
    assert winner.total_score == 98 and winner.total_score > runner_up.total_score
    assert "降缺货风险" in result.rationale
    blocked = select_supplier(cases["no_compliant_supplier"].candidates)
    assert blocked.selected is None and not blocked.rankings
    assert blocked.stop_reason is StopReason.NO_COMPLIANT_SUPPLIER


def test_acc_016_main_scenario_to_arrival() -> None:
    service = build_default_container().supply_chain_service
    inputs = MAIN[0].inputs
    pending = service.run_end_to_end(
        inputs.sku_key,
        inputs.as_of,
        actor_role=Role.PLANNER,
        idempotency_key=inputs.idempotency_key,
    )
    assert pending.status is CheckpointStatus.PENDING_APPROVAL
    assert pending.selected_supplier_id == "SUP-B" and pending.suggested_qty == 240
    assert pending.po_id is None and pending.approval_id
    draft_id = pending.approval_id
    with pytest.raises(PermissionDenied):
        service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    service.control_plane.approve_request(draft_id, Role.APPROVER_MANAGER)
    pending = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert service.control_plane.get_approval(draft_id).state is ApprovalState.EXECUTED
    assert pending.approval_id != draft_id
    assert pending.po_id and pending.approval_id and pending.erp_po_no is None
    ledger = service.control_plane.ledger.query()
    replay = service.run_replenishment(
        sku_key=inputs.sku_key,
        as_of=inputs.as_of,
        actor_role=Role.PLANNER,
        idempotency_key=inputs.idempotency_key,
    )
    assert replay.decision.reused_draft and replay.control_plane_decision is not None
    assert replay.control_plane_decision.approval_id == draft_id
    assert service.control_plane.ledger.query() == ledger
    approval = service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    assert approval.state is ApprovalState.APPROVED
    done = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert done.status is CheckpointStatus.COMPLETED and done.erp_po_no
    tracking = done.arrival_tracking
    assert tracking and tracking.erp_po_no == done.erp_po_no
    assert tracking.status == "scheduled"
    arrived = service.resume_run(done.run_id, actor_role=Role.PLANNER, as_of=tracking.eta_date)
    assert arrived.arrival_tracking and arrived.arrival_tracking.status == "arrived"
    assert arrived.erp_po_no == done.erp_po_no
    assert tracking.order_date == inputs.as_of and tracking.lead_time_days == 5
    assert tracking.eta_date == tracking.order_date + timedelta(days=tracking.lead_time_days)


def test_acc_017_run_and_resume_permissions() -> None:
    service = build_default_container().supply_chain_service
    inputs = MAIN[0].inputs
    with pytest.raises(PermissionDenied):
        service.run_end_to_end(
            inputs.sku_key,
            inputs.as_of,
            actor_role=Role.VIEWER,
            idempotency_key=inputs.idempotency_key,
        )
    pending = service.run_end_to_end(
        inputs.sku_key,
        inputs.as_of,
        actor_role=Role.PLANNER,
        idempotency_key=inputs.idempotency_key,
    )
    assert pending.po_id is None and pending.approval_id
    service.control_plane.approve_request(pending.approval_id, Role.APPROVER_MANAGER)
    pending = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert pending.po_id
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    with pytest.raises(PermissionDenied):
        service.resume_run(pending.run_id, actor_role=Role.BUYER)
    assert service.get_checkpoint(pending.run_id) == pending


def test_fixture_coverage() -> None:
    assert sorted(c.id for c in MAIN) == ["client_tee_rd_s_51_to_72", "srs_main_230_to_240"]
    assert sorted(c.id for c in STOPS) == [
        "budget_conflict_no_reduction",
        "idempotency_conflict_changed_qty",
        "invalid_carton_negative",
        "invalid_carton_zero",
        "missing_sales_empty",
        "missing_sales_promo_only",
        "negative_inventory_cross_scope_masked",
        "negative_inventory_direct",
    ]
    assert sorted(c.id for c in ORDERS) == [
        "po_erp_unknown_supplier_rejected",
        "po_high_risk_multi_approval",
        "po_rejected_flow",
        "po_single_approval_and_idempotent_erp",
    ]


def _check_summary(
    case: GoldenMainScenario, result: ReplenishmentDecision, route: ApprovalRoute
) -> None:
    data, stock, calc = case.inputs, case.inventory, case.calculation
    assert result.status is ReplenishmentStatus.OK
    assert result.approval_route is route
    assert result.inventory == stock
    assert result.calculation == calc
    assert result.to_summary_dict() == {
        "sku_key": data.sku_key,
        "as_of": data.as_of,
        "idempotency_key": data.idempotency_key,
        "status": "ok",
        "approval_route": route.value,
        "stop_reason": None,
        "stop_message": None,
        "reused_draft": False,
        "deducted_shipment_ids": case.deducted_shipment_ids,
        "inventory": {
            "on_hand": stock.on_hand,
            "fba": stock.fba,
            "reserved": stock.reserved,
            "unavailable": stock.unavailable,
            "snapshot_at": None,
        },
        "calculation": {
            "daily_avg": calc.daily_avg,
            "target_arrival_date": calc.target_arrival_date,
            "target_qty": calc.target_qty,
            "effective_in_transit": calc.effective_in_transit,
            "net_gap": calc.net_gap,
            "suggested_qty": calc.suggested_qty,
            "cargo_value": {"cents": calc.cargo_value.cents, "currency": "CNY"},
        },
    }


@pytest.mark.parametrize("case", MAIN, ids=[c.id for c in MAIN])
@pytest.mark.parametrize("mode", [AutonomyLevel.AUTONOMOUS, AutonomyLevel.SEMI_AUTO])
def test_acc_011(case: GoldenMainScenario, mode: AutonomyLevel) -> None:
    data = case.inputs
    decision = evaluate_replenishment(
        sku_key=data.sku_key,
        as_of=data.as_of,
        idempotency_key=data.idempotency_key,
        sales_windows=data.sales_windows,
        inventory=data.inventory,
        shipments=data.shipments,
        rule=data.rule,
    )
    _check_summary(case, decision, case.domain_approval_route)
    service = build_service_from_golden(case, mode)
    run = service.run_replenishment(
        sku_key=data.sku_key,
        as_of=data.as_of,
        idempotency_key=data.idempotency_key,
        actor_role=Role.PLANNER,
    )
    expected = (
        case.autonomous_outcome if mode is AutonomyLevel.AUTONOMOUS else case.semi_auto_outcome
    )
    assert run.control_plane_decision is not None
    assert run.control_plane_decision.outcome is expected
    _check_summary(case, run.decision, ApprovalRoute(expected.value))
    draft = service.draft_repo.get_by_idempotency_key(data.idempotency_key)
    assert draft is not None and draft.suggested_qty == case.calculation.suggested_qty
    assert draft.cargo_value == case.calculation.cargo_value
    assert draft.approval_route is run.decision.approval_route
    records = service.control_plane.ledger.query()
    assert records and all(r.policy_version == "golden-v1" for r in records)


@pytest.mark.parametrize("case", STOPS, ids=[c.id for c in STOPS])
def test_acc_012_024_025_stopped_checkpoint_replay(case: GoldenStopCase) -> None:
    service = build_service_from_golden(case)
    data = case.inputs

    def run() -> WorkflowCheckpoint:
        return service.run_end_to_end(
            data.sku_key,
            data.as_of,
            actor_role=Role.PLANNER,
            idempotency_key=data.idempotency_key,
        )

    stopped = run()
    assert stopped.status is CheckpointStatus.STOPPED
    assert stopped.stop_reason is case.stop_reason
    assert run() == stopped
    assert service.list_checkpoints() == (stopped,)
    assert service.draft_repo.get_by_idempotency_key(data.idempotency_key) is case.existing_draft
    assert not service.control_plane.ledger


@pytest.mark.parametrize("case", STOPS, ids=[c.id for c in STOPS])
def test_acc_012(case: GoldenStopCase) -> None:
    service = build_service_from_golden(case)
    data = case.inputs
    if case.id == "negative_inventory_cross_scope_masked":
        assert data.inventory.reserved > 0 and data.inventory.has_negative_source
    key = data.idempotency_key
    assert service.draft_repo.get_by_idempotency_key(key) is case.existing_draft
    run = service.run_replenishment(
        sku_key=data.sku_key, as_of=data.as_of, idempotency_key=key, actor_role=Role.PLANNER
    )
    result = run.decision
    assert result.status is case.status is ReplenishmentStatus.STOP
    assert result.stop_reason is case.stop_reason
    assert result.stop_message and result.stop_message.strip()
    assert result.approval_route is None and run.control_plane_decision is None
    assert not result.reused_draft
    assert service.draft_repo.get_by_idempotency_key(key) is case.existing_draft
    if case.stop_reason in (StopReason.BUDGET_CONFLICT, StopReason.IDEMPOTENCY_CONFLICT):
        assert result.calculation is not None
        assert result.calculation.suggested_qty == case.suggested_qty
        assert result.calculation.cargo_value == case.cargo_value
        if case.stop_reason is StopReason.BUDGET_CONFLICT:
            assert result.calculation.cargo_value > data.rule.budget
        else:
            assert case.existing_draft is not None
            assert case.existing_draft.suggested_qty != case.suggested_qty
    else:
        assert result.calculation is None


@pytest.mark.parametrize("case", ORDERS, ids=[c.id for c in ORDERS])
def test_acc_014_015(case: GoldenPOERPCase) -> None:
    service = build_service_from_golden(case)
    erp = service.erp_port
    assert isinstance(erp, ERPStubAdapter)
    plane = service.control_plane
    with patch.object(erp, "create_purchase_order", wraps=erp.create_purchase_order) as submit:
        created = service.create_purchase_order(
            sku_key=case.sku_key,
            supplier_id=case.supplier_id,
            qty=case.qty,
            unit_price=case.unit_price,
            idempotency_key=case.idempotency_key,
            actor_role=Role.BUYER,
        )
        po = created.po
        assert po is not None and po.approval_id is not None
        assert po.total == case.total and po.status is PurchaseOrderStatus.PENDING_APPROVAL
        policy = created.control_plane_decision
        assert policy is not None and policy.approval_id == po.approval_id
        high = case.id == "po_high_risk_multi_approval"
        assert policy.outcome is (PolicyOutcome.MULTI_APPROVAL if high else PolicyOutcome.APPROVAL)
        assert policy.required_approvers == (
            ("采购经理", "财务", "负责人") if high else ("采购经理",)
        )
        assert plane.get_approval(po.approval_id).state is ApprovalState.PENDING
        submit.assert_not_called()
        if case.reject:
            done = service.reject_purchase_order(po.po_id, case.approvers[0], "预算未批准")
            with pytest.raises(PurchaseOrderStateError):
                service.execute_purchase_order(po.po_id, Role.PLANNER)
            submit.assert_not_called()
            assert done.erp_receipt is None
        else:
            for role in case.approvers:
                with pytest.raises(PurchaseOrderStateError):
                    service.execute_purchase_order(po.po_id, Role.PLANNER)
                service.approve_purchase_order(po.po_id, role)
            submit.assert_not_called()
            assert plane.get_approval(po.approval_id).state is ApprovalState.APPROVED
            done = service.execute_purchase_order(po.po_id, Role.PLANNER)
            submit.assert_called_once()
            receipt = done.erp_receipt
            assert receipt is not None and receipt.status is case.erp_status
            assert receipt.idempotency_key == case.idempotency_key
            assert receipt.po_number == case.po_number
            if receipt.status is ERPReceiptStatus.REJECTED:
                assert done.failure_reason and done.status is PurchaseOrderStatus.FAILED
            if case.id == "po_single_approval_and_idempotent_erp":
                assert done.erp_submission_attempted
                assert plane.get_approval(po.approval_id).state is ApprovalState.EXECUTED
                assert erp.create_purchase_order(po) == receipt
                assert service.po_repo.get_by_idempotency_key(case.idempotency_key) == done
                second = erp.submit_raw(
                    sku_key=case.sku_key,
                    supplier_id=case.supplier_id,
                    qty=case.qty,
                    unit_price=case.unit_price,
                    idempotency_key=case.idempotency_key + "-next",
                )
                assert second.status is ERPReceiptStatus.CONFIRMED
                assert second.po_number == case.next_po_number == "PO-2026-0002"
    assert done.status is case.po_status
    assert service.po_repo.get(po.po_id) == done
    approval = plane.get_approval(po.approval_id)
    assert approval.state is case.approval_state
    assert not approval.execution_locked
    records = plane.ledger.query()
    assert any(r.approval_id == po.approval_id for r in records)
    assert all(r.policy_version == "golden-v1" for r in records)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("unit_cost", 20.0),
        ("budget", True),
        ("unit_cost", 20),
        ("carton", False),
        ("moq", 100.0),
    ],
)
def test_reject_noncanonical_numbers(field: str, bad: object) -> None:
    path = DEFAULT_DIR / "main_scenario.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows[0]["rule"][field] = bad
    with (
        patch.object(Path, "read_text", return_value=json.dumps(rows)),
        pytest.raises((ValueError, TypeError)),
    ):
        load_main_scenarios(path)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "600"])
@pytest.mark.parametrize("second_order", [False, True], ids=["primary", "second_order"])
def test_reject_invalid_po_quantity(bad: object, second_order: bool) -> None:
    path = DEFAULT_DIR / "po_erp_cases.json"
    root = json.loads(path.read_text(encoding="utf-8"))
    case = root["cases"][0]
    order = case.setdefault("second_order", {}) if second_order else case
    order["qty"] = bad
    with (
        patch.object(Path, "read_text", return_value=json.dumps(root)),
        pytest.raises((ValueError, TypeError)),
    ):
        load_po_erp_cases(path)


@pytest.mark.parametrize(
    "missing", [Role.APPROVER_MANAGER, Role.APPROVER_FINANCE, Role.APPROVER_DIRECTOR]
)
def test_acc_014_each_signature_required(missing: Role) -> None:
    case = next(c for c in ORDERS if c.id == "po_high_risk_multi_approval")
    service = build_service_from_golden(case)
    po = service.create_purchase_order(
        sku_key=case.sku_key,
        supplier_id=case.supplier_id,
        qty=case.qty,
        unit_price=case.unit_price,
        idempotency_key=case.idempotency_key,
        actor_role=Role.BUYER,
    ).po
    assert po is not None and po.approval_id is not None
    for role in case.approvers:
        if role is not missing:
            service.approve_purchase_order(po.po_id, role)
    approval = service.control_plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.PENDING and len(approval.approved_by) == 2
    with patch.object(service.erp_port, "create_purchase_order") as submit:
        with pytest.raises(PurchaseOrderStateError):
            service.execute_purchase_order(po.po_id, Role.PLANNER)
        submit.assert_not_called()


def test_acc_018_policy_replay() -> None:
    case = load_supply_chain_p2_cases().acc_018_policy_replay
    service = build_service_from_golden(MAIN[0])
    for row in case.policies:
        service.register_policy_version(
            row.policy(case.currency), actor_role=Role.ADMIN, activate=True
        )
    service.set_autonomy_level(case.autonomy_level, actor_role=Role.PLANNER)
    intent = ActionIntent(
        "test",
        case.action_type,
        case.object_ref,
        Money.from_str(case.amount, case.currency),
        case.reversibility,
        "test",
        Role.PLANNER,
    )
    active = service.policy_registry.active
    results = service.replay_policy_versions(
        intent, [p.version for p in case.policies], actor_role=Role.PLANNER
    )
    assert [(r.policy_version, r.risk_level, r.outcome) for r in results] == [
        (p.version, p.risk_level, p.outcome) for p in case.policies
    ]
    assert len({r.risk_level for r in results}) == len({r.outcome for r in results}) == 2
    assert service.policy_registry.active is active
    assert service.query_audit_dashboard(actor_role=Role.VIEWER).total_count == 0


def test_acc_019_audit_dashboard() -> None:
    case = load_supply_chain_p2_cases().acc_019_audit_dashboard
    service = build_service_from_golden(MAIN[0])
    plane = service.control_plane
    assert plane is not None
    for row in case.records:
        plane.ledger.append(
            ActionLedgerRecord(**row.model_dump(), approval_id=None, idempotency_key=row.record_id)
        )
    for query in case.queries:
        report = service.query_audit_dashboard(actor_role=Role.VIEWER, **query.filters.model_dump())
        assert report.total_count == len(query.ids)
        assert tuple(r.record_id for r in report.records) == query.ids
        assert dict(report.by_outcome) == query.by_outcome
        assert dict(report.by_risk_level) == query.by_risk_level
        assert dict(report.by_policy_version) == query.by_policy_version


def test_fr_038_autonomy_matrix() -> None:
    service = build_service_from_golden(MAIN[0])
    plane = service.control_plane
    assert plane is not None
    for case in load_supply_chain_p2_cases().autonomy_matrix_cases:
        service.set_autonomy_level(case.level, actor_role=Role.PLANNER)
        for action, expected in (
            (ActionType.PAYMENT, case.payment),
            (ActionType.PURCHASE_ORDER, case.irreversible_po),
        ):
            key = f"{case.level.value}-{action.value}"
            intent = ActionIntent(key, action, "sku-A", Money(100, "CNY"), False, key, Role.PLANNER)
            decision = plane.evaluate(intent)
            assert decision.outcome is expected
            if action is ActionType.PAYMENT or case.level is AutonomyLevel.ASSISTED:
                assert decision.outcome is PolicyOutcome.DENY
            else:
                assert decision.outcome is PolicyOutcome.APPROVAL and decision.approval_id


def test_fr_041_explanation_facts() -> None:
    scenarios = {case.id: case for case in (*MAIN, *STOPS)}
    for example in load_supply_chain_p2_cases().explanation_cases:
        case = scenarios[example.case_id]
        service = build_service_from_golden(case)
        data = case.inputs
        run = service.run_replenishment(
            sku_key=data.sku_key,
            as_of=data.as_of,
            idempotency_key=data.idempotency_key,
            actor_role=Role.PLANNER,
        )
        explanation = service.explain_decision(run.decision)
        assert explanation.grounded_facts == example.facts
        assert all(fact in explanation.summary for fact in example.facts)
        assert not explanation.used_llm and not explanation.used_fallback
        valid = "本次补货结果如下。" + explanation.summary
        service.llm = StubLLMAdapter(responses=[valid + "请立即向供货方下单。", valid])
        rejected = service.explain_decision(run.decision)
        assert rejected.used_fallback and not rejected.used_llm and rejected.fallback_reason
        assert rejected.summary == explanation.summary and rejected.grounded_facts == example.facts
        accepted = service.explain_decision(run.decision)
        assert accepted.used_llm and not accepted.used_fallback
        assert accepted.summary == valid and accepted.grounded_facts == example.facts


@pytest.mark.parametrize("field,value", [("extra", 1), ("amount", 500), ("reversibility", 1)])
def test_p2_rejects_invalid_fixture(tmp_path: Path, field: str, value: int) -> None:
    raw = json.loads((DEFAULT_DIR / "p2_cases.json").read_bytes())
    raw["acc_018_policy_replay"][field] = value
    (tmp_path / "p2_cases.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_supply_chain_p2_cases(tmp_path)
