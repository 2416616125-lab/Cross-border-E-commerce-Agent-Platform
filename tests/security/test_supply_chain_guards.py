from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from threading import Event
from unittest.mock import Mock, patch

import pytest

from jun_commerce.application import SupplyChainService, supply_chain_service
from jun_commerce.domain.shared import (
    ActionIntent,
    ActionType,
    ApprovalState,
    AutonomyLevel,
    ControlPlane,
    ExchangeRate,
    InvalidStateTransitionError,
    Money,
    PermissionDenied,
    PolicyOutcome,
    PolicyRegistry,
    PolicyVersion,
    RiskLevel,
    Role,
    StopReason,
    UnauthorizedApproverError,
)
from jun_commerce.domain.shared.control_plane import ExecutionOutcome
from jun_commerce.domain.supply_chain import (
    PurchaseOrderConflictError,
    PurchaseOrderStateError,
    PurchaseOrderStatus,
    PurchasePlan,
    RunCheckpoint,
    SupplierCandidate,
    render_deterministic_explanation,
    transition_purchase_order,
    verify_explanation_grounding,
)
from jun_commerce.domain.supply_chain.models import (
    InventorySnapshot,
    ReplenishmentCalculation,
    ReplenishmentDecision,
    ReplenishmentRule,
    ReplenishmentStatus,
    SalesWindow,
)
from jun_commerce.infrastructure.erp import ERPStubAdapter, JunCommerceERPAdapter
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.infrastructure.repositories import (
    InMemoryDraftRepository,
    InMemoryInTransitRepository,
    InMemoryInventoryRepository,
    InMemoryPurchaseOrderRepository,
    InMemoryRuleRepository,
    InMemorySalesRepository,
)

DAY = date(2026, 1, 1)
NEXT = date(2026, 1, 2)
PRICE = Money(100, "CNY")
ORDER = dict(
    sku_key="A",
    supplier_id="S",
    qty=1,
    unit_price=PRICE,
    idempotency_key="po",
    actor_role=Role.BUYER,
)
RUN = dict(sku_key="A", as_of=DAY, idempotency_key="draft", actor_role=Role.BUYER)


def make_service(mode=AutonomyLevel.AUTONOMOUS):
    registry = PolicyRegistry()
    registry.register(PolicyVersion("v1", autonomy_level=mode))
    return SupplyChainService(
        InMemorySalesRepository(
            {("A", DAY): [SalesWindow(1, 1)], ("A", NEXT): [SalesWindow(1, 2)]}
        ),
        InMemoryInventoryRepository({("A", day): InventorySnapshot(0, 0) for day in (DAY, NEXT)}),
        InMemoryInTransitRepository({}),
        InMemoryRuleRepository({"A": ReplenishmentRule(1, 0, 1, 1, PRICE, Money(1000, "CNY"))}),
        InMemoryDraftRepository(),
        InMemoryPurchaseOrderRepository(),
        Mock(wraps=ERPStubAdapter(["S"])),
        ControlPlane(registry),
        registry,
    )


@pytest.mark.parametrize("role", [role for role in Role if role not in (Role.PLANNER, Role.BUYER)])
def test_acc_017_run_denied_before_draft_or_checkpoint(role):
    svc = make_service()
    with pytest.raises(PermissionDenied):
        svc.run_end_to_end(**(RUN | {"actor_role": role}))
    assert svc.draft_repo.get_by_idempotency_key("draft") is None
    assert svc.po_repo.get_by_idempotency_key("draft") is None
    assert not svc.list_checkpoints()
    svc.erp_port.create_purchase_order.assert_not_called()


def test_checkpoint_replay_enforces_role_and_assisted_audit():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    checkpoint = svc.run_end_to_end(
        **RUN, candidates=[SupplierCandidate("S", "厂", PRICE, 2, 1, "ok")]
    )
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    with pytest.raises(PermissionDenied):
        svc.run_replenishment(**(RUN | {"actor_role": Role.VIEWER}))
    svc.policy_registry.register(PolicyVersion("manual", autonomy_level=AutonomyLevel.ASSISTED))
    svc.policy_registry.activate("manual")
    replay = svc.run_replenishment(**RUN)
    assert replay.control_plane_decision.outcome is PolicyOutcome.DENY
    assert replay.decision.approval_route is None
    assert [
        r.policy_version for r in svc.control_plane.ledger.query(outcome=PolicyOutcome.DENY)
    ] == ["v1", "manual"]
    assert svc.draft_repo.get_by_idempotency_key("draft") == draft
    assert svc.list_checkpoints() == (checkpoint,)


@pytest.mark.parametrize("cost", [Money(101, "CNY"), Money(100, "USD")])
def test_checkpoint_replay_checks_cargo_and_currency(cost):
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    checkpoint = svc.run_end_to_end(
        **RUN, candidates=[SupplierCandidate("S", "厂", PRICE, 2, 1, "ok")]
    )
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    rule = replace(svc.rule_repo.get_rule("A"), unit_cost=cost, budget=Money(1000, cost.currency))
    svc.rule_repo = InMemoryRuleRepository({"A": rule})
    replay = svc.run_replenishment(**RUN)
    assert replay.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert svc.draft_repo.get_by_idempotency_key("draft") == draft
    assert svc.list_checkpoints() == (checkpoint,)
    assert len(svc.control_plane.ledger) == 1


def test_pending_draft_cannot_be_bypassed_or_replaced_by_another_approval():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    draft = svc.run_end_to_end(**RUN, candidates=[SupplierCandidate("S", "厂", PRICE, 2, 1, "ok")])
    assert draft.po_id is None and draft.approval_id
    with pytest.raises(PermissionDenied):
        svc.resume_run(draft.run_id, actor_role=Role.PLANNER)
    other = svc.run_replenishment(**(RUN | {"idempotency_key": "other"}))
    other_id = other.control_plane_decision.approval_id
    svc.control_plane.approve_request(other_id, Role.APPROVER_MANAGER)
    svc.checkpoint_repo.save(replace(draft, approval_id=other_id))
    ledger = svc.control_plane.ledger.query()
    assert svc.run_replenishment(**RUN).decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert svc.control_plane.ledger.query() == ledger
    with pytest.raises(ValueError, match="Checkpoint and draft differ"):
        svc.resume_run(draft.run_id, actor_role=Role.PLANNER)
    assert svc.po_repo.get_by_idempotency_key("draft") is None
    svc.erp_port.create_purchase_order.assert_not_called()


def test_acc_017_buyer_can_start_only_planner_can_resume_after_approval():
    svc = make_service()
    pending = svc.run_end_to_end(
        **RUN, candidates=[SupplierCandidate("S", "厂", PRICE, 2, 1, "ok")]
    )
    assert pending.po_id and pending.initiator_role is Role.BUYER
    with pytest.raises(PermissionDenied):
        svc.resume_run(pending.run_id, actor_role=Role.PLANNER)
    svc.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    for role in Role:
        if role is not Role.PLANNER:
            with pytest.raises(PermissionDenied):
                svc.resume_run(pending.run_id, actor_role=role)
    with pytest.raises(PermissionDenied):
        svc.run_end_to_end(**(RUN | {"actor_role": Role.VIEWER}))
    assert svc.list_checkpoints() == (pending,)
    svc.erp_port.create_purchase_order.assert_not_called()


def test_viewer_denied_and_audited():
    svc = make_service()
    with pytest.raises(PermissionDenied):
        svc.run_replenishment(**(RUN | {"actor_role": Role.VIEWER, "sku_key": "unknown"}))
    with pytest.raises(PermissionDenied):
        svc.create_purchase_order(**(ORDER | {"actor_role": Role.VIEWER}))
    records = svc.control_plane.ledger.query()
    assert [r.action_type for r in records] == [ActionType.DRAFT, ActionType.PURCHASE_ORDER]
    assert all(r.outcome is PolicyOutcome.DENY and r.policy_version == "v1" for r in records)
    assert svc.po_repo.get_by_idempotency_key("po") is None
    svc.erp_port.create_purchase_order.assert_not_called()


def test_assisted_never_writes():
    svc = make_service(AutonomyLevel.ASSISTED)
    assert svc.run_replenishment(**RUN).control_plane_decision.outcome is PolicyOutcome.DENY
    result = svc.create_purchase_order(**ORDER)
    assert result.po is None and result.control_plane_decision.outcome is PolicyOutcome.DENY
    assert svc.draft_repo.get_by_idempotency_key("draft") is None
    assert svc.po_repo.get_by_idempotency_key("po") is None
    svc.erp_port.create_purchase_order.assert_not_called()


def test_low_risk_po_still_requires_manager():
    svc = make_service()
    result = svc.create_purchase_order(**ORDER)
    assert result.control_plane_decision.outcome is PolicyOutcome.APPROVAL
    po = result.po
    assert po.status is PurchaseOrderStatus.PENDING_APPROVAL
    with pytest.raises(PurchaseOrderStateError):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    with pytest.raises(UnauthorizedApproverError):
        svc.approve_purchase_order(po.po_id, Role.APPROVER_FINANCE)
    with pytest.raises(PermissionDenied):
        svc.approve_purchase_order(po.po_id, Role.BUYER)
    with pytest.raises(PermissionDenied):
        svc.reject_purchase_order(po.po_id, Role.BUYER)
    svc.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    for role in (Role.BUYER, Role.VIEWER):
        with pytest.raises(PermissionDenied):
            svc.execute_purchase_order(po.po_id, role)
    svc.erp_port.create_purchase_order.assert_not_called()


def test_partial_approval_and_rejection_block_erp():
    svc = make_service()
    po = svc.create_purchase_order(**(ORDER | {"qty": 500001})).po
    for role in (Role.APPROVER_MANAGER, Role.APPROVER_FINANCE):
        assert svc.approve_purchase_order(po.po_id, role).state is ApprovalState.PENDING
        with pytest.raises(PurchaseOrderStateError):
            svc.execute_purchase_order(po.po_id, Role.PLANNER)
    svc.reject_purchase_order(po.po_id, Role.APPROVER_DIRECTOR)
    with pytest.raises(PurchaseOrderStateError):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    svc.erp_port.create_purchase_order.assert_not_called()


@pytest.mark.parametrize("supplier", ["S", "unknown"])
def test_terminal_order_cannot_execute_again(supplier):
    svc = make_service()
    po = svc.create_purchase_order(**(ORDER | {"supplier_id": supplier})).po
    svc.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    closed = svc.execute_purchase_order(po.po_id, Role.PLANNER)
    for target in PurchaseOrderStatus:
        with pytest.raises(PurchaseOrderStateError):
            transition_purchase_order(closed, target, failure_reason="retry")
    with pytest.raises(PurchaseOrderStateError):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    svc.erp_port.create_purchase_order.assert_called_once_with(
        replace(po, erp_submission_attempted=True)
    )


def test_order_replay_cannot_change_payload_or_bypass_rbac():
    svc = make_service()
    po = svc.create_purchase_order(**ORDER).po
    for change in (
        {"qty": 2},
        {"qty": True},
        {"qty": 1.0},
        {"supplier_id": "T"},
        {"sku_key": "B"},
        {"unit_price": Money(2, "CNY")},
        {"unit_price": Money(100, "USD")},
    ):
        with pytest.raises(PurchaseOrderConflictError):
            svc.create_purchase_order(**(ORDER | change))
    assert len(svc.control_plane.ledger) == 1
    with pytest.raises(PermissionDenied):
        svc.create_purchase_order(**(ORDER | {"actor_role": Role.VIEWER}))
    assert svc.po_repo.get_by_idempotency_key("po") is po
    svc.erp_port.create_purchase_order.assert_not_called()


def test_draft_quantity_conflict_preserves_original():
    svc = make_service()
    svc.run_replenishment(**RUN)
    original = svc.draft_repo.get_by_idempotency_key("draft")
    assert original.suggested_qty == 1
    retry = svc.run_replenishment(**(RUN | {"as_of": NEXT}))
    assert retry.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert retry.control_plane_decision is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is original
    assert len(svc.control_plane.ledger) == 1


def test_viewer_does_not_need_fx_to_be_denied():
    svc = make_service()
    request = ORDER | {"actor_role": Role.VIEWER, "unit_price": Money(1, "USD")}
    with pytest.raises(PermissionDenied):
        svc.create_purchase_order(**request)
    (record,) = svc.control_plane.ledger.query()
    assert record.outcome is PolicyOutcome.DENY
    svc.erp_port.create_purchase_order.assert_not_called()


def approved_order(svc, **changes):
    po = svc.create_purchase_order(**(ORDER | changes)).po
    assert (
        svc.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER).state is ApprovalState.APPROVED
    )
    return po


def observe_contention(repo, key, waiting):
    get_lock = supply_chain_service._key_lock

    def observe(owner, requested):
        lock = get_lock(owner, requested)
        if owner is repo and requested == key and lock.locked():
            waiting.set()
        return lock

    return patch.object(supply_chain_service, "_key_lock", observe)


def race_erp(reject):
    svc = make_service()
    po = approved_order(svc)
    peer = replace(svc)
    entered, release, waiting = Event(), Event(), Event()
    erp = ERPStubAdapter(["S"])

    def submit(order):
        entered.set()
        assert release.wait(5)
        return erp.create_purchase_order(order)

    def contend():
        if reject:
            return peer.reject_purchase_order(po.po_id, Role.APPROVER_MANAGER)
        return peer.execute_purchase_order(po.po_id, Role.PLANNER)

    svc.erp_port.create_purchase_order.side_effect = submit
    with observe_contention(svc.po_repo, po.po_id, waiting), ThreadPoolExecutor(2) as pool:
        first = pool.submit(svc.execute_purchase_order, po.po_id, Role.PLANNER)
        try:
            assert entered.wait(5)
            second = pool.submit(contend)
            assert waiting.wait(5)
        finally:
            release.set()
        confirmed = first.result(timeout=5)
        with pytest.raises(PurchaseOrderStateError):
            second.result(timeout=5)
    assert confirmed.status is PurchaseOrderStatus.CONFIRMED
    assert svc.po_repo.get(po.po_id) is confirmed
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.EXECUTED
    svc.erp_port.create_purchase_order.assert_called_once_with(
        replace(po, erp_submission_attempted=True)
    )


def test_reject_during_execution_cannot_create_rejected_erp_order():
    race_erp(reject=True)


def test_concurrent_execute_only_submits_to_erp_once():
    race_erp(reject=False)


def assert_direct_rejection_blocked(svc, po):
    approval = svc.control_plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.APPROVED and approval.execution_locked
    with pytest.raises(InvalidStateTransitionError, match="Approval locked for execution"):
        svc.control_plane.reject_request(po.approval_id, Role.APPROVER_MANAGER)
    assert svc.control_plane.get_approval(po.approval_id) == approval


@pytest.mark.parametrize("pause_owner", ["rejected", "executing"])
def test_direct_rejection_racing_execution_lock_is_atomic(pause_owner):
    svc = make_service()
    po = approved_order(svc)
    plane = svc.control_plane
    paused, resume = Event(), Event()

    class PausingClaim(dict):
        def setdefault(self, key, default=None):
            if key == "gate" and default == pause_owner:
                paused.set()
                assert resume.wait(5)
            return super().setdefault(key, default)

    # Pause after authorization and state checks, immediately before the atomic claim.
    request = plane._approvals[po.approval_id]
    object.__setattr__(request, "_claim", PausingClaim(request._claim))

    def reject():
        plane.reject_request(po.approval_id, Role.APPROVER_MANAGER)

    def execute():
        return svc.execute_purchase_order(po.po_id, Role.PLANNER)

    execution_wins = pause_owner == "rejected"
    with ThreadPoolExecutor(1) as pool:
        loser = pool.submit(reject if execution_wins else execute)
        try:
            assert paused.wait(5)
            if execution_wins:
                assert execute().status is PurchaseOrderStatus.CONFIRMED
            else:
                reject()
        finally:
            resume.set()
        with pytest.raises(InvalidStateTransitionError):
            loser.result(timeout=5)

    snapshot = plane.get_approval(po.approval_id)
    assert not snapshot.execution_locked
    if execution_wins:
        assert snapshot.state is ApprovalState.EXECUTED
        assert snapshot.rejected_by is None
        assert svc.po_repo.get(po.po_id).erp_receipt.po_number == "PO-2026-0001"
        svc.erp_port.create_purchase_order.assert_called_once()
    else:
        assert snapshot.state is ApprovalState.REJECTED
        assert svc.po_repo.get(po.po_id) == po
        svc.erp_port.create_purchase_order.assert_not_called()


def test_direct_control_plane_rejection_during_erp_submission():
    svc = make_service()
    po = approved_order(svc)
    entered, release = Event(), Event()
    erp = ERPStubAdapter(["S"])

    def submit(order):
        entered.set()
        assert release.wait(5)
        return erp.create_purchase_order(order)

    svc.erp_port.create_purchase_order.side_effect = submit
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(svc.execute_purchase_order, po.po_id, Role.PLANNER)
        try:
            assert entered.wait(5)
            assert_direct_rejection_blocked(svc, po)
            runner = Mock(return_value=(ExecutionOutcome.EXTERNAL_REJECTED, None))
            with pytest.raises(InvalidStateTransitionError, match="already running"):
                svc.control_plane.run_approved_execution(po.approval_id, Role.ADMIN, runner)
            runner.assert_not_called()
        finally:
            release.set()
        confirmed = future.result(timeout=5)
    assert svc.po_repo.get(po.po_id) is confirmed
    assert confirmed.status is PurchaseOrderStatus.CONFIRMED
    approval = svc.control_plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.EXECUTED and not approval.execution_locked


def test_first_marker_save_failure_releases_execution_lock():
    svc = make_service()
    po = approved_order(svc)
    with patch.object(svc.po_repo, "save", side_effect=OSError), pytest.raises(OSError):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    svc.erp_port.create_purchase_order.assert_not_called()
    assert not svc.control_plane.get_approval(po.approval_id).execution_locked
    svc.control_plane.reject_request(po.approval_id, Role.APPROVER_MANAGER)


def test_submission_marker_persisted_then_save_raises_keeps_lock_and_recovers():
    svc = make_service()
    po = approved_order(svc)
    save = svc.po_repo.save
    error = OSError("Marker save acknowledgement lost")

    def save_then_raise(order):
        save(order)
        raise error

    with patch.object(svc.po_repo, "save", save_then_raise), pytest.raises(OSError) as caught:
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert caught.value is error
    marked = svc.po_repo.get(po.po_id)
    assert marked == replace(po, erp_submission_attempted=True)
    svc.erp_port.create_purchase_order.assert_not_called()
    assert_direct_rejection_blocked(svc, po)

    done = replace(svc).execute_purchase_order(po.po_id, Role.ADMIN)
    svc.erp_port.create_purchase_order.assert_called_once_with(marked)
    assert svc.po_repo.get(po.po_id) is done
    assert done.status is PurchaseOrderStatus.CONFIRMED
    assert done.erp_receipt.idempotency_key == po.idempotency_key
    assert done.erp_receipt.po_number == "PO-2026-0001"
    approval = svc.control_plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.EXECUTED and not approval.execution_locked


@pytest.mark.parametrize("readback", [None, OSError("Marker read failed")])
def test_marker_save_with_uncertain_readback_keeps_lock_and_original_error(readback):
    svc = make_service()
    po = approved_order(svc)
    error = OSError("Marker save failed")
    with (
        patch.object(svc.po_repo, "get", side_effect=[po, readback]) as get,
        patch.object(svc.po_repo, "save", side_effect=error),
        pytest.raises(OSError) as caught,
    ):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert get.call_count == 2
    assert caught.value is error
    svc.erp_port.create_purchase_order.assert_not_called()
    assert_direct_rejection_blocked(svc, po)


def test_unrelated_erp_rejection_cannot_unlock_submission():
    svc = make_service()
    po = approved_order(svc)
    unrelated = replace(po, supplier_id="unknown", idempotency_key="unrelated")
    svc.erp_port.create_purchase_order.return_value = ERPStubAdapter(["S"]).create_purchase_order(
        unrelated
    )
    with pytest.raises(PurchaseOrderStateError, match="receipt key mismatch"):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert_direct_rejection_blocked(svc, po)


def test_erp_rejection_committed_then_save_raises_recovers():
    svc = make_service()
    po = approved_order(svc, supplier_id="unknown")
    save = svc.po_repo.save
    plane = svc.control_plane
    ledger = plane.ledger.query()

    def save_then_raise(order):
        save(order)
        if order.status is PurchaseOrderStatus.FAILED:
            raise OSError("Failed PO save acknowledgement lost")

    with (
        patch.object(svc.po_repo, "save", save_then_raise),
        pytest.raises(OSError, match="Failed PO save acknowledgement lost"),
    ):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)

    failed = svc.po_repo.get(po.po_id)
    assert failed.status is PurchaseOrderStatus.FAILED
    assert failed.approval_id == po.approval_id
    assert failed.erp_receipt.idempotency_key == po.idempotency_key
    assert_direct_rejection_blocked(svc, po)

    peer = replace(svc)
    with patch.object(peer.po_repo, "save") as retry_save:
        recovered = peer.execute_purchase_order(po.po_id, Role.ADMIN)
    retry_save.assert_not_called()
    assert recovered is failed
    assert peer.po_repo.get_by_idempotency_key(po.idempotency_key) is failed
    approval = plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.APPROVED and not approval.execution_locked
    assert plane.ledger.query() == ledger
    svc.erp_port.create_purchase_order.assert_called_once_with(
        replace(po, erp_submission_attempted=True)
    )
    with pytest.raises(PurchaseOrderStateError):
        peer.execute_purchase_order(po.po_id, Role.ADMIN)


def test_erp_rejection_failed_save_failure_keeps_lock_and_recovers():
    svc = make_service()
    po = approved_order(svc, supplier_id="unknown")
    save = svc.po_repo.save
    failures = []

    def fail_first_save(order):
        if order.status is PurchaseOrderStatus.FAILED:
            assert_direct_rejection_blocked(svc, po)
            failures.append(order)
            if len(failures) == 1:
                raise OSError("Failed PO save interrupted")
        save(order)

    with patch.object(svc.po_repo, "save", fail_first_save):
        with pytest.raises(OSError, match="Failed PO save interrupted"):
            svc.execute_purchase_order(po.po_id, Role.PLANNER)
        pending = svc.po_repo.get(po.po_id)
        assert pending == replace(po, erp_submission_attempted=True)
        assert_direct_rejection_blocked(svc, po)
        failed = replace(svc).execute_purchase_order(po.po_id, Role.ADMIN)

    assert failed.status is PurchaseOrderStatus.FAILED and failed.failure_reason
    assert failures == [failed, failed]
    assert svc.po_repo.get(po.po_id) is failed
    assert [call.args[0] for call in svc.erp_port.create_purchase_order.call_args_list] == [
        pending,
        pending,
    ]
    approval = svc.control_plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.APPROVED and not approval.execution_locked


def test_erp_rejection_does_not_consume_approval():
    svc = make_service()
    po = approved_order(svc, supplier_id="unknown")
    failed = svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert failed.erp_submission_attempted
    assert failed.status is PurchaseOrderStatus.FAILED and failed.failure_reason
    assert svc.po_repo.get(po.po_id) is failed
    approval = svc.control_plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.APPROVED and not approval.execution_locked


def activate_assisted(svc):
    svc.policy_registry.register(PolicyVersion("assisted", autonomy_level=AutonomyLevel.ASSISTED))
    svc.policy_registry.activate("assisted")


def test_mismatched_policy_registries_cannot_bypass_assisted_mode():
    svc = make_service()
    po = approved_order(svc)
    plane = svc.control_plane
    before = plane.get_approval(po.approval_id)
    activate_assisted(svc)
    other = PolicyRegistry()
    other.register(PolicyVersion("v1", autonomy_level=AutonomyLevel.AUTONOMOUS))
    with pytest.raises(ValueError, match="must share the same PolicyRegistry"):
        SupplyChainService(**(vars(svc) | {"policy_registry": other}))
    with pytest.raises(ValueError, match="must share the same PolicyRegistry"):
        replace(svc, policy_registry=other)

    svc.policy_registry = other
    with pytest.raises(PermissionDenied, match="Assisted mode blocks external ERP writes"):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    svc.erp_port.create_purchase_order.assert_not_called()
    assert svc.po_repo.get(po.po_id) is po
    assert plane.get_approval(po.approval_id) == before
    denial = plane.ledger.query()[-1]
    assert denial.policy_version == "assisted" and denial.outcome is PolicyOutcome.DENY


def test_assisted_activation_blocks_previously_approved_po():
    svc = make_service()
    po = approved_order(svc)
    activate_assisted(svc)
    with pytest.raises(PermissionDenied, match="Assisted mode blocks external ERP writes"):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    svc.erp_port.create_purchase_order.assert_not_called()


@pytest.mark.parametrize("provide_fx", [False, True])
def test_assisted_activation_records_current_policy_denial(provide_fx):
    svc = make_service()
    fx = ExchangeRate.create("7", DAY, "fixture")
    po = approved_order(svc, unit_price=Money(200000, "USD"), fx=fx)
    activate_assisted(svc)
    now = datetime(2026, 1, 2, tzinfo=UTC)
    with pytest.raises(PermissionDenied):
        svc.execute_purchase_order(po.po_id, Role.PLANNER, fx=fx if provide_fx else None, now=now)
    original, denial = svc.control_plane.ledger.query()
    assert original.approval_id == po.approval_id
    assert denial.policy_version == "assisted" and denial.outcome is PolicyOutcome.DENY
    assert denial.approval_id is None and denial.created_at == now
    assert denial.action_type is ActionType.PURCHASE_ORDER and denial.object_ref == po.po_id
    assert denial.idempotency_key == po.idempotency_key
    assert denial.risk_level is (RiskLevel.MEDIUM if provide_fx else RiskLevel.LOW)
    svc.erp_port.create_purchase_order.assert_not_called()


def test_assisted_activation_does_not_consume_existing_approval():
    svc = make_service()
    po = approved_order(svc)
    before = svc.control_plane.get_approval(po.approval_id)
    activate_assisted(svc)
    with pytest.raises(PermissionDenied):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert svc.control_plane.get_approval(po.approval_id) == before
    assert svc.po_repo.get(po.po_id) is po
    svc.policy_registry.activate("v1")
    assert (
        svc.execute_purchase_order(po.po_id, Role.PLANNER).status is PurchaseOrderStatus.CONFIRMED
    )
    svc.erp_port.create_purchase_order.assert_called_once_with(
        replace(po, erp_submission_attempted=True)
    )


def test_assisted_replay_cannot_reuse_previous_draft_authorization():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    original = svc.run_replenishment(**RUN)
    activate_assisted(svc)
    retry = svc.run_replenishment(**RUN)
    assert retry.control_plane_decision.outcome is PolicyOutcome.DENY
    assert retry.decision.approval_route is None
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    assert draft.control_plane_decision is original.control_plane_decision
    assert len(svc.control_plane.ledger) == 2


def race_drafts():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    peer = replace(svc)
    saving, release, waiting = Event(), Event(), Event()
    save = svc.draft_repo.save

    def hold_save(draft):
        saving.set()
        assert release.wait(5)
        save(draft)

    def conflict():
        return peer.run_replenishment(**(RUN | {"as_of": NEXT}))

    with (
        patch.object(svc.draft_repo, "save", hold_save),
        observe_contention(svc.checkpoint_repo, "draft", waiting),
        ThreadPoolExecutor(2) as pool,
    ):
        first = pool.submit(svc.run_replenishment, **RUN)
        try:
            assert saving.wait(5)
            second = pool.submit(conflict)
            assert waiting.wait(5)
        finally:
            release.set()
        return svc, first.result(timeout=5), second.result(timeout=5)


def test_concurrent_draft_quantity_conflict_returns_domain_stop():
    _, _, retry = race_drafts()
    assert retry.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert retry.control_plane_decision is None


def test_concurrent_draft_conflict_preserves_first_draft_and_approval():
    svc, first, _ = race_drafts()
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    assert draft.suggested_qty == 1 and draft.as_of == DAY
    assert draft.control_plane_decision is first.control_plane_decision
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == draft.control_plane_decision.approval_id
    assert svc.control_plane.get_approval(record.approval_id).state is ApprovalState.PENDING


def commit_then_lose_receipt(svc=None):
    if svc is None:
        svc = make_service()
    po = approved_order(svc)
    erp = ERPStubAdapter(["S"])
    receipts = []

    def submit(order):
        assert order.erp_submission_attempted
        assert svc.po_repo.get(order.po_id) is order
        receipt = erp.create_purchase_order(order)
        receipts.append(receipt)
        if len(receipts) == 1:
            raise TimeoutError("ERP receipt lost")
        return receipt

    svc.erp_port.create_purchase_order.side_effect = submit
    with pytest.raises(TimeoutError, match="ERP receipt lost"):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert receipts[0].po_number == "PO-2026-0001"
    pending = svc.po_repo.get(po.po_id)
    assert pending.status is PurchaseOrderStatus.PENDING_APPROVAL
    assert pending.erp_submission_attempted and pending.erp_receipt is None
    return svc, po, erp, receipts


def test_direct_control_plane_rejection_after_submission_marker():
    svc = make_service()
    save = svc.po_repo.save

    def check_marker(order):
        if order.erp_submission_attempted:
            assert_direct_rejection_blocked(svc, order)
        save(order)

    with patch.object(svc.po_repo, "save", check_marker):
        _, po, erp, receipts = commit_then_lose_receipt(svc)
    assert_direct_rejection_blocked(svc, po)
    with patch.object(svc.po_repo, "save", wraps=save) as retry_save:
        done = svc.execute_purchase_order(po.po_id, Role.PLANNER)
    retry_save.assert_called_once_with(done)
    assert svc.po_repo.get(po.po_id) is done
    assert done.status is PurchaseOrderStatus.CONFIRMED
    assert done.erp_receipt is receipts[0] is receipts[1]
    assert done.erp_receipt.idempotency_key == po.idempotency_key
    assert done.erp_receipt.po_number == "PO-2026-0001"
    approval = svc.control_plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.EXECUTED and not approval.execution_locked
    other = replace(po, po_id="other", idempotency_key="other")
    assert erp.create_purchase_order(other).po_number == "PO-2026-0002"


@pytest.mark.parametrize("role", [Role.PLANNER, Role.ADMIN])
def test_uncertain_erp_submission_cannot_be_manually_unlocked(role):
    svc, po, _, receipts = commit_then_lose_receipt()
    plane = svc.control_plane
    assert not hasattr(plane, "release_approval_execution_lock")
    assert not hasattr(plane, "lock_approval_for_execution")
    with pytest.raises(InvalidStateTransitionError):
        plane.execute_approved(po.approval_id, role)
    for outcome in ExecutionOutcome:
        forged = Mock(return_value=(outcome, None))
        with pytest.raises(InvalidStateTransitionError):
            plane.run_approved_execution(po.approval_id, role, forged)
        forged.assert_not_called()
        assert_direct_rejection_blocked(svc, po)
    done = replace(svc).execute_purchase_order(po.po_id, role)
    assert done.status is PurchaseOrderStatus.CONFIRMED
    assert done.erp_receipt is receipts[0] is receipts[1]
    assert done.erp_receipt.idempotency_key == po.idempotency_key
    assert done.erp_receipt.po_number == "PO-2026-0001"
    approval = plane.get_approval(po.approval_id)
    assert approval.state is ApprovalState.EXECUTED and not approval.execution_locked


def test_erp_committed_then_timeout_blocks_rejection():
    svc, po, _, _ = commit_then_lose_receipt()
    peer = replace(svc)
    with pytest.raises(PurchaseOrderStateError, match="cannot reject uncertain order"):
        peer.reject_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    with pytest.raises(PurchaseOrderStateError):
        peer.po_repo.save(po)
    assert peer.po_repo.get(po.po_id).erp_submission_attempted
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.APPROVED
    svc.erp_port.create_purchase_order.assert_called_once()


def test_uncertain_erp_result_recovers_with_same_idempotency_key():
    svc, po, erp, receipts = commit_then_lose_receipt()
    done = replace(svc).execute_purchase_order(po.po_id, Role.PLANNER)
    assert done.status is PurchaseOrderStatus.CONFIRMED and done.erp_submission_attempted
    assert done.erp_receipt is receipts[0] is receipts[1]
    assert done.erp_receipt.idempotency_key == po.idempotency_key
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.EXECUTED
    assert svc.po_repo.get_by_idempotency_key(po.idempotency_key) is done
    other = replace(po, po_id="other", idempotency_key="other")
    assert erp.create_purchase_order(other).po_number == "PO-2026-0002"


@pytest.mark.parametrize("draft_retry", [False, True])
def test_policy_switch_during_assisted_denial_never_creates_approval(draft_retry):
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    po = approved_order(svc)
    if draft_retry:
        svc.run_replenishment(**RUN)
    activate_assisted(svc)
    snapshot = svc.policy_registry.active
    before = len(svc.control_plane.ledger)
    reads = []

    def switch_after_read(registry):
        policy = registry.get("v1") if reads else snapshot
        reads.append(policy.version)
        registry.activate("v1")
        return policy

    with patch.object(PolicyRegistry, "active", property(switch_after_read)):
        if draft_retry:
            route = svc.run_replenishment(**RUN).control_plane_decision
            assert route.policy_version == "assisted" and route.outcome is PolicyOutcome.DENY
        else:
            with pytest.raises(PermissionDenied):
                svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert reads == ["assisted"]
    assert svc.policy_registry.active.version == "v1"
    (denial,) = svc.control_plane.ledger.query()[before:]
    assert denial.policy_version == "assisted" and denial.outcome is PolicyOutcome.DENY
    assert denial.approval_id is None and denial.created_at.tzinfo is UTC
    with pytest.raises(KeyError):
        svc.control_plane.get_approval(f"approval-{before + 1}")
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.APPROVED
    assert svc.po_repo.get(po.po_id) is po
    svc.erp_port.create_purchase_order.assert_not_called()


def assert_run_denied(role, action, mode):
    svc = make_service(mode)
    with patch.object(ControlPlane, "evaluate") as evaluate:
        with pytest.raises(PermissionDenied, match="Supply chain run role required"):
            if action is ActionType.DRAFT:
                svc.run_replenishment(**(RUN | {"actor_role": role}))
            else:
                svc.create_purchase_order(**(ORDER | {"actor_role": role}))
        evaluate.assert_not_called()
    (record,) = svc.control_plane.ledger.query()
    assert record.action_type is action and record.outcome is PolicyOutcome.DENY
    assert record.policy_version == "v1" and record.approval_id is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is None
    assert svc.po_repo.get_by_idempotency_key("po") is None
    with pytest.raises(KeyError):
        svc.control_plane.get_approval("approval-1")
    svc.erp_port.create_purchase_order.assert_not_called()


def test_ads_operator_cannot_create_purchase_order():
    assert_run_denied(Role.ADS_OPERATOR, ActionType.PURCHASE_ORDER, AutonomyLevel.AUTONOMOUS)


def test_cs_agent_cannot_run_replenishment():
    assert_run_denied(Role.CS_AGENT, ActionType.DRAFT, AutonomyLevel.AUTONOMOUS)


@pytest.mark.parametrize(
    "role", [Role.ADS_OPERATOR, Role.CS_AGENT, Role.VIEWER, Role.FINANCE, Role.SAFETY_OFFICER]
)
@pytest.mark.parametrize("action", [ActionType.DRAFT, ActionType.PURCHASE_ORDER])
def test_non_supply_chain_roles_only_leave_denial(role, action):
    assert_run_denied(role, action, AutonomyLevel.SEMI_AUTO)


def test_confirmed_erp_then_po_save_failure_is_recoverable():
    svc = make_service()
    po = approved_order(svc)
    save = svc.po_repo.save
    confirmations = []

    def fail_first_confirmation(order):
        if order.status is PurchaseOrderStatus.CONFIRMED:
            confirmations.append(order.erp_receipt)
            if len(confirmations) == 1:
                raise OSError("Confirmation save failed")
        save(order)

    with patch.object(svc.po_repo, "save", fail_first_confirmation):
        with pytest.raises(OSError, match="Confirmation save failed"):
            svc.execute_purchase_order(po.po_id, Role.PLANNER)
        pending = svc.po_repo.get(po.po_id)
        assert pending.status is PurchaseOrderStatus.PENDING_APPROVAL
        assert pending.erp_submission_attempted
        approval = svc.control_plane.get_approval(po.approval_id)
        assert approval.state is ApprovalState.EXECUTED
        peer = replace(svc)
        with patch.object(ControlPlane, "execute_approved") as execute:
            recovered = peer.execute_purchase_order(po.po_id, Role.ADMIN)
            execute.assert_not_called()

    assert recovered.status is PurchaseOrderStatus.CONFIRMED
    assert svc.po_repo.get_by_idempotency_key(po.idempotency_key) is recovered
    assert svc.control_plane.get_approval(po.approval_id) == approval
    assert recovered.erp_receipt is confirmations[0] is confirmations[1]
    assert recovered.erp_receipt.po_number == "PO-2026-0001"
    assert [call.args[0] for call in svc.erp_port.create_purchase_order.call_args_list] == [
        pending,
        pending,
    ]
    other = approved_order(svc, idempotency_key="next")
    assert (
        svc.execute_purchase_order(other.po_id, Role.PLANNER).erp_receipt.po_number
        == "PO-2026-0002"
    )


def test_executed_without_submission_marker_cannot_recover():
    svc = make_service()
    po = approved_order(svc)
    svc.control_plane.execute_approved(po.approval_id, Role.PLANNER)
    with pytest.raises(PurchaseOrderStateError):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    svc.erp_port.create_purchase_order.assert_not_called()


@pytest.mark.parametrize(
    "role",
    [
        Role.BUYER,
        Role.ADS_OPERATOR,
        Role.CS_AGENT,
        Role.VIEWER,
        Role.FINANCE,
        Role.SAFETY_OFFICER,
    ],
)
def test_unauthorized_execution_audits_current_policy_without_side_effects(role):
    svc = make_service()
    fx = ExchangeRate.create("7", DAY, "fixture")
    po = approved_order(svc, unit_price=Money(200000, "USD"), fx=fx)
    before = svc.control_plane.get_approval(po.approval_id)
    svc.policy_registry.register(PolicyVersion("v2"))
    svc.policy_registry.activate("v2")
    now = datetime(2026, 1, 3, tzinfo=UTC)
    with patch.object(ControlPlane, "evaluate") as evaluate:
        with pytest.raises(PermissionDenied):
            svc.execute_purchase_order(po.po_id, role, fx=fx, now=now)
        evaluate.assert_not_called()
    original, denial = svc.control_plane.ledger.query()
    assert original.approval_id == po.approval_id
    assert denial.action_type is ActionType.PURCHASE_ORDER
    assert denial.object_ref == po.po_id and denial.idempotency_key == po.idempotency_key
    assert denial.outcome is PolicyOutcome.DENY and denial.approval_id is None
    assert denial.policy_version == "v2" and denial.created_at == now
    assert denial.risk_level is RiskLevel.MEDIUM
    assert svc.po_repo.get(po.po_id) is po
    assert svc.control_plane.get_approval(po.approval_id) == before
    svc.erp_port.create_purchase_order.assert_not_called()


def test_denied_execution_of_unknown_order_uses_requested_id_for_audit():
    svc = make_service()
    with pytest.raises(PermissionDenied):
        svc.execute_purchase_order("missing", Role.BUYER)
    (denial,) = svc.control_plane.ledger.query()
    assert denial.object_ref == denial.idempotency_key == "missing"
    assert denial.outcome is PolicyOutcome.DENY and denial.approval_id is None
    assert denial.risk_level is RiskLevel.LOW
    svc.erp_port.create_purchase_order.assert_not_called()


def test_rejected_approval_then_po_save_failure_is_recoverable():
    svc = make_service()
    po = svc.create_purchase_order(**ORDER).po
    save = svc.po_repo.save
    attempts = []

    def fail_first_rejection(order):
        if order.status is PurchaseOrderStatus.REJECTED:
            attempts.append(order)
            if len(attempts) == 1:
                raise OSError("Rejection save failed")
        save(order)

    with patch.object(svc.po_repo, "save", fail_first_rejection):
        with pytest.raises(OSError, match="Rejection save failed"):
            svc.reject_purchase_order(po.po_id, Role.APPROVER_MANAGER, "budget exceeded")
        approval = svc.control_plane.get_approval(po.approval_id)
        assert approval.state is ApprovalState.REJECTED
        assert approval.rejected_by == "采购经理" and approval.reason == "budget exceeded"
        peer = replace(svc)
        with patch.object(ControlPlane, "reject_request") as reject:
            with pytest.raises(PermissionDenied):
                peer.reject_purchase_order(po.po_id, Role.BUYER)
            with pytest.raises(UnauthorizedApproverError):
                peer.reject_purchase_order(po.po_id, Role.APPROVER_FINANCE)
            assert peer.po_repo.get(po.po_id) is po
            recovered = peer.reject_purchase_order(po.po_id, Role.APPROVER_MANAGER, "changed")
            reject.assert_not_called()
    assert attempts == [recovered, recovered]
    assert recovered.status is PurchaseOrderStatus.REJECTED
    assert recovered.failure_reason == approval.reason
    assert svc.po_repo.get_by_idempotency_key(po.idempotency_key) is recovered
    assert svc.control_plane.get_approval(po.approval_id) == approval
    svc.erp_port.create_purchase_order.assert_not_called()


def test_denied_execution_still_audited_when_policy_currency_changes():
    svc = make_service()
    po = approved_order(svc)
    svc.policy_registry.register(PolicyVersion("eur", currency="EUR"))
    svc.policy_registry.activate("eur")
    with pytest.raises(PermissionDenied):
        svc.execute_purchase_order(
            po.po_id, Role.BUYER, fx=ExchangeRate.create("7", DAY, "fixture")
        )
    _, denial = svc.control_plane.ledger.query()
    assert denial.outcome is PolicyOutcome.DENY and denial.policy_version == "eur"
    assert denial.idempotency_key == po.idempotency_key
    svc.erp_port.create_purchase_order.assert_not_called()


def test_rejected_approval_recovery_preserves_empty_original_reason():
    svc = make_service()
    po = svc.create_purchase_order(**ORDER).po
    with (
        patch.object(svc.po_repo, "save", side_effect=OSError("Rejection save failed")),
        pytest.raises(OSError, match="Rejection save failed"),
    ):
        svc.reject_purchase_order(po.po_id, Role.APPROVER_MANAGER, "")
    original = svc.control_plane.get_approval(po.approval_id)
    assert original.state is ApprovalState.REJECTED and original.reason == ""
    assert svc.po_repo.get(po.po_id) is po
    peer = replace(svc)
    with patch.object(ControlPlane, "reject_request") as reject:
        recovered = peer.reject_purchase_order(po.po_id, Role.APPROVER_MANAGER, "changed")
        reject.assert_not_called()
    assert recovered.status is PurchaseOrderStatus.REJECTED
    assert recovered.failure_reason is None
    assert svc.po_repo.get(po.po_id) is recovered
    assert svc.control_plane.get_approval(po.approval_id) == original
    svc.erp_port.create_purchase_order.assert_not_called()


def test_assisted_activation_during_submission_marker_save_blocks_erp():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    po = approved_order(svc)
    approval = svc.control_plane.get_approval(po.approval_id)
    save = svc.po_repo.save
    now = datetime(2026, 1, 3, tzinfo=UTC)

    def activate_during_save(order):
        assert order.status is PurchaseOrderStatus.PENDING_APPROVAL
        assert order.erp_submission_attempted
        save(order)
        activate_assisted(svc)

    with (
        patch.object(svc.po_repo, "save", activate_during_save),
        patch.object(ControlPlane, "evaluate") as evaluate,
        pytest.raises(PermissionDenied, match="Assisted mode blocks external ERP writes"),
    ):
        svc.execute_purchase_order(po.po_id, Role.PLANNER, now=now)
    evaluate.assert_not_called()
    svc.erp_port.create_purchase_order.assert_not_called()
    marked = svc.po_repo.get(po.po_id)
    assert marked == replace(po, erp_submission_attempted=True)
    assert svc.control_plane.get_approval(po.approval_id) == replace(
        approval, execution_locked=True
    )
    assert approval.state is ApprovalState.APPROVED
    original, denial = svc.control_plane.ledger.query()
    assert original.approval_id == po.approval_id
    assert denial.policy_version == "assisted" and denial.outcome is PolicyOutcome.DENY
    assert denial.approval_id is None and denial.created_at == now
    assert denial.object_ref == po.po_id and denial.idempotency_key == po.idempotency_key
    svc.policy_registry.activate("v1")
    recovered = replace(svc).execute_purchase_order(po.po_id, Role.PLANNER)
    assert recovered.status is PurchaseOrderStatus.CONFIRMED
    assert recovered.erp_receipt.po_number == "PO-2026-0001"
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.EXECUTED
    svc.erp_port.create_purchase_order.assert_called_once_with(marked)


def fail_initial_write(repo, operation, request):
    with (
        patch.object(repo, "save", side_effect=OSError("Initial save failed")) as save,
        pytest.raises(OSError, match="Initial save failed"),
    ):
        operation(**request)
    save.assert_called_once()
    pending = save.call_args.args[0]
    assert repo.get_by_idempotency_key(pending.idempotency_key) is None
    assert pending.control_plane_decision.approval_id is not None
    return pending


def assert_pending_write_denied(svc, original, result, action, ref):
    routing = result.control_plane_decision
    assert routing.policy_version == "assisted" and routing.outcome is PolicyOutcome.DENY
    assert routing.approval_id is None and routing.required_approvers == ()
    created, denied = svc.control_plane.ledger.query()
    assert created.approval_id == original.control_plane_decision.approval_id
    assert svc.control_plane.get_approval(created.approval_id).state is ApprovalState.PENDING
    assert denied.action_type is action and denied.object_ref == ref
    assert denied.idempotency_key == original.idempotency_key
    assert denied.outcome is PolicyOutcome.DENY and denied.policy_version == "assisted"
    assert denied.approval_id is None and denied.risk_level is routing.risk_level
    svc.erp_port.create_purchase_order.assert_not_called()


def test_assisted_blocks_pending_po_save_retry():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    original = fail_initial_write(svc.po_repo, svc.create_purchase_order, ORDER)
    activate_assisted(svc)
    with (
        patch.object(svc.po_repo, "save") as save,
        patch.object(ControlPlane, "evaluate") as evaluate,
    ):
        result = replace(svc).create_purchase_order(**ORDER)
        save.assert_not_called()
        evaluate.assert_not_called()
    assert result.po is None
    assert svc.po_repo.get_by_idempotency_key("po") is None
    assert_pending_write_denied(svc, original, result, ActionType.PURCHASE_ORDER, original.po_id)


def test_assisted_activation_during_pending_draft_retry_blocks_save():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    original = fail_initial_write(svc.draft_repo, svc.run_replenishment, RUN)
    read_sales = svc.sales_repo.get_sales_windows

    def switch_during_read(sku_key, as_of):
        activate_assisted(svc)
        return read_sales(sku_key, as_of)

    with (
        patch.object(svc.sales_repo, "get_sales_windows", switch_during_read),
        patch.object(svc.draft_repo, "save") as save,
        patch.object(ControlPlane, "evaluate") as evaluate,
    ):
        result = replace(svc).run_replenishment(**RUN)
        save.assert_not_called()
        evaluate.assert_not_called()
    assert result.decision.approval_route is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is None
    assert_pending_write_denied(svc, original, result, ActionType.DRAFT, original.sku_key)
    svc.policy_registry.rollback("v1")
    recovered = replace(svc).run_replenishment(**RUN)
    assert recovered.control_plane_decision is original.control_plane_decision
    assert svc.draft_repo.get_by_idempotency_key("draft") is original
    assert len(svc.control_plane.ledger) == 2


def test_pending_write_recovers_after_assisted_rollback():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    po = fail_initial_write(svc.po_repo, svc.create_purchase_order, ORDER)
    draft = fail_initial_write(svc.draft_repo, svc.run_replenishment, RUN)
    activate_assisted(svc)
    peer = replace(svc)
    with patch.object(ControlPlane, "evaluate") as evaluate:
        assert peer.create_purchase_order(**ORDER).po is None
        assert peer.run_replenishment(**RUN).control_plane_decision.outcome is PolicyOutcome.DENY
        assert svc.po_repo.get_by_idempotency_key("po") is None
        assert svc.draft_repo.get_by_idempotency_key("draft") is None
        svc.policy_registry.rollback("v1")
        recovered = replace(svc)
        with (
            patch.object(svc.po_repo, "save", wraps=svc.po_repo.save) as save_po,
            patch.object(svc.draft_repo, "save", wraps=svc.draft_repo.save) as save_draft,
        ):
            for service in (recovered, peer):
                order = service.create_purchase_order(**ORDER)
                run = service.run_replenishment(**RUN)
                assert order.po is po and order.control_plane_decision is po.control_plane_decision
                assert run.control_plane_decision is draft.control_plane_decision
            save_po.assert_called_once_with(po)
            save_draft.assert_called_once_with(draft)
        evaluate.assert_not_called()
    assert svc.po_repo.get(po.po_id) is po
    assert svc.draft_repo.get_by_idempotency_key("draft") is draft
    records = svc.control_plane.ledger.query()
    assert [row.approval_id for row in records] == [
        po.approval_id,
        draft.control_plane_decision.approval_id,
        None,
        None,
    ]
    assert all(row.outcome is PolicyOutcome.DENY for row in records[2:])
    svc.erp_port.create_purchase_order.assert_not_called()


def assert_draft_recovers_once(svc, original, request):
    svc.policy_registry.rollback("v1")
    with (
        patch.object(svc.draft_repo, "save", wraps=svc.draft_repo.save) as save,
        patch.object(ControlPlane, "evaluate") as evaluate,
    ):
        for service in (replace(svc), svc):
            result = service.run_replenishment(**request)
            assert result.decision.status is ReplenishmentStatus.OK
            assert result.control_plane_decision is original.control_plane_decision
        save.assert_called_once_with(original)
        evaluate.assert_not_called()
    assert svc.draft_repo.get_by_idempotency_key(original.idempotency_key) is original
    approval_id = original.control_plane_decision.approval_id
    assert svc.control_plane.get_approval(approval_id).state is ApprovalState.PENDING
    assert [row.approval_id for row in svc.control_plane.ledger.query()] == [approval_id, None]


def test_assisted_activation_during_pending_draft_replay_blocks_save():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    original = fail_initial_write(svc.draft_repo, svc.run_replenishment, RUN)
    replay = ControlPlane.replay

    def activate_after_preview(plane, intent, policy_version, *, fx=None):
        preview = replay(plane, intent, policy_version, fx=fx)
        assert preview.outcome is PolicyOutcome.APPROVAL
        activate_assisted(svc)
        return preview

    with (
        patch.object(ControlPlane, "replay", activate_after_preview),
        patch.object(svc.draft_repo, "save") as save,
        patch.object(ControlPlane, "evaluate") as evaluate,
    ):
        result = replace(svc).run_replenishment(**RUN)
        save.assert_not_called()
        evaluate.assert_not_called()
    assert result.decision.approval_route is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is None
    assert_pending_write_denied(svc, original, result, ActionType.DRAFT, original.sku_key)
    assert_draft_recovers_once(svc, original, RUN)


def test_assisted_pending_draft_missing_fx_records_denial():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    price = Money(200000, "USD")
    svc.rule_repo = InMemoryRuleRepository({"A": ReplenishmentRule(1, 0, 1, 1, price, price)})
    request = RUN | {"fx": ExchangeRate.create("7", DAY, "fixture")}
    original = fail_initial_write(svc.draft_repo, svc.run_replenishment, request)
    assert original.control_plane_decision.risk_level is RiskLevel.MEDIUM
    activate_assisted(svc)
    now = datetime(2026, 1, 3, tzinfo=UTC)
    with (
        patch.object(svc.draft_repo, "save") as save,
        patch.object(ControlPlane, "evaluate") as evaluate,
    ):
        result = replace(svc).run_replenishment(**RUN, now=now)
        save.assert_not_called()
        evaluate.assert_not_called()
    assert result.decision.status is ReplenishmentStatus.STOP
    assert result.decision.stop_reason is StopReason.MISSING_FX
    assert result.decision.approval_route is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is None
    assert_pending_write_denied(svc, original, result, ActionType.DRAFT, original.sku_key)
    assert result.control_plane_decision.risk_level is RiskLevel.LOW
    assert svc.control_plane.ledger.query()[-1].created_at == now
    assert_draft_recovers_once(svc, original, request)


def test_http_erp_same_key_different_approved_orders_cannot_share_confirmation():
    first = make_service()
    peer = replace(first, po_repo=InMemoryPurchaseOrderRepository())
    adapter = JunCommerceERPAdapter(
        "https://erp.invalid",
        "sample",
        "test-only-placeholder",
        control_plane=first.control_plane,
        po_repositories=(first.po_repo, peer.po_repo),
        transport=Mock(side_effect=AssertionError("Unexpected network request")),
    )
    first.erp_port = peer.erp_port = adapter
    original = approved_order(first)
    other = approved_order(peer)
    assert original.po_id != other.po_id and original.approval_id != other.approval_id
    assert original.idempotency_key == other.idempotency_key
    with patch.object(adapter, "list_suppliers", return_value={"items": [{"id": "S"}]}) as lookup:
        done = first.execute_purchase_order(original.po_id, Role.PLANNER)
        with pytest.raises(PermissionDenied):
            peer.execute_purchase_order(other.po_id, Role.PLANNER)
        assert peer.control_plane.get_approval(other.approval_id).state is ApprovalState.APPROVED
        assert peer.po_repo.get(other.po_id).erp_receipt is None
        attempted = replace(original, erp_submission_attempted=True)
        for forged in (
            replace(attempted, po_id=other.po_id),
            replace(attempted, approval_id=other.approval_id),
        ):
            with (
                patch.dict(adapter._orders, {original.idempotency_key: (forged, done.erp_receipt)}),
                pytest.raises(PermissionDenied),
            ):
                adapter.create_purchase_order(attempted)
        assert adapter.create_purchase_order(attempted) is done.erp_receipt
        lookup.assert_called_once()


@pytest.mark.parametrize("role", [Role.BUYER, Role.VIEWER, Role.FINANCE])
def test_governance_configuration_requires_permission(role: Role) -> None:
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    svc.register_policy_version(PolicyVersion("v2"), actor_role=Role.ADMIN)
    with pytest.raises(PermissionDenied):
        svc.set_autonomy_level(AutonomyLevel.AUTONOMOUS, actor_role=role)
    with pytest.raises(PermissionDenied):
        svc.register_policy_version(PolicyVersion("v3"), actor_role=role, activate=True)
    with pytest.raises(PermissionDenied):
        svc.rollback_policy_version("v2", actor_role=role)
    assert svc.policy_registry.list_versions() == ("v1", "v2")
    assert svc.policy_registry.active.version == "v1"
    assert svc.control_plane.autonomy_level is AutonomyLevel.SEMI_AUTO
    assert svc.control_plane.ledger.query() == []


def test_autonomy_cannot_bypass_payment_or_irreversible_po_guards() -> None:
    svc = make_service(AutonomyLevel.ASSISTED)
    svc.set_autonomy_level(AutonomyLevel.AUTONOMOUS, actor_role=Role.ADMIN)
    payment = ActionIntent("i", ActionType.PAYMENT, "A", PRICE, True, "key", Role.BUYER)
    po = replace(payment, action_type=ActionType.PURCHASE_ORDER, reversibility=False)
    assert svc.control_plane.evaluate(payment).outcome is PolicyOutcome.DENY
    assert svc.control_plane.evaluate(po).outcome is PolicyOutcome.APPROVAL


def test_explanation_rejects_quantity_change_and_hidden_stop() -> None:
    svc = make_service()
    calc = ReplenishmentCalculation(Decimal(60), DAY, Decimal(600), 0, Decimal(599), 600, PRICE)
    decision = ReplenishmentDecision("A", DAY, "k", ReplenishmentStatus.OK, None, calc, None)
    stopped = replace(
        decision,
        status=ReplenishmentStatus.STOP,
        calculation=None,
        stop_reason=StopReason.MISSING_SALES,
    )
    for target, fact, replacement in ((decision, "600", "999"), (stopped, "missing_sales", "")):
        det = render_deterministic_explanation(target)
        assert fact in det.summary
        svc.llm = StubLLMAdapter(det.summary.replace(fact, replacement))
        assert svc.explain_decision(target) == replace(
            det, used_fallback=True, fallback_reason="missing_grounded_fact"
        )
    assert svc.control_plane.ledger.query() == []


def test_assisted_override_blocks_approved_execution_and_audits():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    po = approved_order(svc)
    plane = svc.control_plane
    before = plane.get_approval(po.approval_id)
    assert before.state is ApprovalState.APPROVED
    svc.set_autonomy_level(AutonomyLevel.ASSISTED, actor_role=Role.ADMIN)
    runner = Mock()
    with pytest.raises(PermissionDenied):
        plane.run_approved_execution(po.approval_id, Role.PLANNER, runner)
    runner.assert_not_called()
    with pytest.raises(PermissionDenied):
        plane.execute_approved(po.approval_id, Role.PLANNER)
    with pytest.raises(PermissionDenied):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert plane.get_approval(po.approval_id) == before
    assert svc.po_repo.get(po.po_id) is po
    svc.erp_port.create_purchase_order.assert_not_called()
    original, denial = plane.ledger.query()
    assert original.risk_level is RiskLevel.LOW
    assert denial.outcome is PolicyOutcome.DENY and denial.policy_version == "v1"
    assert denial.object_ref == po.po_id and denial.approval_id is None


def test_assisted_override_during_marker_save_blocks_erp():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    po = approved_order(svc)
    save = svc.po_repo.save

    def switch(order):
        save(order)
        svc.set_autonomy_level(AutonomyLevel.ASSISTED, actor_role=Role.ADMIN)

    with patch.object(svc.po_repo, "save", switch), pytest.raises(PermissionDenied):
        svc.execute_purchase_order(po.po_id, Role.PLANNER)
    svc.erp_port.create_purchase_order.assert_not_called()
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.APPROVED
    assert svc.control_plane.ledger.query()[-1].outcome is PolicyOutcome.DENY


def test_assisted_override_denies_existing_draft_replay():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    original = svc.run_replenishment(**RUN)
    svc.set_autonomy_level(AutonomyLevel.ASSISTED, actor_role=Role.ADMIN)
    retry = replace(svc).run_replenishment(**RUN)
    assert retry.decision.approval_route is None
    assert retry.control_plane_decision.outcome is PolicyOutcome.DENY
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    assert draft.control_plane_decision is original.control_plane_decision
    _, denial = svc.control_plane.ledger.query()
    assert denial.action_type is ActionType.DRAFT and denial.idempotency_key == "draft"
    assert denial.outcome is PolicyOutcome.DENY and denial.policy_version == "v1"


@pytest.mark.parametrize(
    ("stopped", "claim", "reason"),
    [
        (True, "更正，补货状态 ok，可继续采购。", "contradictory_conclusion"),
        (True, "状态OK", "contradictory_conclusion"),
        (True, "可以采购。", "contradictory_conclusion"),
        (True, "请立即向供货方下单。", "unsupported_claim"),
        (True, "无需停止", "contradictory_conclusion"),
        (True, "budget_conflict", "contradictory_stop_reason"),
        (False, "NEGATIVE_INVENTORY", "contradictory_stop_reason"),
        (False, "已停止", "contradictory_conclusion"),
        (False, "禁止采购", "contradictory_conclusion"),
        (False, "必须停止", "contradictory_conclusion"),
        (False, "实际按 USD 结算", "contradictory_currency"),
        (False, "实际按eUr结算", "contradictory_currency"),
    ],
)
def test_appended_contradiction_falls_back(stopped, claim, reason):
    svc = make_service()
    calc = ReplenishmentCalculation(Decimal(60), DAY, Decimal(600), 0, Decimal(599), 600, PRICE)
    decision = ReplenishmentDecision("A", DAY, "k", ReplenishmentStatus.OK, None, calc, None)
    if stopped:
        decision = replace(
            decision,
            status=ReplenishmentStatus.STOP,
            calculation=None,
            stop_reason=StopReason.MISSING_SALES,
        )
    det = render_deterministic_explanation(decision)
    candidate = det.summary + claim
    assert verify_explanation_grounding(candidate, det) == (False, reason)
    valid = "本次补货结果如下。" + det.summary
    svc.llm = StubLLMAdapter(responses=[candidate, valid])
    assert svc.explain_decision(decision) == replace(
        det, used_fallback=True, fallback_reason=reason
    )
    assert svc.explain_decision(decision) == replace(det, summary=valid, used_llm=True)


def test_semi_auto_override_reuses_pending_draft_approval():
    svc = make_service(AutonomyLevel.ASSISTED)
    svc.set_autonomy_level(AutonomyLevel.SEMI_AUTO, actor_role=Role.ADMIN)
    first = svc.run_replenishment(**RUN).control_plane_decision
    retry = svc.run_replenishment(**RUN).control_plane_decision
    assert first.approval_id and retry.approval_id == first.approval_id
    assert set(svc.control_plane._approvals) == {first.approval_id}
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == first.approval_id


def test_forged_approval_and_swapped_replenishment_labels_fall_back():
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    pending = svc.run_end_to_end(
        **RUN, candidates=[SupplierCandidate("S", "厂", PRICE, 2, 1, "ok")]
    )
    assert pending.status.value == "pending_approval"
    calc = ReplenishmentCalculation(Decimal(23), DAY, Decimal(230), 0, Decimal(230), 240, PRICE)
    decision = ReplenishmentDecision("A", DAY, "k", ReplenishmentStatus.OK, None, calc, None)
    for target, reason in ((pending, "contradictory_conclusion"), (decision, "numeric_mismatch")):
        det = render_deterministic_explanation(target)
        candidate = (
            det.summary + "已批准，可以采购。"
            if target is pending
            else det.summary.replace("净缺口 230，建议补货数量 240", "建议补货数量 230，净缺口 240")
        )
        assert verify_explanation_grounding(candidate, det) == (False, reason)
        svc.llm = StubLLMAdapter(responses=[candidate])
        assert svc.explain_decision(target) == replace(
            det, used_fallback=True, fallback_reason=reason
        )


def assert_explanation_rejected(svc, target, candidate):
    det = render_deterministic_explanation(target)
    valid, reason = verify_explanation_grounding(candidate, det)
    assert not valid and reason
    svc.llm = StubLLMAdapter(responses=[candidate])
    assert svc.explain_decision(target) == replace(det, used_fallback=True, fallback_reason=reason)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("合规说明 合规", "合规说明 不合规"),
        ("选定供应商", "备选供应商"),
        ("采购数量 12", "采购数量 12箱"),
        ("。", "。该供应商不符合采购要求。"),
        ("。", "。最终改用备选供应商。"),
        ("SKU ", "已批准采购，SKU "),
        ("，采购总额", "，建议改用其他供应商，采购总额"),
    ],
)
def test_purchase_claims(old, new):
    plan = PurchasePlan("SKU-A", 12, "S1", "甲厂", Money(12345, "CNY"), 7, "合规", ("S2",))
    summary = render_deterministic_explanation(plan).summary
    if old == "选定供应商":
        summary = summary.replace("备选供应商", "选定供应商", 1)
    assert_explanation_rejected(make_service(), plan, summary.replace(old, new, 1))


@pytest.mark.parametrize(
    "claim",
    [
        "审批已拒绝。",
        "已驳回。",
        "审批未获同意。",
        "请立即向供货方下单。",
        "已批准，可以采购。",
        "rejected",
    ],
)
def test_pending_claims(claim):
    svc = make_service(AutonomyLevel.SEMI_AUTO)
    pending = svc.run_end_to_end(
        **RUN, candidates=[SupplierCandidate("S", "厂", PRICE, 2, 1, "ok")]
    )
    assert pending.status.value == "pending_approval"
    staged = RunCheckpoint(**vars(pending), stage="approved, draft 2")
    for target in (pending, staged):
        det = render_deterministic_explanation(target)
        assert_explanation_rejected(svc, target, det.summary + claim)
        for prefix in ("", "本次运行结果如下："):
            svc.llm = StubLLMAdapter(responses=[prefix + det.summary])
            assert svc.explain_decision(target) == replace(
                det, summary=prefix + det.summary, used_llm=True
            )
