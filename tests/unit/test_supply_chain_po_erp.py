from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from decimal import Decimal
from threading import Event
from unittest.mock import patch

import pytest

from jun_commerce.application import SupplyChainService, supply_chain_service
from jun_commerce.domain.shared import (
    ApprovalState,
    AutonomyLevel,
    ControlPlane,
    Money,
    PolicyOutcome,
    PolicyRegistry,
    PolicyVersion,
    RiskLevel,
    Role,
    StopReason,
)
from jun_commerce.domain.supply_chain import (
    ERPReceipt,
    ERPReceiptStatus,
    PurchaseOrder,
    PurchaseOrderConflictError,
    PurchaseOrderStateError,
    PurchaseOrderStatus,
    mark_erp_submission_attempted,
    transition_purchase_order,
)
from jun_commerce.domain.supply_chain.models import (
    ApprovalRoute,
    InventorySnapshot,
    ReplenishmentRule,
    ReplenishmentStatus,
    SalesWindow,
)
from jun_commerce.infrastructure.erp import ERPStubAdapter
from jun_commerce.infrastructure.repositories import (
    InMemoryDraftRepository,
    InMemoryInTransitRepository,
    InMemoryInventoryRepository,
    InMemoryPurchaseOrderRepository,
    InMemoryRuleRepository,
    InMemorySalesRepository,
)

DAY = date(2026, 3, 31)
PRICE = Money(2000, "CNY")
REQUEST = dict(sku_key="A", supplier_id="S", qty=1, unit_price=PRICE, idempotency_key="key")
RUN = dict(sku_key="A", as_of=DAY, idempotency_key="draft", actor_role=Role.PLANNER)


def service(mode=AutonomyLevel.SEMI_AUTO):
    registry = PolicyRegistry()
    registry.register(PolicyVersion("v1", autonomy_level=mode))
    sales = [SalesWindow(30, 300)]
    repo = InMemorySalesRepository({("A", DAY): sales})
    sales.clear()
    assert repo.get_sales_windows("A", DAY) == (SalesWindow(30, 300),)
    return SupplyChainService(
        repo,
        InMemoryInventoryRepository({("A", DAY): InventorySnapshot(70, 40)}),
        InMemoryInTransitRepository({}),
        InMemoryRuleRepository(
            {"A": ReplenishmentRule(20, 14, 24, 24, PRICE, Money(1000000, "CNY"))}
        ),
        InMemoryDraftRepository(),
        InMemoryPurchaseOrderRepository(),
        ERPStubAdapter(["S"]),
        ControlPlane(registry),
        registry,
    )


def test_acc_015():
    erp = ERPStubAdapter(["S", "T"])
    for changes in (
        {"qty": 0},
        {"qty": -1},
        {"qty": True},
        {"qty": 1.0},
        {"supplier_id": "unknown"},
    ):
        assert erp.submit_raw(**(REQUEST | changes)).status is ERPReceiptStatus.REJECTED
    first = erp.submit_raw(**REQUEST)
    assert first.po_number == "PO-2026-0001"
    for changes in (
        {"qty": 2},
        {"qty": True},
        {"supplier_id": "T"},
        {"sku_key": "B"},
        {"unit_price": Money(2000, "USD")},
        {"unit_price": Money(1, "CNY")},
    ):
        rejected = erp.submit_raw(**(REQUEST | changes))
        assert rejected.status is ERPReceiptStatus.REJECTED
        assert rejected.po_number is None
        assert erp.submit_raw(**REQUEST) is first
    assert erp.submit_raw(**(REQUEST | {"idempotency_key": "next"})).po_number == "PO-2026-0002"


def test_order_invariants():
    po = PurchaseOrder(
        po_id="p", status=PurchaseOrderStatus.PENDING_APPROVAL, total=PRICE, **REQUEST
    )
    for qty in (True, 1.0):
        with pytest.raises(TypeError):
            replace(po, qty=qty)
    for changes in (
        {"qty": 0},
        {"qty": -1},
        {"unit_price": Money(-1, "CNY")},
        {"total": Money(1, "CNY")},
    ):
        with pytest.raises(ValueError):
            replace(po, **changes)
    with pytest.raises(ValueError):
        ERPReceipt(" ", ERPReceiptStatus.CONFIRMED, "", "key")
    for status in (
        PurchaseOrderStatus.PENDING_APPROVAL,
        PurchaseOrderStatus.CONFIRMED,
        PurchaseOrderStatus.FAILED,
    ):
        with pytest.raises(PurchaseOrderStateError):
            transition_purchase_order(po, status)
    with pytest.raises(PurchaseOrderStateError):
        transition_purchase_order(
            po,
            PurchaseOrderStatus.CONFIRMED,
            erp_receipt=ERPReceipt("P", ERPReceiptStatus.CONFIRMED, "", "other"),
        )
    failed = transition_purchase_order(po, PurchaseOrderStatus.FAILED, failure_reason="offline")
    assert failed.failure_reason == "offline"


@pytest.mark.parametrize(
    ("mode", "outcome"),
    [
        (AutonomyLevel.AUTONOMOUS, PolicyOutcome.AUTO),
        (AutonomyLevel.SEMI_AUTO, PolicyOutcome.APPROVAL),
        (AutonomyLevel.ASSISTED, PolicyOutcome.DENY),
    ],
)
def test_replenishment_routing(mode, outcome):
    svc = service(mode)
    result = svc.run_replenishment(**RUN)
    assert result.decision.calculation.suggested_qty == 240
    assert result.control_plane_decision.outcome is outcome
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    if outcome is PolicyOutcome.DENY:
        assert result.decision.approval_route is None
        assert draft is None
    else:
        assert draft.cargo_value == Money(480000, "CNY")
        assert (
            draft.approval_route is result.decision.approval_route is ApprovalRoute(outcome.value)
        )
        assert svc.run_replenishment(**RUN).decision.reused_draft
        assert svc.draft_repo.get_by_idempotency_key("draft") is draft
    assert all(row.policy_version == "v1" for row in svc.control_plane.ledger.query())


def test_active_thresholds_and_stop():
    svc = service()
    svc.policy_registry.register(PolicyVersion("v2", Decimal(100), Decimal(200)))
    svc.policy_registry.activate("v2")
    stopped = svc.run_replenishment(**(RUN | {"sku_key": "missing"}))
    assert stopped.decision.stop_reason is StopReason.MISSING_SALES
    assert stopped.decision.stop_message and stopped.control_plane_decision is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is None
    assert len(svc.control_plane.ledger) == 0
    result = svc.run_replenishment(**RUN)
    assert result.decision.approval_route is ApprovalRoute.MULTI_APPROVAL
    assert result.control_plane_decision.outcome is PolicyOutcome.MULTI_APPROVAL
    assert result.control_plane_decision.policy_version == "v2"
    amount = result.decision.calculation.cargo_value
    replay = svc.policy_registry.evaluate_risk_for_version
    assert replay(amount, "v1") is RiskLevel.LOW
    assert replay(amount, "v2") is RiskLevel.HIGH


@pytest.mark.parametrize(
    ("qty", "roles"),
    [
        (500, [Role.APPROVER_MANAGER]),
        (25000, [Role.APPROVER_MANAGER]),
        (25001, [Role.APPROVER_MANAGER, Role.APPROVER_FINANCE, Role.APPROVER_DIRECTOR]),
    ],
)
def test_acc_014(qty, roles):
    svc = service()
    request = REQUEST | {"qty": qty, "actor_role": Role.BUYER}
    result = svc.create_purchase_order(**request)
    po = result.po
    assert po.status is PurchaseOrderStatus.PENDING_APPROVAL
    assert po.total == PRICE.multiply(qty)
    assert len(result.control_plane_decision.required_approvers) == len(roles)
    assert svc.create_purchase_order(**request).po is po
    (record,) = svc.control_plane.ledger.query()
    assert record.policy_version == "v1" and record.approval_id == po.approval_id
    for role in roles:
        snapshot = svc.approve_purchase_order(po.po_id, role)
    assert snapshot.state is ApprovalState.APPROVED
    done = svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert done.status is PurchaseOrderStatus.CONFIRMED
    assert done.erp_receipt.po_number == "PO-2026-0001"
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.EXECUTED
    assert svc.create_purchase_order(**request).po is done


def test_rejection_paths():
    svc = service()
    po = svc.create_purchase_order(**REQUEST, actor_role=Role.BUYER).po
    rejected = svc.reject_purchase_order(po.po_id, Role.APPROVER_MANAGER, "budget")
    assert rejected.status is PurchaseOrderStatus.REJECTED
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.REJECTED
    other = REQUEST | {"supplier_id": "missing", "idempotency_key": "other"}
    po = svc.create_purchase_order(**other, actor_role=Role.BUYER).po
    svc.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    failed = svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert failed.status is PurchaseOrderStatus.FAILED
    assert failed.failure_reason and failed.erp_receipt.status is ERPReceiptStatus.REJECTED
    assert svc.control_plane.get_approval(po.approval_id).state is ApprovalState.APPROVED


def test_draft_to_erp_preserves_quantity_and_amount():
    svc = service(AutonomyLevel.AUTONOMOUS)
    svc.run_replenishment(**RUN)
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    po = svc.create_purchase_order(
        sku_key=draft.sku_key,
        supplier_id="S",
        qty=draft.suggested_qty,
        unit_price=PRICE,
        idempotency_key=draft.idempotency_key,
        actor_role=Role.BUYER,
    ).po
    assert po.total == draft.cargo_value
    svc.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    done = svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert done.erp_receipt.idempotency_key == draft.idempotency_key
    assert done.erp_receipt.po_number == "PO-2026-0001"


def observe_contention(repo, key, waiting):
    get_lock = supply_chain_service._key_lock

    def observe(owner, requested):
        lock = get_lock(owner, requested)
        if owner is repo and requested == key and lock.locked():
            waiting.set()
        return lock

    return patch.object(supply_chain_service, "_key_lock", observe)


def concurrent_create(svc, peer, retry_qty):
    saving, release, waiting = Event(), Event(), Event()
    save = svc.po_repo.save
    request = REQUEST | {"actor_role": Role.BUYER}

    def hold_save(po):
        saving.set()
        assert release.wait(5)
        save(po)

    def retry():
        return peer.create_purchase_order(**(request | {"qty": retry_qty}))

    with (
        patch.object(svc.po_repo, "save", hold_save),
        observe_contention(svc.po_repo, "key", waiting),
        ThreadPoolExecutor(2) as pool,
    ):
        first = pool.submit(svc.create_purchase_order, **request)
        try:
            assert saving.wait(5)
            second = pool.submit(retry)
            assert waiting.wait(5)
        finally:
            release.set()
        return first.result(timeout=5), second


def test_concurrent_identical_po_creates_one_order_and_approval():
    svc = service()
    first, retry = concurrent_create(svc, svc, 1)
    assert retry.result().po is first.po
    assert retry.result().control_plane_decision is first.control_plane_decision
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == first.po.approval_id


def test_concurrent_conflicting_po_does_not_leave_orphan_approval():
    svc = service()
    first, retry = concurrent_create(svc, replace(svc), 2)
    with pytest.raises(PurchaseOrderConflictError):
        retry.result()
    assert svc.po_repo.get_by_idempotency_key("key") is first.po
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == first.po.approval_id


def test_shared_repository_preserves_po_idempotency_across_services():
    svc = service()
    peer = replace(svc)
    first, retry = concurrent_create(svc, peer, 1)
    assert retry.result() == first
    assert peer.po_repo.get(first.po.po_id) is first.po
    assert len(svc.control_plane.ledger) == 1


def test_reused_draft_preserves_original_approval_id():
    svc = service()
    first = svc.run_replenishment(**RUN)
    retry = replace(svc).run_replenishment(**RUN)
    assert retry.decision.reused_draft
    assert retry.control_plane_decision is first.control_plane_decision
    assert retry.control_plane_decision.approval_id
    assert len(svc.control_plane.ledger) == 1


def test_reused_multi_approval_draft_does_not_duplicate_requests():
    svc = service()
    svc.policy_registry.register(PolicyVersion("multi", Decimal(100), Decimal(200)))
    svc.policy_registry.activate("multi")
    first = svc.run_replenishment(**RUN)
    assert first.control_plane_decision.outcome is PolicyOutcome.MULTI_APPROVAL
    assert svc.run_replenishment(**RUN).control_plane_decision is first.control_plane_decision
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == first.control_plane_decision.approval_id


def test_submission_flag_is_boolean_and_pending_only():
    po = service().create_purchase_order(**REQUEST, actor_role=Role.BUYER).po
    with pytest.raises(TypeError):
        replace(po, erp_submission_attempted=1)
    attempted = mark_erp_submission_attempted(po)
    assert mark_erp_submission_attempted(attempted) is attempted
    with pytest.raises(PurchaseOrderStateError):
        transition_purchase_order(attempted, PurchaseOrderStatus.REJECTED)
    with pytest.raises(PurchaseOrderStateError):
        mark_erp_submission_attempted(transition_purchase_order(po, PurchaseOrderStatus.REJECTED))


def test_draft_retry_same_qty_changed_cost_crosses_threshold():
    svc = service(AutonomyLevel.AUTONOMOUS)
    first = svc.run_replenishment(**RUN)
    original = svc.draft_repo.get_by_idempotency_key("draft")
    assert first.control_plane_decision.outcome is PolicyOutcome.AUTO
    assert original.suggested_qty == 240
    rule = replace(
        svc.rule_repo.get_rule("A"), unit_cost=Money(5000, "CNY"), budget=Money(1500000, "CNY")
    )
    peer = replace(svc, rule_repo=InMemoryRuleRepository({"A": rule}))
    retry = peer.run_replenishment(**RUN)
    assert retry.decision.calculation.suggested_qty == original.suggested_qty
    assert retry.decision.calculation.cargo_value == Money(1200000, "CNY")
    assert retry.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert not retry.decision.reused_draft and retry.control_plane_decision is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is original
    assert len(svc.control_plane.ledger) == 1


def test_draft_retry_after_threshold_change_keeps_decision_consistent():
    svc = service(AutonomyLevel.AUTONOMOUS)
    first = svc.run_replenishment(**RUN)
    assert first.control_plane_decision.outcome is PolicyOutcome.AUTO
    svc.policy_registry.register(PolicyVersion("v2", Decimal(100), Decimal(200)))
    svc.policy_registry.activate("v2")
    retry = replace(svc).run_replenishment(**RUN)
    routing = retry.control_plane_decision
    assert retry.decision.reused_draft
    assert routing.policy_version == "v2" and routing.outcome is PolicyOutcome.MULTI_APPROVAL
    assert routing.approval_id and len(routing.required_approvers) == 3
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    assert draft.approval_route is retry.decision.approval_route is ApprovalRoute.MULTI_APPROVAL
    assert draft.control_plane_decision is routing
    assert svc.run_replenishment(**RUN).control_plane_decision is routing
    assert len(svc.control_plane.ledger) == 2


def test_policy_switch_during_draft_evaluation_preserves_consistency():
    svc = service(AutonomyLevel.AUTONOMOUS)
    svc.policy_registry.register(PolicyVersion("v2", Decimal(100), Decimal(200)))
    evaluate = ControlPlane.evaluate

    def switch_before_evaluation(plane, intent, **kwargs):
        assert svc.policy_registry.active.version == "v1"
        assert svc.policy_registry.active.assess_risk(intent.amount) is RiskLevel.LOW
        svc.policy_registry.activate("v2")
        return evaluate(plane, intent, **kwargs)

    with patch.object(ControlPlane, "evaluate", switch_before_evaluation):
        result = svc.run_replenishment(**RUN)
        retry = svc.run_replenishment(**RUN)

    draft = svc.draft_repo.get_by_idempotency_key("draft")
    routing = result.control_plane_decision
    assert draft.approval_route is result.decision.approval_route is ApprovalRoute.MULTI_APPROVAL
    assert draft.control_plane_decision is routing
    assert retry.decision.reused_draft and retry.control_plane_decision is routing
    assert retry.decision.approval_route is draft.approval_route
    (record,) = svc.control_plane.ledger.query()
    assert record.policy_version == routing.policy_version == "v2"
    assert record.risk_level is routing.risk_level is RiskLevel.HIGH
    assert record.outcome is routing.outcome is PolicyOutcome.MULTI_APPROVAL
    assert record.approval_id == routing.approval_id
    approval = svc.control_plane.get_approval(record.approval_id)
    assert approval.state is ApprovalState.PENDING
    assert approval.required_approvers == routing.required_approvers
    assert len(approval.required_approvers) == 3


@pytest.mark.parametrize("switch", [False, True], ids=["semi_auto", "autonomous_to_semi_auto"])
def test_low_risk_draft_uses_actual_approval_and_reuses_it(switch):
    svc = service(AutonomyLevel.AUTONOMOUS if switch else AutonomyLevel.SEMI_AUTO)
    svc.policy_registry.register(PolicyVersion("v2", autonomy_level=AutonomyLevel.SEMI_AUTO))
    evaluate = ControlPlane.evaluate

    def evaluate_once(plane, intent, **kwargs):
        if switch:
            assert svc.policy_registry.active.autonomy_level is AutonomyLevel.AUTONOMOUS
            svc.policy_registry.activate("v2")
        return evaluate(plane, intent, **kwargs)

    with patch.object(ControlPlane, "evaluate", evaluate_once):
        first = svc.run_replenishment(**RUN)
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    routing = first.control_plane_decision
    assert first.decision.approval_route is draft.approval_route is ApprovalRoute.APPROVAL
    assert draft.control_plane_decision is routing
    assert routing.risk_level is RiskLevel.LOW
    assert routing.approval_id is not None
    with patch.object(ControlPlane, "evaluate") as evaluate_retry:
        retry = replace(svc).run_replenishment(**RUN)
        evaluate_retry.assert_not_called()
    assert retry.decision.reused_draft
    assert retry.decision.approval_route is ApprovalRoute.APPROVAL
    assert retry.control_plane_decision is routing
    assert svc.draft_repo.get_by_idempotency_key("draft") is draft
    (record,) = svc.control_plane.ledger.query()
    assert record.outcome is routing.outcome is PolicyOutcome.APPROVAL
    assert record.policy_version == routing.policy_version == ("v2" if switch else "v1")
    assert record.approval_id == routing.approval_id
    assert svc.control_plane.get_approval(record.approval_id).state is ApprovalState.PENDING


DRAFT_ORDER = REQUEST | {"actor_role": Role.BUYER, "idempotency_key": "draft", "qty": 240}


def assert_draft_blocks_changed_order(**changes):
    svc = service()
    svc.run_replenishment(**RUN)
    draft = svc.draft_repo.get_by_idempotency_key("draft")
    with (
        patch.object(ControlPlane, "evaluate") as evaluate,
        patch.object(svc.erp_port, "create_purchase_order") as submit,
    ):
        with pytest.raises(PurchaseOrderConflictError, match="idempotency_conflict"):
            svc.create_purchase_order(**(DRAFT_ORDER | changes))
        evaluate.assert_not_called()
        submit.assert_not_called()
    assert svc.po_repo.get_by_idempotency_key("draft") is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is draft
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == draft.control_plane_decision.approval_id


def test_po_rejects_changed_quantity_for_existing_draft_key():
    assert_draft_blocks_changed_order(qty=241)


def test_po_rejects_changed_sku_for_existing_draft_key():
    assert_draft_blocks_changed_order(sku_key="B")


@pytest.mark.parametrize("draft_first", [True, False])
def test_concurrent_draft_and_po_conflict_preserves_original_payload(draft_first):
    svc = service()
    peer = replace(svc)
    repo = svc.draft_repo if draft_first else svc.po_repo
    save = repo.save
    saving, release, waiting = Event(), Event(), Event()
    order = DRAFT_ORDER | {"qty": 241}

    def hold_save(value):
        saving.set()
        assert release.wait(5)
        save(value)

    with (
        patch.object(repo, "save", hold_save),
        observe_contention(repo, "draft", waiting),
        ThreadPoolExecutor(2) as pool,
    ):
        if draft_first:
            first = pool.submit(svc.run_replenishment, **RUN)
        else:
            first = pool.submit(svc.create_purchase_order, **order)
        try:
            assert saving.wait(5)
            if draft_first:
                second = pool.submit(peer.create_purchase_order, **order)
            else:
                second = pool.submit(peer.run_replenishment, **RUN)
            assert waiting.wait(5)
        finally:
            release.set()
        winner = first.result(timeout=5)
        if draft_first:
            with pytest.raises(PurchaseOrderConflictError):
                second.result(timeout=5)
            assert svc.po_repo.get_by_idempotency_key("draft") is None
            assert svc.draft_repo.get_by_idempotency_key("draft").suggested_qty == 240
        else:
            stopped = second.result(timeout=5)
            assert stopped.decision.status is ReplenishmentStatus.STOP
            assert stopped.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
            assert stopped.control_plane_decision is None
            assert svc.draft_repo.get_by_idempotency_key("draft") is None
            assert svc.po_repo.get_by_idempotency_key("draft") is winner.po
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == winner.control_plane_decision.approval_id


def fail_first_save(repo, attempts):
    save = repo.save

    def save_after_retry(value):
        attempts.append(value)
        if len(attempts) == 1:
            raise OSError("Initial save failed")
        save(value)

    return patch.object(repo, "save", save_after_retry)


def test_po_initial_save_failure_retry_reuses_approval():
    svc = service()
    attempts = []
    order = DRAFT_ORDER | {"qty": 241}
    with fail_first_save(svc.po_repo, attempts):
        with pytest.raises(OSError, match="Initial save failed"):
            svc.create_purchase_order(**order)
        assert svc.po_repo.get_by_idempotency_key("draft") is None
        peer = replace(svc)
        with patch.object(ControlPlane, "evaluate") as evaluate:
            with pytest.raises(PurchaseOrderConflictError):
                peer.create_purchase_order(**DRAFT_ORDER)
            stopped = peer.run_replenishment(**RUN)
            assert stopped.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
            recovered = peer.create_purchase_order(**order)
            assert svc.create_purchase_order(**order).po is recovered.po
            evaluate.assert_not_called()
    original, retry = attempts
    assert original is retry is recovered.po
    assert recovered.control_plane_decision is original.control_plane_decision
    assert svc.po_repo.get(original.po_id) is original
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == original.approval_id
    assert svc.control_plane.get_approval(record.approval_id).intent_id == original.po_id


def test_draft_initial_save_failure_retry_reuses_approval():
    svc = service()
    attempts = []
    with fail_first_save(svc.draft_repo, attempts):
        with pytest.raises(OSError, match="Initial save failed"):
            svc.run_replenishment(**RUN)
        assert svc.draft_repo.get_by_idempotency_key("draft") is None
        peer = replace(svc)
        changed_rule = replace(svc.rule_repo.get_rule("A"), unit_cost=Money(2100, "CNY"))
        changed = replace(peer, rule_repo=InMemoryRuleRepository({"A": changed_rule}))
        with patch.object(ControlPlane, "evaluate") as evaluate:
            with pytest.raises(PurchaseOrderConflictError):
                peer.create_purchase_order(**(DRAFT_ORDER | {"qty": 241}))
            stopped = changed.run_replenishment(**RUN)
            assert stopped.decision.status is ReplenishmentStatus.STOP
            assert stopped.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
            recovered = peer.run_replenishment(**RUN)
            assert (
                svc.run_replenishment(**RUN).control_plane_decision
                is recovered.control_plane_decision
            )
            evaluate.assert_not_called()
    original, retry = attempts
    assert original is retry is svc.draft_repo.get_by_idempotency_key("draft")
    assert recovered.control_plane_decision is original.control_plane_decision
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == recovered.control_plane_decision.approval_id
    assert svc.control_plane.get_approval(record.approval_id).state is ApprovalState.PENDING


@pytest.mark.parametrize("pending", [False, True])
def test_existing_po_changed_sku_without_sales_returns_idempotency_conflict(pending):
    svc = service()
    if pending:
        with fail_first_save(svc.po_repo, []), pytest.raises(OSError, match="Initial save failed"):
            svc.create_purchase_order(**DRAFT_ORDER)
    else:
        svc.create_purchase_order(**DRAFT_ORDER)
    peer = replace(svc)
    with (
        patch.object(peer.sales_repo, "get_sales_windows") as sales,
        patch.object(ControlPlane, "evaluate") as evaluate,
    ):
        result = peer.run_replenishment(**(RUN | {"sku_key": "missing"}))
        sales.assert_not_called()
        evaluate.assert_not_called()
    assert result.decision.status is ReplenishmentStatus.STOP
    assert result.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert result.decision.calculation is None and result.control_plane_decision is None
    assert svc.draft_repo.get_by_idempotency_key("draft") is None
    assert len(svc.control_plane.ledger) == 1
    assert peer.create_purchase_order(**DRAFT_ORDER).po.sku_key == "A"
    assert len(svc.control_plane.ledger) == 1


def test_pending_draft_save_retry_after_policy_change_does_not_orphan_approval():
    svc = service()
    attempts = []
    with fail_first_save(svc.draft_repo, attempts):
        with pytest.raises(OSError, match="Initial save failed"):
            svc.run_replenishment(**RUN)
        original = attempts[0]
        routing = original.control_plane_decision
        assert routing.approval_id is not None
        assert svc.draft_repo.get_by_idempotency_key("draft") is None
        svc.policy_registry.register(PolicyVersion("v2", autonomy_level=AutonomyLevel.SEMI_AUTO))
        svc.policy_registry.activate("v2")
        with patch.object(ControlPlane, "evaluate") as evaluate:
            result = replace(svc).run_replenishment(**RUN)
            retry = replace(svc).run_replenishment(**RUN)
            assert retry.control_plane_decision is routing
            evaluate.assert_not_called()
    assert len(attempts) == 2
    assert attempts[1] is original is svc.draft_repo.get_by_idempotency_key("draft")
    assert result.decision.reused_draft
    assert result.control_plane_decision is routing
    assert result.decision.approval_route is ApprovalRoute.APPROVAL
    (record,) = svc.control_plane.ledger.query()
    assert record.approval_id == routing.approval_id
    assert svc.control_plane.get_approval(record.approval_id).state is ApprovalState.PENDING


def test_pending_draft_is_saved_before_stricter_approval():
    svc = service()
    attempts = []
    evaluate = ControlPlane.evaluate

    def check_saved(plane, intent, **kwargs):
        assert svc.draft_repo.get_by_idempotency_key("draft") is attempts[0]
        return evaluate(plane, intent, **kwargs)

    with fail_first_save(svc.draft_repo, attempts):
        with pytest.raises(OSError, match="Initial save failed"):
            svc.run_replenishment(**RUN)
        svc.policy_registry.register(PolicyVersion("strict", Decimal(100), Decimal(200)))
        svc.policy_registry.activate("strict")
        with patch.object(ControlPlane, "evaluate", check_saved):
            result = replace(svc).run_replenishment(**RUN)

    original, restored, updated = attempts
    assert original is restored
    assert updated is svc.draft_repo.get_by_idempotency_key("draft")
    assert updated.control_plane_decision is result.control_plane_decision
    assert updated.approval_route is ApprovalRoute.MULTI_APPROVAL
    first, second = svc.control_plane.ledger.query()
    assert first.idempotency_key == second.idempotency_key == "draft"
    assert first.approval_id == original.control_plane_decision.approval_id
    assert second.approval_id == updated.control_plane_decision.approval_id
    assert first.approval_id != second.approval_id
    assert svc.control_plane.get_approval(first.approval_id).state is ApprovalState.PENDING


def test_shared_repository_replays_confirmed_order_without_new_approval():
    svc = service()
    po = svc.create_purchase_order(**REQUEST, actor_role=Role.BUYER).po
    svc.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    done = svc.execute_purchase_order(po.po_id, Role.PLANNER)
    assert done.status is PurchaseOrderStatus.CONFIRMED
    before = svc.control_plane.ledger.query()
    peer = replace(svc)
    with patch.object(peer.erp_port, "create_purchase_order") as submit:
        replay = peer.create_purchase_order(**REQUEST, actor_role=Role.BUYER)
        assert replay.po is done
        submit.assert_not_called()
    assert svc.control_plane.ledger.query() == before
