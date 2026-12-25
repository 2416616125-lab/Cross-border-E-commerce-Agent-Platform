from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from threading import Event
from unittest.mock import Mock, patch

import pytest

from jun_commerce.application import (
    InMemoryCheckpointStore,
    SupplyChainService,
    supply_chain_service,
)
from jun_commerce.domain.shared import (
    AutonomyLevel,
    ControlPlane,
    Money,
    PermissionDenied,
    PolicyRegistry,
    PolicyVersion,
    Role,
    StopReason,
)
from jun_commerce.domain.supply_chain import CheckpointStatus
from jun_commerce.domain.supply_chain.models import (
    InventorySnapshot,
    ReplenishmentRule,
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
from jun_commerce.infrastructure.repositories.supply_chain_golden import (
    InMemorySupplierCatalogRepository,
    load_supplier_cases,
)

DAY = date(2026, 1, 1)
SKU = "SKU-013"
RUN = dict(sku_key=SKU, as_of=DAY, actor_role=Role.PLANNER, idempotency_key="request")


@pytest.fixture
def service():
    registry = PolicyRegistry()
    registry.register(PolicyVersion("v1"))
    case = next(case for case in load_supplier_cases() if case.id == "ACC-013")
    rule = ReplenishmentRule(10, 0, 1, 1, Money(900, "CNY"), Money(200000, "CNY"))
    return SupplyChainService(
        InMemorySalesRepository({(SKU, DAY): [SalesWindow(1, 10)]}),
        InMemoryInventoryRepository({(SKU, DAY): InventorySnapshot(0, 0)}),
        InMemoryInTransitRepository({}),
        InMemoryRuleRepository({SKU: rule}),
        InMemoryDraftRepository(),
        InMemoryPurchaseOrderRepository(),
        Mock(wraps=ERPStubAdapter(["SUP-B"])),
        ControlPlane(registry),
        registry,
        InMemorySupplierCatalogRepository({SKU: case.candidates}),
        InMemoryCheckpointStore(),
    )


def submit_po(service, draft):
    assert draft.po_id is None and draft.approval_id
    assert service.po_repo.get_by_idempotency_key(draft.idempotency_key) is None
    with pytest.raises(PermissionDenied):
        service.resume_run(draft.run_id, actor_role=Role.PLANNER)
    service.control_plane.approve_request(draft.approval_id, Role.APPROVER_MANAGER)
    pending = service.resume_run(draft.run_id, actor_role=Role.PLANNER)
    assert pending.status is CheckpointStatus.PENDING_APPROVAL
    assert pending.po_id and pending.approval_id != draft.approval_id
    return pending


def test_acc_016_approved_run_tracks_supplier_eta_and_replays_once(service):
    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(lambda _: service.run_end_to_end(**RUN), range(8)))
    pending = runs[0]
    assert runs == [pending] * 8
    assert pending.status is CheckpointStatus.PENDING_APPROVAL
    assert pending.selected_supplier_id == "SUP-B"
    assert "降缺货风险" in pending.supplier_rationale
    service.supplier_catalog = None
    pending = submit_po(service, pending)
    assert service.get_checkpoint(pending.run_id) == pending
    service.erp_port.create_purchase_order.assert_not_called()
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    with ThreadPoolExecutor(max_workers=4) as pool:
        completed = list(
            pool.map(
                lambda _: service.resume_run(pending.run_id, actor_role=Role.PLANNER), range(8)
            )
        )
    done = completed[0]
    assert completed == [done] * 8
    assert done.status is CheckpointStatus.COMPLETED and done.erp_po_no
    tracking = done.arrival_tracking
    assert tracking.erp_po_no == done.erp_po_no and tracking.po_id == pending.po_id
    assert tracking.quantity == 100 and tracking.supplier_id == "SUP-B"
    assert tracking.order_date == DAY and tracking.lead_time_days == 5
    assert tracking.eta_date == DAY + timedelta(days=5)
    assert tracking.status == "scheduled"
    assert service.resume_run(done.run_id, actor_role=Role.PLANNER) == done
    assert service.run_end_to_end(**RUN) == done
    assert service.list_checkpoints() == (done,)
    assert_terminal_replay(service, done)
    arrived = service.resume_run(done.run_id, actor_role=Role.PLANNER, as_of=tracking.eta_date)
    assert arrived.arrival_tracking.status == "arrived"
    assert service.get_checkpoint(done.run_id) == arrived
    assert service.resume_run(done.run_id, actor_role=Role.PLANNER) == arrived
    service.erp_port.create_purchase_order.assert_called_once()
    for change in ({"quantity": 0}, {"lead_time_days": 0}, {"eta_date": DAY}):
        with pytest.raises(ValueError):
            replace(tracking, **change)


def test_resume_after_checkpoint_save_failure_reuses_confirmed_po(service):
    pending = submit_po(service, service.run_end_to_end(**RUN))
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    with patch.object(service.checkpoint_repo, "save", side_effect=OSError), pytest.raises(OSError):
        service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert service.get_checkpoint(pending.run_id) == pending
    confirmed = service.po_repo.get(pending.po_id)
    done = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert done.status is CheckpointStatus.COMPLETED
    assert done.erp_po_no == confirmed.erp_receipt.po_number
    service.erp_port.create_purchase_order.assert_called_once()


def test_legacy_checkpoint_falls_back_to_rule_lead_time(service):
    pending = submit_po(service, service.run_end_to_end(**RUN))
    service.checkpoint_repo.save(replace(pending, supplier_lead_time_days=None))
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    done = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert done.arrival_tracking.eta_date == DAY + timedelta(days=10)


def test_rejected_approval_cannot_resume(service):
    pending = submit_po(service, service.run_end_to_end(**RUN))
    service.reject_purchase_order(pending.po_id, Role.APPROVER_MANAGER, "拒绝")
    rejected = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert rejected.status is CheckpointStatus.REJECTED
    assert service.get_checkpoint(pending.run_id) == rejected
    assert_terminal_replay(service, rejected)
    with pytest.raises(ValueError):
        service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    service.erp_port.create_purchase_order.assert_not_called()


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"sku_key": "unknown"}, StopReason.MISSING_SALES),
        ({"budget_limit": Money(89999, "CNY")}, StopReason.BUDGET_CONFLICT),
        ({"budget_limit": Money(95000, "USD")}, StopReason.MISSING_FX),
        ({"budget_limit": Money(95000, "CNY")}, StopReason.BUDGET_CONFLICT),
        ({"candidates": []}, StopReason.NO_COMPLIANT_SUPPLIER),
    ],
)
def test_stopped_run_cannot_resume(service, changes, reason):
    stopped = service.run_end_to_end(**(RUN | changes))
    assert stopped.status is CheckpointStatus.STOPPED
    assert stopped.stop_reason is reason
    assert stopped.suggested_qty == (None if reason is StopReason.MISSING_SALES else 100)
    ledger = service.control_plane.ledger.query()
    approvals = set(service.control_plane._approvals)
    with patch.object(service.draft_repo, "save") as save:
        assert service.run_end_to_end(**(RUN | changes)) == stopped
        assert service.run_end_to_end(**RUN).stop_reason is StopReason.IDEMPOTENCY_CONFLICT
        replay = service.run_replenishment(**RUN)
        assert replay.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
        save.assert_not_called()
    assert service.control_plane.ledger.query() == ledger
    assert set(service.control_plane._approvals) == approvals
    assert service.list_checkpoints() == (stopped,)
    assert service.po_repo.get_by_idempotency_key("request") is None
    with pytest.raises(ValueError):
        service.resume_run(stopped.run_id, actor_role=Role.PLANNER)
    service.erp_port.create_purchase_order.assert_not_called()


def test_stopped_replay_distinguishes_reason_and_quantity(service):
    stopped = service.run_end_to_end(**RUN, candidates=[])
    assert stopped.suggested_qty == 100
    for limit in (Money(89999, "CNY"), Money(95000, "CNY"), Money(95000, "USD")):
        changed = service.run_end_to_end(**RUN, budget_limit=limit)
        assert changed.suggested_qty == 100
        assert changed.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    for stock, qty in ((-1, None), (100, 0), (1, 99)):
        service.inventory_repo = InMemoryInventoryRepository(
            {(SKU, DAY): InventorySnapshot(stock, 0)}
        )
        changed = service.run_end_to_end(**RUN, candidates=[])
        assert changed.suggested_qty == qty
        assert changed.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert service.list_checkpoints() == (stopped,)


def test_cross_entry_waits_for_first_checkpoint(service):
    saving, release, waiting = Event(), Event(), Event()
    save = service.checkpoint_repo.save
    key_lock = supply_chain_service._key_lock

    def pause(checkpoint):
        saving.set()
        assert release.wait(5)
        save(checkpoint)

    def observe(owner, key):
        lock = key_lock(owner, key)
        if owner is service.checkpoint_repo and key == "request":
            assert lock.locked()
            waiting.set()
        return lock

    with (
        ThreadPoolExecutor(max_workers=3) as pool,
        patch.object(service.checkpoint_repo, "save", side_effect=pause),
    ):
        first = pool.submit(service.run_end_to_end, **RUN)
        try:
            assert saving.wait(5)
            service.policy_registry.register(PolicyVersion("v2"))
            service.policy_registry.activate("v2")
            with patch.object(supply_chain_service, "_key_lock", side_effect=observe):
                second = pool.submit(replace(service).run_replenishment, **RUN)
                assert waiting.wait(2)
                other = pool.submit(
                    service.run_replenishment,
                    **(RUN | {"idempotency_key": "other", "sku_key": "missing"}),
                )
                assert other.result(timeout=2).decision.stop_reason is StopReason.MISSING_SALES
                assert not second.done()
        finally:
            release.set()
        draft = first.result(timeout=3)
        replay = second.result(timeout=3)
    assert replay.control_plane_decision.approval_id == draft.approval_id
    assert replay.control_plane_decision.policy_version == "v1"
    assert set(service.control_plane._approvals) == {draft.approval_id}
    assert len(service.control_plane.ledger) == 1
    pending = submit_po(service, draft)
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    assert service.resume_run(draft.run_id, actor_role=Role.PLANNER).erp_po_no
    service.erp_port.create_purchase_order.assert_called_once()


def assert_terminal_replay(service, checkpoint):
    service.policy_registry.register(PolicyVersion("terminal"))
    service.policy_registry.activate("terminal")
    draft = service.draft_repo.get_by_idempotency_key("request")
    ledger = service.control_plane.ledger.query()
    approvals = set(service.control_plane._approvals)
    with (
        patch.object(service.draft_repo, "save") as save,
        patch.object(service.po_repo, "save") as order,
    ):
        replay = service.run_replenishment(**RUN)
        assert replay.decision.reused_draft
        assert replay.control_plane_decision == draft.control_plane_decision
        save.assert_not_called()
        order.assert_not_called()
    assert service.get_checkpoint(checkpoint.run_id) == checkpoint
    assert service.control_plane.ledger.query() == ledger
    assert set(service.control_plane._approvals) == approvals


def test_noncompliant_candidates_override_catalog(service):
    case = next(case for case in load_supplier_cases() if case.id == "no_compliant_supplier")
    stopped = service.run_end_to_end(**RUN, candidates=case.candidates)
    assert stopped.status is CheckpointStatus.STOPPED
    assert stopped.stop_reason is StopReason.NO_COMPLIANT_SUPPLIER
    assert service.po_repo.get_by_idempotency_key("request") is None


def test_policy_change_replay_preserves_draft_approval_and_resume(service):
    original = service.run_end_to_end(**RUN)
    assert original.status is CheckpointStatus.PENDING_APPROVAL
    plane = service.control_plane
    ledger_size = len(plane.ledger)
    service.policy_registry.register(PolicyVersion("v2"))
    service.policy_registry.activate("v2")

    assert service.run_end_to_end(**RUN) == original
    draft = service.draft_repo.get_by_idempotency_key(original.idempotency_key)
    assert draft.control_plane_decision.approval_id == original.approval_id
    assert set(plane._approvals) == {original.approval_id}
    assert len(plane.ledger) == ledger_size

    pending = submit_po(service, original)
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    done = service.resume_run(original.run_id, actor_role=Role.PLANNER)
    assert done.status is CheckpointStatus.COMPLETED and done.erp_po_no
    service.erp_port.create_purchase_order.assert_called_once()


def test_replay_recalculates_quantity_before_returning_checkpoint(service):
    original = service.run_end_to_end(**RUN)
    changed = replace(
        service, sales_repo=InMemorySalesRepository({(SKU, DAY): [SalesWindow(1, 11)]})
    )
    stopped = changed.run_end_to_end(**RUN)
    assert stopped.status is CheckpointStatus.STOPPED
    assert stopped.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert stopped.suggested_qty == 110
    assert changed.run_replenishment(**RUN).decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    assert service.run_end_to_end(**RUN) == original
    assert service.list_checkpoints() == (original,)


def test_automatic_draft_only_requires_po_approval(service):
    service.policy_registry.register(PolicyVersion("auto", autonomy_level=AutonomyLevel.AUTONOMOUS))
    service.policy_registry.activate("auto")
    pending = service.run_end_to_end(**RUN)
    assert pending.po_id and pending.approval_id
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    done = service.resume_run(
        pending.run_id, actor_role=Role.PLANNER, as_of=DAY + timedelta(days=6)
    )
    assert done.arrival_tracking.status == "arrived"
    service.erp_port.create_purchase_order.assert_called_once()


def test_erp_rejection_survives_checkpoint_retry(service):
    pending = submit_po(service, service.run_end_to_end(**RUN))
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    service.erp_port = Mock(wraps=ERPStubAdapter([]))
    with patch.object(service.checkpoint_repo, "save", side_effect=OSError), pytest.raises(OSError):
        service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    failed = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert failed.status is CheckpointStatus.FAILED
    assert failed.detail == "Unknown supplier" and failed.erp_po_no is None
    assert service.get_checkpoint(pending.run_id) == failed
    assert_terminal_replay(service, failed)
    service.erp_port.create_purchase_order.assert_called_once()


def test_conflicting_requests_preserve_both_indexes(service):
    pending = service.run_end_to_end(**RUN)
    for change in ({"sku_key": "other"}, {"as_of": DAY + timedelta(days=1)}):
        stopped = service.run_end_to_end(**(RUN | change))
        assert stopped.status is CheckpointStatus.STOPPED
        assert stopped.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    next_day = DAY + timedelta(days=1)
    other_date = replace(
        service,
        sales_repo=InMemorySalesRepository({(SKU, next_day): [SalesWindow(1, 10)]}),
        inventory_repo=InMemoryInventoryRepository({(SKU, next_day): InventorySnapshot(0, 0)}),
    )
    replay = other_date.run_replenishment(**(RUN | {"as_of": next_day}))
    assert replay.decision.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    conflict = other_date.run_end_to_end(**(RUN | {"as_of": next_day}))
    assert conflict.status is CheckpointStatus.STOPPED
    assert conflict.stop_reason is StopReason.IDEMPOTENCY_CONFLICT
    for change in ({"run_id": "other"}, {"idempotency_key": "other"}):
        with pytest.raises(ValueError, match="idempotency_conflict"):
            service.checkpoint_repo.save(replace(pending, **change))
    assert service.run_end_to_end(**RUN) == service.get_checkpoint(pending.run_id) == pending
    with pytest.raises(ValueError):
        service.resume_run("unknown", actor_role=Role.PLANNER)
