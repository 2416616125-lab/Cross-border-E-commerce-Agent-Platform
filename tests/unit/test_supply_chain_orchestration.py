from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from unittest.mock import Mock, patch

import pytest

from jun_commerce.application import InMemoryCheckpointStore, SupplyChainService
from jun_commerce.domain.shared import (
    ControlPlane,
    Money,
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


def test_acc_016_approved_run_tracks_supplier_eta_and_replays_once(service):
    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(lambda _: service.run_end_to_end(**RUN), range(8)))
    pending = runs[0]
    assert runs == [pending] * 8
    assert pending.status is CheckpointStatus.PENDING_APPROVAL
    assert pending.selected_supplier_id == "SUP-B"
    assert "降缺货风险" in pending.supplier_rationale
    assert pending.po_id and pending.approval_id
    assert service.get_checkpoint(pending.run_id) == pending
    service.erp_port.create_purchase_order.assert_not_called()
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    service.supplier_catalog = None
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
    assert tracking.status == "in_transit"
    assert service.resume_run(done.run_id, actor_role=Role.PLANNER) == done
    assert service.run_end_to_end(**RUN) == done
    assert service.list_checkpoints() == (done,)
    service.erp_port.create_purchase_order.assert_called_once()
    for change in ({"quantity": 0}, {"lead_time_days": 0}, {"eta_date": DAY}):
        with pytest.raises(ValueError):
            replace(tracking, **change)


def test_resume_after_checkpoint_save_failure_reuses_confirmed_po(service):
    pending = service.run_end_to_end(**RUN)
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
    pending = service.run_end_to_end(**RUN)
    service.checkpoint_repo.save(replace(pending, supplier_lead_time_days=None))
    service.approve_purchase_order(pending.po_id, Role.APPROVER_MANAGER)
    done = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert done.arrival_tracking.eta_date == DAY + timedelta(days=10)


def test_rejected_approval_cannot_resume(service):
    pending = service.run_end_to_end(**RUN)
    service.reject_purchase_order(pending.po_id, Role.APPROVER_MANAGER, "拒绝")
    rejected = service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    assert rejected.status is CheckpointStatus.REJECTED
    assert service.get_checkpoint(pending.run_id) == rejected
    with pytest.raises(ValueError):
        service.resume_run(pending.run_id, actor_role=Role.PLANNER)
    service.erp_port.create_purchase_order.assert_not_called()


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"sku_key": "unknown"}, StopReason.MISSING_SALES),
        ({"budget_limit": Money(95000, "CNY")}, StopReason.BUDGET_CONFLICT),
        ({"candidates": []}, StopReason.NO_COMPLIANT_SUPPLIER),
    ],
)
def test_stopped_run_cannot_resume(service, changes, reason):
    stopped = service.run_end_to_end(**(RUN | changes))
    assert stopped.status is CheckpointStatus.STOPPED
    assert stopped.stop_reason is reason
    assert service.list_checkpoints() == (stopped,)
    assert service.po_repo.get_by_idempotency_key("request") is None
    with pytest.raises(ValueError):
        service.resume_run(stopped.run_id, actor_role=Role.PLANNER)
    service.erp_port.create_purchase_order.assert_not_called()


def test_noncompliant_candidates_override_catalog(service):
    case = next(case for case in load_supplier_cases() if case.id == "no_compliant_supplier")
    stopped = service.run_end_to_end(**RUN, candidates=case.candidates)
    assert stopped.status is CheckpointStatus.STOPPED
    assert stopped.stop_reason is StopReason.NO_COMPLIANT_SUPPLIER
    assert service.po_repo.get_by_idempotency_key("request") is None


def test_conflicting_requests_preserve_both_indexes(service):
    pending = service.run_end_to_end(**RUN)
    for change in ({"sku_key": "other"}, {"as_of": DAY + timedelta(days=1)}):
        with pytest.raises(ValueError, match="idempotency_conflict"):
            service.run_end_to_end(**(RUN | change))
    for change in ({"run_id": "other"}, {"idempotency_key": "other"}):
        with pytest.raises(ValueError, match="idempotency_conflict"):
            service.checkpoint_repo.save(replace(pending, **change))
    assert service.run_end_to_end(**RUN) == service.get_checkpoint(pending.run_id) == pending
    with pytest.raises(ValueError):
        service.resume_run("unknown", actor_role=Role.PLANNER)
