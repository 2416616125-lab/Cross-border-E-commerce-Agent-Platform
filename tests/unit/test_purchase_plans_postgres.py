from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.repositories import purchase_plans as stores
from jun_commerce.interfaces.api import purchase_plans as api
from jun_commerce.interfaces.api.deps import (
    build_default_container,
    build_procurement_v2_service_from_golden,
)


@pytest.fixture
def preview():
    return build_procurement_v2_service_from_golden().plan("30天 预算10万元 高利润 单位贡献利润")


def test_sqlite_preview_restart_owner_and_retention(tmp_path, preview):
    path = str(tmp_path / "plans.db")
    store = stores.SQLitePlanStore(path)
    try:
        store.save_preview("private", "b", preview)
        with store.transaction():
            for index in range(129):
                store.save_preview(str(index), "a", preview)
    finally:
        store.close()
    reopened = stores.SQLitePlanStore(path)
    try:
        assert reopened.get_preview("0", "a") is None
        assert reopened.get_preview("1", "a") == preview
        assert reopened.get_preview("128", "a") == preview
        assert reopened.get_preview("private", "a") is None
        assert reopened.get_preview("private", "b") == preview
    finally:
        reopened.close()


def test_nested_preview_transaction_and_rollback(preview):
    first, second = MagicMock(), MagicMock()
    store = stores.PostgresPlanStore("test")
    with patch.object(stores, "open_postgres_connection", side_effect=[first, second]) as connect:
        with store.transaction(), store.transaction():
            store.save_preview("token", "owner", preview)
            lock, insert, trim = first.execute.call_args_list
            assert lock.args == ("SELECT pg_advisory_xact_lock(63782301, 10)",)
            assert insert.args[1][:2] == ("token", "owner")
            assert "OFFSET 128" in trim.args[0] and trim.args[1] == ("owner",)
            first.execute.return_value.fetchone.return_value = (insert.args[1][2],)
            assert store.get_preview("token", "owner") == preview
            assert first.execute.call_args.args[1] == ("token", "owner")
            first.commit.assert_not_called()
        first.commit.assert_called_once()
        first.close.assert_called_once()
        with pytest.raises(ValueError), store.transaction():
            raise ValueError
        second.rollback.assert_called_once()
        second.close.assert_called_once()
        second.commit.assert_not_called()
        assert connect.call_count == 2


@pytest.mark.parametrize("path", [":memory:", "explicit.db"])
def test_explicit_sqlite_wins(monkeypatch, tmp_path, path):
    monkeypatch.setenv("DATABASE_URL", "test")
    monkeypatch.setenv(
        "JUN_COMMERCE_PROCUREMENT_DB", path if path == ":memory:" else str(tmp_path / path)
    )
    with patch.object(stores, "open_postgres_connection") as connect:
        plans = api.plan_service(build_default_container())
        assert isinstance(plans.store, stores.SQLitePlanStore)
        plans.store.close()
        connect.assert_not_called()


@pytest.mark.parametrize("configured", [True, False])
def test_postgres_failure_never_falls_back(monkeypatch, configured):
    monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB")
    container = build_default_container()
    if configured:
        container.settings = container.settings.model_copy(
            update={"database_url": SecretStr("test")}
        )
    with (
        patch.object(api, "AccountSettings") as settings,
        patch.object(
            stores, "open_postgres_connection", side_effect=RuntimeError("offline")
        ) as connect,
    ):
        settings.return_value.database_url = None if configured else SecretStr("test")
        with pytest.raises(RuntimeError, match="offline"):
            api.plan_service(container, workbench=True)
        connect.assert_called_once_with("test")


def test_no_database_offline(monkeypatch):
    monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB")
    with patch.object(api, "AccountSettings") as settings:
        settings.return_value.database_url = None
        plans = api.plan_service(build_default_container())
        assert isinstance(plans.store, stores.SQLitePlanStore)
        plans.store.close()


def test_standalone_sqlite_shared_replay_and_release(tmp_path, monkeypatch):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "purchase.db"))
    container = build_default_container()
    left = api.plan_service(container)
    right = api.plan_service(build_default_container())
    case = next(iter(container.supply_cases.values()))
    try:
        with left.replenishing(case.sku, "single") as orders:
            draft = case.service.run_end_to_end(
                case.sku,
                case.as_of,
                actor_role=Role.PLANNER,
                idempotency_key="single",
                open_purchases=orders,
            )
        assert not right.open_purchases()
        assert right.store.last_approval_sequence() == int(
            draft.approval_id.removeprefix("approval-")
        )
        with right.tracking(None, approval_id=draft.approval_id, action="批准"):
            right.service.control_plane.approve_request(draft.approval_id, Role.APPROVER_MANAGER)
        with left.tracking(None, run_id=draft.run_id, action="执行"):
            po = left.service.resume_run(draft.run_id, actor_role=Role.PLANNER)
        assert po.po_id and po.approval_id
        assert right.store.last_approval_sequence() == int(po.approval_id.removeprefix("approval-"))
        assert len(right.open_purchases()[case.sku]) == 1
        with right.tracking(None, approval_id=po.approval_id, action="驳回"):
            right.service.reject_purchase_order(po.po_id, Role.APPROVER_MANAGER, "复核")
        assert not left.open_purchases()
        left.sync()
        left.sync()
        assert len(left.store.standalone_executions()) == 1
        assert len(left.service.control_plane.ledger.query(object_ref=po.po_id)) == 1
    finally:
        left.store.close()
        right.store.close()


def test_commit_failure_restores_draft_and_sequence():
    container = build_default_container()
    plans = api.plan_service(container, use_environment=False)
    real_transaction = plans.store.transaction
    case = next(iter(container.supply_cases.values()))
    key = "rollback"
    plane = plans.service.control_plane
    sequence = plane.ledger.next_sequence

    @contextmanager
    def failed_commit():
        with real_transaction():
            with patch.object(plans.store, "transaction", real_transaction):
                yield
            raise RuntimeError("commit failed")

    def start():
        with plans.replenishing(case.sku, key) as orders:
            return case.service.run_end_to_end(
                case.sku,
                case.as_of,
                actor_role=Role.PLANNER,
                idempotency_key=key,
                open_purchases=orders,
            )

    try:
        with (
            patch.object(plans.store, "transaction", failed_commit),
            pytest.raises(RuntimeError, match="commit failed"),
        ):
            start()
        assert plans.store.standalone_executions() == []
        assert plane.ledger.next_sequence == sequence
        assert not plans.service.list_checkpoints()
        assert plans.service.draft_repo.get_by_idempotency_key(key) is None
        with pytest.raises(KeyError):
            plane.get_approval(f"approval-{sequence}")
        draft = start()
        assert draft.approval_id == f"approval-{sequence}"
        with plans.tracking(None, approval_id=draft.approval_id, action="批准"):
            plane.approve_request(draft.approval_id, Role.APPROVER_MANAGER)
        with (
            patch.object(plans.store, "transaction", failed_commit),
            pytest.raises(RuntimeError, match="commit failed"),
            plans.tracking(None, run_id=draft.run_id, action="执行"),
        ):
            plans.service.resume_run(draft.run_id, actor_role=Role.PLANNER)
        assert plans.service.get_checkpoint(draft.run_id) == draft
        assert plans.service.po_repo.get_by_idempotency_key(key) is None
        assert plane.get_approval(draft.approval_id).state.value == "approved"
        with plans.tracking(None, run_id=draft.run_id, action="执行"):
            po = plans.service.resume_run(draft.run_id, actor_role=Role.PLANNER)
            assert po.po_id
        with plans.tracking(None, approval_id=po.approval_id, action="批准"):
            plans.service.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
        erp = plans.service.erp_port
        assert erp.snapshot_state() == (0, {})
        with (
            patch.object(plans.store, "transaction", failed_commit),
            pytest.raises(RuntimeError, match="commit failed"),
            plans.tracking(None, run_id=po.run_id, action="执行"),
        ):
            done = plans.service.resume_run(po.run_id, actor_role=Role.PLANNER)
            assert done.erp_po_no == "PO-2026-0001"
            assert erp.snapshot_state()[0] == 1
        assert erp.snapshot_state() == (0, {})
        assert plans.service.get_checkpoint(po.run_id) == po
        assert not plans.service.po_repo.get(po.po_id).erp_submission_attempted
        assert plane.get_approval(po.approval_id).state.value == "approved"
        with plans.tracking(None, run_id=po.run_id, action="执行"):
            assert (
                plans.service.resume_run(po.run_id, actor_role=Role.PLANNER).erp_po_no
                == "PO-2026-0001"
            )
    finally:
        plans.store.close()


def test_replenish_ticket_without_workflow_can_be_rejected_on_other_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(tmp_path / "draft.db"))
    container = build_default_container()
    left = api.plan_service(container)
    right = api.plan_service(build_default_container())
    case = next(iter(container.supply_cases.values()))
    try:
        with left.replenishing(case.sku, None) as orders:
            outcome = case.service.run_replenishment(
                sku_key=case.sku,
                as_of=case.as_of,
                actor_role=Role.PLANNER,
                idempotency_key="no-run",
                open_purchases=orders,
            )
        ticket = outcome.control_plane_decision.approval_id
        assert ticket and not right.open_purchases()
        with right.tracking(None, approval_id=ticket, action="驳回"):
            right.service.control_plane.reject_request(ticket, Role.APPROVER_MANAGER, "stop")
        left.sync()
        assert left.service.control_plane.get_approval(ticket).state.value == "rejected"
        assert not right.service.list_checkpoints()
    finally:
        left.store.close()
        right.store.close()
