from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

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
