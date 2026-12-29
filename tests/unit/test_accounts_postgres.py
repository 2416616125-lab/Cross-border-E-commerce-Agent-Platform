"""Deterministic policy checks and authentication entry points without a database."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from jun_commerce.application.account_service import AccountService
from jun_commerce.domain.shared.accounts import (
    AccountStorageError,
    InvalidCredentialsError,
    LoginThrottledError,
)
from jun_commerce.infrastructure.repositories.accounts_golden import load_golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import (
    InMemoryAccountWork,
    InMemorySessionRepository,
    ScryptPasswordHasher,
)
from jun_commerce.interfaces.api.app import create_app, create_service_app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient


@pytest.mark.parametrize("factory", [create_app, create_service_app, WorkbenchApiClient])
def test_real_factory_never_defaults_to_memory(factory, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("SERVICE_API_KEY", "dedicated-synthetic")
    with pytest.raises(AccountStorageError):
        factory()


def test_workbench_requires_startup_and_database(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    app = create_app(research_from_env=True)
    with pytest.raises(AccountStorageError), TestClient(app):
        pytest.fail("Application accepted missing database")
    client = TestClient(app)
    try:
        assert client.get("/health").status_code == 503
        assert client.post("/api/v1/auth/login", json={}).status_code == 503
    finally:
        client.close()


def test_rolling_window_retry_and_uniform_work():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    hasher = Mock(wraps=ScryptPasswordHasher())
    service = AccountService(
        InMemoryAccountWork(load_golden_accounts(), InMemorySessionRepository()),
        hasher,
        clock=lambda: now,
    )
    for name in ["unknown", "buyer_demo"]:
        with pytest.raises(InvalidCredentialsError):
            service.login(name, "invalid")
    assert hasher.verify.call_count == 2
    now += timedelta(minutes=15)
    for _ in range(4):
        with pytest.raises(InvalidCredentialsError):
            service.login(" buyer_demo ", "invalid")
    with pytest.raises(LoginThrottledError) as error:
        service.login("buyer_demo", "invalid")
    assert error.value.retry_after_seconds == 900
    now += timedelta(seconds=899, milliseconds=1)
    with pytest.raises(LoginThrottledError) as error:
        service.login("buyer_demo", "buyer_demo-demo")
    assert error.value.retry_after_seconds == 1
    now += timedelta(milliseconds=999)
    token, actor = service.login("buyer_demo", "buyer_demo-demo")
    assert service.authenticate_token(token) == actor


@pytest.mark.parametrize("name", ["admin", "maintainer", "cs_demo"])
def test_self_change_revalidates_token_and_rejects_invalid_passwords(name):
    repo = load_golden_accounts()
    sessions = InMemorySessionRepository()
    service = AccountService(InMemoryAccountWork(repo, sessions), ScryptPasswordHasher())
    old = name + "-demo"
    token, actor = service.login(name, old)
    foreign, _ = service.login("buyer_demo", "buyer_demo-demo")
    with pytest.raises(InvalidCredentialsError):
        service.change_password(actor, old, "new-secret", token=foreign)
    for value in ("1234567", "        ", old, "x" * 1025):
        with pytest.raises(ValueError):
            service.change_password(actor, old, value, token=token)
    assert not repo.audit_entries()
    with (
        patch.object(sessions, "revoke_all", side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        service.change_password(actor, old, "password2", token=token)
    assert repo.get(name) == actor and not repo.audit_entries()
    service.change_password(actor, old, "abcdefgh")
    with pytest.raises(InvalidCredentialsError):
        service.authenticate_token(token)
    assert service.login(name, "abcdefgh")[1].account_id == name
