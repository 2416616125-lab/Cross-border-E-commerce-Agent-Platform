"""Account durability and isolation in a dedicated PostgreSQL test schema."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import psycopg
import pytest
from pydantic import SecretStr

from jun_commerce.application.account_service import AccountService
from jun_commerce.config import AccountSettings
from jun_commerce.domain.shared.accounts import (
    AccountAlreadyExistsError,
    AccountStorageError,
    AccountType,
    AuthenticationError,
    InvalidCredentialsError,
    LoginThrottledError,
)
from jun_commerce.infrastructure.repositories.accounts_memory import ScryptPasswordHasher
from jun_commerce.infrastructure.repositories.accounts_postgres import (
    PostgresAccountWork,
    PostgresSessionRepository,
    initialize_accounts,
)

pytestmark = pytest.mark.usefixtures("account_database")


def service(audience="workbench"):
    url = AccountSettings().required_database()
    return AccountService(PostgresAccountWork(url, audience), ScryptPasswordHasher())


def together(*jobs):
    barrier = Barrier(len(jobs))

    def run(fn):
        barrier.wait(timeout=10)
        return fn()

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return list(pool.map(run, jobs))


def test_parallel_bootstrap_restart_replay_and_reset():
    settings = AccountSettings()

    def start():
        initialize_accounts(settings)

    together(start, start, start)
    left, right = service(), service()
    token, user = left.login("buyer_demo", "buyer_demo-demo")
    assert right.authenticate_token(token) == user
    with pytest.raises(InvalidCredentialsError):
        service("embedded").authenticate_token(token)
    old, _ = service("embedded").login("buyer_demo", "buyer_demo-demo")
    right.change_password(user, "buyer_demo-demo", "new-password1", token=token)
    start()
    assert service().authenticate_token(token).account_id == user.account_id
    with pytest.raises(InvalidCredentialsError):
        service("embedded").authenticate_token(old)
    with pytest.raises(InvalidCredentialsError):
        service().login("buyer_demo", "buyer_demo-demo")
    admin_token, admin = right.login("admin", "admin-demo")
    right.reset_password(admin, user.account_id, "new-password2", token=admin_token)
    with pytest.raises(InvalidCredentialsError):
        left.authenticate_token(token)
    assert service().login("buyer_demo", "new-password2")[1].is_active
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        assert db.execute("SELECT count(*) FROM schema_migrations").fetchone() == (6,)
        assert db.execute(
            "SELECT 1 FROM schema_migrations WHERE filename='003_unified_persistence.sql'"
        ).fetchone() == (1,)
        assert db.execute(
            "SELECT 1 FROM schema_migrations WHERE filename='004_account_session_audiences.sql'"
        ).fetchone() == (1,)
        assert db.execute(
            "SELECT 1 FROM schema_migrations WHERE filename='005_knowledge_hnsw_index.sql'"
        ).fetchone() == (1,)
        assert db.execute(
            "SELECT 1 FROM schema_migrations WHERE filename='006_runtime_config.sql'"
        ).fetchone() == (1,)
        assert db.execute(
            "SELECT 1 FROM pg_indexes WHERE schemaname=current_schema() "
            "AND indexname='rules_embedding_hnsw'"
        ).fetchone() == (1,)
        assert {
            "procurement_stock",
            "purchase_plans",
            "purchase_runs",
            "standalone_purchase_executions",
            "procurement_previews",
            "operations_events",
            "support_cases",
            "support_events",
            "support_orders",
            "research_history",
            "runtime_config",
        } <= {
            row[0]
            for row in db.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname=current_schema()"
            )
        }
        assert db.execute("SELECT count(*) FROM accounts WHERE username='admin'").fetchone() == (1,)
        rows = db.execute("SELECT token_hash FROM account_sessions").fetchall()
        assert rows and all(len(digest) == 64 and digest != token for (digest,) in rows)
        assert db.execute("SELECT count(*) FROM account_audit_entries").fetchone() == (2,)


def test_non_demo_mode_initial_passwords_conflict_and_no_overwrite():
    cfg = AccountSettings(seed_demo_accounts=False, admin_initial_password=SecretStr("first-pass"))
    with pytest.raises(AccountStorageError):
        initialize_accounts(cfg)
    cfg = cfg.model_copy(update={"maintainer_initial_password": SecretStr("maintain-test")})
    initialize_accounts(cfg)
    s = service()
    _, admin = s.login("admin", "first-pass")
    assert {a.account_type for a in s.list_accounts(admin)} == {
        AccountType.ADMIN,
        AccountType.MAINTAINER,
    }
    with pytest.raises(InvalidCredentialsError):
        s.login("ops_demo", "ops_demo-demo")
    s.change_password(admin, "first-pass", "replacement")
    initialize_accounts(cfg)
    assert service().login("admin", "replacement")[1].account_id == "admin"
    s.create_business_account(admin, "ops_demo", "unrelated", "strong-test", frozenset())
    with pytest.raises(AccountStorageError):
        initialize_accounts(AccountSettings())


def test_parallel_failures_persist_through_restart_and_reset():
    initialize_accounts(AccountSettings())
    workers = [service() for _ in range(5)]

    def reject(worker):
        def attempt():
            try:
                worker.login("ops_demo", "invalid")
            except LoginThrottledError:
                return 429
            except InvalidCredentialsError:
                return 401
            pytest.fail("Unexpected success")

        return attempt

    assert sorted(together(*(reject(w) for w in workers))) == [401, 401, 401, 401, 429]
    initialize_accounts(AccountSettings())
    with pytest.raises(LoginThrottledError):
        service().login("ops_demo", "ops_demo-demo")
    s = service()
    _, admin = s.login("admin", "admin-demo")
    s.reset_password(admin, "ops_demo", "reset-secret")
    assert service().login("ops_demo", "reset-secret")[1].is_active


def test_sql_error_after_password_and_audit_rolls_back_every_write():
    initialize_accounts(AccountSettings())
    s = service()
    token, user = s.login("cs_demo", "cs_demo-demo")
    _, admin = s.login("admin", "admin-demo")
    with (
        patch.object(
            PostgresSessionRepository,
            "revoke_all",
            side_effect=psycopg.OperationalError("private-marker"),
        ),
        pytest.raises(AccountStorageError) as exc,
    ):
        s.reset_password(admin, user.account_id, "fresh-password")
    assert "private-marker" not in str(exc.value)
    assert service().authenticate_token(token) == user
    assert service().login("cs_demo", "cs_demo-demo")[1] == user
    assert not service().list_audit_entries(admin)


def test_concurrent_changes_unique_create_and_reset_race():
    initialize_accounts(AccountSettings())
    s = service()
    _, admin = s.login("admin", "admin-demo")

    def create():
        try:
            return service().create_business_account(
                admin, "小陈", "小陈", "staff-initial", frozenset()
            )
        except AccountAlreadyExistsError:
            return None

    created = together(create, create)
    assert created.count(None) == 1
    user = next(a for a in created if a is not None)

    def rotate(password):
        def change():
            try:
                service().change_password(user, "staff-initial", password)
                return password
            except AuthenticationError:
                return None

        return change

    changes = together(rotate("first-alternative"), rotate("second-alternative"))
    assert changes.count(None) == 1
    password = next(p for p in changes if p is not None)

    def login():
        try:
            return service().login("小陈", password)[0]
        except InvalidCredentialsError:
            return None

    def reset():
        s.reset_password(admin, user.account_id, "new-reset")

    token, _ = together(login, reset)
    if token:
        with pytest.raises(InvalidCredentialsError):
            service().authenticate_token(token)
    assert service().login("小陈", "new-reset")[1].account_id == user.account_id
