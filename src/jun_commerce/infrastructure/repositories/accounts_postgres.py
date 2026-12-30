"""Account operations share one connection and transaction per use case."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import LiteralString

import psycopg
from pydantic import SecretStr

from jun_commerce.config import AccountSettings
from jun_commerce.domain.shared.accounts import (
    Account,
    AccountAlreadyExistsError,
    AccountAuditEntry,
    AccountNotFoundError,
    AccountSession,
    AccountStorageError,
    AccountType,
    AccountWork,
    FeatureCode,
    LoginAttempts,
    validate_new_password,
)
from jun_commerce.domain.shared.control_plane import Role

from .accounts_golden import golden_accounts
from .accounts_memory import ScryptPasswordHasher
from .postgres_store import Row, open_postgres_connection

_FIELDS: LiteralString = (
    "account_id,username,display_name,account_type,password_hash,is_active,"
    "granted_features,approver_roles,created_at,updated_at"
)
_INSERT: LiteralString = (
    "INSERT INTO accounts (" + _FIELDS + ") VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
)


def _values(a: Account) -> Row:
    return (
        a.account_id,
        a.username,
        a.display_name,
        a.account_type.value,
        a.password_hash,
        a.is_active,
        sorted(f.value for f in a.granted_features),
        sorted(r.value for r in a.approver_roles),
        a.created_at,
        a.updated_at,
    )


def _account(row: Row) -> Account:
    return Account(
        row[0],
        row[1],
        row[2],
        AccountType(row[3]),
        row[4],
        row[5],
        frozenset(map(FeatureCode, row[6])),
        row[8],
        row[9],
        frozenset(map(Role, row[7])),
    )


class PostgresAccountRepository:
    def __init__(self, db: psycopg.Connection[Row], write: bool) -> None:
        self.db = db
        self.lock: LiteralString = " FOR UPDATE" if write else ""

    def get(self, account_id: str) -> Account:
        row = self.db.execute(
            "SELECT " + _FIELDS + " FROM accounts WHERE account_id=%s" + self.lock, (account_id,)
        ).fetchone()
        if not row:
            raise AccountNotFoundError
        return _account(row)

    def by_username(self, username: str) -> Account | None:
        row = self.db.execute(
            "SELECT " + _FIELDS + " FROM accounts WHERE username=%s" + self.lock, (username,)
        ).fetchone()
        return _account(row) if row else None

    def list_accounts(self) -> tuple[Account, ...]:
        rows = self.db.execute("SELECT " + _FIELDS + " FROM accounts ORDER BY created_at,username")
        return tuple(map(_account, rows))

    def save(self, account: Account, entry: AccountAuditEntry) -> None:
        if entry.action == "create":
            try:
                self.db.execute(_INSERT, _values(account))
            except psycopg.errors.UniqueViolation:
                raise AccountAlreadyExistsError from None
        else:
            values = _values(account)
            updated = self.db.execute(
                """UPDATE accounts SET password_hash=%s, is_active=%s, granted_features=%s,
                   approver_roles=%s, updated_at=%s WHERE account_id=%s""",
                (*values[4:8], account.updated_at, account.account_id),
            )
            if updated.rowcount != 1:
                raise AccountNotFoundError
        self.db.execute(
            """INSERT INTO account_audit_entries
            (entry_id,actor_account_id,target_account_id,action,detail,created_at)
            VALUES (%s,%s,%s,%s,%s,%s)""",
            (
                entry.entry_id,
                entry.actor_account_id,
                entry.target_account_id,
                entry.action,
                entry.detail,
                entry.created_at,
            ),
        )

    def audit_entries(self) -> tuple[AccountAuditEntry, ...]:
        rows = self.db.execute(
            """SELECT entry_id,actor_account_id,target_account_id,action,detail,created_at
            FROM account_audit_entries ORDER BY created_at DESC,entry_id DESC"""
        )
        return tuple(AccountAuditEntry(*r) for r in rows)


class PostgresSessionRepository:
    def __init__(self, db: psycopg.Connection[Row], audience: str) -> None:
        self.db = db
        self.audience = audience

    def save(self, session: AccountSession) -> None:
        self.db.execute(
            """INSERT INTO account_sessions(token_hash,account_id,audience,expires_at)
            VALUES (%s,%s,%s,%s)""",
            (session.token_hash, session.account_id, self.audience, session.expires_at),
        )

    def get(self, token_hash: str) -> AccountSession | None:
        row = self.db.execute(
            """SELECT token_hash,account_id,expires_at,revoked FROM account_sessions
            WHERE token_hash=%s AND audience=%s""",
            (token_hash, self.audience),
        ).fetchone()
        return AccountSession(*row) if row else None

    def revoke(self, token_hash: str) -> None:
        self.db.execute(
            "UPDATE account_sessions SET revoked=true WHERE token_hash=%s AND audience=%s",
            (token_hash, self.audience),
        )

    def revoke_all(self, account_id: str, *, keep: str | None = None) -> None:
        self.db.execute(
            """UPDATE account_sessions SET revoked=true
            WHERE account_id=%s AND NOT revoked AND token_hash IS DISTINCT FROM %s""",
            (account_id, keep),
        )


class PostgresLoginAttempts:
    def __init__(self, db: psycopg.Connection[Row]) -> None:
        self.db = db

    def load(self, key: str) -> LoginAttempts:
        # Unknown names have no account row to lock. Serialize their first failure too.
        self.db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 1))", (key,))
        row = self.db.execute(
            "SELECT failures,locked_until FROM account_login_attempts WHERE username_digest=%s",
            (key,),
        ).fetchone()
        return LoginAttempts(tuple(row[0]), row[1]) if row else LoginAttempts()

    def record(self, key: str, state: LoginAttempts) -> None:
        self.db.execute(
            """INSERT INTO account_login_attempts(username_digest,failures,locked_until)
            VALUES (%s,%s,%s) ON CONFLICT(username_digest) DO UPDATE SET
            failures=excluded.failures, locked_until=excluded.locked_until""",
            (key, list(state.failures), state.locked_until),
        )

    def clear(self, key: str) -> None:
        self.db.execute("DELETE FROM account_login_attempts WHERE username_digest=%s", (key,))


class PostgresAccountWork:
    def __init__(self, url: SecretStr, audience: str) -> None:
        self.url = url
        self.audience = audience

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[AccountWork]:
        try:
            db = open_postgres_connection(self.url.get_secret_value())
        except RuntimeError:
            raise AccountStorageError from None
        try:
            with db:
                if not write:
                    db.set_read_only(True)
                    db.set_isolation_level(psycopg.IsolationLevel.REPEATABLE_READ)
                yield AccountWork(
                    PostgresAccountRepository(db, write),
                    PostgresSessionRepository(db, self.audience),
                    PostgresLoginAttempts(db),
                )
        except psycopg.Error:
            raise AccountStorageError from None


def assert_no_active_demo_accounts(url: SecretStr) -> None:
    demo = golden_accounts()
    hasher = ScryptPasswordHasher()
    try:
        with open_postgres_connection(url.get_secret_value()) as db:
            db.set_read_only(True)
            rows = db.execute(
                "SELECT account_id, username, account_type, password_hash, is_active "
                "FROM accounts WHERE account_id = ANY(%s) OR username = ANY(%s)",
                ([a.account_id for a in demo], [a.username for a in demo]),
            )
            for _, username, kind, digest, active in rows:
                if active is not True:
                    continue
                if kind == AccountType.BUSINESS.value:
                    raise ValueError("Disable demo accounts before enabling HTTP ERP")
                if hasher.verify(f"{username}-demo", digest):
                    raise ValueError("Rotate default demo passwords before enabling HTTP ERP")
    except (RuntimeError, psycopg.Error):
        raise AccountStorageError from None


def _seed(db: psycopg.Connection[Row], settings: AccountSettings) -> None:
    secrets = {
        AccountType.ADMIN: settings.admin_initial_password,
        AccountType.MAINTAINER: settings.maintainer_initial_password,
    }
    for account in golden_accounts():
        if not settings.seed_demo_accounts and account.account_type is AccountType.BUSINESS:
            continue
        existing = db.execute(
            "SELECT account_id,username,account_type FROM accounts "
            "WHERE account_id=%s OR username=%s",
            (account.account_id, account.username),
        ).fetchall()
        if existing:
            if existing != [(account.account_id, account.username, account.account_type.value)]:
                raise AccountStorageError
            continue
        initial = secrets.get(account.account_type)
        if initial is not None and initial.get_secret_value():
            password = initial.get_secret_value()
            validate_new_password(password)
            account = replace(account, password_hash=ScryptPasswordHasher().hash(password))
        elif not settings.seed_demo_accounts:
            raise AccountStorageError
        db.execute(_INSERT, _values(account))


SCHEMA_MIGRATIONS = (
    "001_init_schema.sql",
    "002_accounts_persistence.sql",
    "003_unified_persistence.sql",
    "004_account_session_audiences.sql",
    "005_knowledge_hnsw_index.sql",
    "006_runtime_config.sql",
)


def initialize_accounts(settings: AccountSettings, *, seed: bool = True) -> SecretStr:
    """Serialize concurrent bootstrap and keep schema and seeds in one transaction."""
    migrations = Path(__file__).resolve().parents[4] / "migrations"
    try:
        url = settings.required_database()
        with open_postgres_connection(url.get_secret_value()) as db:
            db.execute("SET LOCAL lock_timeout = '10s'")
            db.execute("SELECT pg_advisory_xact_lock(63782301, 2)")
            db.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
                filename TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
            for name in SCHEMA_MIGRATIONS:
                if db.execute(
                    "SELECT 1 FROM schema_migrations WHERE filename=%s", (name,)
                ).fetchone():
                    continue
                source = (migrations / name).read_text(encoding="utf8").strip()
                # The original script also runs standalone in the Docker entrypoint.
                if name == "001_init_schema.sql":
                    source = source.removeprefix("BEGIN;").removesuffix("COMMIT;")
                db.execute(psycopg.sql.SQL(source))
                db.execute("INSERT INTO schema_migrations(filename) VALUES (%s)", (name,))
            if seed:
                _seed(db, settings)
            db.execute("""SELECT a.password_hash, s.token_hash, s.audience, e.actor_account_id,
                          l.username_digest, l.failures, l.locked_until
                          FROM accounts a, account_sessions s, account_audit_entries e,
                          account_login_attempts l, runtime_config LIMIT 0""")
        return url
    except (RuntimeError, OSError, ValueError, psycopg.Error, AccountStorageError):
        raise AccountStorageError("Check DATABASE_URL and account initialization") from None
