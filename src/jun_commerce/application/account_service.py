import secrets
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from threading import Lock
from uuid import uuid4

from jun_commerce.domain.shared.accounts import (
    Account,
    AccountAuditEntry,
    AccountDisabledError,
    AccountRepositoryPort,
    AccountSession,
    AccountType,
    FeatureCode,
    InvalidCredentialsError,
    PasswordHasherPort,
    SessionRepositoryPort,
    require_account_type,
)
from jun_commerce.domain.shared.control_plane import PermissionDenied, Role


def _now() -> datetime:
    return datetime.now(UTC)


def _token_hash(token: str) -> str:
    return sha256(token.encode()).hexdigest()


class AccountService:
    def __init__(
        self,
        accounts: AccountRepositoryPort,
        sessions: SessionRepositoryPort,
        hasher: PasswordHasherPort,
        *,
        session_ttl: timedelta = timedelta(hours=8),
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self._accounts = accounts
        self._sessions = sessions
        self._hasher = hasher
        self._ttl = session_ttl
        self._clock = clock
        # Serialize issuance with disable and read-modify-write operations.
        self._lock = Lock()

    def login(self, username: str, password: str) -> tuple[str, Account]:
        candidate = self._accounts.by_username(username.strip())
        if not candidate or not self._hasher.verify(password, candidate.password_hash):
            raise InvalidCredentialsError
        with self._lock:
            account = self._accounts.get(candidate.account_id)
            if not account.is_active:
                raise AccountDisabledError
            token = secrets.token_urlsafe(32)
            self._sessions.save(
                AccountSession(_token_hash(token), account.account_id, self._clock() + self._ttl)
            )
            return token, account

    def logout(self, token: str) -> None:
        with self._lock:
            self._sessions.revoke(_token_hash(token))

    def authenticate_token(self, token: str) -> Account:
        with self._lock:
            session = self._sessions.get(_token_hash(token))
            if not session or session.revoked or session.expires_at <= self._clock():
                raise InvalidCredentialsError
            account = self._accounts.get(session.account_id)
            if not account.is_active:
                raise AccountDisabledError
            return account

    def list_accounts(self, actor: Account) -> tuple[Account, ...]:
        require_account_type(actor, AccountType.ADMIN)
        return self._accounts.list_accounts()

    def colleagues(self, actor: Account, feature: FeatureCode) -> tuple[str, ...]:
        """Only names of active co-workers eligible for assignment to the same job."""
        from jun_commerce.domain.shared.accounts import has_feature, require_feature

        require_feature(actor, feature)
        return tuple(
            sorted(a.username for a in self._accounts.list_accounts() if has_feature(a, feature))
        )

    def list_audit_entries(self, actor: Account) -> tuple[AccountAuditEntry, ...]:
        require_account_type(actor, AccountType.ADMIN)
        return self._accounts.audit_entries()

    def _save(self, actor: Account, target: Account, action: str) -> Account:
        features = ",".join(sorted(f.value for f in target.granted_features))
        roles = ",".join(sorted(r.value for r in target.approver_roles))
        entry = AccountAuditEntry(
            uuid4().hex,
            actor.account_id,
            target.account_id,
            action,
            f"active={target.is_active} features={features} roles={roles}",
            target.updated_at,
        )
        self._accounts.save(target, entry)
        return target

    def create_business_account(
        self,
        actor: Account,
        username: str,
        display_name: str,
        password: str,
        granted_features: frozenset[FeatureCode],
        approver_roles: frozenset[Role] = frozenset(),
    ) -> Account:
        require_account_type(actor, AccountType.ADMIN)
        digest = self._hasher.hash(password)
        with self._lock:
            now = self._clock()
            target = Account(
                uuid4().hex,
                username.strip(),
                display_name.strip(),
                AccountType.BUSINESS,
                digest,
                True,
                granted_features,
                now,
                now,
                approver_roles,
            )
            return self._save(actor, target, "create")

    def _business_target(self, actor: Account, account_id: str) -> Account:
        require_account_type(actor, AccountType.ADMIN)
        target = self._accounts.get(account_id)
        if target.account_type is not AccountType.BUSINESS:
            raise PermissionDenied("Business target required")
        return target

    def set_account_active(self, actor: Account, account_id: str, is_active: bool) -> Account:
        with self._lock:
            target = self._business_target(actor, account_id)
            if not is_active:
                self._sessions.revoke_all(account_id)
            return self._save(
                actor,
                replace(target, is_active=is_active, updated_at=self._clock()),
                "enable" if is_active else "disable",
            )

    def assign_features(
        self,
        actor: Account,
        account_id: str,
        granted_features: frozenset[FeatureCode],
        approver_roles: frozenset[Role] = frozenset(),
    ) -> Account:
        with self._lock:
            target = self._business_target(actor, account_id)
            return self._save(
                actor,
                replace(
                    target,
                    granted_features=granted_features,
                    approver_roles=approver_roles,
                    updated_at=self._clock(),
                ),
                "assign_features",
            )
