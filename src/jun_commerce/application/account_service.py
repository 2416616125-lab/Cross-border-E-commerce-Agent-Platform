import secrets
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import uuid4

from jun_commerce.domain.shared.accounts import (
    Account,
    AccountAuditEntry,
    AccountDisabledError,
    AccountSession,
    AccountType,
    AccountUnitOfWork,
    AccountWork,
    AuthenticationError,
    FeatureCode,
    InvalidCredentialsError,
    LoginThrottledError,
    PasswordHasherPort,
    has_feature,
    require_account_type,
    require_feature,
    validate_new_password,
)
from jun_commerce.domain.shared.control_plane import PermissionDenied, Role


def _now() -> datetime:
    return datetime.now(UTC)


def _token_hash(token: str) -> str:
    return sha256(token.encode()).hexdigest()


class AccountOperationError(ValueError): ...


class AccountService:
    def __init__(
        self,
        work: AccountUnitOfWork,
        hasher: PasswordHasherPort,
        *,
        disallow_demo_identities: bool = False,
        demo_business_usernames: frozenset[str] = frozenset(),
        demo_all_usernames: frozenset[str] = frozenset(),
        session_ttl: timedelta = timedelta(hours=8),
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self._demo_business = demo_business_usernames if disallow_demo_identities else frozenset()
        self._demo_all = demo_all_usernames if disallow_demo_identities else frozenset()
        self._work = work
        self._hasher = hasher
        self._ttl = session_ttl
        self._clock = clock
        self._dummy = hasher.hash(secrets.token_urlsafe(24))

    def _default_password(self, account: Account, password: str) -> bool:
        return account.username in self._demo_all and password == f"{account.username}-demo"

    def _assert_identity_eligible(self, account: Account) -> None:
        if account.username in self._demo_business:
            raise AuthenticationError("Demo accounts are disabled while HTTP ERP is active")
        if account.username in self._demo_all and self._hasher.verify(
            f"{account.username}-demo", account.password_hash
        ):
            raise AuthenticationError(
                "Default demo password is not allowed while HTTP ERP is active"
            )

    def _check_password(
        self, tx: AccountWork, username: str, account: Account | None, password: str
    ) -> AuthenticationError | None:
        key = _token_hash(username)
        state = tx.attempts.load(key)
        now = self._clock()
        if seconds := state.retry_after(now):
            return LoginThrottledError(seconds)
        valid = self._hasher.verify(password, account.password_hash if account else self._dummy)
        error: AuthenticationError = InvalidCredentialsError()
        if valid and account and account.is_active:
            try:
                self._assert_identity_eligible(account)
            except AuthenticationError as exc:
                error = exc
            else:
                tx.attempts.clear(key)
                return None
        failed = state.failed(now)
        tx.attempts.record(key, failed)
        if seconds := failed.retry_after(now):
            return LoginThrottledError(seconds)
        return error

    def login(self, username: str, password: str) -> tuple[str, Account]:
        username = username.strip()
        if not username or "\x00" in username or len(username) > 128:
            raise InvalidCredentialsError
        with self._work.transaction() as tx:
            account = tx.accounts.by_username(username)
            error = self._check_password(tx, username, account, password)
            if error is None and account is not None:
                token = secrets.token_urlsafe(32)
                tx.sessions.save(
                    AccountSession(
                        _token_hash(token), account.account_id, self._clock() + self._ttl
                    )
                )
                return token, account
        # Commit the failed attempt before reporting a rejected credential.
        raise error or InvalidCredentialsError()

    def logout(self, token: str) -> None:
        with self._work.transaction() as tx:
            tx.sessions.revoke(_token_hash(token))

    def _session(self, tx: AccountWork, token: str) -> AccountSession:
        session = tx.sessions.get(_token_hash(token))
        if not session or session.revoked or session.expires_at <= self._clock():
            raise InvalidCredentialsError
        return session

    def authenticate_token(self, token: str) -> Account:
        with self._work.transaction(write=False) as tx:
            session = self._session(tx, token)
            account = tx.accounts.get(session.account_id)
            if not account.is_active:
                raise AccountDisabledError
            self._assert_identity_eligible(account)
            return account

    def _current(self, tx: AccountWork, actor: Account, token: str | None) -> Account:
        current = tx.accounts.get(actor.account_id)
        if (
            not actor.is_active
            or not current.is_active
            or current.username in self._demo_business
            or current.account_type != actor.account_type
        ):
            raise PermissionDenied("Inactive or changed account")
        if token is not None and self._session(tx, token).account_id != current.account_id:
            raise InvalidCredentialsError
        return current

    def list_accounts(self, actor: Account) -> tuple[Account, ...]:
        with self._work.transaction(write=False) as tx:
            require_account_type(self._current(tx, actor, None), AccountType.ADMIN)
            return tx.accounts.list_accounts()

    def colleagues(self, actor: Account, feature: FeatureCode) -> tuple[str, ...]:
        """Only active co-workers eligible for assignment to the same job."""
        with self._work.transaction(write=False) as tx:
            require_feature(self._current(tx, actor, None), feature)
            return tuple(
                sorted(a.username for a in tx.accounts.list_accounts() if has_feature(a, feature))
            )

    def list_audit_entries(self, actor: Account) -> tuple[AccountAuditEntry, ...]:
        with self._work.transaction(write=False) as tx:
            require_account_type(self._current(tx, actor, None), AccountType.ADMIN)
            return tx.accounts.audit_entries()

    def _save(self, tx: AccountWork, actor: Account, target: Account, action: str) -> Account:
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
        tx.accounts.save(target, entry)
        return target

    def create_business_account(
        self,
        actor: Account,
        username: str,
        display_name: str,
        password: str,
        granted_features: frozenset[FeatureCode],
        approver_roles: frozenset[Role] = frozenset(),
        *,
        token: str | None = None,
    ) -> Account:
        require_account_type(actor, AccountType.ADMIN)
        validate_new_password(password)
        if "\x00" in username or "\x00" in display_name:
            raise ValueError("Invalid name")
        digest = self._hasher.hash(password)
        with self._work.transaction() as tx:
            actor = self._current(tx, actor, token)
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
            return self._save(tx, actor, target, "create")

    def _business_target(
        self, tx: AccountWork, actor: Account, account_id: str, token: str | None
    ) -> Account:
        require_account_type(self._current(tx, actor, token), AccountType.ADMIN)
        target = tx.accounts.get(account_id)
        if target.account_type is not AccountType.BUSINESS:
            raise PermissionDenied("Business target required")
        return target

    def set_account_active(
        self, actor: Account, account_id: str, is_active: bool, *, token: str | None = None
    ) -> Account:
        with self._work.transaction() as tx:
            target = self._business_target(tx, actor, account_id, token)
            if is_active and target.username in self._demo_business:
                raise AccountOperationError(
                    "Demo accounts cannot be enabled while HTTP ERP is active"
                )
            if not is_active:
                tx.sessions.revoke_all(account_id)
            return self._save(
                tx,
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
        *,
        token: str | None = None,
    ) -> Account:
        with self._work.transaction() as tx:
            target = self._business_target(tx, actor, account_id, token)
            return self._save(
                tx,
                actor,
                replace(
                    target,
                    granted_features=granted_features,
                    approver_roles=approver_roles,
                    updated_at=self._clock(),
                ),
                "assign_features",
            )

    def _rotate(
        self,
        tx: AccountWork,
        actor: Account,
        target: Account,
        password: str,
        action: str,
        keep: str | None = None,
    ) -> None:
        if self._default_password(target, password):
            raise AccountOperationError(
                "Default demo password is not allowed while HTTP ERP is active"
            )
        validate_new_password(password)
        if self._hasher.verify(password, target.password_hash):
            raise ValueError("Choose a different password")
        changed = replace(
            target, password_hash=self._hasher.hash(password), updated_at=self._clock()
        )
        self._save(tx, actor, changed, action)
        tx.sessions.revoke_all(target.account_id, keep=keep)
        tx.attempts.clear(_token_hash(target.username))

    def change_password(
        self, actor: Account, current_password: str, new_password: str, *, token: str | None = None
    ) -> None:
        with self._work.transaction() as tx:
            current = self._current(tx, actor, token)
            error = self._check_password(tx, current.username, current, current_password)
            if error is None:
                self._rotate(
                    tx,
                    current,
                    current,
                    new_password,
                    "change_password",
                    _token_hash(token) if token else None,
                )
                return
        raise error

    def reset_password(
        self, actor: Account, account_id: str, new_password: str, *, token: str | None = None
    ) -> None:
        with self._work.transaction() as tx:
            target = self._business_target(tx, actor, account_id, token)
            self._rotate(tx, actor, target, new_password, "reset_password")
