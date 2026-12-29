import hashlib
import hmac
import secrets
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from threading import Lock

from jun_commerce.domain.shared.accounts import (
    Account,
    AccountAlreadyExistsError,
    AccountAuditEntry,
    AccountNotFoundError,
    AccountSession,
    AccountWork,
    LoginAttempts,
)


class ScryptPasswordHasher:
    @staticmethod
    def _digest(password: str, salt: bytes) -> bytes:
        return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)

    def hash(self, password: str) -> str:
        if not password.strip():
            raise ValueError("Empty password")
        salt = secrets.token_bytes(16)
        return f"scrypt${salt.hex()}${self._digest(password, salt).hex()}"

    def verify(self, password: str, password_hash: str) -> bool:
        try:
            scheme, salt, digest = password_hash.split("$")
            if scheme != "scrypt" or len(salt) != 32 or len(digest) != 64:
                return False
            return hmac.compare_digest(
                self._digest(password, bytes.fromhex(salt)), bytes.fromhex(digest)
            )
        except ValueError:
            return False


class InMemoryAccountRepository:
    def __init__(self, accounts: Iterable[Account] = ()) -> None:
        self._lock = Lock()
        self._accounts = {a.account_id: a for a in accounts}
        self._names = {a.username: a.account_id for a in self._accounts.values()}
        self._entries: list[AccountAuditEntry] = []

    def get(self, account_id: str) -> Account:
        with self._lock:
            try:
                return self._accounts[account_id]
            except KeyError:
                raise AccountNotFoundError from None

    def by_username(self, username: str) -> Account | None:
        with self._lock:
            return self._accounts.get(self._names.get(username, ""))

    def list_accounts(self) -> tuple[Account, ...]:
        with self._lock:
            return tuple(self._accounts.values())

    def save(self, account: Account, entry: AccountAuditEntry) -> None:
        with self._lock:
            if self._names.get(account.username, account.account_id) != account.account_id:
                raise AccountAlreadyExistsError
            self._accounts[account.account_id] = account
            self._names[account.username] = account.account_id
            self._entries.append(entry)

    def audit_entries(self) -> tuple[AccountAuditEntry, ...]:
        with self._lock:
            return tuple(reversed(self._entries))


class InMemorySessionRepository:
    def __init__(self) -> None:
        self._lock = Lock()
        self._sessions: dict[str, AccountSession] = {}

    def save(self, session: AccountSession) -> None:
        with self._lock:
            self._sessions[session.token_hash] = session

    def get(self, token_hash: str) -> AccountSession | None:
        with self._lock:
            return self._sessions.get(token_hash)

    def revoke(self, token_hash: str) -> None:
        with self._lock:
            if session := self._sessions.get(token_hash):
                self._sessions[token_hash] = replace(session, revoked=True)

    def revoke_all(self, account_id: str, *, keep: str | None = None) -> None:
        with self._lock:
            for key, session in self._sessions.items():
                if session.account_id == account_id and key != keep:
                    self._sessions[key] = replace(session, revoked=True)


class InMemoryAccountWork:
    def __init__(self, accounts: InMemoryAccountRepository, sessions: InMemorySessionRepository):
        self.accounts = accounts
        self.sessions = sessions
        self._lock = Lock()
        self._attempts: dict[str, LoginAttempts] = {}

    def load(self, key: str) -> LoginAttempts:
        return self._attempts.get(key, LoginAttempts())

    def record(self, key: str, state: LoginAttempts) -> None:
        self._attempts[key] = state

    def clear(self, key: str) -> None:
        self._attempts.pop(key, None)

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[AccountWork]:
        with self._lock:
            a, s = self.accounts, self.sessions
            if write:
                snapshot = (
                    a._accounts.copy(),
                    a._names.copy(),
                    a._entries.copy(),
                    s._sessions.copy(),
                    self._attempts.copy(),
                )
            try:
                yield AccountWork(a, s, self)
            except BaseException:
                if write:
                    a._accounts, a._names, a._entries, s._sessions, self._attempts = snapshot
                raise
