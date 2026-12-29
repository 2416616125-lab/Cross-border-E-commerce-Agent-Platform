import typing
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from math import ceil
from typing import Protocol

from .control_plane import _APPROVERS, ApprovalSnapshot, PermissionDenied, Role, _chain_approver


class AccountType(str, Enum):  # noqa: UP042
    BUSINESS = "business"
    ADMIN = "admin"
    MAINTAINER = "maintainer"


class FeatureCode(str, Enum):  # noqa: UP042
    RESEARCH_USE = "research:use"
    SUPPLY_CHAIN_PLAN = "supply_chain:plan"
    SUPPLY_CHAIN_BUY = "supply_chain:buy"
    SUPPLY_CHAIN_VIEW = "supply_chain:view"
    APPROVAL_DECIDE = "approval:decide"
    PROFIT_RECONCILE = "profit:reconcile"
    ADS_OPERATE = "ads:operate"
    MANAGEMENT_VIEW = "management:view"
    SERVICE_SUPPORT = "service:support"
    SERVICE_SAFETY_COMPLIANCE = "service:safety_compliance"


class AccountError(Exception): ...


class AuthenticationError(AccountError): ...


class InvalidCredentialsError(AuthenticationError): ...


class AccountStorageError(AccountError): ...


class LoginThrottledError(AuthenticationError):
    def __init__(self, seconds: int):
        self.retry_after_seconds = seconds


class AccountDisabledError(AuthenticationError): ...


class AccountAlreadyExistsError(AccountError): ...


class AccountNotFoundError(AccountError): ...


@dataclass(frozen=True)
class Account:
    account_id: str
    username: str
    display_name: str
    account_type: AccountType
    password_hash: str = field(repr=False)
    is_active: bool
    granted_features: frozenset[FeatureCode]
    created_at: datetime
    updated_at: datetime
    approver_roles: frozenset[Role] = frozenset()

    def __post_init__(self) -> None:
        if not self.username.strip() or not self.display_name.strip():
            raise ValueError("Missing account name")
        features = frozenset(FeatureCode(f) for f in self.granted_features)
        roles = frozenset(Role(r) for r in self.approver_roles)
        if self.account_type is not AccountType.BUSINESS and (features or roles):
            raise PermissionDenied("Business grants only")
        if roles and (
            FeatureCode.APPROVAL_DECIDE not in features or not roles.issubset(_APPROVERS)
        ):
            raise PermissionDenied("Invalid approval grants")
        object.__setattr__(self, "granted_features", features)
        object.__setattr__(self, "approver_roles", roles)


@dataclass(frozen=True)
class AccountSession:
    token_hash: str = field(repr=False)
    account_id: str
    expires_at: datetime
    revoked: bool = False


@dataclass(frozen=True)
class AccountAuditEntry:
    entry_id: str
    actor_account_id: str
    target_account_id: str
    action: str
    detail: str
    created_at: datetime


class PasswordHasherPort(Protocol):
    def hash(self, password: str) -> str: ...
    def verify(self, password: str, password_hash: str) -> bool: ...


class AccountRepositoryPort(Protocol):
    def get(self, account_id: str) -> Account: ...
    def by_username(self, username: str) -> Account | None: ...
    def list_accounts(self) -> tuple[Account, ...]: ...
    def save(self, account: Account, entry: AccountAuditEntry) -> None: ...
    def audit_entries(self) -> tuple[AccountAuditEntry, ...]: ...


class SessionRepositoryPort(Protocol):
    def save(self, session: AccountSession) -> None: ...
    def get(self, token_hash: str) -> AccountSession | None: ...
    def revoke(self, token_hash: str) -> None: ...
    def revoke_all(self, account_id: str, *, keep: str | None = None) -> None: ...


_WINDOW = timedelta(minutes=15)


@dataclass(frozen=True)
class LoginAttempts:
    failures: tuple[datetime, ...] = ()
    locked_until: datetime | None = None

    def retry_after(self, now: datetime) -> int:
        if self.locked_until and self.locked_until > now:
            return ceil((self.locked_until - now).total_seconds())
        return 0

    def failed(self, now: datetime) -> "LoginAttempts":
        recent = tuple(t for t in self.failures if t > now - _WINDOW) + (now,)
        return LoginAttempts(recent, now + _WINDOW if len(recent) >= 5 else None)


class LoginAttemptsPort(Protocol):
    def load(self, key: str) -> LoginAttempts: ...
    def record(self, key: str, state: LoginAttempts) -> None: ...
    def clear(self, key: str) -> None: ...


@dataclass(frozen=True)
class AccountWork:
    accounts: AccountRepositoryPort
    sessions: SessionRepositoryPort
    attempts: LoginAttemptsPort


class AccountUnitOfWork(Protocol):
    def transaction(self, *, write: bool = True) -> typing.ContextManager[AccountWork]: ...


def validate_new_password(password: str) -> None:
    if not 8 <= len(password) <= 1024 or not password.strip():
        raise ValueError("Invalid password")


def has_feature(account: Account, feature: FeatureCode) -> bool:
    return (
        account.is_active
        and account.account_type is AccountType.BUSINESS
        and feature in account.granted_features
    )


def require_account_type(account: Account, expected: AccountType) -> None:
    if not account.is_active or account.account_type is not expected:
        raise PermissionDenied("Account type")


def require_feature(account: Account, feature: FeatureCode) -> None:
    if not has_feature(account, feature):
        raise PermissionDenied("Missing feature")


def derive_supply_chain_role(
    account: Account,
    *,
    for_resume: bool = False,
    for_approval: bool = False,
    approval: ApprovalSnapshot | None = None,
    decision: str = "approve",
) -> Role:
    if for_approval:
        require_feature(account, FeatureCode.APPROVAL_DECIDE)
        for role in _APPROVERS:
            name = _chain_approver(role, approval.required_approvers if approval else ())
            if (
                not for_resume
                and role in account.approver_roles
                and (
                    approval is None
                    or (
                        name in approval.required_approvers
                        and (decision == "reject" or name not in approval.approved_by)
                    )
                )
            ):
                return role
        raise PermissionDenied("No assigned approver")
    if has_feature(account, FeatureCode.SUPPLY_CHAIN_PLAN):
        return Role.PLANNER
    if not for_resume:
        if has_feature(account, FeatureCode.SUPPLY_CHAIN_BUY):
            return Role.BUYER
        if has_feature(account, FeatureCode.SUPPLY_CHAIN_VIEW):
            return Role.VIEWER
    raise PermissionDenied("Supply chain")


def derive_service_role(account: Account, *, for_support: bool = False) -> Role:
    if not for_support and has_feature(account, FeatureCode.SERVICE_SAFETY_COMPLIANCE):
        return Role.SAFETY_OFFICER
    require_feature(account, FeatureCode.SERVICE_SUPPORT)
    return Role.CS_AGENT
