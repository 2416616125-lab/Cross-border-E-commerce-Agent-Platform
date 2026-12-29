from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest

from jun_commerce.application.account_service import AccountService
from jun_commerce.domain.shared.accounts import (
    AccountAlreadyExistsError,
    AuthenticationError,
    FeatureCode,
    derive_service_role,
    derive_supply_chain_role,
    has_feature,
)
from jun_commerce.domain.shared.control_plane import PermissionDenied, RBACGuard, Role
from jun_commerce.infrastructure.repositories.accounts_golden import load_golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import (
    InMemoryAccountWork,
    InMemorySessionRepository,
    ScryptPasswordHasher,
)


def test_scrypt_salts_and_verification() -> None:
    hasher = ScryptPasswordHasher()
    password = "synthetic passphrase"
    digest = hasher.hash(password)
    assert digest != hasher.hash(password)
    assert len(bytes.fromhex(digest.split("$")[1])) == 16
    assert password not in digest
    assert hasher.verify(password, digest)
    assert not hasher.verify("wrong", digest)
    assert not hasher.verify(password, "invalid")


def test_session_digest_expiry_and_logout() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    sessions = InMemorySessionRepository()
    service = AccountService(
        InMemoryAccountWork(load_golden_accounts(), sessions),
        ScryptPasswordHasher(),
        clock=lambda: now,
        session_ttl=timedelta(seconds=10),
    )
    token, account = service.login("buyer_demo", "buyer_demo-demo")
    assert sessions.get(token) is None
    assert sessions.get(sha256(token.encode()).hexdigest()) is not None
    assert service.authenticate_token(token) == account
    now += timedelta(seconds=10)
    with pytest.raises(AuthenticationError):
        service.authenticate_token(token)
    second, _ = service.login("buyer_demo", "buyer_demo-demo")
    service.logout(second)
    with pytest.raises(AuthenticationError):
        service.authenticate_token(second)


def test_grants_and_role_boundaries() -> None:
    repo = load_golden_accounts()
    service = AccountService(
        InMemoryAccountWork(repo, InMemorySessionRepository()), ScryptPasswordHasher()
    )
    admin = repo.get("admin")
    buyer = repo.get("buyer_demo")
    assert not has_feature(admin, FeatureCode.PROFIT_RECONCILE)
    assert not has_feature(replace(buyer, is_active=False), FeatureCode.SUPPLY_CHAIN_BUY)
    assert derive_supply_chain_role(buyer) is Role.BUYER
    with pytest.raises(PermissionDenied):
        derive_supply_chain_role(buyer, for_resume=True)
    viewer = service.assign_features(
        admin, buyer.account_id, frozenset({FeatureCode.SUPPLY_CHAIN_VIEW})
    )
    assert derive_supply_chain_role(viewer) is Role.VIEWER
    with pytest.raises(PermissionDenied):
        RBACGuard.require(derive_supply_chain_role(viewer), "run")
    grants = frozenset({FeatureCode.APPROVAL_DECIDE})
    pending = service.assign_features(admin, buyer.account_id, grants)
    with pytest.raises(PermissionDenied):
        derive_supply_chain_role(pending, for_approval=True)
    with pytest.raises(PermissionDenied):
        service.assign_features(admin, buyer.account_id, grants, frozenset({Role.ADMIN}))
    finance = service.assign_features(
        admin, buyer.account_id, grants, frozenset({Role.APPROVER_FINANCE})
    )
    assert derive_supply_chain_role(finance, for_approval=True) is Role.APPROVER_FINANCE
    assert derive_service_role(repo.get("cs_demo")) is Role.CS_AGENT
    assert derive_service_role(repo.get("ops_demo")) is Role.SAFETY_OFFICER
    assert derive_supply_chain_role(repo.get("ops_demo"), for_resume=True) is Role.PLANNER
    for actor in (admin, repo.get("maintainer")):
        with pytest.raises(PermissionDenied):
            derive_service_role(actor)
        with pytest.raises(PermissionDenied):
            service.assign_features(admin, actor.account_id, grants)
    with pytest.raises(AccountAlreadyExistsError):
        service.create_business_account(admin, "admin", "duplicate", "synthetic", grants)
    assert len(service.list_audit_entries(admin)) == 3


def test_approval_role_filters_previous_votes_only_for_approval() -> None:
    from jun_commerce.domain.shared.control_plane import ApprovalSnapshot, ApprovalState

    manager = load_golden_accounts().get("ops_demo")
    approved = ApprovalSnapshot(
        "approval", "intent", ("采购经理",), ApprovalState.APPROVED, ("采购经理",), None, None
    )
    assert (
        derive_supply_chain_role(manager, for_approval=True, approval=approved, decision="reject")
        is Role.APPROVER_MANAGER
    )
    with pytest.raises(PermissionDenied):
        derive_supply_chain_role(manager, for_approval=True, approval=approved)
    finance = replace(manager, approver_roles=frozenset({Role.APPROVER_FINANCE}))
    with pytest.raises(PermissionDenied):
        derive_supply_chain_role(finance, for_approval=True, approval=approved, decision="reject")
