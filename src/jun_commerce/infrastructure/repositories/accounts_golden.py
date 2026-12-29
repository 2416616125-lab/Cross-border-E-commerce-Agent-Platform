"""Demo accounts for initial bootstrap and offline unit tests."""

import json
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from jun_commerce.domain.shared.accounts import Account, AccountType, FeatureCode
from jun_commerce.domain.shared.control_plane import Role

from .accounts_memory import InMemoryAccountRepository, ScryptPasswordHasher


@cache
def _demo_hash(username: str) -> str:
    return ScryptPasswordHasher().hash(username + "-demo")


def golden_accounts() -> tuple[Account, ...]:
    path = Path(__file__).resolve().parents[4] / "data/golden/accounts.json"
    created = datetime(2026, 1, 1, tzinfo=UTC)
    return tuple(
        Account(
            account_id=row["username"],
            username=row["username"],
            display_name=row["display_name"],
            account_type=AccountType(row["account_type"]),
            password_hash=_demo_hash(row["username"]),
            is_active=True,
            granted_features=frozenset(map(FeatureCode, row["granted_features"])),
            approver_roles=frozenset(map(Role, row.get("approver_roles", []))),
            created_at=created,
            updated_at=created,
        )
        for row in json.loads(path.read_text(encoding="utf-8"))
    )


def load_golden_accounts() -> InMemoryAccountRepository:
    return InMemoryAccountRepository(golden_accounts())
