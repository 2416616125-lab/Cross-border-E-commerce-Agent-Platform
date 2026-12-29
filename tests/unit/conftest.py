"""Only UI unit tests inject in-memory authentication into the embedded client."""

import pytest

from jun_commerce.application.account_service import AccountService
from jun_commerce.infrastructure.repositories.accounts_golden import load_golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import (
    InMemoryAccountWork,
    InMemorySessionRepository,
    ScryptPasswordHasher,
)


@pytest.fixture(autouse=True)
def web_account_service(request, monkeypatch):
    if request.node.path.stem.startswith("test_web_"):

        def memory_service(audience):
            assert audience == "embedded"
            return AccountService(
                InMemoryAccountWork(load_golden_accounts(), InMemorySessionRepository()),
                ScryptPasswordHasher(),
            )

        monkeypatch.setattr("jun_commerce.interfaces.api.app.runtime_accounts", memory_service)
