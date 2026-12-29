"""Isolate embedded authentication and research history per Web test."""

import pytest

from jun_commerce.application.account_service import AccountService
from jun_commerce.infrastructure.repositories.accounts_golden import load_golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import (
    InMemoryAccountWork,
    InMemorySessionRepository,
    ScryptPasswordHasher,
)
from jun_commerce.infrastructure.repositories.research_history import InMemoryResearchHistoryStore


@pytest.fixture(autouse=True)
def web_account_service(request, monkeypatch):
    if request.node.path.stem.startswith("test_web_"):
        import streamlit as st

        def memory_service(audience):
            assert audience == "embedded"
            return AccountService(
                InMemoryAccountWork(load_golden_accounts(), InMemorySessionRepository()),
                ScryptPasswordHasher(),
            )

        monkeypatch.setattr("jun_commerce.interfaces.api.app.runtime_accounts", memory_service)
        store = InMemoryResearchHistoryStore()
        monkeypatch.setattr(
            "jun_commerce.interfaces.api.app.build_research_history_store", lambda: store
        )
        st.cache_resource.clear()
        try:
            yield store
        finally:
            st.cache_resource.clear()
    else:
        yield None
