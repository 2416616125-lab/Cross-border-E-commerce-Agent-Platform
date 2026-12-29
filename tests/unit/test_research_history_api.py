import json
from datetime import datetime
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from jun_commerce.application.account_service import AccountService
from jun_commerce.application.research_history import (
    SessionOnlyError,
    Snapshot,
    validate_archivable,
)
from jun_commerce.infrastructure.repositories.accounts_golden import load_golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import (
    InMemoryAccountWork,
    InMemorySessionRepository,
    ScryptPasswordHasher,
)
from jun_commerce.infrastructure.repositories.research_history import InMemoryResearchHistoryStore
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.research_history import ApiResearchHistory

PATH = "/api/v1/product-research/history"
KIND, STATUS = "完整调研", "调研完成"


def snapshot():
    return Snapshot(
        record_id=uuid4().hex,
        query="smart desk lamp",
        created=datetime(2026, 1, 15, 12, 30),
        stream=True,
        market="US",
        timeframe="",
        inputs={},
        elapsed=3,
        events=(
            {
                "event": "stage",
                "data": {
                    "stage": "market_overview",
                    "status": "completed",
                    "data": {"total_product_count": 12},
                },
            },
            {"event": "complete", "data": {"report_markdown": "private@example.test"}},
        ),
    )


def test_api_save_replay_conflict_and_filters():
    accounts = AccountService(
        InMemoryAccountWork(load_golden_accounts(), InMemorySessionRepository()),
        ScryptPasswordHasher(),
    )
    with (
        patch("jun_commerce.interfaces.api.app.runtime_accounts", return_value=accounts),
        patch(
            "jun_commerce.interfaces.api.app.build_research_history_store",
            InMemoryResearchHistoryStore,
        ),
    ):
        app = create_app()
    with TestClient(app) as client:
        login = client.post(
            "/api/v1/auth/login", json={"username": "ops_demo", "password": "ops_demo-demo"}
        )
        client.headers["Authorization"] = "Bearer " + login.json()["access_token"]
        item = validate_archivable(snapshot(), KIND, STATUS)
        body = {"snapshot": item.model_dump(mode="json"), "kind": KIND, "status": STATUS}
        for _ in range(2):
            assert client.post(PATH, json=body).status_code == 200
        body["snapshot"]["elapsed"] = 9
        assert client.post(PATH, json=body).status_code == 409
        page = client.post(
            PATH + "/search", json={"keyword": "DESK", "kind": KIND, "market": "US"}
        ).json()
        assert page["total"] == 1 and page["rows"][0]["record_id"] == item.record_id
        assert client.post(PATH + "/search", json={"market": "UK"}).json()["total"] == 0
        assert client.get(PATH + "/" + item.record_id).json() == item.model_dump(mode="json")


def test_projection_precedes_transport_and_search_uses_body():
    calls = []

    def handle(request):
        calls.append(request)
        if request.url.path.endswith("/search"):
            return httpx.Response(200, json={"rows": [], "total": 0, "pages": 1, "number": 1})
        return httpx.Response(200, json={"saved": True})

    with WorkbenchApiClient(
        "https://workbench.test", "initial", transport=httpx.MockTransport(handle)
    ) as client:
        history = ApiResearchHistory(client)
        client.set_token("other")
        item = snapshot()
        with pytest.raises(SessionOnlyError):
            history.save(item.model_copy(update={"query": "private@example.test"}), KIND, STATUS)
        assert not calls
        history.save(item, KIND, STATUS)
        assert len(calls) == 1
        assert calls[0].headers["Authorization"] == "Bearer initial"
        assert b"private@example.test" not in calls[0].content
        assert json.loads(calls[0].content)["snapshot"] == validate_archivable(
            item, KIND, STATUS
        ).model_dump(mode="json")
        assert not history.records("desk", KIND)
        assert len(calls) == 2 and calls[1].method == "POST" and not calls[1].url.query
        assert json.loads(calls[1].content)["keyword"] == "desk"


def test_in_memory_accounts_and_concurrent_replay():
    from concurrent.futures import ThreadPoolExecutor

    from jun_commerce.infrastructure.repositories.research_history import (
        ResearchHistoryConflictError,
    )

    store = InMemoryResearchHistoryStore()
    item = snapshot()
    with ThreadPoolExecutor(2) as workers:
        jobs = [workers.submit(store.save, "alice", item, KIND, STATUS) for _ in range(2)]
        for job in jobs:
            job.result()
    assert store.search("alice").total == 1
    assert store.read("bob", item.record_id) is None and store.search("bob").total == 0
    changed = item.model_copy(update={"elapsed": 7})
    store.save("bob", changed, KIND, STATUS)
    with pytest.raises(ResearchHistoryConflictError):
        store.save("alice", changed, KIND, STATUS)
    assert store.read("alice", item.record_id) == validate_archivable(item, KIND, STATUS)
    assert store.read("bob", item.record_id) == validate_archivable(changed, KIND, STATUS)
