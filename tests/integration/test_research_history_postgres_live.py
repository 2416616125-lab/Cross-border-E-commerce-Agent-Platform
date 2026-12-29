from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from uuid import UUID

import pytest

from jun_commerce.application.research_history import Snapshot, validate_archivable
from jun_commerce.config import AccountSettings
from jun_commerce.infrastructure.repositories.accounts_postgres import initialize_accounts
from jun_commerce.infrastructure.repositories.research_history import (
    PostgresResearchHistoryStore,
    ResearchHistoryConflictError,
    build_research_history_store,
)

pytestmark = pytest.mark.usefixtures("account_database")


def test_workers_restart_concurrent_replay_and_isolation():
    initialize_accounts(AccountSettings())
    first, second = build_research_history_store(), build_research_history_store()
    assert isinstance(first, PostgresResearchHistoryStore)
    kind, status = "完整调研", "调研完成"
    item = Snapshot(
        record_id=UUID(int=1, version=4).hex,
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
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(store.save, "one", item, kind, status) for store in (first, second)]
        for job in jobs:
            job.result()
    assert second.search("one").total == 1
    assert second.read("two", item.record_id) is None
    changed = item.model_copy(update={"elapsed": 7})
    with pytest.raises(ResearchHistoryConflictError):
        second.save("one", changed, kind, status)
    second.save("two", changed, kind, status)
    for n, market in [(2, "US"), (3, "UK")]:
        first.save(
            "one",
            item.model_copy(update={"record_id": UUID(int=n, version=4).hex, "market": market}),
            kind,
            status,
        )
    restarted = build_research_history_store()
    assert restarted.read("one", item.record_id) == validate_archivable(item, kind, status)
    assert restarted.read("two", item.record_id) == validate_archivable(changed, kind, status)
    page = restarted.search("one", "DESK", kind, "US", 2, 1)
    assert (page.total, page.number, page.pages) == (2, 2, 2)
    assert [r.record_id for r in page.rows] == [item.record_id]
    assert restarted.search("one", "%").total == 0
    assert restarted.search("one", kind="单项查询").total == 0
    assert restarted.search("one", page_size=None).total == 3
