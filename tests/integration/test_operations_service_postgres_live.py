import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from jun_commerce.application.service_cases import (
    AdvanceReturn,
    CaseConflictError,
    CaseQuery,
    OpenComplaint,
    OpenReturn,
    UpdateComplaint,
)
from jun_commerce.config import AccountSettings
from jun_commerce.infrastructure.repositories.accounts_postgres import initialize_accounts
from jun_commerce.infrastructure.repositories.operations import (
    ChangedError,
    PostgresOperationsJournal,
)
from jun_commerce.infrastructure.repositories.postgres_store import (
    PostgresRMARepository,
    open_postgres_connection,
)
from jun_commerce.infrastructure.repositories.service_cases import (
    PostgresServiceJournal,
    ServiceJournal,
)
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.operations_source import SAMPLE, dataset_namespace
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient

from .test_operations_workbench import CAMPAIGN, STORE

pytestmark = pytest.mark.usefixtures("account_database")


@pytest.fixture
def database(account_database):
    return initialize_accounts(AccountSettings()).get_secret_value()


def race(write, conflict):
    barrier = Barrier(4)

    def attempt(index):
        barrier.wait(timeout=10)
        try:
            return write(index)
        except conflict:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(attempt, range(4)))
    assert results.count(None) == 3
    return next(value for value in results if value is not None)


def test_store_version_restart_and_move(database, monkeypatch):
    monkeypatch.delenv("JUN_COMMERCE_OPERATIONS_NAMESPACE", raising=False)

    original = PostgresOperationsJournal(database, dataset_namespace("/one/shop.json"))
    other = PostgresOperationsJournal(database, dataset_namespace("/two/shop.json"))
    original.append("US", "task", "item", 0, "account-a", {"n": 1})
    assert other.history("US", "task") == {}
    assert not other.stores_with_tasks()
    other.append("US", "task", "item", 0, "account-b", {"n": 2})
    assert original.history("US", "task") != other.history("US", "task")

    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_NAMESPACE", "shop-move")

    def append(index):
        db = PostgresOperationsJournal(database, dataset_namespace("/one/shop.json"))
        return db.append("US", "task", "item", 0, "operator", {"n": index})

    first = race(append, ChangedError)
    restarted = PostgresOperationsJournal(database, dataset_namespace("/two/shop.json"))
    second = restarted.append("US", "task", "item", 1, "operator", {"n": 5})
    assert restarted.history("US", "task") == {"item": [first, second]}
    assert restarted.stores_with_tasks() == {"US"}
    assert restarted.history("EU", "task") == {}


def test_returns_atomicity_replay_and_owner(database):
    def command():
        return OpenReturn(
            action="return",
            request_id=uuid4().hex,
            order_no="O-12",
            return_no="R-1",
            sku="D-1",
            requested_qty=2,
            reason="商品破损",
        )

    journal = PostgresServiceJournal("a", database)
    commands = [command() for _ in range(4)]
    first = race(lambda i: journal.record(commands[i]), CaseConflictError)
    key = first.summary.case_id
    original = next(c for c in commands if c.request_id == key)
    assert journal.record(original) == first
    with pytest.raises(CaseConflictError):
        journal.record(original.model_copy(update={"requested_qty": 1}))
    foreign = PostgresServiceJournal("b", database)
    with pytest.raises(CaseConflictError):
        foreign.record(original)
    assert foreign.summaries() == []
    other = foreign.record(command())
    advance = AdvanceReturn(
        action="advance", request_id=uuid4().hex, case_id=key, revision=1, stage="authorized"
    )
    latest = journal.record(advance)
    with pytest.raises(CaseConflictError):
        journal.record(advance.model_copy(update={"request_id": uuid4().hex}))
    assert journal.read(key) == latest and len(latest.events) == 2
    assert latest.summary.rma.stage.value == "authorized"
    with open_postgres_connection(database) as db:
        for owner, case in (("a", latest), ("b", other)):
            repo = PostgresRMARepository(db, owner=owner)
            assert repo.list_by_order("O-12") == repo.list_all() == (case.summary.rma,)
        assert len(PostgresRMARepository(db).list_all()) == 2


def test_search_parity(database, tmp_path):
    pg = PostgresServiceJournal("a", database)
    local = ServiceJournal("a", tmp_path)
    for title in ("Straße", "测试", "跟进"):
        command = OpenComplaint(request_id=uuid4().hex, action="complaint", note=title)
        for store in (pg, local):
            store.record(command)
    update = UpdateComplaint(
        action="followup",
        request_id=uuid4().hex,
        case_id=command.request_id,
        revision=1,
        status="处理中",
        note="跟进中",
    )
    for store in (pg, local):
        store.record(update)
    for options in ({}, {"keyword": "STRASSE"}, {"page": 99}, {"status": "处理中"}):
        query = CaseQuery(kind="complaint", page_size=1, **options)
        left, right = pg.search(query), local.search(query)
        assert left.totals == right.totals and left.totals.count == 3
        assert (left.page, left.total) == (right.page, right.total)
        assert [v.case_id for v in left.items] == [v.case_id for v in right.items]


def test_chat_turn_projection(database, monkeypatch):
    monkeypatch.delenv("JUN_COMMERCE_SERVICE_DIR")
    with TestClient(create_app()) as client:
        login = client.post(
            "/api/v1/auth/login", json={"username": "cs_demo", "password": "cs_demo-demo"}
        )
        headers = {"Authorization": "Bearer " + login.json()["access_token"]}
        body = {"request_id": uuid4().hex, "message": "退货政策 buyer@example.test"}
        path = "/api/v1/service/conversations/turn"
        result = client.post(path, headers=headers, json=body)
        assert result.status_code == 200
        assert client.post(path, headers=headers, json=body).json() == result.json()
        event = result.json()["events"][0]
        assert "[email]" in event["note"] and "buyer@example.test" not in result.text
    with open_postgres_connection(database) as db:
        rows = db.execute(
            """SELECT t.turn_index,t.redacted_user_text,t.handoff_reason
            FROM service_conversation_turns t JOIN support_cases c
            ON c.owner=t.owner AND c.id=t.session_id WHERE t.session_id=%s""",
            (body["request_id"],),
        ).fetchall()
        assert rows == [(1, event["note"], event["answer"]["draft"].get("handoff_reason"))]


@pytest.mark.parametrize("move", [False, True])
def test_same_name_task_access(database, tmp_path, monkeypatch, move):
    monkeypatch.delenv("JUN_COMMERCE_OPERATIONS_DB")
    monkeypatch.delenv("JUN_COMMERCE_OPERATIONS_NAMESPACE", raising=False)
    if move:
        monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_NAMESPACE", "campaign-history")

    def select(directory, user):
        data = json.loads(SAMPLE.read_text())
        for shop in data["stores"]:
            shop["access"] = [user]
        path = tmp_path / directory / "orders.json"
        path.parent.mkdir()
        path.write_text(json.dumps(data))
        monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))

    select("first", "ads_demo")
    with WorkbenchApiClient(None) as client:
        client.login("ads_demo", "ads_demo-demo")
        task = client.operations(
            "create-task",
            **CAMPAIGN,
            owner="ads_demo",
            due="2027-01-04",
            goal="降低获客成本",
            term="white t shirt",
            request_id="same-creation",
        )
        assert client.operations("tasks", **STORE)["items"]
    user = "ads_demo" if move else "ops_demo"
    select("second", user)
    with WorkbenchApiClient(None) as client:
        client.login(user, user + "-demo")
        items = client.operations("tasks", **STORE)["items"]
        assert [row["key"] for row in items] == ([task["key"]] if move else [])
