import os
from contextlib import contextmanager
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo


@pytest.fixture(autouse=True)
def isolated_research_history(monkeypatch, tmp_path_factory, request):
    """Keep simulated workbench sessions away from operators' real histories."""
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", ":memory:")
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", ":memory:")
    monkeypatch.delenv("JUN_COMMERCE_OPERATIONS_FILE", raising=False)
    monkeypatch.setenv(
        "JUN_COMMERCE_SERVICE_DIR",
        str(tmp_path_factory.getbasetemp() / "service" / str(id(request.node))),
    )
    if "web" in request.node.path.stem:
        monkeypatch.setenv("JUN_COMMERCE_HISTORY_DIR", str(tmp_path_factory.mktemp("research")))


@contextmanager
def _isolated_schema(url):
    """Use only a new, private schema in the explicitly selected disposable test DB."""
    name = "test_auth_" + uuid4().hex
    identifier = sql.Identifier(name)
    with psycopg.connect(url) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
    try:
        yield make_conninfo(url, options=f"-csearch_path={name},public")
    finally:
        with psycopg.connect(url) as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


@pytest.fixture(scope="session")
def account_test_url():
    url = os.getenv("DATABASE_URL")
    if not url:
        # Do not load the operator's .env when running tests.
        yield ""
        return
    with _isolated_schema(url) as isolated:
        yield isolated


@pytest.fixture(autouse=True)
def account_runtime(monkeypatch, request):
    if request.node.path.parent.name == "unit":
        return
    monkeypatch.setenv("DATABASE_URL", request.getfixturevalue("account_test_url"))
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "true")
    for key in ("ADMIN_INITIAL_PASSWORD", "MAINTAINER_INITIAL_PASSWORD"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def account_database(monkeypatch, account_runtime):
    """Tests that rotate credentials or change grants must not affect other cases."""
    url = os.environ["DATABASE_URL"]
    if not url:
        pytest.fail("Set DATABASE_URL to a dedicated PostgreSQL test database")
    with _isolated_schema(url) as isolated:
        monkeypatch.setenv("DATABASE_URL", isolated)
        yield
