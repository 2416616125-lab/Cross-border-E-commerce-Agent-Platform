import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from jun_commerce.application.operations.statements import identity
from jun_commerce.infrastructure.repositories import operations as events
from jun_commerce.infrastructure.repositories import service_cases as cases
from jun_commerce.interfaces.api import operations as api
from jun_commerce.interfaces.api import operations_source as source


def test_dataset_identity(monkeypatch):
    monkeypatch.delenv("JUN_COMMERCE_OPERATIONS_NAMESPACE", raising=False)
    assert source.dataset_namespace("/old/orders.json") != source.dataset_namespace(
        "/new/orders.json"
    )
    assert source.dataset_namespace("/old/orders.json") == "source-" + identity(
        str(Path("/old/orders.json").resolve())
    )
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_NAMESPACE", "  group  ")
    assert source.dataset_namespace("/old/orders.json") == source.dataset_namespace(
        "/new/orders.json"
    )
    assert source.dataset_namespace("other.json") == "ns-" + identity("group")
    assert source.dataset_namespace(None) == "example"


def test_snapshot_key_and_projection_isolation(tmp_path, monkeypatch):
    path = tmp_path / "export.json"
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))
    raw = source.SAMPLE.read_bytes()
    path.write_bytes(raw)
    stamp = path.stat()
    with patch.object(Path, "open", side_effect=PermissionError), pytest.raises(PermissionError):
        source.read_stores()
    with patch.object(source.Export, "model_validate", wraps=source.Export.model_validate) as parse:
        sample, shops = source.read_stores()
        assert not sample
        shops[0].products.clear()
        assert source.read_stores()[1][0].products
        assert parse.call_count == 1
        path.write_bytes(raw.replace("美国示例店".encode(), "英国示例店".encode()))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert source.read_stores()[1][0].name == "英国示例店"
        assert parse.call_count == 2
    data = json.loads(raw)
    data["stores"].append(data["stores"][0])
    for bad in ("{", '{"stores":[],"stores":[]}', json.dumps(data)):
        path.write_text(bad)
        with pytest.raises(ValueError):
            source.read_stores()
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        source.read_stores()


def test_explicit_database_precedence(monkeypatch, tmp_path):
    settings = SimpleNamespace(database_url=SecretStr("unused"))
    for module in (api, cases):
        monkeypatch.setattr(module, "AccountSettings", lambda: settings)
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_DB", ":memory:")
    monkeypatch.setenv("JUN_COMMERCE_SERVICE_DIR", str(tmp_path))
    local = api.journal()
    assert isinstance(local, events.OperationsJournal)
    local.close()
    assert cases.service_journal("a") == cases.ServiceJournal("a", tmp_path)
    monkeypatch.delenv("JUN_COMMERCE_OPERATIONS_DB")
    monkeypatch.delenv("JUN_COMMERCE_SERVICE_DIR")
    offline = api.journal(configured=False)
    assert isinstance(offline, events.OperationsJournal)
    offline.close()
    pg = api.journal(workbench=True)
    service = cases.service_journal("a")
    assert isinstance(pg, events.PostgresOperationsJournal)
    assert isinstance(service, cases.PostgresServiceJournal)
    with (
        patch.object(events, "open_postgres_connection", side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        pg.history("x", "task")
    with (
        patch.object(cases, "open_postgres_connection", side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        service.summaries()
    settings.database_url = None
    memory = api.journal(workbench=True)
    assert isinstance(memory, events.OperationsJournal)
    memory.close()
    assert cases.service_journal("a") == cases.ServiceJournal("a", Path("output/service"))
