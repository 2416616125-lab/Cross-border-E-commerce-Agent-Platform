"""Keep login independent of the procurement model during a Streamlit source reload."""

from importlib.util import module_from_spec, spec_from_file_location

import httpx
import pytest

from jun_commerce.interfaces.api import schemas
from jun_commerce.interfaces.web import api_client


def test_workbench_loads_with_an_older_cached_purchase_schema(monkeypatch: pytest.MonkeyPatch):
    # Re-execute the web client while the sibling schemas module is still cached.
    monkeypatch.delattr(schemas, "PendingPurchase")
    spec = spec_from_file_location("reloaded_client", api_client.__file__)
    assert spec and spec.loader
    reloaded = module_from_spec(spec)
    spec.loader.exec_module(reloaded)

    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"username": "demo"}))
    with reloaded.WorkbenchApiClient("http://127.0.0.1:8000", transport=transport) as client:
        assert client.me()["username"] == "demo"
        with pytest.raises(ImportError, match="PendingPurchase"):
            client.pending_purchases()
