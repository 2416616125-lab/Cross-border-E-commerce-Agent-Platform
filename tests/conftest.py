import pytest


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
