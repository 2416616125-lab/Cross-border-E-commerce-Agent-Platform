"""Exercise live inventory replacement through authenticated workbench routes."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from jun_commerce.infrastructure.repositories.purchase_plans import SQLitePlanStore
from jun_commerce.interfaces.api.app import create_app

from .test_procurement_snapshot import AS_OF, DATA, PRODUCT, QUOTE, STOCK, imported
from .test_procurement_v2_imported_stock import install
from .test_purchase_plans import BASE, PENDING, PLANS, PREVIEW, QUERY, decide, login, resume
from .test_workbench_erp_runtime import erp_runtime as erp_runtime

RELOAD = BASE + "/erp/reload"
CATALOG = BASE + "/catalog"
REQUEST = {**QUERY, "store_name": "主店", "as_of": AS_OF.isoformat()}
ORDER = {
    "name": "采购",
    "submit": True,
    "idempotency_key": "live-plan",
    "lines": [
        {
            "sku_key": "CAB-1",
            "supplier_id": "S001",
            "order_qty": 100,
            "unit_price": {"currency": "CNY", "cents": 1190},
            "order_date": "2026-12-28",
            "expected_arrival_date": "2027-01-01",
        }
    ],
}


def inventory(status="ok"):
    return imported(
        DATA
        | {
            "replenishment": [STOCK | {"unit_profit_cents": 300}],
            "suppliers": [DATA["suppliers"][0] | {"compliance": status}],
        }
    )


def pending_line(client):
    plan = client.post(PLANS, json=ORDER).json()
    response = client.post(f"{PLANS}/{plan['plan_id']}/execute", json={"version": plan["version"]})
    line = response.json()["lines"][0]
    assert line["po_id"] and line["approval_id"] and not line["erp_po_no"]
    return line


def test_reload_replaces_inventory_preserving_pending_orders(tmp_path, monkeypatch, caplog):
    path = tmp_path / "stock.db"
    monkeypatch.setenv("JUN_COMMERCE_PROCUREMENT_DB", str(path))
    with TestClient(create_app()) as client:
        maintainer = login(client, "maintainer")
        buyer = login(client, "buyer_demo")
        client.headers.update(login(client))
        install(inventory(), path, monkeypatch)
        assert client.post(RELOAD, headers=buyer).status_code == 403
        assert client.post(RELOAD).status_code == 403
        assert "CAB-1" not in client.get(CATALOG).text
        info = client.post(RELOAD, headers=maintainer).json()
        assert info["source"] == "ERP 接口" and info["reloaded_at"]
        assert "CAB-1" in client.get(CATALOG).text
        assert client.get("/api/v1/supply-chain/overview").json()[0]["suggested_qty"] == 100
        preview = client.post(PREVIEW, json=REQUEST).json()
        assert preview["plans"][0]["lines"][0]["sku_key"] == "CAB-1"
        line = pending_line(client)
        pending = client.get(PENDING).json()
        assert pending
        marker = "credential-must-remain-private"
        with patch.object(SQLitePlanStore, "stock", side_effect=RuntimeError(marker)):
            failed = client.post(RELOAD, headers=maintainer)
            assert failed.status_code == 503 and marker not in failed.text
        assert "CAB-1" in client.get(CATALOG).text
        with patch(
            "jun_commerce.interfaces.api.purchase_plans.refreshed_purchase_erp",
            side_effect=ValueError(marker),
        ):
            failed = client.post(RELOAD, headers=maintainer, json={"refresh_erp_config": True})
            assert failed.status_code == 503 and marker not in failed.text
        assert marker not in caplog.text
        second = client.post(RELOAD, headers=maintainer).json()
        assert second["snapshot_version"] == info["snapshot_version"] + 1
        assert client.get(PENDING).json() == pending
        assert client.get(PLANS).json()[0]["lines"][0] == line


def test_workbench_rotates_purchase_client_without_returning_credentials(
    erp_runtime, monkeypatch, caplog
):
    _, settings, calls, transport = erp_runtime
    marker = "rotated-test-credential"
    monkeypatch.setenv("ERP_MODE", "http")
    monkeypatch.setenv("ERP_BASE_URL", "https://isolated.invalid")
    monkeypatch.setenv("ERP_APP_ID", "rotated-test-id")
    monkeypatch.setenv("ERP_APP_SECRET", marker)
    with (
        patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings),
        patch("jun_commerce.infrastructure.erp.jun_commerce_erp._transport", transport),
        TestClient(create_app(research_from_env=True)) as client,
    ):
        token = client.post(
            "/api/v1/auth/login",
            json={"username": "maintainer", "password": "maintainer-rotated-pass"},
        ).json()["access_token"]
        client.headers.update({"Authorization": "Bearer " + token})
        container = client.app.state.container
        old = container.erp_client
        response = client.post(RELOAD, json={"refresh_erp_config": True})
        assert response.json()["erp_config_refreshed"] is True
        current = container.erp_client
        assert current is not old and current is container.supply_chain_service.erp_port
        assert current.snapshot_state() == old.snapshot_state()
        assert all(case.service.erp_port is current for case in container.supply_cases.values())
        assert container.procurement_v2_service.fx_port.erp is current
        assert not calls
        for value in (marker, "rotated-test-id", token, "isolated.invalid"):
            assert value not in response.text and value not in caplog.text


def test_reload_rejects_unpriced_catalog_before_publication(tmp_path, monkeypatch):
    path = tmp_path / "pricing.db"
    install(inventory(), path, monkeypatch)
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        maintainer = login(client, "maintainer")
        version = client.post(RELOAD, headers=maintainer).json()["snapshot_version"]
        line = pending_line(client)
        before = client.get(CATALOG).json()
        mixed = imported(
            DATA
            | {
                "suppliers": [
                    *DATA["suppliers"],
                    DATA["suppliers"][0] | {"supplier_code": "S002", "name": "供应商乙"},
                ],
                "supplier_quotes": [
                    *DATA["supplier_quotes"],
                    DATA["supplier_quotes"][0] | {"supplier_code": "S002", "currency": "USD"},
                ],
            }
        )
        install(mixed, path, monkeypatch)
        failed = client.post(RELOAD, headers=maintainer)
        assert failed.status_code == 503
        assert "exchange rates" in failed.json()["detail"]
        assert client.get(CATALOG).json() == before
        assert client.post(decide(line), json={"decision": "approve"}).status_code == 200
        assert client.post(resume(line), json={}).json()["erp_po_no"]
        install(inventory(), path, monkeypatch)
        assert client.post(RELOAD, headers=maintainer).json()["snapshot_version"] == version + 1


def test_restored_mixed_supplier_isolated_without_fx(tmp_path, monkeypatch):
    mixed = {"sku": "MIX-2"}
    snapshot = imported(
        DATA
        | {
            "products": [PRODUCT, PRODUCT | mixed],
            "replenishment": [STOCK, STOCK | mixed],
            "suppliers": [
                *DATA["suppliers"],
                DATA["suppliers"][0]
                | {"supplier_code": "S002", "name": "供应商乙", "compliance": "pending"},
            ],
            "supplier_quotes": [
                QUOTE,
                QUOTE | mixed,
                QUOTE | mixed | {"supplier_code": "S002", "currency": "USD"},
            ],
        }
    )
    install(snapshot, tmp_path / "mixed.db", monkeypatch)
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        line = pending_line(client)
        body = ORDER | {
            "idempotency_key": "mixed",
            "lines": [ORDER["lines"][0] | {"sku_key": "MIX-2"}],
        }
        plan = client.post(PLANS, json=body).json()
        pending = client.post(
            f"{PLANS}/{plan['plan_id']}/execute", json={"version": plan["version"]}
        ).json()["lines"][0]
        assert client.patch(
            BASE + "/suppliers/S002/compliance",
            json={"version": 0, "reason": "资质复核", "compliance_status": "ok"},
        ).is_success
        catalog = client.get(CATALOG)
        assert catalog.is_success and "CAB-1" in catalog.text and "MIX-2" not in catalog.text
        assert client.post(decide(pending), json={"decision": "approve"}).status_code == 409
        assert client.post(decide(line), json={"decision": "approve"}).is_success
        assert client.post(resume(line), json={}).json()["erp_po_no"]
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        catalog = client.get(CATALOG)
        assert catalog.is_success and "CAB-1" in catalog.text and "MIX-2" not in catalog.text
        assert client.post("/api/v1/supply-chain/runs", json=mixed).status_code == 409
        assert client.post(resume(pending), json={}).status_code == 409
