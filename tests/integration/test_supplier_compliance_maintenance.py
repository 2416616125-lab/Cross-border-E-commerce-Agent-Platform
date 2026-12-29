"""Supplier changes apply to live facts and unplaced orders, including after restart."""

import pytest
from fastapi.testclient import TestClient

from jun_commerce.interfaces.api.app import create_app

from .test_erp_hot_reload import CATALOG, ORDER, REQUEST, inventory, pending_line
from .test_procurement_v2_imported_stock import install
from .test_purchase_plans import BASE, PLANS, PREVIEW, decide, login, resume

SUPPLIERS = BASE + "/suppliers"
PATCH = SUPPLIERS + "/S001/compliance"


def change(status, version):
    return {
        "version": version,
        "reason": "资质复核",
        "compliance_status": status,
        "quality_note": "抽检通过",
    }


def test_restore_filtered_quote_and_recheck_version(tmp_path, monkeypatch):
    install(inventory("pending"), tmp_path / "stock.db", monkeypatch)
    with TestClient(create_app()) as client:
        buyer = login(client, "buyer_demo")
        client.headers.update(login(client))
        (row,) = client.get(SUPPLIERS).json()
        assert row["effective_status"] == "pending" and "CAB-1" not in client.get(CATALOG).text
        body = change("ok", row["version"])
        assert client.patch(PATCH, json=body, headers=buyer).status_code == 403
        saved = client.patch(PATCH, json=body).json()
        assert saved["version"] == row["version"] + 1 and saved["updated_by"] == "ops_demo"
        assert client.patch(PATCH, json=body).status_code == 409
        assert "抽检通过" in client.get(CATALOG).text
        assert client.post(PREVIEW, json=REQUEST).json()["status"] == "planned"
    with TestClient(create_app()) as client:
        client.headers.update(login(client))
        assert client.get(SUPPLIERS).json() == [saved]
        expired = change("ok", saved["version"]) | {"valid_to": "2000-01-01"}
        assert client.patch(PATCH, json=expired).json()["effective_status"] == "expired"
        assert "CAB-1" not in client.get(CATALOG).text


@pytest.mark.parametrize("placed", [True, False])
def test_recheck_dispatch_but_keep_tracking(tmp_path, monkeypatch, placed):
    install(inventory(), tmp_path / "stock.db", monkeypatch)
    with TestClient(create_app()) as client:
        admin = login(client, "admin")
        client.headers.update(login(client))
        line = pending_line(client)
        assert client.post(decide(line), json={"decision": "approve"}).json()["state"] == "approved"
        if placed:
            receipt = client.post(resume(line), json={}).json()["erp_po_no"]
            assert receipt
        blocked = client.patch(PATCH, json=change("blocked", 0), headers=admin).json()
        assert blocked["effective_status"] == "blocked"
        assert "CAB-1" not in client.get(CATALOG).text
        assert not client.post(PREVIEW, json=REQUEST).json()["plans"]
        assert client.post(PLANS, json=ORDER | {"idempotency_key": "another"}).status_code == 422
        if placed:
            result = client.post(resume(line), json={"as_of": "2027-01-01"}).json()
            assert (
                result["erp_po_no"] == receipt and result["arrival_tracking"]["status"] == "arrived"
            )
        else:
            assert client.post(resume(line), json={}).status_code == 409
            assert client.patch(PATCH, json=change("ok", blocked["version"])).is_success
            assert client.post(resume(line), json={}).json()["erp_po_no"]


@pytest.mark.usefixtures("account_database")
def test_postgres_workers_recheck_submission_execution_and_read_only_access(monkeypatch):
    from jun_commerce.config import AccountSettings
    from jun_commerce.infrastructure.repositories.accounts_postgres import initialize_accounts
    from jun_commerce.infrastructure.repositories.purchase_plans import PostgresPlanStore

    monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB")
    # Migrate the isolated schema before importing stock, just as app startup does.
    store = PostgresPlanStore(initialize_accounts(AccountSettings()).get_secret_value())
    snapshot = inventory()
    store.import_stock(snapshot)
    assert store.stock() == snapshot
    with TestClient(create_app()) as writer, TestClient(create_app()) as buyer:
        admin = login(writer, "admin")
        assert writer.post(
            "/api/v1/admin/accounts",
            headers=admin,
            json={
                "username": "reader",
                "password": "reader-demo",
                "display_name": "只读",
                "granted_features": ["supply_chain:view"],
            },
        ).is_success
        read = login(writer, "reader")
        assert writer.get(SUPPLIERS, headers=read).is_success
        assert writer.patch(PATCH, json=change("ok", 0), headers=read).status_code == 403
        assert writer.post(BASE + "/erp/reload", headers=read).status_code == 403
        writer.headers.update(login(writer, "maintainer"))
        buyer.headers.update(login(buyer, "buyer_demo"))
        assert "CAB-1" in buyer.get(CATALOG).text
        response = buyer.post(PLANS, json=ORDER | {"submit": False})
        assert response.status_code == 200, response.text
        draft = response.json()
        path = PLANS + "/" + draft["plan_id"]
        assert writer.patch(PATCH, json=change("pending", 0)).is_success
        assert buyer.post(path + "/submit", json={"version": draft["version"]}).status_code == 422
        assert writer.patch(PATCH, json=change("ok", 1)).is_success
        submitted = buyer.post(path + "/submit", json={"version": draft["version"]}).json()
        assert writer.patch(PATCH, json=change("blocked", 2)).is_success
        assert (
            buyer.post(path + "/execute", json={"version": submitted["version"]}).status_code == 422
        )
        assert buyer.get(PLANS).json()[0]["status"] == "submitted"
