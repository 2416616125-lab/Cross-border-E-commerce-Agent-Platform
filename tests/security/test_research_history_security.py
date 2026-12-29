from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from jun_commerce.interfaces.api.app import create_app

pytestmark = pytest.mark.usefixtures("account_database")
PATH = "/api/v1/product-research/history"


def login(client, name):
    result = client.post("/api/v1/auth/login", json={"username": name, "password": name + "-demo"})
    assert result.status_code == 200
    return {"Authorization": "Bearer " + result.json()["access_token"]}


def test_history_bearer_grants_ownership_and_redacted_rejections(caplog):
    marker = "synthetic-private@example.test"
    key = uuid4().hex
    item = {
        "record_id": key,
        "query": "smart desk lamp",
        "created": "2026-01-15T12:30:00",
        "stream": True,
        "market": "US",
        "timeframe": "",
        "inputs": {},
        "elapsed": 3,
        "events": [
            {
                "event": "stage",
                "data": {
                    "stage": "market_overview",
                    "status": "completed",
                    "data": {"total_product_count": 12},
                },
            },
            {"event": "complete", "data": {"report_markdown": "report"}},
        ],
    }
    body = {"snapshot": item, "kind": "完整调研", "status": "调研完成"}
    with TestClient(create_app()) as client:
        owner = login(client, "ops_demo")
        buyer = login(client, "buyer_demo")
        for headers, code in [
            ({}, 401),
            ({"X-API-Key": "planner-key"}, 401),
            ({**owner, "X-API-Key": "planner-key"}, 401),
            (buyer, 403),
        ]:
            assert client.post(PATH, headers=headers, json=body).status_code == code
            assert client.post(PATH + "/search", headers=headers, json={}).status_code == code
            assert client.get(PATH + "/" + key, headers=headers).status_code == code
        for invalid in (
            {**body, "owner": marker},
            {**body, "extra": marker},
            {**body, "snapshot": {**item, "owner": marker}},
            {**body, "snapshot": {**item, "query": marker}},
            {
                **body,
                "snapshot": {
                    **item,
                    "events": [{"event": "stage", "data": {"status": "running", "text": marker}}],
                },
            },
        ):
            response = client.post(PATH, headers=owner, json=invalid)
            assert response.status_code == 422 and marker not in response.text
        response = client.post(PATH + "/search", headers=owner, json={"owner": marker})
        assert response.status_code == 422 and marker not in response.text
        assert client.post(PATH + "/search", headers=owner, json={}).json()["total"] == 0
        assert client.post(PATH, headers=owner, json=body).status_code == 200
        assert client.get(PATH + "/" + key, headers=owner).status_code == 200
        admin = login(client, "admin")
        assert (
            client.post(
                "/api/v1/admin/accounts/buyer_demo/features",
                headers=admin,
                json={"granted_features": ["research:use"]},
            ).status_code
            == 200
        )
        peer = login(client, "buyer_demo")
        assert client.get(PATH + "/" + key, headers=peer).status_code == 404
        assert client.get(PATH + "/" + key + "?owner=ops_demo", headers=peer).status_code == 422
        assert client.post(PATH + "/search", headers=peer, json={}).json()["total"] == 0
        assert marker not in caplog.text
