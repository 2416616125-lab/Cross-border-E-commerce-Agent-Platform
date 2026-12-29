"""Credential transitions across the authenticated API."""

import pytest
from fastapi.testclient import TestClient

from jun_commerce.interfaces.api.app import create_app

pytestmark = pytest.mark.usefixtures("account_database")
LOGIN = "/api/v1/auth/login"
CHANGE = "/api/v1/auth/change-password"
ME = "/api/v1/auth/me"
RESET = "/api/v1/admin/accounts/{}/password"


def auth(client, name):
    response = client.post(LOGIN, json={"username": name, "password": name + "-demo"})
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_reset_requires_admin_business_target_and_preserves_disabled_state(caplog):
    with TestClient(create_app()) as api:
        admin, buyer, maintenance = [auth(api, n) for n in ("admin", "buyer_demo", "maintainer")]
        marker = "secret-reset-marker"
        body = {"new_password": marker}
        path = RESET.format("buyer_demo")
        for headers, code in ((buyer, 403), (maintenance, 403), ({"X-API-Key": "admin"}, 401)):
            assert api.post(path, headers=headers, json=body).status_code == code
        for target in ("admin", "maintainer"):
            assert api.post(RESET.format(target), headers=admin, json=body).status_code == 403
        assert api.post(path, headers=admin, json={**body, "is_active": True}).status_code == 422
        assert api.get(ME, headers=buyer).status_code == 200
        status = "/api/v1/admin/accounts/buyer_demo/status"
        assert api.post(status, headers=admin, json={"is_active": False}).status_code == 200
        response = api.post(path, headers=admin, json=body)
        assert response.status_code == 200
        credentials = {"username": "buyer_demo", "password": marker}
        assert api.post(LOGIN, json=credentials).status_code == 401
        assert api.post(status, headers=admin, json={"is_active": True}).status_code == 200
        assert api.get(ME, headers=buyer).status_code == 401
        assert api.post(LOGIN, json=credentials).status_code == 200
        listing = api.get("/api/v1/admin/accounts", headers=admin)
        audit = listing.json()["audit_entries"]
        assert [x["action"] for x in audit] == ["enable", "reset_password", "disable"]
        assert audit[1]["actor_account_id"] == "admin"
        assert audit[1]["target_account_id"] == "buyer_demo"
        for value in (marker, admin["Authorization"][7:], "password_hash", "token_hash"):
            assert value not in response.text + listing.text + caplog.text


def test_wrong_password_and_locking_across_auth_endpoints():
    with TestClient(create_app()) as api:
        actor = auth(api, "buyer_demo")
        body = {"current_password": "incorrect", "new_password": "updated-123"}
        assert api.post(CHANGE, json=body).status_code == 401
        assert (
            api.post(CHANGE, json={**body, "account_id": "admin"}, headers=actor).status_code == 422
        )
        for _ in range(4):
            assert api.post(CHANGE, json=body, headers=actor).status_code == 401
        deny = api.post(CHANGE, json=body, headers=actor)
        assert deny.status_code == 429 and 0 < int(deny.headers["Retry-After"]) <= 900
        assert api.get(ME, headers=actor).status_code == 200
        for name in ("buyer_demo", "unknown-user"):
            for attempt in range(5):
                r = api.post(LOGIN, json={"username": name, "password": name + "-demo"})
                if name == "buyer_demo" or attempt == 4:
                    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
                    assert r.json() == deny.json()
                else:
                    assert r.status_code == 401 and r.json() == {"detail": "Unauthorized"}
        admin = auth(api, "admin")
        changed = {"new_password": "changed-secret"}
        assert api.post(RESET.format("buyer_demo"), headers=admin, json=changed).status_code == 200
        assert api.get(ME, headers=actor).status_code == 401
        assert (
            api.post(
                LOGIN, json={"username": "buyer_demo", "password": "changed-secret"}
            ).status_code
            == 200
        )
