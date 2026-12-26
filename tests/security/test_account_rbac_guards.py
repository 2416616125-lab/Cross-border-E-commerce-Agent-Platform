import pytest
from fastapi.testclient import TestClient

from jun_commerce.interfaces.api.app import create_app

ADMIN = "/api/v1/admin/accounts"
OVERVIEW = "/api/v1/maintainer/overview"
ME = "/api/v1/auth/me"
LOGIN = "/api/v1/auth/login"


def _login(client: TestClient, name: str) -> dict[str, str]:
    password = name + "-demo"
    response = client.post(LOGIN, json={"username": name, "password": password})
    assert response.status_code == 200
    assert password not in response.text and "password_hash" not in response.text
    return {"Authorization": "Bearer " + response.json()["access_token"]}


@pytest.mark.parametrize("name", ["maintainer", "buyer_demo"])
def test_admin_boundary(name: str) -> None:
    with TestClient(create_app()) as client:
        headers = _login(client, name)
        assert client.get(ADMIN, headers=headers).status_code == 403
        for path in ("", "/buyer_demo/features", "/buyer_demo/status"):
            assert client.post(ADMIN + path, headers=headers, json={}).status_code == 403
        overview = client.get(OVERVIEW, headers=headers)
        if name == "maintainer":
            assert overview.status_code == 200
            assert overview.json()["tools_count"] > 0
            assert overview.json()["policy_versions"]
            assert "password" not in overview.text and "api_key" not in overview.text
        else:
            assert overview.status_code == 403
        for path in (
            "profit/bridge",
            "product-research/chat",
            "ads/funnel",
            "service/inquiry",
            "approvals/id/decide",
            "supply-chain/runs/id/resume",
        ):
            response = client.post(
                "/api/v1/" + path,
                headers={**headers, "X-API-Key": "planner-key", "X-Role": "admin"},
                json={"role": "admin"},
            )
            assert response.status_code == 403


def test_account_mutations_and_session_revocation() -> None:
    with TestClient(create_app()) as client:
        admin = _login(client, "admin")
        assert client.get(OVERVIEW, headers=admin).status_code == 403
        assert (
            client.post("/api/v1/profit/bridge", headers=admin, json={"order_no": "P1"}).status_code
            == 403
        )
        for target in ("admin", "maintainer"):
            assert (
                client.post(
                    ADMIN + "/" + target + "/status", headers=admin, json={"is_active": False}
                ).status_code
                == 403
            )
            assert (
                client.post(
                    ADMIN + "/" + target + "/features", headers=admin, json={"granted_features": []}
                ).status_code
                == 403
            )
        body = {
            "username": "reader",
            "display_name": "Reader",
            "password": "synthetic-marker",
            "granted_features": ["supply_chain:view"],
        }
        invalid = client.post(ADMIN, headers=admin, json={**body, "account_type": "admin"})
        assert invalid.status_code == 422
        created = client.post(ADMIN, headers=admin, json=body)
        assert created.status_code == 200 and created.json()["account_type"] == "business"
        reader = client.post(LOGIN, json={"username": "reader", "password": body["password"]})
        credential = {"Authorization": "Bearer " + reader.json()["access_token"]}
        assert client.get("/api/v1/audit/ledger", headers=credential).status_code == 200
        assert (
            client.post("/api/v1/supply-chain/runs", headers=credential, json={}).status_code == 403
        )
        sessions = [_login(client, "buyer_demo") for _ in range(2)]
        for active in (False, True):
            assert (
                client.post(
                    ADMIN + "/buyer_demo/status", headers=admin, json={"is_active": active}
                ).status_code
                == 200
            )
            for headers in sessions:
                denied = client.get(ME, headers=headers)
                assert denied.status_code == 401 and denied.json() == {"detail": "Unauthorized"}
            if not active:
                assert (
                    client.post(
                        LOGIN, json={"username": "buyer_demo", "password": "buyer_demo-demo"}
                    ).status_code
                    == 401
                )
        buyer = _login(client, "buyer_demo")
        assert client.post("/api/v1/auth/logout", headers=buyer).status_code == 200
        assert client.get(ME, headers=buyer).status_code == 401
        listing = client.get(ADMIN, headers=admin)
        assert len(listing.json()["audit_entries"]) == 3
        for response in (listing, created, invalid, client.get(ME, headers=admin)):
            for value in (
                "password_hash",
                "token_hash",
                body["password"],
                admin["Authorization"][7:],
            ):
                assert value not in response.text


def test_invalid_bearer_never_falls_back() -> None:
    with TestClient(create_app()) as client:
        assert client.get(ME).status_code == 401
        for auth in ("Bearer invalid", "Basic invalid", "Bearer ", ""):
            for path in ("profit/bridge", "supply-chain/runs"):
                response = client.post(
                    "/api/v1/" + path,
                    json={"order_no": "P1"},
                    headers={"Authorization": auth, "X-API-Key": "planner-key"},
                )
                assert response.status_code == 401 and response.json() == {"detail": "Unauthorized"}
        cs = _login(client, "cs_demo")
        assert client.post("/api/v1/service/history-audit", headers=cs, json={}).status_code == 403
        assert (
            client.post(
                "/data-lab/knowledge/search", headers=cs, json={"query": "退货政策"}
            ).status_code
            == 200
        )


def test_bearer_run_approval_and_policy_boundaries() -> None:
    with TestClient(create_app()) as client:
        buyer = _login(client, "buyer_demo")
        ops = _login(client, "ops_demo")
        runs = "/api/v1/supply-chain/runs"
        run = client.post(
            runs, headers=buyer, json={"claimed_role": "planner", "idempotency_key": "bearer-test"}
        )
        assert run.status_code == 200
        pending = run.json()
        assert pending["status"] == "pending_approval"
        decision = f"/api/v1/approvals/{pending['approval_id']}/decide"
        approval = {"decision": "approve", "claimed_role": "approver_director"}
        assert client.post(decision, headers=buyer, json=approval).status_code == 403
        approved = client.post(decision, headers=ops, json=approval)
        assert approved.status_code == 200 and approved.json()["approvals_received"] == ["采购经理"]
        resume = f"{runs}/{pending['run_id']}/resume"
        assert client.post(resume, headers={**buyer, "X-API-Key": "planner-key"}).status_code == 403
        assert client.post(resume, headers=ops).status_code == 200
        policy = "/api/v1/supply-chain/autonomy"
        change = {"autonomy_level": "assisted"}
        assert client.post(policy, headers=ops, json=change).status_code == 403
        maintainer = _login(client, "maintainer")
        assert client.post(policy, headers=maintainer, json=change).status_code == 200


def test_configured_container_isolated_from_demo_sessions() -> None:
    from dataclasses import replace

    from pydantic import SecretStr

    from jun_commerce.interfaces.api.deps import build_default_container

    demo = build_default_container()
    with TestClient(create_app(demo)) as client:
        headers = _login(client, "admin")
    configured = replace(
        demo,
        settings=demo.settings.model_copy(
            update={"service_api_key": SecretStr("synthetic-marker")}
        ),
    )
    with TestClient(create_app(configured)) as client:
        assert client.get(ME, headers=headers).status_code == 401
        assert (
            client.post(LOGIN, json={"username": "admin", "password": "admin-demo"}).status_code
            == 401
        )
