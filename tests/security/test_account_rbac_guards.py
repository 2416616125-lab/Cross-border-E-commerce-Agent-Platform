from unittest.mock import Mock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient

pytestmark = pytest.mark.usefixtures("account_database")

ADMIN = "/api/v1/admin/accounts"
OVERVIEW = "/api/v1/maintainer/overview"
ME = "/api/v1/auth/me"
LOGIN = "/api/v1/auth/login"


ORIGINS = ["https://workbench.test", "http://localhost", "http://127.0.0.1", "http://[::1]"]


@pytest.mark.parametrize("origin", ORIGINS)
@pytest.mark.parametrize(
    "port",
    ["8_080", "+8443", "08080", "", " 8080", "８０８０", "0", "-1", "65536", "70000", "abc", "bad"],
)
def test_invalid_port_rejected_before_credentials(origin: str, port: str) -> None:
    calls = Mock()
    api = WorkbenchApiClient.__new__(WorkbenchApiClient)
    with patch.object(httpx, "Client") as constructor, pytest.raises(ValueError) as error:
        api.__init__(f"{origin}:{port}", "token-marker", transport=httpx.MockTransport(calls))
    constructor.assert_not_called()
    calls.assert_not_called()
    assert getattr(api, "bearer_token", None) is None
    assert str(error.value) == "无效服务地址"


@pytest.mark.parametrize("origin", ORIGINS)
@pytest.mark.parametrize("port", [None, 1, 65535, 8000, 8443, 443, 80])
def test_credentials_sent_to_valid_port(origin: str, port: int | None) -> None:
    base = origin if port is None else f"{origin}:{port}"
    default_port = 443 if origin.startswith("https://") else 80
    calls = Mock(return_value=httpx.Response(200, json={}))
    with WorkbenchApiClient(base, "token-marker", transport=httpx.MockTransport(calls)) as api:
        api.me()
    calls.assert_called_once()
    request = calls.call_args.args[0]
    assert request.url.scheme == httpx.URL(base).scheme
    assert request.url.host == httpx.URL(base).host
    assert request.url.port == (None if port == default_port else port)
    assert request.headers["Authorization"] == "Bearer token-marker"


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
        assert client.get("/api/v1/audit/ledger", headers=credential).status_code == 403
        dashboard = client.post("/api/v1/supply-chain/audit-dashboard", headers=credential, json={})
        assert dashboard.status_code == 200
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


def test_anonymous_business_requests_fail_before_processing() -> None:
    with TestClient(create_app()) as client:
        for path, payload in (
            ("/api/v1/product-research/chat", {"query": "你好"}),
            ("/api/v1/product-research/pipeline/stream", {"keyword": "mouse", "timeframe": "4m"}),
            ("/api/v1/profit/bridge", {"order_no": "P1"}),
            ("/api/v1/ads/funnel", {}),
            ("/api/v1/audit/ledger", None),
            ("/api/v1/supply-chain/replenish", {}),
            ("/api/v1/service/inquiry", {"message": "退货"}),
            ("/data-lab/knowledge/search", {"query": "退货"}),
            ("/api/v1/approvals/unknown/decide", {"decision": "reject"}),
        ):
            response = client.get(path) if payload is None else client.post(path, json=payload)
            assert response.status_code == 401, path
            assert response.json() == {"detail": "Unauthorized"}
        assert not client.app.state.container.control_plane.ledger


def test_dropping_revoked_authorization_does_not_restore_access() -> None:
    path = "/api/v1/profit/bridge"
    with TestClient(create_app()) as client:
        for disable in (False, True):
            ops = _login(client, "ops_demo")
            assert client.post(path, headers=ops, json={"order_no": "P1"}).status_code == 200
            if disable:
                result = client.post(
                    ADMIN + "/ops_demo/status",
                    headers=_login(client, "admin"),
                    json={"is_active": False},
                )
            else:
                result = client.post("/api/v1/auth/logout", headers=ops)
            assert result.status_code == 200
            for headers in ({}, ops, {**ops, "X-API-Key": "finance-key"}):
                denied = client.post(path, headers=headers, json={"order_no": "P1"})
                assert denied.status_code == 401 and denied.json() == {"detail": "Unauthorized"}


def test_legacy_keys_are_scoped_to_server_roles() -> None:
    with TestClient(create_app()) as client:
        for path, key in (
            ("product-research/chat", "viewer-key"),
            ("profit/bridge", "planner-key"),
            ("ads/funnel", "finance-key"),
            ("audit/ledger", "ads-operator-key"),
        ):
            method = "GET" if path == "audit/ledger" else "POST"
            for value, status in ((key, 403), ("unknown", 401)):
                response = client.request(
                    method,
                    "/api/v1/" + path,
                    headers={"X-API-Key": value, "X-Role": "admin"},
                    json={},
                )
                assert response.status_code == status
        for protected in (ADMIN, OVERVIEW, ME):
            assert client.get(protected, headers={"X-API-Key": "planner-key"}).status_code == 401


@pytest.mark.parametrize("execute", [False, True])
def test_manager_rejection_after_approval(execute: bool) -> None:
    with TestClient(create_app()) as client:
        manager = _login(client, "ops_demo")
        assert client.get(ME, headers=manager).json()["approver_roles"] == ["approver_manager"]
        runs = "/api/v1/supply-chain/runs"
        pending = client.post(
            runs, headers=manager, json={"idempotency_key": "manager-review"}
        ).json()
        assert pending["status"] == "pending_approval"
        path = f"/api/v1/approvals/{pending['approval_id']}/decide"
        approve = {"decision": "approve"}
        reject = {"decision": "reject", "reason": "复核"}
        approved = client.post(path, headers=manager, json=approve)
        assert approved.status_code == 200 and approved.json()["state"] == "approved"
        assert approved.json()["required_approvers"] == ["采购经理"]
        assert client.post(path, headers=manager, json=approve).status_code == 403
        other = _login(client, "buyer_demo")
        assert client.post(path, headers=other, json=reject).status_code == 403
        assigned = client.post(
            ADMIN + "/buyer_demo/features",
            headers=_login(client, "admin"),
            json={"granted_features": ["approval:decide"], "approver_roles": ["approver_finance"]},
        )
        assert assigned.status_code == 200
        assert client.post(path, headers=other, json=reject).status_code == 403
        resume = f"{runs}/{pending['run_id']}/resume"
        plane = client.app.state.container.control_plane
        if execute:
            assert client.post(resume, headers=manager).status_code == 200
            assert plane.get_approval(pending["approval_id"]).state.value == "executed"
            assert client.post(path, headers=manager, json=reject).status_code == 409
            assert plane.get_approval(pending["approval_id"]).state.value == "executed"
        else:
            rejected = client.post(path, headers=manager, json=reject)
            assert rejected.status_code == 200 and rejected.json()["state"] == "rejected"
            assert client.post(resume, headers=manager).json()["status"] == "rejected"


def test_route_policies_are_exhaustive_and_default_deny() -> None:
    from jun_commerce.interfaces.api.app import _ROUTE_POLICIES

    app = create_app()
    routes = {
        (method, route.path)
        for route in app.routes
        if route.path.startswith(("/api/v1/", "/data-lab/", "/health"))
        for method in route.methods
    }
    assert routes == set(_ROUTE_POLICIES)
    assert {key for key, policy in _ROUTE_POLICIES.items() if policy == "research_history"} == {
        ("POST", "/api/v1/product-research/history"),
        ("POST", "/api/v1/product-research/history/search"),
        ("GET", "/api/v1/product-research/history/{record_id}"),
    }
    assert {key for key, policy in _ROUTE_POLICIES.items() if policy == "public"} == {
        ("GET", "/health"),
        ("GET", "/api/v1/tools"),
        ("POST", LOGIN),
    }

    @app.post("/api/v1/supply-chain/unassigned")
    def unassigned() -> None:
        pytest.fail("Unassigned handler reached")

    with TestClient(app) as client:
        for headers in ({"X-API-Key": "planner-key"}, _login(client, "ops_demo")):
            assert (
                client.post("/api/v1/supply-chain/unassigned", headers=headers).status_code == 403
            )


@pytest.mark.parametrize("branch", ["ledger", "audit-dashboard", "scenario", "run"])
def test_supply_chain_read_matrix(branch: str) -> None:
    from unittest.mock import Mock, patch

    from jun_commerce.application import SupplyChainService
    from jun_commerce.domain.shared import ActionLedger, Role
    from jun_commerce.infrastructure.knowledge import InMemoryApiKeyRoleResolver
    from jun_commerce.interfaces.api.deps import build_default_container

    container = build_default_container()
    container.api_key_resolver = InMemoryApiKeyRoleResolver(
        {role.value + "-key": role for role in Role}
    )
    with TestClient(create_app(container)) as client:
        planner = {"X-API-Key": "planner-key"}
        run = client.post(
            "/api/v1/supply-chain/runs", headers=planner, json={"idempotency_key": "read-matrix"}
        )
        assert run.status_code == 200
        path = "/api/v1/supply-chain/explain"
        if branch == "ledger":
            path = "/api/v1/audit/ledger"
        elif branch == "audit-dashboard":
            path = "/api/v1/supply-chain/audit-dashboard"
        body = {"run_id": run.json()["run_id"]} if branch == "run" else {}

        def check(headers: dict[str, str], status: int, *, forge: bool = False) -> None:
            response = client.request(
                "GET" if branch == "ledger" else "POST",
                path,
                headers={**headers, "X-Role": "admin"},
                json={**body, "claimed_role": "planner"} if forge else body,
            )
            assert response.status_code == status
            if status != 200:
                assert response.json() == {
                    "detail": "Forbidden" if status == 403 else "Unauthorized"
                }

        admin = _login(client, "admin")
        revoked = _login(client, "buyer_demo")
        assert client.post("/api/v1/auth/logout", headers=revoked).status_code == 200
        disabled = _login(client, "buyer_demo")
        assert (
            client.post(
                ADMIN + "/buyer_demo/status", headers=admin, json={"is_active": False}
            ).status_code
            == 200
        )
        without_view = _login(client, "finance_demo")
        maintainer = _login(client, "maintainer")
        llm = Mock()
        with (
            patch.object(container.supply_chain_service, "llm", llm),
            patch.object(ActionLedger, "query") as query,
            patch.object(ActionLedger, "build_dashboard") as dashboard,
            patch.object(SupplyChainService, "get_checkpoint") as lookup,
            patch.object(SupplyChainService, "_preview_replenishment") as preview,
        ):
            for headers in (
                {},
                {"X-API-Key": "invalid"},
                revoked,
                disabled,
                {**planner, **revoked},
                {**planner, "Authorization": "Bearer invalid"},
            ):
                check(headers, 401)
            for role in ("ads_operator", "cs_agent", "finance", "safety_officer"):
                check({"X-API-Key": role + "-key"}, 403)
                check({"X-API-Key": role + "-key"}, 403, forge=True)
            for headers in (admin, without_view, {**planner, **without_view}):
                check(headers, 403)
            if branch != "ledger":
                check(maintainer, 403)
            for call in (query, dashboard, lookup, preview, llm.complete):
                call.assert_not_called()

        for role in (
            "viewer",
            "planner",
            "buyer",
            "admin",
            "approver_manager",
            "approver_finance",
            "approver_director",
        ):
            check({"X-API-Key": role + "-key"}, 403 if branch == "ledger" else 200)
        check(_login(client, "ops_demo"), 403 if branch == "ledger" else 200)
        if branch == "ledger":
            check(maintainer, 200)


def test_runtime_settings_are_versioned_and_allowlisted() -> None:
    from jun_commerce.interfaces.api.admin_config import ALLOWED_RUNTIME_CONFIG_FIELDS

    path = "/api/v1/admin/runtime-config"
    with TestClient(create_app()) as client:
        headers = _login(client, "admin")
        initial = client.get(path, headers=headers).json()
        assert set(initial) == ALLOWED_RUNTIME_CONFIG_FIELDS | {
            "updated_at",
            "updated_by",
            "persisted",
            "version",
            "secrets_managed_via_env",
        }
        values = {k: initial[k] for k in ALLOWED_RUNTIME_CONFIG_FIELDS}
        values.update(expected_version=initial["version"], research_max_paid_requests=12)
        for invalid in (
            {"default_target_profit_margin": 0.25},
            {"cache_ttl_hours": True},
            {"database_url": "invalid"},
        ):
            assert client.put(path, headers=headers, json=values | invalid).status_code == 422
        saved = client.put(path, headers=headers, json=values)
        assert saved.status_code == 200 and saved.json()["research_max_paid_requests"] == 12
        assert client.put(path, headers=headers, json=values).status_code == 409
        assert client.get(path, headers=headers).json() == saved.json()


def test_data_lab_requires_one_key_and_ignores_role_overrides() -> None:
    from jun_commerce.domain.shared.control_plane import Role
    from jun_commerce.infrastructure.knowledge import load_golden_service_cases

    key = next(k for k, v in load_golden_service_cases().api_keys.items() if v is Role.CS_AGENT)
    path = "/data-lab/documents"
    with TestClient(create_app()) as client:
        assert client.get(path, headers=_login(client, "admin")).status_code == 401
        assert client.get(path, headers=[("x-api-key", key)] * 2).status_code == 401
        assert client.get(path, headers={"x-api-key": "invalid"}).status_code == 403
        headers = {"x-api-key": key, "x-role": "admin"}
        listing = client.get(path + "?role=admin", headers=headers).json()
        assert listing["role"] == Role.CS_AGENT.value
        assert all(not d["name"].endswith("-restricted.md") for d in listing["documents"])
        for name in ("after-sales-manual-restricted.md", "unknown.md", "AGENTS.md"):
            missing = client.get(path + "/" + name, headers=headers)
            assert missing.status_code == 404 and missing.json() == {"detail": "Document not found"}
        report = client.get("/data-lab/warehouse/tables", headers=headers).json()
        assert {t["table_name"] for t in report["tables"]} == {
            "knowledge_rules",
            "rma_records",
            "service_conversation_turns",
        }


def test_operations_import_replay_and_policy_version() -> None:
    base = "/api/v1/operations/"
    with TestClient(create_app()) as client:
        headers = _login(client, "ops_demo")
        store = {"store_id": "US-DEMO"}
        month = store | {"month": "2026-12"}
        fields = month | {"evidence_type": "bank_receipt", "idempotency_key": "receipt-replay"}
        item = {"reference": "import-101", "evidence_date": "2026-12-13", "amount": "10.05"}
        path = base + "evidence/import"
        saved = client.post(
            path, headers=headers, json=fields | {"format": "json", "items": [item]}
        )
        assert saved.status_code == 200 and saved.json()["items"][0]["amount_cents"] == 1005
        csv = "reference,evidence_date,amount\nimport-101,2026-12-13,10.05"
        replay = client.post(
            path, headers=headers, json=fields | {"format": "csv", "csv_content": csv}
        )
        assert replay.json()["replayed"]
        conflict = fields | {"format": "json", "items": [item | {"amount": "10.06"}]}
        assert client.post(path, headers=headers, json=conflict).status_code == 409
        listing = client.post(base + "evidence/list", headers=headers, json=month).json()
        assert listing["items"] == saved.json()["items"]
        policy = client.post(base + "search-policy/get", headers=headers, json=store).json()
        update = store | dict(
            version=policy["version"],
            brand_terms=["Example"],
            trademarks=["Other"],
            prohibited_phrases=["unverified"],
            source="manual",
            policy_version="v2",
            note="review",
        )
        path = base + "search-policy/upsert"
        invalid = update | {"linked_rule_ids": ["missing-rule"]}
        assert client.post(path, headers=headers, json=invalid).status_code == 422
        assert client.post(path, headers=headers, json=update).json()["brand_terms"] == ["Example"]
        assert client.post(path, headers=headers, json=update).status_code == 409
