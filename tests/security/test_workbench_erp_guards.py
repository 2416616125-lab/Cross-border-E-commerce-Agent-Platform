from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from typer.testing import CliRunner

from jun_commerce.config import Settings
from jun_commerce.domain.shared.accounts import AccountType
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.erp.refund_evidence import ERPRefundEvidenceAdapter
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container, runtime_accounts
from jun_commerce.interfaces.cli.main import app as cli

API = "jun_commerce.interfaces.api.app."
CLI = "jun_commerce.interfaces.cli.main."
TRANSPORT = "jun_commerce.infrastructure.erp.jun_commerce_erp._transport"


def configured(**updates):
    return Settings(
        _env_file=None,
        erp_mode="http",
        llm_provider="stub",
        research_data_mode="golden",
        seed_demo_accounts=False,
        erp_base_url="https://guard.invalid",
        erp_app_id="guard-client",
        erp_app_secret=SecretStr("guard-secret"),
        service_api_key=None,
    ).model_copy(update=updates)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"seed_demo_accounts": True}, "Disable SEED_DEMO_ACCOUNTS"),
        *[
            ({"erp_base_url": url}, "Invalid ERP base URL")
            for url in (
                "http://guard.invalid",
                "https://user:guard-secret@guard.invalid",
                "https://guard.invalid?q=guard-secret",
                "https://guard.invalid/\n",
            )
        ],
        ({"erp_app_id": None}, "Missing ERP HTTP configuration"),
        ({"erp_app_id": " "}, "Missing ERP HTTP configuration"),
        ({"erp_app_secret": None}, "Missing ERP HTTP configuration"),
        ({"erp_app_secret": SecretStr(" ")}, "Missing ERP HTTP configuration"),
        ({"service_store_name": "Store\n"}, "Invalid ERP store name"),
    ],
)
def test_invalid_configuration_precedes_database_and_transport(change, reason):
    settings = configured(**change)
    with (
        patch(API + "get_settings", return_value=settings),
        patch(CLI + "get_settings", return_value=settings),
        patch(API + "runtime_accounts") as accounts,
        patch(CLI + "_prepare_database") as database,
        patch(CLI + "uvicorn.run") as serve,
        patch(TRANSPORT) as remote,
    ):
        with (
            pytest.raises(ValueError, match=reason) as failure,
            TestClient(create_app(research_from_env=True)),
        ):
            pytest.fail("unexpected startup")
        result = CliRunner().invoke(cli, ["serve"])
        assert result.exit_code == 1 and "配置无效" in result.output
        for marker in ("guard.invalid", "guard-client", "guard-secret"):
            assert marker not in str(failure.value) + result.output
        for target in (accounts, database, serve, remote):
            target.assert_not_called()


@pytest.mark.parametrize("unsafe", ["business", "admin", "maintainer"])
def test_existing_accounts_are_preserved(account_database, monkeypatch, unsafe):
    for name in ("admin", "maintainer"):
        if unsafe != name:
            monkeypatch.setenv(name.upper() + "_INITIAL_PASSWORD", name + "-changed")
    accounts = runtime_accounts("workbench")
    _, admin = accounts.login("admin", "admin-demo" if unsafe == "admin" else "admin-changed")
    if unsafe != "business":
        for account in accounts.list_accounts(admin):
            if account.account_type is AccountType.BUSINESS:
                accounts.set_account_active(admin, account.account_id, False)
    before = accounts.list_accounts(admin)
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "false")
    error = "Disable demo accounts" if unsafe == "business" else "Rotate default demo passwords"
    with (
        patch(API + "get_settings", return_value=configured()),
        patch(TRANSPORT) as remote,
        pytest.raises(ValueError, match=error),
        TestClient(create_app(research_from_env=True)),
    ):
        pytest.fail("unexpected startup")
    remote.assert_not_called()
    assert accounts.list_accounts(admin) == before


@pytest.mark.parametrize("injected", [False, True])
def test_public_keys_rejected(account_database, monkeypatch, injected):
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "false")
    monkeypatch.setenv("ADMIN_INITIAL_PASSWORD", "admin-changed")
    monkeypatch.setenv("MAINTAINER_INITIAL_PASSWORD", "maintainer-changed")
    settings = configured()
    with patch(API + "get_settings", return_value=settings), patch(TRANSPORT) as remote:
        app = (
            create_app(build_default_container(settings))
            if injected
            else create_app(research_from_env=True)
        )
        with TestClient(app) as client:
            for key in (
                "planner-key",
                "buyer-key",
                "key-cs-agent",
                "key-admin",
                "procurement-manager-key",
            ):
                for method, path in (
                    ("GET", "supply-chain/overview"),
                    ("GET", "approvals/pending-purchases"),
                    ("POST", "approvals/unknown/decide"),
                    ("POST", "service/inquiry"),
                ):
                    result = client.request(method, "/api/v1/" + path, headers={"X-API-Key": key})
                    assert result.status_code in (401, 403)
        remote.assert_not_called()


def test_return_number_privacy_before_lookup():
    client = Mock()
    client.list_sales_returns.return_value = {"items": [], "total": 0}
    evidence = ERPRefundEvidenceAdapter(client, store_name="Store")
    for number in ("13800138000", "test@example.invalid", "11010519491231002X"):
        assert evidence.lookup(order_no="O1", return_no=number, actor_role=Role.CS_AGENT) is None
    client.list_sales_returns.assert_not_called()
    for number in ("RET-2026-001", "RMA-1001", "RTN_9981"):
        evidence.lookup(order_no="O1", return_no=number, actor_role=Role.CS_AGENT)
        client.list_sales_returns.assert_called_once_with(q=number, offset=0, limit=100)
        client.reset_mock()
