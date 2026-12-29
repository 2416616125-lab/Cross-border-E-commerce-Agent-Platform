"""ACC-017. Role separation survives credential rotation and API restarts."""

import httpx
import pytest

from jun_commerce.interfaces.web.api_client import WorkbenchApiClient


@pytest.mark.usefixtures("account_database")
def test_acc_017_access_after_password_rotation():
    with WorkbenchApiClient() as current, WorkbenchApiClient() as other:
        for api in (current, other):
            api.login("buyer_demo", "buyer_demo-demo")
        before = current.me()
        current.change_password("buyer_demo-demo", "buyer-new-password")
        assert current.me()["granted_features"] == before["granted_features"]
        with pytest.raises(httpx.HTTPStatusError) as denied:
            other.me()
        assert denied.value.response.status_code == 401
        with pytest.raises(httpx.HTTPStatusError) as denied:
            current.supply_chain_resume("missing")
        assert denied.value.response.status_code == 403
        with WorkbenchApiClient() as admin:
            admin.login("admin", "admin-demo")
            admin.admin_reset_password("buyer_demo", "buyer-reset-123")
        with pytest.raises(httpx.HTTPStatusError) as denied:
            current.me()
        assert denied.value.response.status_code == 401
    with WorkbenchApiClient() as restarted:
        restarted.login("buyer_demo", "buyer-reset-123")
        assert restarted.me()["account_id"] == before["account_id"]
        assert (
            restarted.supply_chain_run(idempotency_key="credential-test")["status"]
            == "pending_approval"
        )


@pytest.mark.usefixtures("account_database")
def test_workbench_change_and_admin_reset(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from jun_commerce.interfaces.web import app

    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    app.st.cache_resource.clear()
    try:
        page = AppTest.from_file(app.__file__, default_timeout=12).run()

        def click(label):
            next(b for b in page.button if b.label == label).click().run()
            assert not page.exception and not page.error

        def login(name):
            page.text_input[0].input(name)
            page.text_input[1].input(name + "-demo")
            click("登录")

        login("buyer_demo")
        click("修改密码")
        for label, value in (
            ("当前密码", "buyer_demo-demo"),
            ("新密码", "updated-sample"),
            ("确认新密码", "updated-sample"),
        ):
            next(t for t in page.text_input if t.label == label).input(value)
        click("保存新密码")
        assert any("密码已修改" in msg.value for msg in page.success)
        with WorkbenchApiClient() as check:
            check.login("buyer_demo", "updated-sample")

        click("退出登录")
        login("admin")
        page.sidebar.radio[1].set_value("账号管理").run()
        page.text_input(key="account_query").input("buyer_demo").run()
        click("账号启停")
        page.text_input(key="reset-new-buyer_demo").input("changed-again")
        page.text_input(key="reset-confirm-buyer_demo").input("changed-again")
        page.checkbox(key="reset-ok-buyer_demo").check()
        click("重置密码")
        with WorkbenchApiClient() as check:
            check.login("buyer_demo", "changed-again")
    finally:
        app.st.cache_resource.clear()
