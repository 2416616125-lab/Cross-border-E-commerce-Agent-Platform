"""Run with streamlit run src/jun_commerce/interfaces/web/app.py."""

import os
from collections.abc import Mapping
from hashlib import sha256

import httpx
import streamlit as st

from jun_commerce.interfaces.web.api_client import WorkbenchApiClient, validate_remote_base_url
from jun_commerce.interfaces.web.presentation import (
    ADMIN,
    ADS,
    ANALYSIS,
    HOME,
    LOG,
    MAINTAINER,
    MESSAGES,
    PAGES,
    PROFIT,
    RESEARCH,
    SERVICE,
    SUPPLY,
    apply_theme,
    heading,
    login_cover,
    navigation,
)
from jun_commerce.interfaces.web.research_history import ResearchHistory
from jun_commerce.interfaces.web.view_research import _research_chat as _research_chat
from jun_commerce.interfaces.web.view_research import (
    clear_question,
    clear_research_session,
    synchronous,
)
from jun_commerce.interfaces.web.view_research import research as research_page

BADGES = {"admin": "管理员", "maintainer": "维护人员", "business": "业务账号"}
DEFAULT_API_URL = "http://127.0.0.1:8000"


def research(client: WorkbenchApiClient) -> None:
    synchronous(client, st)


def features(account: Mapping[str, object]) -> set[str]:
    grants = account.get("granted_features")
    allowed = (
        {item for item in grants if isinstance(item, str)} if isinstance(grants, list) else set()
    )
    # The API requires a decision grant and an assigned approver role.
    if not account.get("approver_roles"):
        allowed.discard("approval:decide")
    return allowed


def build_navigation(account: Mapping[str, object]) -> list[str]:
    kind = account.get("account_type")
    if kind == "admin":
        return [ADMIN]
    if kind == "maintainer":
        return [MAINTAINER]
    if kind != "business":
        return []
    grants = features(account)
    pages = [page for page, required in PAGES.items() if required & grants]
    return pages or (
        [ANALYSIS] if grants & {"management:view", "service:safety_compliance"} else []
    )


@st.cache_resource(scope="session", on_release=WorkbenchApiClient.close)
def _session_client(endpoint: str | None) -> WorkbenchApiClient:
    return WorkbenchApiClient(endpoint)


def _deployment_endpoint() -> str | None:
    mode = os.environ.get("JUN_COMMERCE_WEB_MODE", "online")
    if mode == "online":
        return os.environ.get("JUN_COMMERCE_WEB_API_URL", DEFAULT_API_URL)
    if mode == "offline" and "JUN_COMMERCE_WEB_API_URL" not in os.environ:
        return None
    raise ValueError("登录服务配置异常")


def _clear_workspace() -> None:
    """Discard widget state, reports and local history on logout or permission change."""
    clear_research_session(st)
    for name in list(st.session_state):
        if name not in {"backend", "expired"}:
            del st.session_state[name]


def _expire_session() -> None:
    _clear_workspace()
    if "backend" in st.session_state:
        # Release the cached client without creating a connection to the old service.
        _session_client.clear(st.session_state.pop("backend"))
        st.session_state["expired"] = True


def _rate_limit(exc: httpx.HTTPStatusError) -> None:
    wait = exc.response.headers.get("Retry-After")
    st.error(f"尝试次数过多，请在 {wait} 秒后重试。" if wait else "尝试次数过多，请稍后重试。")


@st.dialog("修改密码")
def _password_dialog(client: WorkbenchApiClient) -> None:
    st.caption("修改后，此账号在其他设备上的会话将失效。")
    with st.form("change_password", clear_on_submit=True, border=False, enter_to_submit=False):
        current = st.text_input("当前密码", type="password", autocomplete="current-password")
        new = st.text_input(
            "新密码",
            type="password",
            autocomplete="new-password",
            help="8 至 1024 个字符，不能与当前密码相同。",
        )
        confirm = st.text_input("确认新密码", type="password", autocomplete="new-password")
        if st.form_submit_button("保存新密码", type="primary"):
            if not current or not new.strip() or not 8 <= len(new) <= 1024 or new == current:
                st.error("请填写当前密码，并设置 8 至 1024 个字符的不同新密码。")
            elif new != confirm:
                st.error("两次输入的新密码不一致。")
            else:
                try:
                    client.change_password(current, new)
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 429:
                        _rate_limit(exc)
                    elif exc.response.status_code == 401:
                        st.error("当前密码不正确或会话已过期。")
                    else:
                        st.error("密码未修改，请检查输入或稍后重试。")
                except (httpx.RequestError, ValueError):
                    st.error("无法确认修改结果，请重新登录核实。")
                else:
                    st.success("密码已修改，其他会话已退出。")


def _login(endpoint: str | None) -> None:
    login_cover()
    st.title("账号登录", anchor=False)
    scope = sha256(endpoint.encode()).hexdigest() if endpoint is not None else "local"
    with st.form(f"login-{scope}", clear_on_submit=True, border=False):
        username = st.text_input(
            "用户名",
            placeholder="请输入用户名",
            autocomplete="username",
            icon=":material/person:",
            label_visibility="collapsed",
        )
        password = st.text_input(
            "密码",
            type="password",
            placeholder="请输入密码",
            autocomplete="current-password",
            icon=":material/lock:",
            label_visibility="collapsed",
        )
        if st.form_submit_button("登录", type="primary", width="stretch"):
            if not username.strip() or not password:
                st.error("请填写用户名和密码。")
                return
            clear_research_session(st)
            st.session_state.pop("backend", None)
            if endpoint is not None:
                try:
                    validate_remote_base_url(endpoint)
                except ValueError:
                    st.error("登录服务配置异常，请联系管理员。")
                    return
            try:
                client = _session_client(endpoint)
            except Exception:
                st.error("登录服务暂时不可用，请稍后重试或联系管理员。")
                return
            try:
                client.login(username, password)
            except httpx.HTTPStatusError as exc:
                client.clear_token()
                if exc.response.status_code == 429:
                    _rate_limit(exc)
                else:
                    st.error("登录失败，请检查用户名和密码，或稍后重试。")
                return
            except httpx.RequestError:
                client.clear_token()
                st.error("暂时无法连接登录服务，请稍后重试。")
                return
            except Exception:
                client.clear_token()
                st.error("登录失败，请检查用户名和密码，或稍后重试。")
                return
            st.session_state["backend"] = endpoint
            st.rerun()
        else:
            st.empty()  # Clear the previous backend's login error.
    st.html('<p class="jc-login-note">账号由管理员分配。如需开通权限，请联系管理员。</p>')


def _workbench(client: WorkbenchApiClient) -> None:
    account = client.me()
    pages = build_navigation(account)
    grants = features(account)
    roles = account.get("approver_roles")
    identity = (
        account["username"],
        account["account_type"],
        sorted(grants),
        sorted(roles) if isinstance(roles, list) else [],
        account.get("account_id"),
    )
    if st.session_state.get("jc_identity", identity) != identity:
        _clear_workspace()
    st.session_state["jc_identity"] = identity
    name = str(account.get("display_name") or account["username"])
    if st.sidebar.button("退出登录", icon=":material/logout:", key="jc_logout", help="退出登录"):
        _clear_workspace()
        st.session_state.pop("backend", None)
        try:
            client.logout()
        except httpx.HTTPError:
            # logout() has already cleared the local credential.
            st.session_state["expired"] = True
        st.rerun()
    if st.sidebar.button("修改密码", icon=":material/key:", key="jc_password"):
        _password_dialog(client)
    page = navigation(
        pages,
        username=name,
        role=BADGES[str(account["account_type"])],
        grants=grants,
        offline=client.offline,
    )
    if RESEARCH not in pages:
        clear_research_session(st)
    if page != RESEARCH:
        clear_question(st)
        st.session_state.pop("rs_detail", None)
    if not pages:
        st.info("尚未分配功能，请联系管理员。")
        return
    if page is None:
        return
    heading(page)
    if page in (HOME, LOG, MESSAGES):
        from jun_commerce.interfaces.web.view_home import home, personal

        if page == HOME:
            home(client, pages, grants, name)
        else:
            personal(client, page, pages, grants)
    elif page == ANALYSIS:
        views = ["经营概览"] if "management:view" in grants else []
        if "service:safety_compliance" in grants:
            views.extend(["知识规则与版本复核", "客服效能统计"])
        if not views:
            return
        view = (
            st.radio(
                "分析内容",
                views,
                horizontal=True,
                label_visibility="collapsed",
                key="jc_analysis_task",
            )
            if len(views) > 1
            else views[0]
        )
        if view == "经营概览":
            from jun_commerce.interfaces.web.view_management import management

            management(client)
        else:
            from jun_commerce.interfaces.web.view_service_analytics import (
                history_audit,
                service_metrics,
            )

            if view == "知识规则与版本复核":
                history_audit(client)
            else:
                service_metrics(client)
    elif page == ADMIN:
        from jun_commerce.interfaces.web.view_admin import admin

        admin(client)
    elif page == MAINTAINER:
        from jun_commerce.interfaces.web.view_maintainer import maintainer

        maintainer(client)
    elif page == RESEARCH:
        archive = None
        if account.get("account_id"):
            archive = ResearchHistory.for_account(
                st.session_state["backend"], str(account["account_id"]), str(account["username"])
            )
        research_page(client, archive=archive)
    elif page == SUPPLY:
        from jun_commerce.interfaces.web.view_supply import supply

        supply(client, grants)
    elif page == PROFIT:
        from jun_commerce.interfaces.web.view_profit import profit

        profit(client)
    elif page == ADS:
        from jun_commerce.interfaces.web.view_ads import ads

        ads(client)
    elif page == SERVICE:
        from jun_commerce.interfaces.web.view_service import service

        service(client, grants)


def main() -> None:
    st.set_page_config(page_title="Jun Commerce 工作台", layout="wide")
    apply_theme()
    try:
        endpoint = _deployment_endpoint()
    except ValueError:
        _expire_session()
        st.error("登录服务配置异常，请联系管理员。")
        return
    try:
        if "backend" in st.session_state and st.session_state["backend"] != endpoint:
            _expire_session()
        if "backend" not in st.session_state:
            notice = st.empty()
            if st.session_state.pop("expired", False):
                notice.warning("会话已过期，请重新登录。")
            _login(endpoint)
        else:
            _workbench(_session_client(endpoint))
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 401 and "backend" in st.session_state:
            _expire_session()
            st.rerun()
        st.error(
            {
                401: "登录失败或会话已过期，请重新登录。",
                403: "无权执行此操作。",
                422: "输入无效，请检查参数。",
                409: "请求冲突，请检查账号或操作记录。",
            }.get(code, "请求未完成，请检查服务状态。")
        )
    except httpx.RequestError:
        st.error("暂时无法连接工作台服务，请稍后重试。")
        st.button("重新连接")
    except ImportError:
        st.error("工作台页面暂时不可用，请联系管理员。")
    except ValueError:
        st.error("输入无效，请检查填写内容。")
    except Exception:
        st.error("请求未完成，请检查服务状态。")


if __name__ == "__main__":
    main()
