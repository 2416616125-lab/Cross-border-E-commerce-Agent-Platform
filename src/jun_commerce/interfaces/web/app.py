"""Run with streamlit run src/jun_commerce/interfaces/web/app.py."""

import json
from collections.abc import Callable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

from jun_commerce.interfaces.api.schemas import RequestModel
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient, validate_remote_base_url
from jun_commerce.interfaces.web.view_research import _research_chat as _research_chat
from jun_commerce.interfaces.web.view_research import research as research_tabs
from jun_commerce.interfaces.web.view_research import synchronous

PAGES = {
    "选品调研": {"research:use"},
    "供应链计划与审批审计": {
        "supply_chain:plan",
        "supply_chain:buy",
        "supply_chain:view",
        "approval:decide",
    },
    "利润与对账": {"profit:reconcile"},
    "广告与经营": {"ads:operate"},
    "客服、退货与合规": {"service:support", "service:safety_compliance"},
}
ADMIN = "账号与功能权限管理"
MAINTAINER = "系统维护与策略治理"
BADGES = {"admin": "管理员", "maintainer": "维护人员", "business": "业务账号"}


def research(client: WorkbenchApiClient) -> None:
    synchronous(client, st)


def features(account: Mapping[str, object]) -> set[str]:
    grants = account.get("granted_features")
    return {item for item in grants if isinstance(item, str)} if isinstance(grants, list) else set()


def build_navigation(account: Mapping[str, object]) -> list[str]:
    kind = account.get("account_type")
    if kind == "admin":
        return [ADMIN]
    if kind == "maintainer":
        return [MAINTAINER]
    if kind != "business":
        return []
    grants = features(account)
    return [page for page, required in PAGES.items() if required & grants]


def operation(
    label: str,
    model: type[RequestModel],
    call: Callable[..., object],
    defaults: Mapping[str, object] | None = None,
) -> object:
    """Render contract fields, keeping nested documents and fixed-point amounts lossless."""
    schema = model.model_json_schema()
    required = schema.get("required", [])
    values: dict[str, Any] = {}
    structured = set()
    with st.expander(label), st.form(label):
        st.caption("带 * 为必填项。日期格式 YYYY-MM-DD，金额使用十进制字符串。")
        for name, field in schema["properties"].items():
            key = f"{label}-{name}"
            title = name + (" *" if name in required else "")
            spec = field.get("anyOf", [field])[0]
            if "$ref" in spec:
                spec = schema["$defs"][spec["$ref"].split("/")[-1]]
            default = (defaults or {}).get(name, field.get("default"))
            if "enum" in spec:
                options = spec["enum"]
                values[name] = st.selectbox(
                    title,
                    options,
                    index=options.index(default) if default in options else None,
                    key=key,
                )
            elif spec.get("type") == "boolean":
                values[name] = st.selectbox(
                    title,
                    [True, False],
                    index=None if default is None else int(not default),
                    key=key,
                )
            elif spec.get("type") in ("object", "array"):
                structured.add(name)
                values[name] = st.text_area(
                    title + " · JSON",
                    json.dumps(default, ensure_ascii=False) if default is not None else "",
                    key=key,
                )
            else:
                if spec.get("type") == "integer":
                    structured.add(name)
                values[name] = st.text_input(
                    title, str(default) if default is not None else "", key=key
                )
        submitted = st.form_submit_button(label)
    if structured:
        with st.expander(f"{label} · 嵌套字段说明"):
            st.json(schema, expanded=False)
    if not submitted:
        return None
    body = {
        k: json.loads(v) if k in structured else v
        for k, v in values.items()
        if v is not None and v != ""
    }
    model.model_validate(body)
    result = call(**body)
    st.json(result)
    return result


@st.cache_resource(scope="session", on_release=WorkbenchApiClient.close)
def _session_client(endpoint: str | None) -> WorkbenchApiClient:
    return WorkbenchApiClient(endpoint)


def _login() -> None:
    st.title("登录工作台")
    offline = st.sidebar.radio("后端", ["进程内离线金样", "远程 FastAPI"]) == "进程内离线金样"
    endpoint = None if offline else st.sidebar.text_input("FastAPI URL", "http://127.0.0.1:8000")
    if offline:
        metadata = Path(__file__).resolve().parents[4] / "data/golden/accounts.json"
        st.caption(
            "离线演示账号 · "
            + "、".join(row["username"] for row in json.loads(metadata.read_text(encoding="utf-8")))
        )
    scope = sha256(endpoint.encode()).hexdigest() if endpoint is not None else "local"
    with st.form(f"login-{scope}", clear_on_submit=True):
        username = st.text_input("用户名")
        password = st.text_input("密码", type="password")
        if st.form_submit_button("登录"):
            st.session_state.pop("backend", None)
            if endpoint is not None:
                try:
                    validate_remote_base_url(endpoint)
                except ValueError:
                    st.error("服务地址无效。远程服务必须使用 HTTPS，仅本机回环地址允许 HTTP。")
                    return
            client = _session_client(endpoint)
            try:
                client.login(username, password)
            except Exception:
                client.clear_token()
                st.error("登录失败，请检查账号、密码和服务状态。")
                return
            st.session_state["backend"] = endpoint
            st.rerun()


def _workbench(client: WorkbenchApiClient) -> None:
    from jun_commerce.interfaces.web.view_admin import admin
    from jun_commerce.interfaces.web.view_ads import ads
    from jun_commerce.interfaces.web.view_maintainer import maintainer
    from jun_commerce.interfaces.web.view_profit import profit
    from jun_commerce.interfaces.web.view_service import service
    from jun_commerce.interfaces.web.view_supply import supply

    account = client.me()
    st.sidebar.text(str(account["username"]))
    st.sidebar.badge(BADGES[str(account["account_type"])])
    if st.sidebar.button("退出登录"):
        st.session_state.pop("backend", None)
        client.logout()
        st.rerun()
    pages = build_navigation(account)
    if not pages:
        st.info("尚未分配功能，请联系管理员。")
        return
    page = st.sidebar.radio("工作台", pages)
    st.title(page)
    if page == ADMIN:
        admin(client)
    elif page == MAINTAINER:
        maintainer(client)
    elif page == "选品调研":
        research_tabs(client)
    elif page == "供应链计划与审批审计":
        supply(client, features(account))
    elif page == "利润与对账":
        profit(client)
    elif page == "广告与经营":
        ads(client)
    elif page == "客服、退货与合规":
        service(client, features(account))


def main() -> None:
    st.set_page_config(page_title="Jun Commerce 工作台", layout="wide")
    st.sidebar.title("Jun Commerce")
    try:
        if "backend" not in st.session_state:
            if st.session_state.pop("expired", False):
                st.warning("会话已过期，请重新登录。")
            _login()
        else:
            _workbench(_session_client(st.session_state["backend"]))
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 401 and "backend" in st.session_state:
            _session_client(st.session_state.pop("backend")).clear_token()
            st.session_state["expired"] = True
            st.rerun()
        st.error(
            {
                401: "登录失败或会话已过期，请重新登录。",
                403: "无权执行此操作。",
                422: "输入无效，请检查参数。",
                409: "请求冲突，请检查账号或操作记录。",
            }.get(code, "请求未完成，请检查服务状态。")
        )
    except ValueError:
        st.error("输入无效，请检查参数和服务地址。")
    except Exception:
        st.error("请求未完成，请检查服务状态。")


if __name__ == "__main__":
    main()
