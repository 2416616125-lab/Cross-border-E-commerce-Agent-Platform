"""Business account management with a read-only permission preview and change log."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal, InvalidOperation
from html import escape
from typing import Any

import httpx
import streamlit as st

from jun_commerce.config import RESEARCH_MAX_PAID_REQUESTS_CEILING
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.labels import option
from jun_commerce.interfaces.web.presentation import (
    ADMIN,
    PAGES,
    SERVICE,
    active_section,
    download,
    facts,
    go,
    grid,
    module_label,
    notify,
    paginate,
    panel,
)

ROLES = ["approver_manager", "approver_finance", "approver_director"]
_ACTIONS = {
    "create": "创建账号",
    "assign_features": "更新权限",
    "enable": "启用账号",
    "disable": "停用账号",
    "change_password": "修改密码",
    "reset_password": "重置密码",
}
_GRANT_GROUPS = {**PAGES, "管理分析": {"management:view"}}
_GRANT_GROUPS[SERVICE] = PAGES[SERVICE] | {"service:safety_compliance"}
_OPTIONS = [code for codes in _GRANT_GROUPS.values() for code in sorted(codes)]
Account = dict[str, Any]


def _grants(prefix: str, account: Account) -> tuple[list[str], list[str]]:
    selected = st.multiselect(
        "业务功能",
        _OPTIONS,
        format_func=option,
        default=account.get("granted_features", []),
        key=prefix + "-features",
        placeholder="选择业务功能",
    )
    roles = st.multiselect(
        "审批人角色",
        ROLES,
        format_func=option,
        default=account.get("approver_roles", []),
        key=prefix + "-roles",
        placeholder="选择审批角色",
        help="分配审批角色时，请同时授予审批决策权限。",
    )
    return selected, roles


def _valid_roles(features: list[str], roles: list[str]) -> bool:
    if roles and "approval:decide" not in features:
        st.warning("分配审批角色时，请同时授予审批决策权限。")
        return False
    return True


def _change_account(username: str, section: str) -> None:
    if section == "权限变更审计":
        st.session_state["audit_user"] = username
        st.session_state["audit_page"] = 1
        go(ADMIN, section)
    else:
        st.session_state["account_dialog"] = (section, username)


def _reset_accounts() -> None:
    st.session_state.update(account_query="", account_status="全部状态", accounts_page=1)


def _reset_audit() -> None:
    st.session_state.update(audit_user=None, audit_page=1)


def _changed(message: str, username: str) -> None:
    st.session_state["change_message"] = message
    st.session_state["account_chosen"] = username
    st.session_state["jc_target"] = "账号管理"
    st.session_state["account_focus"] = username
    st.rerun(scope="app")


def _permissions(account: Account) -> None:
    with panel("permissions", account["display_name"] + " 的权限", "业务账号"):
        enabled = set(account["granted_features"])
        active = [
            (label, sorted(codes & enabled))
            for label, codes in _GRANT_GROUPS.items()
            if codes & enabled
        ]
        if active:
            st.html(
                '<div class="jc-permissions">'
                + "".join(
                    f"<div><b>{escape(module_label(label))}</b>"
                    f"<span>{escape('、'.join(map(option, values)))}</span></div>"
                    for label, values in active
                )
                + "</div>"
            )
        else:
            st.caption("暂未授权业务功能。")
        roles = "、".join(option(code) for code in account["approver_roles"])
        st.html(facts([("采购审批", roles or "未授予")]))
        with st.container(horizontal=True):
            st.button(
                "查看授权记录", on_click=_change_account, args=(account["username"], "权限变更审计")
            )
            st.button("账号启停", on_click=_change_account, args=(account["username"], "账号启停"))
            st.button(
                "调整功能权限",
                type="primary",
                on_click=_change_account,
                args=(account["username"], "功能权限"),
            )


def _audit(entries: list[Account], accounts: list[Account], *, compact: bool = False) -> None:
    names = {row["account_id"]: row["username"] for row in accounts}
    with panel(
        "audit_preview" if compact else "audit_history",
        "权限变更审计",
        "最近 5 条" if compact else "按服务端记录",
    ):
        if compact:
            entries = entries[:5]
        elif entries or accounts:
            targets = list(
                dict.fromkeys(
                    names.get(r["target_account_id"], r["target_account_id"]) for r in entries
                )
            )
            targets.extend(
                row["username"]
                for row in accounts
                if row["account_type"] == "business" and row["username"] not in targets
            )
            st.button("重置筛选", on_click=_reset_audit)
            selected = st.selectbox(
                "目标账号", targets, index=None, placeholder="全部账号", key="audit_user"
            )
            if selected:
                entries = [
                    r
                    for r in entries
                    if names.get(r["target_account_id"], r["target_account_id"]) == selected
                ]
        if not entries:
            st.caption("暂无权限变更记录。")
            return
        rows = []
        for entry in entries:
            fields = dict(item.split("=", 1) for item in entry["detail"].split() if "=" in item)
            values = [
                option(code)
                for k in ("features", "roles")
                for code in fields.get(k, "").split(",")
                if code in _OPTIONS + ROLES
            ]
            granted = "、".join(values) or "未授权业务功能"
            status = {"True": "启用", "False": "停用"}.get(fields.get("active", ""), "—")
            rows.append(
                (
                    datetime.fromisoformat(entry["created_at"])
                    .astimezone()
                    .strftime("%Y-%m-%d %H:%M:%S"),
                    names.get(entry["target_account_id"], "未知账号"),
                    _ACTIONS.get(entry["action"], "账号变更"),
                    names.get(entry["actor_account_id"], "未知账号"),
                    status,
                    granted,
                )
            )
        headers = ["操作时间", "目标账号", "变更事项", "操作人", "变更后状态", "变更后权限"]
        if compact:
            st.html(grid(headers[:5], [row[:5] for row in rows]))
        else:
            download("导出筛选结果", "权限变更审计.csv", headers, rows)
            rows, _, _ = paginate(rows, key="audit")
            st.dataframe(
                [dict(zip(headers, row, strict=True)) for row in rows],
                hide_index=True,
                width="stretch",
            )


def _listing(business: dict[str, Account]) -> None:
    if focus := st.session_state.pop("account_focus", None):
        _reset_accounts()
        if focus in business:
            size = st.session_state.get("accounts_size", 10)
            st.session_state["accounts_page"] = list(business).index(focus) // size + 1
    left, right = st.columns([1.85, 1])
    with left, panel("users", "业务账号", f"共 {len(business)} 个账号"):
        with st.container(horizontal=True, vertical_alignment="center"):
            query = st.text_input(
                "账号搜索",
                placeholder="搜索账号或姓名",
                icon=":material/search:",
                key="account_query",
                label_visibility="collapsed",
            )
            state = st.selectbox(
                "账号状态",
                ["全部状态", "启用", "停用"],
                key="account_status",
                label_visibility="collapsed",
            )
            st.button("重置筛选", on_click=_reset_accounts)
        filtered = [
            row
            for name, row in business.items()
            if query.strip().casefold() in (name + " " + row["display_name"]).casefold()
            and (state == "全部状态" or row["is_active"] == (state == "启用"))
        ]
        filtered, _, _ = paginate(filtered, key="accounts", label="个账号")
        if not filtered:
            st.caption("没有匹配的业务账号。")
            return
        chosen = next(
            (r for r in filtered if r["username"] == st.session_state.get("account_chosen")),
            filtered[0],
        )
        with st.container(key="user_rows"):
            st.html(
                '<div class="jc-user-head"><b>用户</b><b>访问范围</b><b>状态</b><b>操作</b></div>'
            )
            for i, row in enumerate(filtered):
                name = row["username"]
                active = "enabled" if row["is_active"] else "disabled"
                count = sum(
                    bool(codes.intersection(row["granted_features"]))
                    for codes in _GRANT_GROUPS.values()
                )
                css = " selected" if row == chosen else ""
                with st.container(
                    horizontal=True, vertical_alignment="center", key=f"user_row_{i}", wrap=False
                ):
                    st.html(
                        f'<div class="jc-user{css}"><div>'
                        f"<i>{escape(row['display_name'][0].upper())}</i>"
                        f"<div><b>{escape(row['display_name'])}</b>"
                        f"<small>{escape(name)}</small></div></div>"
                        f'<span>{count} 个模块</span><span class="{active}">'
                        f"{'已启用' if row['is_active'] else '已停用'}</span></div>"
                    )
                    st.button(
                        "查看权限",
                        key="user_show_" + row["account_id"],
                        type="tertiary",
                        on_click=st.session_state.update,
                        args=({"account_chosen": name},),
                        help="查看 " + name + " 的权限",
                    )
    with right:
        _permissions(chosen)


def _runtime_config(client: WorkbenchApiClient) -> None:
    st.caption(
        "仅管理非密钥运行参数；API Key、数据库凭据与代理密钥仅通过环境变量维护，"
        "不接收、不入库、不回显。"
    )
    if message := st.session_state.pop("runtime_saved", None):
        st.success(message)
    try:
        cfg: dict[str, Any] = client.admin_get_runtime_config()
    except httpx.HTTPError:
        st.warning("无法读取运行配置。")
        return
    if not cfg:
        return
    st.text(
        f"版本 {cfg['version']} · 更新人 {cfg['updated_by'] or '—'}"
        f" · 更新时间 {cfg['updated_at'] or '—'}"
    )
    providers = ["stub", "deepseek", "openai", "anthropic", "local_sft"]
    levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    current_timeout = float(cfg["scraper_timeout_seconds"])
    min_timeout = min(0.1, current_timeout) if current_timeout > 0 else 0.1
    with st.form("runtime_" + str(cfg["version"]), enter_to_submit=False):
        a, b = st.columns(2)
        margin = a.text_input("目标利润率（0 到 1）", str(cfg["default_target_profit_margin"]))
        fields: dict[str, object] = dict(
            default_marketplace=a.text_input("默认站点", cfg["default_marketplace"])
            .strip()
            .upper(),
            default_currency=a.text_input("默认币种", cfg["default_currency"]).strip().upper(),
            cache_ttl_hours=a.number_input("缓存时长（小时）", 1, 720, cfg["cache_ttl_hours"]),
            research_max_paid_requests=a.number_input(
                "调研付费请求上限",
                0,
                RESEARCH_MAX_PAID_REQUESTS_CEILING,
                cfg.get("research_max_paid_requests", 4),
            ),
            log_level=a.selectbox("日志级别", levels, index=levels.index(cfg["log_level"])),
            scraper_delay_seconds=b.number_input(
                "抓取间隔（秒）", 0.0, 60.0, float(cfg["scraper_delay_seconds"])
            ),
            scraper_max_retries=b.number_input("最大重试次数", 0, 10, cfg["scraper_max_retries"]),
            scraper_timeout_seconds=b.number_input(
                "抓取超时（秒）", min_timeout, 120.0, max(min_timeout, current_timeout)
            ),
            llm_provider=b.selectbox(
                "模型提供方", providers, index=providers.index(cfg["llm_provider"])
            ),
            deepseek_model=b.text_input("DeepSeek 模型", cfg["deepseek_model"]).strip(),
            openai_model=b.text_input("OpenAI 模型", cfg["openai_model"] or "").strip() or None,
        )
        submit = st.form_submit_button("保存运行配置")
    if submit:
        try:
            value = Decimal(margin.strip())
            if not value.is_finite() or not 0 <= value <= 1:
                raise InvalidOperation
            client.admin_update_runtime_config(
                **fields, default_target_profit_margin=str(value), expected_version=cfg["version"]
            )
        except InvalidOperation:
            st.error("目标利润率须为 0 到 1 之间的小数。")
        except httpx.HTTPError:
            st.error("保存失败，请核对参数并刷新配置版本。")
        else:
            st.session_state["runtime_saved"] = "运行配置已保存。"
            st.rerun()


def admin(client: WorkbenchApiClient) -> None:
    section = active_section()
    if section == "账号管理":
        admin_view = st.segmented_control(
            "管理视图", ["账号与权限", "系统运行配置"], default="账号与权限", key="admin_view"
        )
        if admin_view == "系统运行配置":
            _runtime_config(client)
            return

    result = client.admin_list_accounts()
    accounts = result["accounts"]
    entries = result["audit_entries"]
    if not isinstance(accounts, list) or not isinstance(entries, list):
        raise ValueError
    business = {row["username"]: row for row in accounts if row["account_type"] == "business"}
    if message := st.session_state.pop("change_message", None):
        notify(message)
    if section == "账号管理":
        with st.container(key="page_actions", horizontal=True, horizontal_alignment="right"):
            st.button(
                "新建业务账号",
                icon=":material/person_add:",
                type="primary",
                on_click=_change_account,
                args=("", "新建业务账号"),
            )
        _listing(business)
        _audit(entries, accounts, compact=True)
        # Consume once. Dialog interactions rerun locally, dismissal reruns the page.
        if pending := st.session_state.pop("account_dialog", None):
            action, name = pending
            if action == "新建业务账号":
                _new_dialog(client)
            elif name in business:
                _account_dialog(client, business[name], action)
            else:
                st.warning("该账号已不可用，请刷新列表。")
    elif section == "新建业务账号":
        _create(client)
    elif section == "权限变更审计":
        _audit(entries, accounts)
    elif not business:
        st.info("暂无可管理的业务账号。")
    elif section == "功能权限":
        _assign(client, business)
    elif section == "账号启停":
        _status(client, business)


@contextmanager
def _dialog_errors() -> Iterator[None]:
    # Dialog submissions run independently of the page's error handler.
    try:
        yield
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403):
            st.rerun(scope="app")
        st.error("保存失败，请核对输入内容和账号的最新状态。")
    except httpx.RequestError:
        st.error("连接中断，请刷新列表核对保存结果。")
    except ValueError:
        st.warning("请核对账号信息及授权范围。")


@st.dialog("新建业务账号", width="large", on_dismiss="rerun")
def _new_dialog(client: WorkbenchApiClient) -> None:
    with _dialog_errors():
        _create(client)


def _account_dialog(client: WorkbenchApiClient, target: Account, action: str) -> None:
    title = "调整功能权限" if action == "功能权限" else "账号启停"

    @st.dialog(title, width="large", on_dismiss="rerun")
    @_dialog_errors()
    def render() -> None:
        st.text(f"{target['display_name']} · {target['username']}")
        if action == "功能权限":
            _edit_grants(client, target)
        elif action == "账号启停":
            _edit_status(client, target)
            _reset_password(client, target)

    render()


def _create(client: WorkbenchApiClient) -> None:
    with (
        panel("create_user", "新建业务账号", "仅创建业务账号"),
        st.form("create", clear_on_submit=True, border=False, enter_to_submit=False),
    ):
        with st.container(horizontal=True):
            username = st.text_input("新用户名", max_chars=128)
            name = st.text_input("显示名称", max_chars=128)
            password = st.text_input(
                "初始密码", type="password", autocomplete="new-password", max_chars=1024
            )
        grants, roles = _grants("create", {})
        if st.form_submit_button("创建业务账号", type="primary"):
            if not username.strip() or not name.strip() or not password:
                st.warning("请填写用户名、显示名称和初始密码。")
            elif _valid_roles(grants, roles):
                client.admin_create_account(username.strip(), name.strip(), password, grants, roles)
                _changed("已创建业务账号。", username.strip())


def _assign(client: WorkbenchApiClient, business: dict[str, Account]) -> None:
    with panel("assign", "下发与回收功能", "保存后将替换该账号原有授权"):
        target = business[st.selectbox("授权账号", list(business), key="edit_user")]
        _edit_grants(client, target)


def _edit_grants(client: WorkbenchApiClient, target: Account) -> None:
    identifier = target["account_id"]
    with st.form("assign-" + identifier, border=False, enter_to_submit=False):
        grants, roles = _grants("edit-" + identifier + "-" + target["updated_at"], target)
        if st.form_submit_button("保存完整授权", type="primary") and _valid_roles(grants, roles):
            client.admin_assign_features(identifier, grants, roles)
            _changed("已保存账号权限。", target["username"])


def _status(client: WorkbenchApiClient, business: dict[str, Account]) -> None:
    with panel("status", "启用与停用", "停用后将撤销该账号的全部会话"):
        target = business[st.selectbox("状态管理账号", list(business), key="status_user")]
        _edit_status(client, target)
    _reset_password(client, target)


def _edit_status(client: WorkbenchApiClient, target: Account) -> None:
    confirmation = f"confirm-{target['account_id']}-{target['is_active']}"
    confirmed = st.checkbox("我已确认目标账号和状态变更", key=confirmation)
    if (
        st.button(
            "停用业务账号" if target["is_active"] else "启用业务账号",
            key="status-" + target["account_id"],
            disabled=not confirmed,
            type="primary",
        )
        and confirmed
    ):
        client.admin_set_account_status(target["account_id"], not target["is_active"])
        _changed("已更新业务账号状态。", target["username"])


def _reset_password(client: WorkbenchApiClient, target: Account) -> None:
    with panel("password_reset", "重置业务账号密码", "重置后该账号的全部会话将失效，启停状态不变"):
        identifier = target["account_id"]
        st.write("当前账号", target["username"])
        with st.form(
            "reset-" + identifier, clear_on_submit=True, border=False, enter_to_submit=False
        ):
            password = st.text_input(
                "新密码",
                type="password",
                autocomplete="new-password",
                key="reset-new-" + identifier,
            )
            confirm = st.text_input(
                "确认新密码",
                type="password",
                autocomplete="new-password",
                key="reset-confirm-" + identifier,
            )
            approved = st.checkbox("我已核对账号并确认重置密码", key="reset-ok-" + identifier)
            if st.form_submit_button("重置密码"):
                if not approved:
                    st.warning("请先核对账号并确认重置。")
                elif password != confirm:
                    st.warning("两次输入的新密码不一致。")
                elif not password.strip() or not 8 <= len(password) <= 1024:
                    st.warning("新密码需为 8 至 1024 个字符。")
                else:
                    client.admin_reset_password(identifier, password)
                    _changed("已重置密码并撤销该账号的全部会话。", target["username"])
