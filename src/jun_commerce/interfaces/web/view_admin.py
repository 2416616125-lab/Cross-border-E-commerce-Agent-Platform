from typing import Any

import streamlit as st

from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.app import PAGES

ROLES = ["approver_manager", "approver_finance", "approver_director"]


def _grants(prefix: str, account: dict[str, Any]) -> tuple[list[str], list[str]]:
    options = [code for codes in PAGES.values() for code in sorted(codes)]
    selected = st.multiselect(
        "业务功能", options, default=account.get("granted_features", []), key=prefix + "-features"
    )
    roles = st.multiselect(
        "审批人角色",
        ROLES,
        default=account.get("approver_roles", []),
        key=prefix + "-roles",
        help="分配角色需同时授予 approval:decide",
    )
    return selected, roles


def admin(client: WorkbenchApiClient) -> None:
    result = client.admin_list_accounts()
    accounts = result["accounts"]
    if not isinstance(accounts, list):
        raise ValueError
    listing, create, assign, status = st.tabs(
        ["账号与变更审计", "新建业务账号", "下发与回收功能", "启用与停用"]
    )
    with listing:
        st.dataframe(accounts, hide_index=True)
        st.subheader("权限变更审计")
        audit = result["audit_entries"]
        if isinstance(audit, list):
            st.dataframe(audit, hide_index=True)
    with create, st.form("create", clear_on_submit=True):
        username = st.text_input("新用户名")
        name = st.text_input("显示名称")
        password = st.text_input("初始密码", type="password")
        grants, roles = _grants("create", {})
        if st.form_submit_button("创建业务账号"):
            client.admin_create_account(username, name, password, grants, roles)
            st.rerun()
    business = {row["username"]: row for row in accounts if row["account_type"] == "business"}
    if not business:
        st.info("暂无业务账号")
        return
    with assign:
        target = business[st.selectbox("授权账号", list(business))]
        identifier = target["account_id"]
        with st.form("assign-" + identifier):
            grants, roles = _grants("edit-" + identifier, target)
            if st.form_submit_button("保存完整授权"):
                client.admin_assign_features(identifier, grants, roles)
                st.rerun()
    with status:
        target = business[st.selectbox("状态管理账号", list(business))]
        if st.button(
            "停用业务账号" if target["is_active"] else "启用业务账号",
            key="status-" + target["account_id"],
        ):
            client.admin_set_account_status(target["account_id"], not target["is_active"])
            st.rerun()
