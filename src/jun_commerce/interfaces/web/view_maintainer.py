"""Service catalog, active policy and replay of the same action across versions."""

from collections import Counter
from datetime import UTC, datetime
from typing import Any

import streamlit as st

from jun_commerce.domain.shared.control_plane import AutonomyLevel
from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.labels import option
from jun_commerce.interfaces.web.operations import request_form
from jun_commerce.interfaces.web.presentation import (
    MAINTAINER,
    active_section,
    facts,
    go,
    grid,
    numbers,
    panel,
)


def _service(health: s.MaintainerOverview, key: str) -> None:
    with panel("health_" + key):
        st.html(
            numbers(
                [
                    ("服务状态", "运行正常" if health.status == "ok" else health.status),
                    ("可用工具", f"{health.tools_count} 个"),
                    ("策略版本", f"{len(health.policy_versions)} 个"),
                    ("当前版本", health.active_version),
                ],
                accent=0,
            )
        )


def _versions(health: s.MaintainerOverview, key: str) -> None:
    with panel("versions_" + key, "策略版本", "按各版本登记信息展示"):
        if not health.policies:
            st.text("可用版本　" + "、".join(health.policy_versions))
            return
        rows = [
            (
                p.version,
                p.created_at.astimezone().strftime("%Y-%m-%d %H:%M"),
                option(p.autonomy_level.value),
                p.currency,
                "当前生效" if p.version == health.active_version else "历史版本",
            )
            for p in health.policies
        ]
        st.html(grid(["版本号", "登记时间", "默认自主级别", "币种", "状态"], rows))
        st.caption("版本的默认自主级别可能与当前运行时设置不同。")


def _controls(client: WorkbenchApiClient, health: s.MaintainerOverview) -> None:
    policy = next((p for p in health.policies if p.version == health.active_version), None)
    with panel("current", "当前执行策略", health.active_version or "版本未提供"):
        rows: list[tuple[str, object]] = [
            ("自主级别", option(health.autonomy_level.value) if health.autonomy_level else None)
        ]
        if policy:
            rows.extend(
                [
                    ("结算币种", policy.currency),
                    ("低风险上限（不含）", f"{policy.low_threshold:,.2f}"),
                    ("高风险起点（不含）", f"{policy.high_threshold:,.2f}"),
                ]
            )
        st.html(facts(rows))
        with st.expander("调整自主级别"):
            levels = [x.value for x in AutonomyLevel]
            selected = st.selectbox(
                "自主级别",
                levels,
                format_func=option,
                index=levels.index(health.autonomy_level.value) if health.autonomy_level else None,
                key=f"choose_level_{health.autonomy_level}",
            )
            confirm = st.checkbox(
                "已核对新的自主级别", key=f"level-{selected}-{health.autonomy_level}"
            )
            if (
                st.button(
                    "设置自主级别",
                    type="primary",
                    disabled=not confirm or not selected or selected == health.autonomy_level,
                )
                and selected
                and confirm
            ):
                client.supply_chain_autonomy(selected)
                st.session_state["policy_message"] = "已更新自主级别。"
                st.rerun()
    with panel("rollback", "回滚策略"):
        versions = [v for v in health.policy_versions if v != health.active_version]
        if not versions:
            st.caption("当前没有可回滚的历史版本。")
        else:
            target = st.selectbox("目标策略版本", versions, index=None, placeholder="选择历史版本")
            confirmed = st.checkbox(
                "已核对目标版本及复算结果", key=f"rollback-{health.active_version}-{target}"
            )
            if (
                st.button("回滚策略", disabled=not confirmed or not target, type="primary")
                and confirmed
                and target
            ):
                client.supply_chain_policy_rollback(target)
                st.session_state["policy_message"] = "已切换策略版本。"
                st.rerun()


def _recent(key: str) -> None:
    latest = st.session_state.get("policy_result")
    with panel("replay_results_" + key, "最近一次复算", "仅保留本次会话的结果"):
        if not latest:
            st.caption("暂无复算记录。可选择一个或多个版本，比较同一动作的风险等级和审批要求。")
            return
        intent, result = latest
        st.text(
            f"{option(intent['action_type'])}　·　{intent['object_ref']}　·　"
            f"{intent['currency']} {intent['amount']}"
        )
        rows = [
            (
                row["policy_version"],
                option(row["risk_level"]),
                option(row["outcome"]),
                "、".join(row["required_approvers"]) or "无",
            )
            for row in result
        ]
        st.html(grid(["策略版本", "风险等级", "裁决结果", "所需审批人"], rows))


def _catalog(tools: list[dict[str, Any]]) -> None:
    with panel("tools", "工具清单", "按功能名称检索"):
        query = st.text_input(
            "查找工具", placeholder="输入功能名称或适用场景", icon=":material/search:"
        )
        matches = [
            row
            for row in tools
            if query.strip().casefold()
            in (row["summary"] + row["when_to_use"] + row["name"]).casefold()
        ]
        if not matches:
            st.caption("没有匹配的工具。")
            return
        index = st.selectbox(
            "功能", range(len(matches)), format_func=lambda i: matches[i]["summary"]
        )
        tool = matches[index]
        st.html(
            facts(
                [
                    ("所属模块", option(tool["module"])),
                    ("适用场景", tool["when_to_use"]),
                    ("使用限制", tool["when_not_to_use"]),
                ]
            )
        )
        if tool["parameters"]:
            st.html(
                grid(
                    ["参数", "必填", "说明", "约束"],
                    [
                        (
                            option(p["name"]),
                            "是" if p["required"] else "否",
                            p["description"],
                            p["constraints"] or "—",
                        )
                        for p in tool["parameters"]
                    ],
                )
            )
        for guard in tool["guardrails"]:
            st.text(guard)


def _ledger(rows: list[dict[str, object]]) -> None:
    if not rows:
        st.caption("还没有业务动作记录。")
        return
    a, b, c = st.columns(3)
    filters = {}
    for column, label, name in (
        (a, "动作类型", "action_type"),
        (b, "风险等级", "risk_level"),
        (c, "策略判定", "decision"),
    ):
        filters[name] = column.multiselect(
            label, sorted({str(r[name]) for r in rows}), format_func=option, placeholder="全部"
        )
    d, e, f = st.columns([2, 1, 1])
    query = d.text_input("搜索对象、审批编号、策略版本或幂等键").strip().casefold()
    start = e.date_input("起始日期（UTC）", value=None)
    end = f.date_input("截止日期（UTC）", value=None)
    if start and end and end < start:
        st.warning("截止日期需晚于或等于起始日期。")
        return
    selected = []
    for row in rows:
        if any(choices and row[key] not in choices for key, choices in filters.items()):
            continue
        if query and not any(query in str(value).casefold() for value in row.values() if value):
            continue
        stamp = row.get("created_at")
        if start or end:
            if not stamp:
                continue
            instant = datetime.fromisoformat(str(stamp))
            day = instant.astimezone(UTC).date() if instant.tzinfo else instant.date()
            if (start and day < start) or (end and day > end):
                continue
        selected.append(row)
    outcomes = Counter(str(row["decision"]) for row in selected)
    risks = Counter(str(row["risk_level"]) for row in selected)
    st.html(
        numbers(
            [
                ("匹配记录", len(selected)),
                *((option(code) + "风险", count) for code, count in sorted(risks.items())),
            ]
        )
    )
    if not selected:
        st.caption("没有匹配的动作。")
        return
    st.caption(
        "判定结果　"
        + "　".join(f"{option(code)} {count}" for code, count in sorted(outcomes.items()))
    )
    st.dataframe(
        selected,
        hide_index=True,
        width="stretch",
        column_config={
            "record_id": "记录编号",
            "policy_version": "策略版本",
            "action_type": "动作类型",
            "decision": "策略判定",
            "risk_level": "风险等级",
            "approval_id": "审批编号",
            "idempotency_key": "幂等键",
            "object_ref": "业务对象",
            "created_at": "记录时间",
        },
    )


def maintainer(client: WorkbenchApiClient) -> None:
    section = active_section()
    if section == "动作账本":
        with panel("ledger", "原始动作账本", "仅运维人员可见"):
            st.button("刷新账本", icon=":material/refresh:")
            _ledger(client.audit_ledger())
        return
    if section == "工具清单":
        _catalog(client.list_tools()["tools"])
        return
    if section in ("运行概览", "策略治理"):
        with st.container(key="page_actions", horizontal=True, horizontal_alignment="right"):
            st.button("刷新状态", icon=":material/refresh:")
            st.button(
                "多版本复算",
                icon=":material/history:",
                type="primary",
                on_click=go,
                args=(MAINTAINER, "版本记录与复算"),
            )
    health = s.MaintainerOverview.model_validate(client.maintainer_overview())
    if message := st.session_state.pop("policy_message", None):
        st.success(message)
    if section == "运行概览":
        catalog: list[dict[str, Any]] = client.list_tools()["tools"]
        _service(health, "overview")
        with panel("modules", "工具概览", "最后检查　" + datetime.now().strftime("%H:%M:%S")):
            module = st.selectbox("模块筛选", ["全部", *health.modules], format_func=option)
            st.dataframe(
                [
                    {
                        "功能": row["summary"],
                        "适用场景": row["when_to_use"],
                        "使用限制": row["when_not_to_use"],
                    }
                    for row in catalog
                    if module == "全部" or row["module"] == module
                ],
                hide_index=True,
                width="stretch",
            )
    elif section == "策略治理":
        _service(health, "policy")
        left, right = st.columns([1.85, 1])
        with left:
            _versions(health, "active")
            _recent("policy")
        with right:
            _controls(client, health)
        st.html('<div class="jc-notice">切换版本前请先复算。历史单据保留执行时的策略版本。</div>')
    elif section == "版本记录与复算":
        with panel("replay", "多版本复算", "只复算风险和审批要求，不执行动作"):
            defaults: dict[str, Any] = {"versions": list(health.policy_versions)}
            if client.offline:
                defaults.update(
                    action_type="purchase_order",
                    object_ref="demo",
                    amount="1000.00",
                    currency="CNY",
                    reversibility=True,
                )
            params = request_form("执行复算", s.PolicyReplayRequest, defaults)
            if params:
                result = client.supply_chain_policy_replay(**params)
                st.session_state["policy_result"] = (params, result)
                st.rerun()
        _recent("history")
        _versions(health, "history")
