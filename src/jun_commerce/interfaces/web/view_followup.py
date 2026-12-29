"""Owner queue and dated decisions for advertising changes."""

from datetime import date

import streamlit as st

from .api_client import WorkbenchApiClient
from .presentation import ADS, copy_field, download, facts, grid, numbers, panel, remember
from .view_operations import (
    Row,
    amount,
    choose_store,
    handoff,
    jump,
    notice,
    saved,
    scope_note,
    submit_action,
    token,
)
from .view_term_review import term_reviews

STATUS = {
    "new": "待处理",
    "pending": "待审批",
    "approved": "待执行",
    "rejected": "已驳回",
    "observing": "待复盘",
    "reviewed": "已复盘",
    "closed": "已办结",
}
LABELS = {
    "create": "创建",
    "conclude": "排查结论",
    "assign": "转交",
    "submit": "提交审批",
    "approve": "批准",
    "reject": "驳回",
    "execute": "登记执行",
    "review": "记录复盘",
}
VARIABLES = {
    "bid_change": "竞价",
    "budget_change": "预算",
    "negative_keyword": "否定词",
    "pause_target": "暂停目标",
}
VERDICTS = {"retain": "保留", "adjust": "调整", "rollback": "回退"}


def guardrails(row: Row) -> None:
    if row["matched"] and row["margin"]:
        st.text(
            f"保本广告费率参考 {row['margin']}　·　"
            f"同期保本花费约 {amount(row['cap'])} {row['currency']}"
        )
    else:
        st.caption("商品利润、广告费分摊或净销售基数待核，暂不提供保本线。")
    stock = row["stock"]
    if stock:
        st.text(
            f"库存可售 {stock['cover']} 天　·　预计 {stock['eta']} 天后到货 "
            f"{stock['incoming']} 件　·　{stock['eta_date']}"
        )
        if stock["risk"] == "high":
            st.warning(stock["warning"] + "，请先与供应链核实到货。")
    elif row.get("stock_note"):
        st.warning(row["stock_note"])
    else:
        st.caption("可售库存、销量或确认到货时间不足，先核实补货安排。")
    with st.expander("经营目标与风险依据"):
        if plan := row["plan"]:
            st.text(plan["goal"] + "　·　" + plan["objective"])
            for tip in plan["recommendations"] + plan["cautions"]:
                st.text(tip)
        else:
            st.text("未提供商品经营目标。")
        if stock:
            st.text("可选动作　" + "、".join(stock["options"]))
        st.caption(
            "保本参考按扣除退款、货本、平台和履约费后的广告前贡献率计算，不能当作可追加的日预算。"
        )


def _operate(
    client: WorkbenchApiClient, task: Row, action: str, note: str, **kwargs: object
) -> Row | None:
    fields = dict(
        key=task["key"],
        store_id=task["store_id"],
        version=task["version"],
        action=action,
        note=note,
        **kwargs,
    )
    result = submit_action(
        client,
        "task-action",
        fields,
        problem="请检查说明、预算、凭证及观察期。变更方案需要完整成本、库存和折算依据。",
    )
    if result and action != "preview":
        remember("优化跟进 · " + LABELS[action])
        saved("opt", LABELS[action] + "已记录。")
    return result


def _design(client: WorkbenchApiClient, task: Row, owners: list[str], actor: str) -> None:
    key = task["key"]
    if actor in (task["created_by"], task["owner"]):
        with st.expander("调整负责人和期限"), st.form("reassign_" + key, border=False):
            a, b = st.columns(2)
            owner = a.selectbox(
                "交给",
                owners,
                index=owners.index(task["owner"]) if task["owner"] in owners else 0,
            )
            due = b.date_input("完成日期", date.fromisoformat(task["due"]))
            reason = st.text_input("交接说明")
            if st.form_submit_button("保存分派"):
                _operate(client, task, "assign", reason, owner=owner, due=due.isoformat())
    if task["owner"] != actor:
        st.caption("由当前负责人补充排查结论或提交调整方案。")
        return
    with st.form("conclusion_" + key, border=False, enter_to_submit=False):
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        note = a.text_input("排查结论", placeholder="无需调整投放时，在此记录排查结果")
        if b.form_submit_button("完成排查"):
            _operate(client, task, "conclude", note)
    row = task["baseline"]
    if not (row["ready"] and row["matched"] and row["cap"] and row["stock"]):
        st.info("当前基准的窗口、样本、库存或费用依据不完整，仅支持排查。")
        return
    with st.expander(
        "拟定投放调整", icon=":material/edit_note:", expanded=task["status"] == "rejected"
    ):
        st.caption("一次只改变一个变量。获批后由负责人在平台手动执行。")
        with st.form("design_" + key, border=False, enter_to_submit=False):
            a, b, c = st.columns(3)
            choices = [k for k in VARIABLES if k != "negative_keyword" or task.get("term")]
            variable = a.selectbox("调整变量", choices, format_func=VARIABLES.__getitem__)
            metric = b.selectbox("复盘主指标", ["获客成本", "广告费率", "转化率", "贡献利润"])
            cap = c.number_input(
                "观察期总预算（" + task["currency"] + "）",
                min_value=0.01,
                max_value=row["cap"] / 100,
                value=min(row["spend"], row["cap"]) / 100,
            )
            detail = st.text_input("拟改内容及依据", key="action_note")
            a, b = st.columns(2)
            stop = a.text_input("停止条件", placeholder="例如每单广告费连续两天超过 20 美元")
            rollback = b.text_input("回退办法", placeholder="写明恢复对象和原值")
            with st.container(horizontal=True):
                preview = st.form_submit_button("预览方案")
                send = st.form_submit_button("提交审批", type="primary")
        if preview or send:
            result = _operate(
                client,
                task,
                "preview" if preview else "submit",
                detail,
                variable=variable,
                metric=metric,
                cap=f"{cap:.2f}",
                stop=stop,
                rollback=rollback,
            )
            if result:
                st.caption("仅预览，尚未送审。")
                _plan(result["plan"], task)


def _plan(plan: Row, task: Row) -> None:
    st.html(
        facts(
            [
                ("调整变量", VARIABLES[plan["variable"]]),
                ("变更", plan["change"]),
                ("主指标", plan["metric"]),
                ("总预算", amount(plan["cap"]) + " " + task["currency"]),
                ("停止条件", plan["stop"]),
                ("回退办法", plan["rollback"]),
                ("观察期", str(plan["observation"]) + " 天"),
                ("审批岗位", "、".join(plan["approvers"])),
                ("已批准", "、".join(plan["approved_by"]) or "—"),
                ("折算依据", plan["rate"]),
            ]
        )
    )
    download(
        "导出调整方案",
        "广告调整方案.csv",
        [
            "编号",
            "店铺",
            "商品",
            "活动",
            "搜索词",
            "观察天数",
            "主指标",
            "变更",
            "币种",
            "预算",
            "停止条件",
            "回退办法",
            "负责人",
        ],
        [
            [
                plan["id"],
                task["store_id"],
                task["sku"],
                task["campaign"],
                task["term"],
                plan["observation"],
                plan["metric"],
                plan["change"],
                task["currency"],
                amount(plan["cap"]),
                plan["stop"],
                plan["rollback"],
                task["owner"],
            ]
        ],
    )


def _review(client: WorkbenchApiClient, task: Row, actor: str) -> None:
    st.text(
        f"执行凭证 {task['reference']}　·　观察期 {task['executed']} 至 "
        f"{task['observe_until']}　·　复盘日 {task['due']}"
    )
    after, baseline = task["after"], task["baseline"]
    if not after or not after["mature"] or date.fromisoformat(task["due"]) > date.today():
        st.info("观察期或归因窗口未满，或尚未导入完整的同口径数据。")
        return
    rows = []
    for name, r in (("执行前", baseline), ("执行后", after)):
        rows.append(
            [
                name,
                amount(r["spend"]),
                r["orders"],
                r["cost_per_order"],
                r["acos"],
                amount(r.get("profit")) if "profit" in r else "未授权",
            ]
        )
    st.html(grid(["期间", "花费", "归因单", "每单广告费", "广告费率", "商品贡献利润"], rows))
    if task["status"] == "reviewed":
        st.text("复盘结论　" + VERDICTS[task["verdict"]] + "　·　" + task["note"])
        st.caption(task["caution"])
        return
    if actor != task["owner"]:
        return
    if not after["ready"]:
        st.warning("证据不足，仅可基于风险记录回退。")
    with st.form("review_" + task["key"], border=False):
        verdict = st.selectbox(
            "结论",
            list(VERDICTS) if after["ready"] else ["rollback"],
            format_func=VERDICTS.__getitem__,
        )
        note = st.text_input("复盘依据")
        a, b = st.columns(2)
        promo = a.text_input("促销（选填）")
        stock = b.text_input("断货（选填）")
        other = st.text_input("同期其他改动（选填）")
        if st.form_submit_button("记录复盘", type="primary"):
            _operate(
                client,
                task,
                "review",
                note,
                verdict=verdict,
                promotions=[promo] if promo else [],
                changes=[other] if other else [],
                stockouts=[stock] if stock else [],
            )


def _details(client: WorkbenchApiClient, task: Row, owners: list[str], actor: str) -> None:
    row = task["baseline"]
    status = task["status"]
    key = token(task["key"], task["version"])
    if st.session_state.get("opt_item") != key:
        st.session_state["opt_item"] = key
        for widget in ("action_note", "op_decision"):
            st.session_state.pop(widget, None)
    with panel("op_task", task["goal"], STATUS[status]):
        st.text(
            f"{task['sku']}　·　{task['campaign']}　·　"
            f"{task['term'] or '全部搜索词'}　·　负责人 {task['owner']}　·　{task['due']}"
        )
        st.caption(
            f"基准期 {task['start']} 至 {task['end']}　·　{task['window']} 天归因　·　"
            f"{task['currency']}　·　数据截至 {task['as_of']}"
        )
        st.html(
            numbers(
                [
                    ("花费", amount(row["spend"])),
                    ("归因订单", row["orders"]),
                    ("每单广告费", row["cost_per_order"]),
                    ("广告费率", row["acos"]),
                ]
            )
        )
        if task["term"]:
            term = next(t for t in row["terms"] if t["label"] == task["term"])
            st.caption(
                f"上方为活动中该商品的汇总。所选搜索词花费 {amount(term['spend'])}，"
                f"归因 {term['orders']} 单，广告费率 {term['acos']}。"
            )
            term_reviews(row, assigned=task["term"])
        guardrails(row)
        link = {
            k: task[k]
            for k in ("store_id", "sku", "campaign", "start", "end", "currency", "window")
        }
        if task["can_open"]:
            st.button("查看投放证据", type="tertiary", on_click=jump, args=(ADS, "投放分析", link))
        else:
            st.info("当前导入范围不含基准期投放记录。上方保留了创建任务时的证据。")
        if task["plan"]:
            _plan(task["plan"], task)
        if task["basis_changed"]:
            st.warning(
                "最新数据与送审依据不符或资料不全。请核对基准期数据，或驳回后按最新数据重新发起。"
            )
        if status == "rejected":
            st.warning("驳回原因　" + task["note"])
        if status in ("new", "rejected"):
            _design(client, task, owners, actor)
        elif status == "pending" and task["can_approve"]:
            with st.form("decision_" + key, border=False, enter_to_submit=False):
                note = st.text_input("审批意见", key="op_decision")
                with st.container(horizontal=True):
                    approve = st.form_submit_button(
                        "批准", type="primary", disabled=task["basis_changed"]
                    )
                    reject = st.form_submit_button("驳回")
                if approve or reject:
                    _operate(client, task, "approve" if approve else "reject", note)
        elif status == "approved" and task["owner"] == actor:
            with st.form("execution_" + key, border=False):
                st.caption("仅登记今天已在平台手动完成的操作。")
                note = st.text_input("实际变更内容")
                receipt = st.text_input("平台执行回执编号")
                if st.form_submit_button("登记执行", type="primary"):
                    _operate(client, task, "execute", note, reference=receipt)
        elif status in ("observing", "reviewed"):
            _review(client, task, actor)
        st.html(
            grid(
                ["时间（UTC）", "经办人", "操作", "意见或依据", "结果"],
                [
                    (h["at"][:16], h["actor"], LABELS[h["action"]], h["note"], STATUS[h["status"]])
                    for h in task["history"]
                ],
            )
        )


def tasks(client: WorkbenchApiClient, data: Row) -> None:
    link = handoff("优化跟进")
    with panel("opt_filters"):
        a, b, c, d = st.columns(4)
        with a:
            shop = choose_store(data, "opt", link)
        if link:
            st.session_state["opt_bucket"] = link.get("filter", "全部任务")
            st.session_state["opt_status"] = "all"
            st.session_state["opt_search"] = ""
        bucket = b.selectbox(
            "任务范围", ["全部任务", "我的任务", "待我审批", "到期复盘"], key="opt_bucket"
        )
        labels = {"all": "全部状态", **STATUS}
        state = c.selectbox(
            "任务状态", list(labels), format_func=labels.__getitem__, key="opt_status"
        )
        query = d.text_input("商品、活动或负责人", key="opt_search").strip().lower()
        scope_note(data, shop, dated=False)
    notice("opt")
    report = client.operations("tasks", store_id=shop["store_id"])
    actor = data["actor"]
    items = {
        t["key"]: t
        for t in report["items"]
        if (state == "all" or t["status"] == state)
        and (
            bucket == "全部任务"
            or (bucket == "我的任务" and t["owner"] == actor)
            or (bucket == "待我审批" and t["can_approve"])
            or (
                bucket == "到期复盘"
                and t["status"] == "observing"
                and t["due"] <= date.today().isoformat()
            )
        )
        and query in " ".join([t["goal"], t["owner"], t["sku"], t["name"], t["campaign"]]).lower()
    }
    with panel("opt_list", "优化任务", f"{len(items)} 项　·　按期限排序"):
        if not items:
            st.info("没有符合条件的任务。可从具体广告活动创建跟进。")
            if not shop["has_ads"]:
                return
            st.button(
                "查看投放分析",
                on_click=jump,
                args=(ADS, "投放分析", dict(store_id=shop["store_id"])),
            )
            return
        st.html(
            grid(
                ["商品", "广告活动", "目标", "拟改内容", "负责人", "完成或复盘日", "状态"],
                [
                    (
                        t["name"],
                        t["campaign"],
                        t["goal"],
                        (t["plan"] or {}).get("change"),
                        t["owner"],
                        t["due"],
                        "待核对送审依据" if t["basis_changed"] else STATUS[t["status"]],
                    )
                    for t in items.values()
                ],
            )
        )
        select = "task_" + token(shop["store_id"])
        if link.get("task") in items:
            st.session_state[select] = link["task"]
        selector, task_id, campaign_id = st.columns([3, 2, 2], vertical_alignment="bottom")
        chosen = selector.selectbox(
            "查看任务",
            list(items),
            format_func=lambda k: items[k]["goal"] + " · " + items[k]["sku"] + " · " + k[:6],
            key=select,
        )
        with task_id:
            copy_field("任务编号", chosen)
        with campaign_id:
            copy_field("广告活动编号", items[chosen]["campaign"])
    _details(client, items[chosen], report["owners"], actor)
