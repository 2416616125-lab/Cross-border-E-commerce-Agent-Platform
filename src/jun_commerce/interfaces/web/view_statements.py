"""Statement review, matched evidence, dispute tracking and monthly versions."""

import csv
import json
from datetime import date, timedelta
from decimal import Decimal
from io import StringIO

import httpx
import streamlit as st

from .api_client import WorkbenchApiClient
from .presentation import PROFIT, download, facts, grid, numbers, paginate, panel, remember
from .view_operations import (
    Row,
    amount,
    catalog,
    choose_store,
    delta,
    filtered_catalog,
    handoff,
    jump,
    notice,
    saved,
    scope_note,
    submit_action,
    token,
)

STATUS = {
    "pending": "待核对",
    "tracking": "跟进中",
    "claimed": "已登记申诉",
    "replied": "平台已回复",
    "review": "待复核",
    "verified": "已核销",
    "normal": "已确认正常",
}
ACTIONS = {
    "assign": "分派跟进",
    "normal": "确认正常",
    "claim": "登记申诉回执",
    "reply": "登记平台回复",
    "receipt": "登记返款或补扣",
    "verify": "复核销差",
}
SIGN = {"unknown": "待确认", "deduction": "扣费", "receivable": "应收"}
FEE = {"sale": "销售", "refund": "退款", "fee": "费用"}


def _fee(item: Row) -> str:
    return FEE.get(item["fee"], str(item["fee"]))


def _amount(value: int | None) -> str:
    return f"{Decimal(value) / 100:.2f}" if value is not None else "—"


def _direction(item: Row) -> str:
    diff = item["difference"]
    if diff is None:
        return "方向待确认"
    if item["direction"] == "deduction":
        action = "多扣" if diff > 0 else "少扣"
    else:
        action = "多收" if diff > 0 else "少收"
    return action + " " + amount(abs(diff)) if diff else "金额一致"


def _fee_review(client: WorkbenchApiClient, scope: Row, item: Row, owner: str) -> None:
    if (
        item["direction"] != "deduction"
        or item["expanded"]
        or not item["expected_ids"]
        or not item["actual_ids"]
    ):
        return
    with st.expander("费用差异预审", expanded=True, icon=":material/fact_check:"):
        st.text(
            "平台流水 "
            + item["actual_ids"][0]
            + "　·　预期 "
            + _amount(item["expected"])
            + "　·　实际 "
            + _amount(item["actual"])
            + " "
            + item["currency"]
        )
        identity = token(scope, item["key"], item["version"], item["source"])
        with st.form("fee_" + identity, border=False):
            c1, c2, c3, c4 = st.columns(4)
            version = c1.text_input("费率版本", item["fee_version"] or "")
            region = c2.text_input("地区")
            spec = c3.text_input("规格档")
            kind = c4.text_input("费用类型", _fee(item))
            a, b = st.columns([1, 2])
            day = a.date_input("交易日期", value=date.fromisoformat(item["end"]))
            refs = b.text_input("附件编号", placeholder="多个编号用空格分隔")
            with st.container(horizontal=True):
                cross = st.checkbox("可能跨期")
                changed = st.checkbox("规格有变化")
            submit = st.form_submit_button("争议预审")
        if submit:
            fields = dict(
                **scope,
                key=item["key"],
                region=region,
                spec=spec,
                fee_type=kind,
                transaction_date=day.isoformat(),
                fee_version=version or None,
                owner=owner,
                attachments=refs.split(),
                cross_period=cross,
                spec_changed=changed,
            )
            result = submit_action(
                client, "fee", fields, problem="请补齐地区、规格档、费用类型和交易日期。"
            )
            if result:
                st.text(result["reason"])
                for note in result["notes"]:
                    st.text(note)
                if result["status"] == "dispute_ready":
                    st.success("资料符合预审要求，请在平台办理后登记回执。")
                remember("已预审费用差异")


def _follow(
    client: WorkbenchApiClient, scope: Row, item: Row, owners: list[str], actor: str
) -> None:
    status = item["status"]
    if status in ("normal", "verified"):
        return
    default = item["owner"] if item["owner"] in owners else actor
    choices = ["assign", "claim"]
    if item["difference"] is not None:
        choices.extend(["normal", "receipt"])
    if status == "claimed":
        choices.insert(0, "reply")
    if status == "review":
        choices = ["verify"]
        recorder = item.get("recorded_by")
        st.text(
            f"待复核凭证　{item['reference']}　·　申报追回 {amount(item['candidate'])}"
            f"　·　登记人 {recorder or '历史记录（未标注）'}"
        )
        if recorder == actor or (
            item.get("legacy_unattributed_receipt") and item.get("owner") == actor
        ):
            st.warning(
                "职责分离（SoD）：当前账号为凭证登记人或责任人，不能自填自核，"
                "请由其他独立财务账号复核销差。"
            )
            return
    key = token(scope, item["key"], item["version"], item["source"])
    a, b, c = st.columns([1.3, 1, 1])
    action = a.selectbox("处理方式", choices, format_func=ACTIONS.__getitem__, key="action_" + key)
    owner = b.selectbox("负责人", owners, index=owners.index(default), key="bill_owner_" + key)
    due = c.date_input(
        "处理期限",
        value=date.fromisoformat(item["due"]) if item["due"] else date.today() + timedelta(days=3),
        key="bill_due_" + key,
    )
    if action == "assign":
        _fee_review(client, scope, item, owner)
    if st.session_state.get("bill_current") != key:
        st.session_state["bill_current"] = key
        st.session_state.pop("bill_note", None)
    with st.form("resolve_" + key + action, border=False, enter_to_submit=False):
        note = st.text_input("处理说明", placeholder="已核对的依据与下一步", key="bill_note")
        ref, recovery = "", None
        if action not in ("assign", "verify"):
            ref = st.text_input("平台回执或凭证编号")
        if action == "receipt":
            recovery = st.number_input("实际追回金额（补扣填 0）", min_value=0.0, step=1.0)
        submit = st.form_submit_button("保存跟进", type="primary")
    if submit:
        fields = dict(
            **scope,
            key=item["key"],
            version=item["version"],
            source=item["source"],
            action=action,
            owner=owner,
            due=due.isoformat(),
            note=note,
            reference=ref.strip() or None,
            recovered=f"{recovery:.2f}" if recovery is not None else None,
        )
        if submit_action(
            client, "resolve", fields, problem="请核对说明、凭证及金额。追回金额不得高于原差异。"
        ):
            remember("结算差异 · " + ACTIONS[action])
            saved("bill", ACTIONS[action] + "已保存。")


def _month(client: WorkbenchApiClient, scope: Row, bill: Row, shop: Row) -> None:
    snapshots = bill["snapshots"]
    with st.expander(
        "月末复核 · " + scope["month"],
        icon=":material/calendar_month:",
        expanded=True,
        key="review_month_" + token(scope),
    ):
        st.caption(
            f"本月共 {len(bill['batches'])} 个批次，{bill['count']} 笔差异未清。"
            "按全月订单核算，调整单独存档。"
        )
        if snapshots:
            st.html(
                grid(
                    ["版本", "原贡献利润", "调整", "调整后", "依据", "复核人", "操作时间"],
                    [
                        (
                            v["version"],
                            amount(v["before"]),
                            delta(v.get("delta")),
                            amount(v["after"]),
                            (v.get("reference") or ("锁定" if v["action"] == "lock" else "复核"))
                            + " · "
                            + v["note"],
                            v["actor"],
                            v["at"][:16],
                        )
                        for v in snapshots
                    ],
                )
            )
        if bill["changed"]:
            st.warning(
                "锁定后导入数据已变化，历史快照保持不变。"
                if bill["locked"]
                else "复核依据已变化，请核对最新数据和历史调整，避免重复计入。"
            )
        if bill["locked"]:
            st.text("本月复核已锁定，历史版本只读。")
            return
        if not shop["has_orders"]:
            st.caption("未导入本店订单，暂不能复核月度利润。")
            return
        kinds = {
            "fee_adjustment": "补扣或冲回费用",
            "refund": "跨月退款",
            "other_adjustment": "其他调整",
        }
        key = token(scope, len(snapshots), bill["basis"])
        review = st.checkbox("只复核本月数据，不新增调整", key="review_" + key)
        with st.form("month_" + key + str(review), border=False, enter_to_submit=False):
            fields: Row = dict(**scope, kind="review", version=len(snapshots))
            if review:
                fields["note"] = st.text_input("复核说明")
            else:
                cols = st.columns(3)
                fields["kind"] = cols[0].selectbox(
                    "项目", list(kinds), format_func=kinds.__getitem__
                )
                change = cols[1].number_input("对利润的影响（扣减填负数）", step=1.0, value=0.0)
                effective = cols[2].date_input("生效日期", value=date.fromisoformat(shop["as_of"]))
                a, b = st.columns([1, 2])
                fields.update(
                    reference=a.text_input("调整凭证编号"),
                    note=b.text_input("调整依据"),
                    amount=f"{change:.2f}",
                    effective=effective.isoformat(),
                )
            preview = st.form_submit_button("预览整月复核" if review else "预览整月调整")
        if preview:
            st.session_state.pop("month_preview", None)
            result = submit_action(
                client,
                "month",
                fields | {"action": "preview"},
                problem="请核对成本、金额方向、生效日和凭证。无调整时请选择只复核。",
            )
            if result:
                st.session_state["month_preview"] = (key, fields, result)
        previous = st.session_state.get("month_preview")
        if previous and previous[0] != key:
            st.session_state.pop("month_preview")
            st.warning("账期或数据已更新，请重新预览。")
        elif previous and previous[1] == fields:
            _, values, report = previous
            st.html(
                numbers(
                    [
                        ("本月原始利润", amount(report["base"])),
                        ("历史调整合计", delta(report["carried"])),
                        ("本次变动", delta(report["delta"])),
                        ("调整后", amount(report["after"])),
                    ]
                )
            )
            st.text(values.get("reference", "本月复核") + " · " + values["note"])
            if not report["complete"]:
                st.warning("尚未覆盖完整月份，只能保存阶段复核结果。")
            if st.button("确认保存此版本", type="primary") and submit_action(
                client, "month", values | {"action": "save", "basis": report["basis"]}
            ):
                st.session_state.pop("month_preview", None)
                saved("bill", "已保存复核版本，原始账目保持不变。")
        if snapshots and snapshots[-1]["complete"] and not bill["count"] and not bill["changed"]:
            confirmed = st.checkbox("已核对全部批次与调整，确认锁定后只读", key="lock_" + key)
            if st.button("锁定本月复核", disabled=not confirmed) and submit_action(
                client,
                "month",
                dict(
                    **scope,
                    action="lock",
                    version=len(snapshots),
                    basis=bill["basis"],
                    note="已复核全部批次和调整",
                ),
            ):
                saved("bill", "月度复核已锁定。")


def _batches(bill: Row, scope: Row) -> None:
    with st.expander("核对批次与银行回款", expanded=True, icon=":material/receipt_long:"):
        headers = [
            "批次",
            "订单",
            "费项",
            "收扣",
            "本方编号",
            "平台编号",
            "预期",
            "平台",
            "差额",
            "证据来源",
        ]
        rows = []
        for b in bill["batches"]:
            st.text(
                f"{b['id']}　·　{b['start']} 至 {b['end']}　·　应结 "
                f"{amount(b['expected'])}　平台 {amount(b['actual'])}　银行 {amount(b['received'])}"
            )
            for receipt in b["receipts"]:
                st.text(f"{receipt['date']}　{receipt['id']}　{amount(receipt['amount'])}")
            rows.extend(
                [
                    [
                        b["id"],
                        r["order"],
                        _fee(r),
                        SIGN[r["direction"]],
                        "、".join(r["expected_ids"]),
                        "、".join(r["actual_ids"]),
                        _amount(r["expected"]),
                        _amount(r["actual"]),
                        _direction(r),
                        "、".join(r["evidence"]),
                    ]
                    for r in b["rows"]
                ]
            )
        st.html(grid(headers, rows))
        download(
            "导出差异与证据",
            "账单核对.csv",
            ["店铺", "账期", *headers],
            [[scope["store_id"], scope["month"], *r] for r in rows],
        )


def _payload(fmt: str, content: str, note: str) -> Row:
    if fmt == "json":
        items = json.loads(content)
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise ValueError
    elif note:
        reader = csv.DictReader(StringIO(content, newline=""), strict=True)
        names = reader.fieldnames or []
        if len(names) != len(set(names)):
            raise ValueError
        items = list(reader)
    else:
        return {"csv_content": content}
    if note:
        for item in items:
            if None in item or not isinstance(item.get("summary", ""), str):
                raise ValueError
            item["summary"] = " · ".join(filter(None, [item.get("summary"), note]))
        if fmt == "csv":
            out = StringIO()
            writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys([*names, "summary"])))
            writer.writeheader()
            writer.writerows(items)
            return {"csv_content": out.getvalue()}
    return {"items": items}


def _evidence(client: WorkbenchApiClient, store_id: str, month: str) -> None:
    st.caption("仅做内部凭证台账留痕与对账关联，不直连银行，也不会自动冲回已核定净成本。")
    st.caption(
        "必填 reference、evidence_date（YYYY-MM-DD）、amount（金额文本）。"
        "可关联 issue_key、batch_id。"
    )
    with st.form("evidence_" + token(store_id, month), enter_to_submit=False):
        a, b = st.columns(2)
        kind = a.selectbox(
            "凭证类型",
            ["bank_receipt", "platform_dispute"],
            format_func={"bank_receipt": "银行回单", "platform_dispute": "平台争议"}.__getitem__,
        )
        fmt = b.selectbox("导入格式", ["csv", "json"])
        content = st.text_area("凭证明细（CSV 含表头或 JSON 数组）", max_chars=200000)
        key = a.text_input("幂等键（选填）")
        note = b.text_input("备注（选填，追加到每条摘要）")
        submit = st.form_submit_button("导入凭证")
    if submit:
        try:
            result = client.operations_evidence_import(
                store_id=store_id,
                month=month,
                evidence_type=kind,
                format=fmt,
                idempotency_key=key.strip() or None,
                **_payload(fmt, content, note.strip()),
            )
        except (ValueError, csv.Error, httpx.HTTPError):
            st.error("导入失败，请核对格式、币种、关联编号和幂等键。")
        else:
            st.success("已存在相同导入记录。" if result.get("replayed") else "凭证已导入。")
    try:
        ledger = client.operations_evidence_list(store_id, month) or {}
    except httpx.HTTPError:
        st.warning("暂时无法读取凭证台账。")
        return
    if rows := ledger.get("items"):
        st.html(
            grid(
                ["凭证编号", "日期", "币种", "金额", "差异", "批次", "摘要"],
                [
                    (
                        r["reference"],
                        r["evidence_date"],
                        r["currency"],
                        amount(r["amount_cents"]),
                        r.get("issue_key", "—"),
                        r.get("batch_id", "—"),
                        r.get("summary", ""),
                    )
                    for r in rows
                ],
            )
        )
    else:
        st.caption("本账期暂无导入凭证。")


def statements(client: WorkbenchApiClient) -> None:
    source = catalog(client)
    data = filtered_catalog(source, "months") if source else None
    if not data:
        return
    link = handoff("结算对账")
    with panel("bill_filters"):
        left, right = st.columns(2)
        with left:
            shop = choose_store(data, "settle", link)
        key = "settle_month_" + token(shop["store_id"])
        if link.get("month") in shop["months"]:
            st.session_state[key] = link["month"]
        month = right.selectbox("结算账期", shop["months"], key=key)
        if month is None:
            return
        scope_note(data, shop, dated=False)
    scope = {"store_id": shop["store_id"], "month": month}
    bill = client.operations("statements", **scope)
    notice("bill")
    with panel("bill_totals"):
        st.html(
            numbers(
                [
                    ("本期应结", amount(bill["expected"])),
                    ("平台已结", amount(bill["actual"])),
                    ("银行已收", amount(bill["received"])),
                    ("差异待核", amount(bill["unresolved"])),
                ],
                accent=3,
            )
        )
        st.caption(
            f"未匹配 {bill['unmatched']} 笔　·　最早期限 {bill['due'] or '—'}　·　"
            f"已复核追回 {amount(bill['recovered'])}　·　未清差异不计入损失"
        )
        if bill["unknown"]:
            st.warning(
                f"{bill['unknown']} 笔收扣方向待确认，已知差额 {amount(bill['known'])}，暂不合计。"
            )
    views = ["账单与回款", "差异跟进与预审", "月末复核锁定", "回单与争议凭证"]
    if link.get("issue") or link.get("find"):
        st.session_state["bill_view"] = views[1]
    view = st.segmented_control("对账视图", views, default=views[0], key="bill_view")
    if not view or view == views[0]:
        _batches(bill, scope)
        return
    if view == views[3]:
        _evidence(client, shop["store_id"], month)
        return
    if view == views[2]:
        _month(client, scope, bill, shop)
        return
    items = bill["issues"]
    with panel("bill_list", "结算差异", f"{bill['count']} 笔待核　·　按期限排序"):
        if not items:
            st.info("本账期没有待核差异。")
            return
        statuses = {"open": "未清", "all": "全部状态", **STATUS}
        a, b, c, d = st.columns(4)
        key = token(scope)
        pager = "issues_" + key
        reset = st.button("重置筛选", key="reset_" + key)
        if link or reset:
            st.session_state[pager + "_page"] = 1
            st.session_state.pop("issue_" + key, None)
            for part in ("cost", "person", "status", "find"):
                field = part + "_" + key
                if part in link:
                    st.session_state[field] = link[part]
                else:
                    st.session_state.pop(field, None)
        state = a.selectbox(
            "处理状态", list(statuses), format_func=statuses.__getitem__, key="status_" + key
        )
        fee = b.selectbox(
            "费项", ["全部费项", *sorted({_fee(i) for i in items})], key="cost_" + key
        )
        owner = c.selectbox(
            "负责人",
            ["全部人员", *sorted({i["owner"] or "未分派" for i in items})],
            key="person_" + key,
        )
        search = d.text_input("订单、单据或原因", key="find_" + key)
        selected = {
            i["key"]: i
            for i in items
            if (
                state == "all"
                or (state == "open" and i["status"] not in ("normal", "verified"))
                or i["status"] == state
            )
            and (fee == "全部费项" or _fee(i) == fee)
            and (owner == "全部人员" or (i["owner"] or "未分派") == owner)
            and search.strip().lower()
            in " ".join(
                [
                    i["order"],
                    i["batch"],
                    i["hypothesis"],
                    i["reason"],
                    *i["evidence"],
                    *i["expected_ids"],
                    *i["actual_ids"],
                ]
            ).lower()
        }
        if not selected:
            st.info("没有符合筛选条件的差异。")
            return
        if link.get("issue") in selected:
            position = list(selected).index(link["issue"])
            size = st.session_state.get(pager + "_size", 10)
            st.session_state[pager + "_page"] = position // size + 1
        visible, _, _ = paginate(list(selected), key=pager)
        page_items = [selected[k] for k in visible]
        st.html(
            grid(
                ["订单", "费用项目", "本方预期", "平台金额", "差额", "处理状态", "负责人", "期限"],
                [
                    (
                        i["order"],
                        _fee(i),
                        _amount(i["expected"]),
                        _amount(i["actual"]),
                        _direction(i),
                        STATUS[i["status"]],
                        i["owner"],
                        i["due"],
                    )
                    for i in page_items
                ],
            )
        )
        widget = "issue_" + key
        if st.session_state.get(widget) not in visible:
            st.session_state.pop(widget, None)
        if link.get("issue") in visible:
            st.session_state[widget] = link["issue"]
        chosen = st.selectbox(
            "核对差异",
            visible,
            key=widget,
            format_func=lambda k: (
                selected[k]["order"] + " · " + _fee(selected[k]) + " · " + selected[k]["batch"]
            ),
        )
        item = selected[chosen]
    with panel("bill_details", item["order"] + " · " + _fee(item), STATUS[item["status"]]):
        st.html(
            facts(
                [
                    ("本方记录", "、".join(item["expected_ids"]) or "待补充"),
                    ("平台流水", "、".join(item["actual_ids"]) or "待补充"),
                    ("费率版本", item["fee_version"]),
                    ("证据来源", "、".join(item["evidence"])),
                ]
            )
        )
        if item.get("order_scope"):
            origin = dict(
                **scope,
                batch=item["batch"],
                issue=chosen,
                cost=fee,
                person=owner,
                status=state,
                find=search,
            )
            st.button(
                "查看关联订单",
                on_click=jump,
                args=(PROFIT, "利润核算", item["order_scope"] | {"return_bill": origin}),
            )
        if item["changed"]:
            st.warning("来源记录已变化，原处理意见保留在历史中，请重新核对。")
        st.text("待核原因　" + item["hypothesis"])
        st.text("下一步　" + item["next"])
        if item["status"] == "verified":
            st.text(
                f"登记人 {item.get('recorded_by') or '历史记录（未标注）'}　·　"
                f"复核人 {item.get('verified_by') or '—'}"
            )
        if item["history"]:
            st.html(
                grid(
                    ["时间（UTC）", "经办人", "操作", "说明", "凭证", "申报追回"],
                    [
                        (
                            e["at"][:16],
                            e["actor"],
                            ACTIONS[e["action"]],
                            e["note"],
                            e["reference"],
                            amount(e["recovered"]),
                        )
                        for e in item["history"]
                    ],
                )
            )
        if not bill["locked"]:
            _follow(client, scope, item, bill["owners"], data["actor"])
