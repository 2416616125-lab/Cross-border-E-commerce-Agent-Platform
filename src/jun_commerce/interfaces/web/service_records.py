"""The support work queue. Select a record, inspect its history or record a next step."""

from datetime import datetime
from html import escape
from typing import Any
from uuid import uuid4

import httpx
import streamlit as st
from pydantic import ValidationError

from jun_commerce.application.service_cases import (
    AdvanceReturn,
    Case,
    CaseAction,
    CaseLink,
    CasePage,
    CaseQuery,
    CaseRow,
    CaseSummary,
    CaseTotals,
    Context,
    OpenComplaint,
    OpenReturn,
    RecordKind,
    UpdateComplaint,
)
from jun_commerce.domain.service_compliance.models import RMARecord, RMAStage
from jun_commerce.domain.shared.money import Money
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.presentation import (
    SERVICE,
    download,
    facts,
    go,
    grid,
    notify,
    numbers,
    paginate,
    panel,
    remember,
    steps,
)

_SECTIONS = {"chat": "智能客服", "complaint": "客诉处理", "return": "退货处理"}
_STAGE_NAMES = ["申请", "授权", "收货", "检验", "处置"]
_LABELS = dict(zip(RMAStage, _STAGE_NAMES, strict=True))


def stamp(value: datetime) -> str:
    return value.astimezone().strftime("%Y-%m-%d %H:%M")


def reset_search(kind: RecordKind) -> None:
    _first_page(kind)
    st.session_state["sc_find_" + kind] = ""
    if kind != "chat":
        st.session_state["sc_status_" + kind] = ""


def focus(kind: RecordKind, selected: str = "", source: str = "") -> None:
    reset_search(kind)
    st.session_state["sc_open_" + kind] = (selected, source)
    go(SERVICE, _SECTIONS[kind])


def links(item: CaseSummary, rows: list[CaseLink]) -> None:
    # A click in a dialog only reruns its fragment. Navigation needs a full app run.
    with st.container(horizontal=True, key="sc_links"):
        for other in rows:
            if other.case_id == item.conversation_id:
                label = "查看原对话"
            elif other.case_id == item.complaint_id:
                label = "查看关联客诉"
            elif other.kind == "return":
                label = "退货单 " + other.return_no
            else:
                label = "客诉 " + other.case_id[:8].upper()
            clicked = st.button(
                label,
                key="sc_go_" + other.case_id,
                type="tertiary",
                on_click=focus,
                args=(other.kind, other.case_id),
            )
            if clicked and item.kind != "chat":
                st.rerun(scope="app")
        if item.kind == "chat":
            st.button("转为客诉", on_click=focus, args=("complaint", "", item.case_id))
        if item.kind != "return":
            clicked = st.button("登记退货", on_click=focus, args=("return", "", item.case_id))
            if clicked and item.kind == "complaint":
                st.rerun(scope="app")


def request_id(name: str) -> str:
    return str(st.session_state.setdefault("sc_id_" + name, uuid4().hex))


def show_confirmation() -> None:
    if message := st.session_state.pop("sc_message", None):
        notify(message)


def saved(item: CaseSummary, name: str, label: str) -> None:
    st.session_state.pop("sc_id_" + name, None)
    st.session_state["sc_message"] = label
    if item.revision == 1 or item.kind == "chat":
        st.session_state["sc_reset_" + item.kind] = True
    st.session_state["sc_open_" + item.kind] = (item.case_id, "")
    remember(label, attention=item.safety or item.status == "需人工处理")
    st.rerun(scope="app")


def _record(client: WorkbenchApiClient, command: CaseAction, name: str, label: str) -> None:
    saved(client.service_record(command).summary, name, label)


def _submit(label: str) -> bool:
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.form_submit_button("取消"):
            st.rerun(scope="app")
        return st.form_submit_button(label, type="primary")


def _new(client: WorkbenchApiClient, kind: RecordKind, source: Case | None) -> None:
    item = source.summary if source else None
    original = source.events[-1] if source else None
    ctx = original.answer.context if original and original.answer else Context()
    from_chat = item.case_id if item and item.kind == "chat" else None
    from_complaint = item.case_id if item and item.kind == "complaint" else None
    note = original.note if original and from_chat else item.title if item else ""
    name = kind + "_" + (item.case_id if item else "new")
    with st.container(key="sc_new"):
        if item:
            st.caption(
                "已关联" + ("对话" if from_chat else "客诉") + " " + item.case_id[:8].upper()
            )
        with st.form(name + request_id(name), border=False, enter_to_submit=False):
            if kind == "complaint":
                order = st.text_input(
                    "原订单号",
                    item.order_no if item else "",
                    disabled=bool(item and item.order_no),
                    placeholder="暂时未知可稍后补录",
                )
                note = st.text_area(
                    "客诉内容", note, max_chars=4096, placeholder="描述买家遇到的问题和诉求"
                )
                safety = st.checkbox(
                    "涉及产品安全，需立即升级",
                    value=bool(item and item.safety),
                    disabled=bool(item and item.safety),
                )
                if _submit("保存客诉"):
                    if not note.strip():
                        st.warning("请补充客诉内容。")
                        return
                    _record(
                        client,
                        OpenComplaint(
                            action="complaint",
                            request_id=request_id(name),
                            conversation_id=from_chat,
                            order_no=order.strip() or None,
                            note=note,
                            safety=safety,
                        ),
                        name,
                        "已登记客诉",
                    )
                return
            with st.container(horizontal=True):
                order = st.text_input(
                    "原订单号", item.order_no if item else "", disabled=bool(item and item.order_no)
                )
                number = st.text_input("退货单号", ctx.return_no or "")
                sku = st.text_input("退货 SKU", ctx.sku or "")
                quantity = st.number_input("申请件数", 1, 1_000_000, ctx.quantity or 1)
            reason = st.text_input("退货原因", placeholder="例如 尺码偏小、运输破损", max_chars=160)
            review = st.text_area("买家反馈原文", note, max_chars=4096, height=85)
            with st.container(horizontal=True):
                style = st.text_input("款式")
                size = st.text_input("尺码")
                batch = st.text_input("批次", ctx.batch)
                region = st.text_input("站点", ctx.region)
            st.caption("缺失的分组信息会标为未知。请勿填写买家联系方式或住址。")
            if _submit("记录退货申请"):
                if not all(t.strip() for t in (order, number, sku, reason)):
                    st.warning("请填写订单号、退货单号、SKU 和退货原因。")
                    return
                _record(
                    client,
                    OpenReturn(
                        action="return",
                        request_id=request_id(name),
                        conversation_id=from_chat,
                        complaint_id=from_complaint,
                        order_no=order,
                        return_no=number,
                        sku=sku,
                        requested_qty=quantity,
                        reason=reason,
                        review=review,
                        style=style,
                        size=size,
                        batch=batch,
                        region=region,
                    ),
                    name,
                    "已记录退货申请",
                )


def _complaint(client: WorkbenchApiClient, case: Case) -> None:
    info = case.summary
    if info.safety:
        st.error("涉及产品安全，请立即人工上报产品安全负责人，并记录上报结果。")
    st.html(
        facts(
            [
                ("客诉编号", info.case_id[:8].upper()),
                ("订单号", info.order_no or "待补充"),
                ("当前状态", info.status),
                ("登记时间", stamp(case.events[0].at)),
            ]
        )
    )
    st.html(
        grid(
            ["记录时间", "处理状态", "跟进内容"],
            [(stamp(e.at), e.status, e.note) for e in case.events],
        )
    )
    if info.status == "已关闭":
        return
    name = info.case_id + ":" + str(info.revision)
    with st.form("followup_" + name, border=False, enter_to_submit=False):
        statuses = ["处理中", "待补证", "已升级", "已解决"]
        if info.status == "已解决":
            statuses = ["已关闭", "处理中"]
        elif info.status == "待升级":
            statuses = ["已升级"]
        with st.container(horizontal=True):
            status = st.selectbox("处理状态", statuses)
            order = st.text_input("关联订单号", info.order_no, disabled=bool(info.order_no))
        note = st.text_area("处理记录", placeholder="补充证据、处理结果或转交对象", max_chars=4096)
        if _submit("保存处理记录"):
            if not note.strip():
                st.warning("请填写本次处理记录。")
                return
            _record(
                client,
                UpdateComplaint.model_validate(
                    {
                        "action": "followup",
                        "request_id": request_id(name),
                        "case_id": info.case_id,
                        "revision": info.revision,
                        "status": status,
                        "order_no": order.strip() or None,
                        "note": note,
                    }
                ),
                name,
                "已保存客诉处理记录",
            )


def _amount(record: RMARecord) -> str:
    money = record.refund_amount
    return f"{money.currency} {money.to_display_str()}" if money else "—"


def _rma(client: WorkbenchApiClient, case: Case) -> None:
    info = case.summary
    rma = info.rma
    if not rma:
        return
    index = list(RMAStage).index(rma.stage)
    st.html(steps(_STAGE_NAMES, index))
    st.html(
        facts(
            [
                ("订单号", rma.order_no),
                ("退货单号", rma.return_no),
                ("SKU", rma.sku),
                ("申请件数", rma.requested_qty),
                ("实收件数", rma.received_qty),
                ("已回补件数", rma.restock_qty),
                ("退款回执", _amount(rma)),
                ("工单已关闭", "是" if rma.ticket_closed else "否"),
            ]
        )
    )
    st.text("退货原因　" + info.title)
    if info.review:
        st.text("买家反馈　" + info.review)
    with st.expander(
        f"商品信息与处理记录（{len(case.events)}）",
        expanded=rma.stage == RMAStage.DISPOSED,
    ):
        st.html(
            facts(
                [
                    ("款式", info.style or "未知"),
                    ("尺码", info.size or "未知"),
                    ("批次", info.batch or "未知"),
                    ("站点", info.region or "未知"),
                ]
            )
        )
        st.html(
            grid(
                ["时间", "阶段", "处理记录", "实收", "检验记录", "回补", "退款回执", "工单关闭"],
                [
                    (
                        stamp(e.at),
                        _LABELS[e.rma.stage],
                        e.note or "—",
                        e.rma.received_qty,
                        e.rma.inspection_record or "—",
                        e.rma.restock_qty,
                        _amount(e.rma),
                        "是" if e.rma.ticket_closed else "否",
                    )
                    for e in case.events
                    if e.rma
                ],
            )
        )
    if rma.stage == RMAStage.DISPOSED:
        st.success("已记录处置结果。退款和库存回补请分别核对原系统回执。")
        return
    target = list(RMAStage)[index + 1]
    label = "记录" + _LABELS[target]
    name = info.case_id + ":" + str(info.revision)
    with st.form("rma_" + name, border=False, enter_to_submit=False):
        fields: dict[str, Any] = {}
        if target == RMAStage.AUTHORIZED:
            st.caption("请先核对退货授权凭据。记录授权不会通知买家或修改原平台状态。")
        elif target == RMAStage.RECEIVED:
            fields["received_qty"] = st.number_input("实收件数", 1, rma.requested_qty)
        elif target == RMAStage.INSPECTED:
            fields["inspection"] = st.text_area("检验记录", max_chars=4096)
        else:
            with st.container(horizontal=True):
                fields["restock_qty"] = st.number_input("实际回补件数", 0, rma.received_qty)
                fields["currency"] = st.selectbox(
                    "退款币种", ["USD", "EUR", "GBP", "JPY", "CAD", "CNY", "AUD"]
                )
                fields["refund_cents"] = st.number_input(
                    "退款回执金额（分）",
                    min_value=1,
                    value=None,
                    step=1,
                    placeholder="未收到回执请留空",
                )
            fields["ticket_closed"] = st.checkbox("已有工单关闭记录")
            st.caption("仅登记已执行的结果。退款、库存回补和工单关闭相互独立。")
        note = st.text_input("处理备注", max_chars=4096)
        if _submit(label):
            if "inspection" in fields and not fields["inspection"].strip():
                st.warning("请填写检验记录。")
                return
            _record(
                client,
                AdvanceReturn(
                    action="advance",
                    request_id=request_id(name),
                    case_id=info.case_id,
                    revision=info.revision,
                    stage=target,
                    note=note.strip() or None,
                    **fields,
                ),
                name,
                "已" + label,
            )


def _summary(totals: CaseTotals, kind: RecordKind) -> None:
    if kind == "complaint":
        st.html(
            numbers(
                [
                    ("客诉记录", totals.count),
                    ("待处理", totals.pending),
                    ("待安全升级", totals.escalations),
                    ("已关闭", totals.closed),
                ]
            )
        )
        return
    amounts = " / ".join(
        code + " " + Money(value, code).to_display_str()
        for code, value in sorted(totals.refunds.items())
    )
    st.html(
        numbers(
            [
                ("退货申请数", totals.count),
                ("实收退货件数", totals.received_qty),
                ("退款回执金额", amounts or "无回执"),
                ("关闭工单数", totals.closed),
            ]
        )
    )


def _first_page(kind: RecordKind) -> None:
    key = "sc_page_chat" if kind == "chat" else f"sc_{kind}_page"
    st.session_state[key] = 1


def search_box(kind: RecordKind) -> str:
    return st.text_input(
        "搜索会话" if kind == "chat" else "搜索记录",
        placeholder="订单号或关键词" if kind == "chat" else "订单号、单号或关键词",
        icon=":material/search:",
        max_chars=160,
        key="sc_find_" + kind,
        label_visibility="collapsed",
        on_change=_first_page,
        args=(kind,),
    ).strip()


def page_controls(kind: RecordKind, page: CasePage) -> None:
    if kind != "chat":
        # The API already sliced the records. Only page the logical indices locally.
        paginate(range(page.total), key="sc_" + kind, sizes=(5, 10, 20, 50))
        return
    key = "sc_page_chat"
    st.session_state[key] = page.page
    if page.pages <= 1:
        return
    with st.container(
        horizontal=True,
        vertical_alignment="center",
        horizontal_alignment="right",
        key="sc_pages_" + kind,
    ):
        for delta, label in ((-1, "上一页"), (1, "下一页")):
            dest = page.page + delta
            st.button(
                label,
                disabled=not 1 <= dest <= page.pages,
                key=f"sc_move_{kind}_{delta}",
                on_click=st.session_state.update,
                args=({key: dest},),
            )
            if delta == -1:
                st.caption(f"{page.page} / {page.pages}", width="content")


_COMPLAINT_STATES = ["待处理", "待升级", "处理中", "待补证", "已升级", "已解决", "已关闭"]
_RETURN_STATES = {stage.value: label for stage, label in _LABELS.items()}


def _row(row: CaseRow, kind: RecordKind) -> None:
    status = _RETURN_STATES.get(row.status, row.status)
    tone = "active"
    if status == "待升级":
        tone = "urgent"
    elif status in ("待处理", "申请", "待补证"):
        tone = "pending"
    elif status in ("已解决", "已关闭", "处置"):
        tone = "done"
    code = row.return_no or row.case_id[:8].upper()
    detail = escape(row.title)
    if row.sku:
        detail = f"<strong>{escape(row.sku)} × {row.requested_qty}</strong>　" + detail
    with st.container(horizontal=True, vertical_alignment="center", wrap=False):
        st.html(
            '<div class="jc-case-row">'
            f'<b>{escape(code)}</b><span title="{escape(row.title)}">{detail}</span>'
            f"<span>{escape(row.order_no) or '—'}</span>"
            f'<span class="jc-case-state {tone}">{escape(status)}</span>'
            f"<time>{stamp(row.updated)}</time></div>"
        )
        st.button(
            "查看详情",
            key="sc_detail_" + row.case_id,
            type="tertiary",
            on_click=st.session_state.update,
            args=({"sc_open_" + kind: (row.case_id, "")},),
        )


def _dialog(client: WorkbenchApiClient, kind: RecordKind, selected: str, source: str) -> None:
    # Capture the revision shown when the window opens. A concurrent update must
    # still fail with 409 instead of applying stale form values to a newer revision.
    current = client.service_case(selected or source) if selected or source else None
    related = client.service_links(selected) if selected else []
    title = (
        ("客诉详情" if kind == "complaint" else "退货详情")
        if selected
        else ("新增客诉" if kind == "complaint" else "新增退货")
    )

    @st.dialog(title, width=840 if kind == "return" or selected else 600, on_dismiss="rerun")
    def window() -> None:
        try:
            if not selected or not current:
                _new(client, kind, current)
                return
            with st.container(key="sc_detail"):
                if kind == "complaint":
                    _complaint(client, current)
                else:
                    _rma(client, current)
                links(current.summary, related)
        except ValidationError:
            st.warning("请核对必填项、数量和单号格式，编号中请勿包含个人信息。")
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code in (401, 403):
                st.rerun(scope="app")
            elif code == 409:
                st.warning(
                    "记录已有更新，请关闭窗口后重新查看。"
                    if selected
                    else "该退货单号已登记或关联订单不一致，请核对后重试。"
                )
            elif code == 422:
                st.warning("请核对本次处理阶段、数量和凭证。")
            else:
                st.error("暂时无法保存，请稍后重试。")
        except httpx.RequestError:
            st.error("连接中断，请核对记录或重试。")

    window()


def queue(client: WorkbenchApiClient, kind: RecordKind) -> None:
    if st.session_state.pop("sc_reset_" + kind, False):
        reset_search(kind)
    complaint = kind == "complaint"
    note = "未处理优先，同组按更新时间倒序" if complaint else "按更新时间倒序"
    with panel("sc_queue", _SECTIONS[kind] + "记录", note):
        overview = st.empty()
        with st.container(horizontal=True, vertical_alignment="center", key="sc_filters"):
            keyword = search_box(kind)
            labels = {state: state for state in _COMPLAINT_STATES} if complaint else _RETURN_STATES
            status = st.selectbox(
                "筛选状态",
                ["", *labels],
                format_func=lambda k: labels.get(k, "全部状态"),
                key="sc_status_" + kind,
                label_visibility="collapsed",
                width=160,
                on_change=_first_page,
                args=(kind,),
            )
            if keyword or status:
                st.button("重置", on_click=reset_search, args=(kind,))
            st.button(
                "新增客诉" if complaint else "新增退货",
                icon=":material/add:",
                type="primary",
                on_click=st.session_state.update,
                args=({"sc_open_" + kind: ("", "")},),
            )
        page = client.service_page(
            CaseQuery(
                kind=kind,
                page=st.session_state.get(f"sc_{kind}_page", 1),
                page_size=st.session_state.get(f"sc_{kind}_size", 10),
                keyword=keyword,
                status=status,
            )
        )
        with overview.container():
            _summary(page.totals, kind)
        with st.container(key="sc_rows"):
            first = (
                "<b>客诉编号</b><b>客诉内容</b>"
                if complaint
                else ("<b>退货单号</b><b>商品、件数与退货原因</b>")
            )
            st.html(
                '<div class="jc-case-head">'
                + first
                + "<b>原订单号</b><b>状态</b><b>更新时间</b><b>操作</b></div>"
            )
            for row in page.items:
                _row(row, kind)
            if not page.items:
                text = (
                    "没有符合条件的记录，请调整筛选条件。"
                    if keyword or status
                    else (
                        "暂无客诉记录，点击「新增客诉」登记。"
                        if complaint
                        else "暂无退货记录，点击「新增退货」登记。"
                    )
                )
                st.html(f'<div class="jc-case-empty">{text}</div>')
        page_controls(kind, page)
        if page.items:
            download(
                "导出当前页",
                _SECTIONS[kind] + ".csv",
                ["记录编号", "订单号", "退货单号", "SKU", "状态", "更新时间"],
                [
                    (
                        row.case_id,
                        row.order_no,
                        row.return_no,
                        row.sku,
                        _RETURN_STATES.get(row.status, row.status),
                        stamp(row.updated),
                    )
                    for row in page.items
                ],
            )
    if target := st.session_state.pop("sc_open_" + kind, None):
        _dialog(client, kind, *target)
