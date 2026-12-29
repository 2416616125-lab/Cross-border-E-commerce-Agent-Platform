"""Permission-aware home, inventory comparison and session activity."""

from datetime import datetime
from decimal import Decimal
from html import escape
from math import cos, pi, sin

import httpx
import streamlit as st

from jun_commerce.interfaces.api.schemas import StockPreview
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.presentation import (
    ADS,
    LOG,
    MESSAGES,
    PROFIT,
    RESEARCH,
    SUPPLY,
    go,
    grid,
    module_label,
    numbers,
    panel,
    sections,
    svg_uri,
    task_destination,
)

# Prefer one primary action per module. The picker includes all authorized tasks.
_PREFERRED = ("选品问答", "补货计划", "采购审批", "结算对账", "投放分析", "智能客服")
_AVATAR = svg_uri("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<circle cx="32" cy="32" r="32" fill="#daebff"/>
<path d="M12 53C17 42 5 10 30 7s24 31 21 46" fill="#253960"/>
<path fill="#ffd4af" d="M17 29q11-1 18-14 6 11 13 12c-2 24-26 24-31 2"/>
<path fill="#1677ff" d="M8 54q24-17 48 0a32 32 0 0 1-48 0"/>
<path fill="#ffd4af" d="M26 38h12v11l-6 5-6-5"/>
<path fill="white" d="m25 45 7 7 7-7 4 4-5 9-6-5-6 5-5-9"/>
<circle fill="#243858" cx="26" cy="29" r="1.5"/><circle fill="#243858" cx="39" cy="29" r="1.5"/>
<path d="M29 36q3 3 6 0" stroke="#b75b4b" stroke-width="1.4" fill="none"/>
</svg>""")


def stock(client: WorkbenchApiClient) -> list[StockPreview]:
    try:
        return client.stock_overview()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            st.caption("当前服务尚未提供库存预览，请联系维护人员核对服务版本。")
        elif exc.response.status_code >= 500:
            st.warning("库存预览暂不可用，请稍后重试。其余功能仍可使用。")
        else:
            raise
        return []
    except httpx.RequestError:
        st.warning("未能读取库存快照，请检查连接后重试。")
        return []


def available(item: StockPreview) -> int | None:
    if item.on_hand is None or item.fba is None:
        return None
    return item.on_hand + item.fba


def cover(item: StockPreview) -> Decimal | None:
    qty = available(item)
    if item.stop_reason or not item.daily_avg or qty is None:
        return None
    return Decimal(qty) / item.daily_avg


def days(item: StockPreview) -> str:
    value = cover(item)
    return f"{value:.1f}".removesuffix(".0") + " 天" if value is not None else "—"


def _radar(items: list[StockPreview]) -> str:
    """Plot quantities in the same unit. Never invent a score from incomplete research."""
    axes = ["本地可售", "平台可售", "预留库存", "不可用库存", "确认在途"]
    series: list[tuple[str, list[int]]] = []
    for item in items:
        values = [item.on_hand, item.fba, item.reserved, item.unavailable, item.in_transit]
        if not item.stop_reason and all(v is not None for v in values):
            series.append((item.sku, [v for v in values if v is not None]))
    if not series:
        return '<p class="jc-muted">库存数据不完整，暂时无法比较。</p>'
    extent = max(1, max(max(vals) for _, vals in series))
    limit = ((extent + 24) // 25) * 25

    def xy(i: int, radius: float) -> tuple[float, float]:
        angle = 2 * pi * i / len(axes)
        return 174 + radius * sin(angle), 130 - radius * cos(angle)

    def polygon(radii: list[float]) -> str:
        return " ".join("{:.1f},{:.1f}".format(*xy(i, r)) for i, r in enumerate(radii))

    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 348 264" fill="none">'
    for i in range(1, 6):
        svg += f'<polygon points="{polygon([19 * i] * 5)}" stroke="#dce5f3"/>'
    for i, label in enumerate(axes):
        x, y = xy(i, 95)
        lx, ly = xy(i, 123)
        svg += f'<path d="M174 130L{x} {y}" stroke="#e0e7f2"/>'
        svg += (
            f'<text fill="#667085" font-size="12" x="{lx}" y="{ly + 5}" '
            f'text-anchor="middle">{label}</text>'
        )
    legend = ""
    for (sku, vals), color in zip(series, ["#1677ff", "#ff932b", "#7254e8"], strict=False):
        radii = [v * 95 / limit for v in vals]
        svg += (
            f'<polygon points="{polygon(radii)}" stroke="{color}" '
            f'stroke-width="1.7" fill="{color}" fill-opacity=".11"/>'
        )
        for i, radius in enumerate(radii):
            x, y = xy(i, radius)
            svg += f'<circle cx="{x}" cy="{y}" r="2.8" fill="{color}"/>'
        legend += f'<span><i style="background:{color}"></i>{escape(sku)}</span>'
    alt = "；".join(
        f"{k} " + "、".join(f"{n} {v}件" for n, v in zip(axes, a, strict=True))
        for k, a in series[:3]
    )
    return (
        f'<div class="jc-radar"><img src="{svg_uri(svg + "</svg>")}" alt="{escape(alt)}" '
        f'title="{escape(alt)}"><div>{legend}</div></div>'
    )


def _links(pages: list[str], grants: set[str]) -> dict[str, str]:
    destinations = {name: page for page in pages for name in sections(page, grants)}
    return {name: destinations[name] for name in _PREFERRED if name in destinations} | destinations


def _keep_shortcuts() -> None:
    # Streamlit forgets widget keys on pages where the widget is absent.
    st.session_state["jc_pinned"] = st.session_state["shortcut_choices"]


def _shortcuts(links: dict[str, str]) -> None:
    with panel("launch", "快速开始"):
        pinned = st.session_state.get("jc_pinned")
        if pinned:
            pinned = list(dict.fromkeys(map(task_destination, pinned)))
        selected = (
            [item for item in pinned if item in links] if pinned is not None else list(links)[:6]
        )
        if pinned and not selected:
            selected = list(links)[:6]
        with st.container(key="jc_quick"):
            for name in selected:
                st.button(
                    name,
                    key="shortcut-" + name,
                    type="tertiary",
                    on_click=go,
                    args=(links[name], name),
                    width="stretch",
                )
        with st.popover("调整入口", icon=":material/add:", key="jc_customize"):
            st.multiselect(
                "常用功能",
                list(links),
                default=selected,
                key="shortcut_choices",
                max_selections=6,
                on_change=_keep_shortcuts,
                placeholder="选择常用功能",
            )


def _open_activity(page: str, section: str, inbox: bool) -> None:
    if inbox:
        from jun_commerce.interfaces.web.purchase_lists import clear_filters

        clear_filters("approvals")
    if page == RESEARCH and (
        task := getattr(st.session_state.get("research_session"), "task", None)
    ):
        section = task.destination
        if section == "调研记录与报告":
            st.session_state["rs_detail"] = task.record_id
    go(page, section)


def _activity(links: dict[str, str], gaps: int | None, awaiting: int = 0) -> None:
    events = st.session_state.get("jc_events", [])
    session = st.session_state.get("research_session")
    task = session.task if session else None
    research_status = "查看历史结果与报告"
    if task:
        research_status = task.status
        if task.stages:
            done = sum(r.get("status") != "skipped" for r in task.stages)
            research_status += f"　{done}/9 步"
    status = {
        "补货计划": (
            "inventory_2",
            "库存预警",
            f"{gaps} 款商品需要补货" if gaps is not None else "按商品核对库存缺口",
        ),
        "采购审批": ("assignment_turned_in", "采购审批", "核对采购待办与审批依据"),
        "结算对账": ("receipt_long", "结算对账", "匹配交易并追查差异"),
        "智能客服": ("headset_mic", "智能客服", "查看对话和回复建议"),
        "选品问答": ("manage_search", "选品调研", research_status),
        "投放分析": ("campaign", "投放分析", "按归因窗口检查转化"),
        "合规预审": ("verified_user", "合规预审", "核对材料与适用条款"),
    }
    if "采购审批" not in links and "采购执行" in links:
        status["采购执行"] = ("local_shipping", "采购执行", "查看采购单与运行进度")
    if "智能客服" in links:
        status.pop("合规预审")
    with panel("feed"):
        with st.container(key="jc_feed_head", horizontal=True, vertical_alignment="center"):
            st.html("<h3>工作动态</h3>")
            st.button("查看全部", type="tertiary", on_click=go, args=(LOG,))
        with st.container(key="jc_actions"):
            for link, (icon, title, detail) in status.items():
                if link not in links:
                    continue
                page, section = links[link], link
                if link == "选品问答":
                    section = task.destination if task else "调研记录与报告"
                last = next((e for e in events if e[2:4] == (page, section)), None)
                stamp = "　" + last[0][-5:] if last else ""
                summary = last[1] if last and link not in ("补货计划", "选品问答") else detail
                inbox = link == "采购审批" and awaiting > 0
                if inbox:
                    summary = f"{awaiting} 项采购等待你审批"
                if inbox or (link == "补货计划" and gaps):
                    summary = f"**{summary}**"
                st.button(
                    f"**{title}**  \n{summary}  \n*{section}{stamp}*",
                    icon=f":material/{icon}:",
                    key="activity-" + link,
                    on_click=_open_activity,
                    args=(page, section, inbox),
                    width="stretch",
                )


def _pending_count(client: WorkbenchApiClient) -> int | None:
    try:
        return len(client.pending_purchases())
    except ImportError:
        st.warning("工作台仍在使用旧版采购数据模型，请重启前端服务后查看审批待办。")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in {403, 404} and exc.response.status_code < 500:
            raise
        st.warning("未能同步审批待办，请在采购审批页核对。")
    except httpx.RequestError:
        st.warning("未能同步审批待办，请稍后重新打开采购审批页。")
    return None


def _work_items(client: WorkbenchApiClient, pages: list[str], *, compact: bool) -> None:
    if PROFIT not in pages and ADS not in pages:
        return
    from .view_operations import amount, jump

    try:
        result = client.operations("inbox")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 404 and exc.response.status_code < 500:
            raise
        st.warning("经营待办暂未同步，请到对应业务页面核对。")
        return
    except httpx.RequestError:
        st.warning("经营待办暂未同步。")
        return
    items = result["items"]
    if not items:
        return
    links = {
        "loss": (PROFIT, "利润核算", "款商品亏损"),
        "missing": (PROFIT, "利润核算", "款缺核算数据"),
        "settlement": (PROFIT, "结算对账", "笔差异待核"),
        "spend": (ADS, "投放分析", "项投放超保本线"),
        "approval": (ADS, "优化跟进", "项投放待审批"),
        "review": (ADS, "优化跟进", "项投放待复盘"),
        "assigned": (ADS, "优化跟进", "项投放待处理"),
    }
    name = "经营待办" + (" · 演示" if result["sample"] else "")
    index: dict[str, int] = {}
    with st.container(key="op_inbox", horizontal=compact, vertical_alignment="center"):
        st.html("<strong>" + name + "</strong>", width="content")
        for item in items[:4] if compact else items:
            kind = item["kind"]
            module, task, label = links[kind]
            seq = index.get(kind, 0)
            index[kind] = seq + 1
            extra = (
                "　" + amount(item["amount"]) + " " + item["currency"]
                if item.get("amount") is not None
                else ""
            )
            title = f"{item['count']} {label}{extra}"
            due = "　期限 " + item["due"] if item.get("due") else ""
            st.button(
                title if compact else item["store"] + "　" + title + due,
                key=f"op_home_{kind}_{seq}",
                help=item["store"] + due,
                on_click=jump,
                args=(module, task, item["fields"]),
                width="content" if compact else "stretch",
            )
        if compact and len(items) > 4:
            st.button("全部待办", type="tertiary", on_click=go, args=(MESSAGES,))


def home(client: WorkbenchApiClient, pages: list[str], grants: set[str], name: str) -> None:
    links = _links(pages, grants)
    items = stock(client) if "supply_chain:view" in grants else []
    # Keep the home screen compact when an ERP snapshot contains hundreds of products.
    focus = sorted(
        items,
        key=lambda row: (
            not bool(row.suggested_qty and not row.stop_reason),
            cover(row) if cover(row) is not None else Decimal("Infinity"),
        ),
    )[:5]
    awaiting = _pending_count(client) if "采购审批" in links else 0
    gaps = (
        sum(1 for item in items if item.suggested_qty and not item.stop_reason) if items else None
    )
    hour = datetime.now().hour
    greeting = "早安" if hour < 12 else "下午好" if hour < 18 else "晚上好"
    events = st.session_state.get("jc_events", [])
    count = sum(1 for e in events if e[-1])
    task = getattr(st.session_state.get("research_session"), "task", None)
    pending = int(task is not None and not task.done.is_set())
    metrics = [("待补货商品", gaps)] if gaps is not None else [("需关注", count)]
    if RESEARCH in pages:
        metrics.append(("进行中调研", pending))
    if awaiting:
        metrics.append(("待审批采购", awaiting))
    metrics.append(("本次操作", len(events)))
    summary = numbers(metrics)
    st.html(
        f'<div class="jc-welcome"><img src="{_AVATAR}" alt=""><div>'
        f"<h2>{greeting}，{escape(name)}</h2>"
        f"</div>{summary}</div>"
    )
    _work_items(client, pages, compact=True)
    left, right = st.columns([2.02, 1])
    with left:
        _activity(links, gaps, awaiting or 0)
        if items:
            with panel("focus", "重点商品", "可售时长按现货计算，不含在途"):
                data = [
                    [
                        i.sku,
                        i.daily_avg,
                        available(i),
                        i.in_transit,
                        days(i),
                        i.suggested_qty if not i.stop_reason else "暂停",
                    ]
                    for i in focus
                ]
                st.html(
                    grid(
                        ["商品 / SKU", "日均销量", "可用库存", "确认在途", "可售时长", "建议补货"],
                        data,
                        products=True,
                    )
                )
                st.button(
                    "查看补货明细",
                    type="tertiary",
                    on_click=go,
                    args=(SUPPLY, "补货计划"),
                    icon=":material/arrow_forward:",
                    icon_position="right",
                )
        else:
            with panel("recent", "最近操作", "本次会话"):
                _recent(events[:5])
    with right:
        _shortcuts(links)
        if items:
            with panel("radar", "商品库存对比", "单位为件"):
                st.html(_radar(focus[:3]))
        else:
            with panel("permissions", "我的权限"):
                for page in pages:
                    st.text(module_label(page))


def _recent(events: list[tuple[str, str, str, str, bool]]) -> None:
    if events:
        st.html(
            grid(
                ["时间", "操作", "页面", "状态"],
                [
                    (when, label, section, "需关注" if flag else "已完成")
                    for when, label, _, section, flag in events
                ],
            )
        )
    else:
        st.caption("本次会话中还没有相关记录。")


def personal(client: WorkbenchApiClient, page: str, pages: list[str], grants: set[str]) -> None:
    events = st.session_state.get("jc_events", [])
    if page == MESSAGES:
        _work_items(client, pages, compact=False)
        events = [e for e in events if e[-1]]
        if SUPPLY in pages and "采购审批" in sections(SUPPLY, grants):
            with panel("inbox", "我的采购待办", "按已分配的审批角色查询"):
                awaiting = _pending_count(client)
                if awaiting is not None:
                    st.text(
                        f"有 {awaiting} 项采购等待你审批。" if awaiting else "当前没有待审批采购。"
                    )
                st.button(
                    "查看采购待办",
                    on_click=_open_activity,
                    args=(SUPPLY, "采购审批", True),
                )
    title = "需关注的操作" if page == MESSAGES else "操作记录"
    with panel("personal", title, "仅本次会话 · 最多 50 条"):
        _recent(events)
        if events:
            with st.container(horizontal=True):
                for name, section in dict.fromkeys((e[2], e[3]) for e in events):
                    if name in pages and section in sections(name, grants):
                        st.button(section, on_click=go, args=(name, section))
    if page == LOG and "supply_chain:view" in grants:
        st.button("查看采购分析", on_click=go, args=(SUPPLY, "采购分析"))
