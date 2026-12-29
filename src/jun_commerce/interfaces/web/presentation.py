"""Shared Ant Design Pro layout and navigation for the Streamlit workbench."""

from base64 import b64encode
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import TypeVar

import streamlit as st
from streamlit.errors import StreamlitAPIException

T = TypeVar("T")

_ROOT = Path(__file__).parent
_MARK = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none">
  <path d="M1 10 20 0l19 10-19 10z" fill="#58a8ff"/>
  <path d="M1 14l8 4v9l9 5v8L1 31zm11 6 6 3v6l-6-3z" fill="#1677ff"/>
  <path d="M22 23l17-9v17L22 40v-8l9-5v-3l-9 5z" fill="#0c3ec6"/>
</svg>"""


def svg_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode("ascii")


_BRAND = f'<div class="jc-brand"><img src="{svg_uri(_MARK)}" alt=""><span>Jun Commerce</span></div>'
# Decorative paths follow the artwork, with no external assets on the sign-in page.
_NETWORK = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 900"
    preserveAspectRatio="none" fill="none">
  <g stroke="#cde0ff" stroke-width="1">
    <path d="M-5 233 37 301 162 203 312 314 375 124M37 301 263 485
    162 203M312 314 263 485 54 633-5 738M54 633 90 810 335 735Z"/>
    <path d="M1445 164 1386 267 1350 90 1105 165 1386 267 1177 415
    1128 586 1066 776M1177 415 1278 696 1403 599 1177 415M1278 696
    1128 586M1403 599 1445 667"/>
  </g>"""
for _x, _y, _r, _shade in (
    (37, 301, 5, "#91caff"),
    (162, 203, 11, "#69b1ff"),
    (312, 314, 4, "#85a5ff"),
    (375, 124, 7, "#ffcf76"),
    (263, 485, 13, "#91caff"),
    (54, 633, 9, "#85c0ff"),
    (90, 810, 4, "#6fa8ff"),
    (335, 735, 5, "#adc6ff"),
    (1350, 90, 4, "#91baff"),
    (1105, 165, 5, "#adc6ff"),
    (1386, 267, 9, "#a5cdff"),
    (1177, 415, 13, "#a5cdff"),
    (1128, 586, 4, "#adc6ff"),
    (1066, 776, 7, "#ffda91"),
    (1278, 696, 11, "#85c0ff"),
    (1403, 599, 5, "#add5ff"),
):
    _NETWORK += (
        f'<g transform="translate({_x} {_y})"><circle r="{_r}" fill="{_shade}" opacity=".6"/>'
        f'<circle r="{_r + 8}" stroke="{_shade}" opacity=".32"/></g>'
    )
_NETWORK += "</svg>"

HOME = "工作台"
RESEARCH = "选品调研"
SUPPLY = "供应链计划与审批审计"
PROFIT = "利润与对账"
ADS = "广告与经营"
SERVICE = "客服、退货与合规"
ADMIN = "账号与功能权限管理"
MAINTAINER = "系统维护与策略治理"
MESSAGES = "消息中心"
LOG = "操作日志"
ANALYSIS = "管理分析"
_NAV = {
    RESEARCH: ("search", RESEARCH),
    SUPPLY: ("package_2", "供应链与采购"),
    PROFIT: ("account_balance_wallet", PROFIT),
    ADS: ("monitoring", ADS),
    SERVICE: ("headset_mic", SERVICE),
    ADMIN: ("group", "账号与权限"),
    MAINTAINER: ("monitor_heart", "系统维护"),
}


@dataclass(frozen=True)
class _Page:
    title: str
    keywords: str
    # Business pages require at least one of these grants. Staff modules are role-gated.
    grants: tuple[str, ...] = ()
    scenario: str = ""


_RESEARCH = ("research:use",)
_STOCK = ("supply_chain:view",)
_PLAN = ("supply_chain:plan",)
_RUN = (*_PLAN, "supply_chain:buy")
_FINANCE = ("profit:reconcile",)
_ADS = ("ads:operate",)
_SUPPORT = ("service:support",)
_COMPLIANCE = ("service:safety_compliance",)
_ANALYSTS = (*_COMPLIANCE, "management:view")

# Keep tools searchable even when they are contextual actions within a larger job.
_TASKS = {
    RESEARCH: (
        _Page("选品问答", "快捷调研 咨询 智能问答", _RESEARCH),
        _Page("市场概览", "单项查询 单维度 市场容量 价格带", _RESEARCH, "单项调研"),
        _Page("趋势分析", "趋势曲线 季节性 增长率", _RESEARCH, "单项调研"),
        _Page("类目穿透", "类目树 BSR", _RESEARCH, "单项调研"),
        _Page("竞品分析", "ASIN 竞品价格 销量", _RESEARCH, "单项调研"),
        _Page("评论分析", "ASIN 情感 痛点", _RESEARCH, "单项调研"),
        _Page("关键词研究", "长尾词 竞争度 CPC", _RESEARCH, "单项调研"),
        _Page("单品利润测算", "单件利润 采购成本 关税 头程运费 费率 FBA", _RESEARCH, "单项调研"),
        _Page("供应商寻源", "1688 Alibaba 比价", _RESEARCH, "单项调研"),
        _Page("综合评分", "五维评分 推荐等级", _RESEARCH, "单项调研"),
        _Page("完整调研", "发起调研 专项调研 九步调研 调研条件 目标利润率", _RESEARCH),
        _Page(
            "调研记录与报告",
            "九步调研进度 选品报告 调研任务 阶段 证据 提前停止 调研报告 历史报告 调研历史 导出",
            _RESEARCH,
        ),
    ),
    SUPPLY: (
        _Page("补货计划", "补货测算 SKU", (*_STOCK, *_PLAN)),
        _Page(
            "采购计划",
            "新建计划 供应商选择 供应商评选 供应商评分 供应商合规筛选与评分 "
            "交期 起订量 MOQ 草稿 提交计划",
            (*_STOCK, *_RUN),
        ),
        _Page("补货草稿", "单独提交补货草稿 补货请求 SKU", _RUN, "采购计划"),
        _Page("采购执行", "执行计划 发起采购 撤回 重新发起 下单 采购单 ERP PO", _RUN),
        _Page("采购审批", "审批意见 审批待办 待审批采购 审批编号 驳回", ("approval:decide",)),
        _Page("采购状态", "流程跟踪 到货跟踪 到货状态 采购进度 回执", (*_STOCK, *_RUN)),
        _Page(
            "采购分析", "采购计划记录 采购审计 审计看板 审批记录 策略版本 风险统计 决策解释", _STOCK
        ),
    ),
    PROFIT: (
        _Page(
            "利润核算",
            "利润核算与亏损分析 订单利润桥 单笔订单 贡献率 净销售 汇率 扣费 "
            "亏损拆解 多商品分析 多SKU 汇总 管理口径 "
            "利润归因 归因解释 财务解释 订单归因 退款成本核验 退款成本回转 "
            "处置 检验记录 退回可售 敏感性分析 单因素 退款模拟 广告费 商品成本",
            _FINANCE,
        ),
        _Page(
            "结算对账",
            "结算对账与差异分析 结算周期 核对账单 交易匹配 差异定位 "
            "取证 对账差异分析 差异假设 结算差异 费用差异核对 "
            "费用争议 争议预审 费率 附件 回款 到账 月末复核 月末回刷 月末调整 版本",
            _FINANCE,
        ),
    ),
    ADS: (
        _Page(
            "投放分析",
            "广告投放分析 广告投放漏斗 异常下钻 加权 归因窗口 CTR CPC CVR ACOS "
            "ROAS 数据质量 广告数据 缺失 "
            "异常记录 搜索词分析 品牌拆分 品牌词 否定词 搜索词审核 搜索词合规审核 "
            "异常诊断 异常诊断与实验 漏斗诊断 经营诊断 异常排查",
            _ADS,
        ),
        _Page(
            "优化跟进",
            "库存与投放决策 实验单建议 单变量实验 预算 停止线 "
            "回退 竞价 盈亏平衡 保本 盈亏线 盈亏平衡点 "
            "经营模式决策 投放策略 精品 铺货 库存联防 补货 联合决策 断货 在途 复盘 优化任务",
            _ADS,
        ),
    ),
    SERVICE: (
        _Page(
            "智能客服",
            "消息与规则 知识检索 客服草稿核验 3C 分流 安全升级 隐私检查 多语言回复",
            _SUPPORT,
        ),
        _Page("客诉处理", "客诉记录 转交 工单 处理记录 投诉", _SUPPORT),
        _Page("退货处理", "RMA 售后核对 退货流程 退货单 退款回执 收货 检验 处置", _SUPPORT),
        _Page("退货根因分析", "退货率核对 退货原因分析 尺码诊断 低样本 履约量 取证", _SUPPORT),
        _Page("合规预审", "材料 销售前 清单", _COMPLIANCE),
    ),
    ADMIN: (
        _Page("账号管理", "账号列表 业务账号 权限预览"),
        _Page("新建业务账号", "创建账号 用户名 初始密码"),
        _Page("功能权限", "下发 回收 授权 审批人角色"),
        _Page("账号启停", "启用 停用 禁用"),
        _Page("权限变更审计", "变更记录 授权记录"),
    ),
    MAINTAINER: (
        _Page("运行概览", "服务状态 工具概览"),
        _Page("工具清单", "目录 工具详情 使用限制"),
        _Page("动作账本", "原始记录 审计 编号"),
        _Page("策略治理", "供应链策略 风险控制 注册 回滚"),
        _Page("版本记录与复算", "历史版本 多版本复算 策略版本"),
    ),
}
PAGES = {
    module: {grant for task in tasks for grant in task.grants}
    for module, tasks in _TASKS.items()
    if module not in (ADMIN, MAINTAINER)
}
_MANAGEMENT_ICONS = {
    "账号管理": "group",
    "新建业务账号": "person_add",
    "功能权限": "admin_panel_settings",
    "账号启停": "toggle_on",
    "权限变更审计": "history",
    "运行概览": "monitor_heart",
    "工具清单": "construction",
    "动作账本": "receipt_long",
    "策略治理": "policy",
    "版本记录与复算": "history",
}


def module_label(page: str) -> str:
    return ANALYSIS if page == ANALYSIS else _NAV[page][1]


def _authorized(page: str, grants: set[str]) -> Iterator[_Page]:
    for task in _TASKS.get(page, ()):
        if not task.grants or grants.intersection(task.grants):
            yield task


def sections(page: str, grants: set[str]) -> list[str]:
    """Concrete destinations for shortcuts, handoffs and individual task checks."""
    return [task.title for task in _authorized(page, grants)]


def scenarios(page: str, grants: set[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for task in _authorized(page, grants):
        groups.setdefault(task.scenario or task.title, []).append(task.title)
    return groups


def apply_theme() -> None:
    st.html(_ROOT / "workbench.css")


def login_cover() -> None:
    st.html(
        f'<div class="jc-cover"><img class="jc-network" src="{svg_uri(_NETWORK)}" alt="">'
        f"{_BRAND}<p>跨境电商运营工作台</p></div>"
        '<div class="jc-footer"><span>Jun Commerce　·　选品调研</span>　'
        f"<span>{module_label(SUPPLY)}</span>　<span>{PROFIT}</span>　<span>{ADS}</span>　"
        f"<span>{SERVICE}</span></div>"
    )


def task_destination(title: str) -> str:
    """Resolve old shortcuts and handoffs to the job that owns each tool."""
    if title == "智能采购规划":
        return "补货计划"
    for module in (PROFIT, ADS):
        for task in _TASKS[module]:
            if title in task.keywords.split():
                return task.title
    return title


def go(page: str, section: str | None = None) -> None:
    """Queue a destination in a callback, checked against fresh grants on rerun."""
    st.session_state["jc_module"] = None if page in (HOME, MESSAGES, LOG, ANALYSIS) else page
    st.session_state["jc_space"] = page if page in (MESSAGES, LOG, ANALYSIS) else None
    st.session_state["jc_target"] = section


def _module_changed() -> None:
    st.session_state["jc_space"] = None
    st.session_state.pop("jc_target", None)


def _nav_label(page: str) -> str:
    icon, label = _NAV[page]
    return f":material/{icon}: {label}"


def _section_label(section: str) -> str:
    icon = _MANAGEMENT_ICONS.get(section)
    return f":material/{icon}: {section}" if icon else section


def _normalized(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def search_results(pages: list[str], grants: set[str], query: str) -> Iterator[tuple[str, str]]:
    term = _normalized(query)
    matches = []
    if (
        "management:view" in grants
        and term
        and term in _normalized("管理分析 经营概览 经营复盘 经营看板")
    ):
        yield ANALYSIS, "经营概览"
    for module in pages:
        for task in _authorized(module, grants):
            title = _normalized(task.title)
            terms = [task.scenario, *task.keywords.split()]
            if module == SUPPLY and task.title == "补货计划":
                if "supply_chain:plan" in grants:
                    terms.extend(("预算", "分配", "方案", "多商品", "促销", "V2"))
                if "supply_chain:view" in grants:
                    terms.extend(("库存预警", "净缺口", "补货决策"))
            if term in title or any(term in _normalized(w) for w in terms):
                rank = 0 if term == title else 1
            elif term == _normalized(module_label(module)) or term == _normalized(module):
                rank = 2
            else:
                continue
            matches.append((rank, module, task.title))
    for _, module, title in sorted(matches, key=lambda row: row[0]):
        yield module, title


@st.dialog("查找功能")
def _search(pages: list[str], grants: set[str]) -> None:
    query = st.text_input("搜索", placeholder="搜索模块、功能或业务指标", icon=":material/search:")
    found = False
    for module, item in search_results(pages, grants, query):
        found = True
        if st.button(
            f"{module_label(module)}　/　{item}", key=f"find-{module}-{item}", width="stretch"
        ):
            go(module, item)
            st.rerun()
    if not found:
        st.caption("没有匹配的页面，请更换关键词。")


def _toolbar(pages: list[str], grants: set[str], profile: str, role: str) -> None:
    scope = {"管理员": "权限中心", "维护人员": "运维中心"}.get(role, "运营中心")
    with st.container(key="jc_top", horizontal=True, vertical_alignment="center", wrap=False):
        st.html(_BRAND)
        st.html(f'<span class="jc-scope">{scope}</span>', width="content")
        if pages and st.button(
            "搜索功能", icon=":material/search:", key="jc_find", help="查找功能"
        ):
            _search(pages, grants)
        with st.popover("", icon=":material/help:", help="帮助", key="jc_help"):
            st.subheader("工作台帮助", anchor=False)
            st.text("在左侧选择业务场景，再在页内切换功能。顶部搜索可直达已授权的功能。")
            if RESEARCH in pages:
                st.text(
                    "在「调研记录与报告」查看进度、结果与报告。在线采集可能产生费用，提交前请核对参数。"
                )
            st.text("如需开通其他功能，请联系管理员。")
        if pages and role == "业务账号":
            st.button(
                "",
                icon=":material/notifications:",
                key="jc_bell",
                help=MESSAGES,
                on_click=go,
                args=(MESSAGES,),
            )
        st.html(profile, width="content")


def navigation(
    pages: list[str],
    *,
    username: str,
    role: str,
    grants: set[str] | None = None,
    offline: bool = False,
) -> str | None:
    grants = grants or set()
    business = role == "业务账号"
    selected = st.session_state.get("jc_module")
    if selected is not None and selected not in pages:
        st.session_state.pop("jc_module", None)
    target = task_destination(st.session_state.pop("jc_target", None) or "") or None
    space = st.session_state.get("jc_space")
    if space == ANALYSIS and target == "经营概览" and "management:view" in grants:
        st.session_state["jc_analysis_task"] = target
    if space == ANALYSIS and not grants.intersection(_ANALYSTS):
        space = None
    analytics_only = pages == [ANALYSIS]
    if analytics_only and not space:
        space = ANALYSIS
    home = (
        business
        and pages
        and not space
        and not selected
        and (len(pages) > 1 or "jc_module" in st.session_state)
    )
    if pages and business and not analytics_only:
        with st.sidebar.container(key="jc_start_active" if home else "jc_start"):
            st.button(
                HOME,
                icon=":material/dashboard:",
                key="jc_home",
                width="stretch",
                on_click=go,
                args=(HOME,),
            )
    page = None
    if pages and not analytics_only:
        with st.sidebar.container(key="jc_menu" if business else "jc_management"):
            page = st.radio(
                "业务模块" if business else module_label(pages[0]),
                pages,
                format_func=_nav_label,
                width="stretch",
                index=None if len(pages) > 1 or space or home else 0,
                key="jc_module",
                on_change=_module_changed,
            )
            if page in pages:
                choices = scenarios(page, grants)
                destination = next(
                    (name for name, tasks in choices.items() if target in tasks), None
                )
                if destination:
                    st.session_state["jc_section"] = destination
                elif choices and st.session_state.get("jc_section") not in choices:
                    # Push a new value to the browser when the radio's option list changes.
                    st.session_state["jc_section"] = next(iter(choices))
                if choices:
                    scenario = st.radio(
                        "业务场景" if business else "模块页面",
                        list(choices),
                        format_func=_section_label,
                        key="jc_section",
                        label_visibility="collapsed",
                        width="stretch",
                    )
                    tasks = choices[scenario]
                    st.session_state["jc_choices"] = tasks
                    if target in tasks:
                        st.session_state["jc_task"] = target
                    elif st.session_state.get("jc_task") not in tasks:
                        st.session_state["jc_task"] = tasks[0]
    if business and pages:
        with st.sidebar.container(key="jc_personal"):
            st.html('<div class="jc-group">个人空间</div>')
            if grants.intersection(_ANALYSTS):
                st.button(
                    ANALYSIS,
                    icon=":material/query_stats:",
                    on_click=go,
                    args=(ANALYSIS,),
                    width="stretch",
                    key="jc_open" if space == ANALYSIS else "jc_analysis",
                )
            for title, icon in ((MESSAGES, "notifications"), (LOG, "history")):
                st.button(
                    title,
                    icon=f":material/{icon}:",
                    on_click=go,
                    args=(title,),
                    key="jc_open" if space == title else "jc_" + icon,
                    width="stretch",
                )
        page = page or space or HOME
    profile = (
        f'<div class="jc-profile" title="{escape(role)}">'
        f'<b aria-hidden="true">{escape(username[:1].upper())}</b>'
        f"<strong>{escape(username)}</strong></div>"
    )
    st.sidebar.html(
        f'<div class="jc-environment">{"离线样本" if offline else "已连接后端"}</div>'
        f'<div class="jc-mobile">{profile}</div>'
    )
    _toolbar(pages, grants, profile, role)
    return page


def active_section() -> str:
    return str(st.session_state.get("jc_task", ""))


def heading(page: str) -> None:
    label = active_section() if page in _NAV else page
    group = (
        module_label(page)
        if page in _NAV
        else ("个人空间" if page in (LOG, MESSAGES, ANALYSIS) else "")
    )
    crumb = "首页　/　" + (f"{group}　/　" if group else "")
    tasks = st.session_state.get("jc_choices", []) if page in _NAV else []
    if len(tasks) > 1 and (scenario := st.session_state["jc_section"]) != label:
        crumb += f"{scenario}　/　"
    st.html(
        f'<div class="jc-heading"><div>{escape(crumb)}<span>{escape(label)}</span></div>'
        f"<h1>{escape(label)}</h1></div>"
    )
    if len(tasks) > 1:
        st.radio("当前功能", tasks, horizontal=True, key="jc_task", label_visibility="collapsed")


@contextmanager
def panel(key: str, title: str = "", note: str = "") -> Iterator[None]:
    with st.container(key="panel_" + key, border=True):
        if title:
            panel_title(title, note)
        yield


def panel_title(title: str, note: str = "") -> None:
    st.html(
        f'<div class="jc-panel-title"><h3>{escape(title)}</h3><span>{escape(note)}</span></div>'
    )


def summary(
    title: str, detail: str, metrics: Sequence[tuple[str, object]], *, accent: int = -1
) -> str:
    return (
        f'<div class="jc-summary"><div><b>{escape(title)}</b>'
        f"<span>{escape(detail)}</span></div>" + numbers(metrics, accent=accent) + "</div>"
    )


def numbers(items: Sequence[tuple[str, object]], *, accent: int = -1) -> str:
    cells = "".join(
        f'<div><span>{escape(label)}</span><strong class="{"jc-blue" if i == accent else ""}">'
        f"{escape(str(value)) if value is not None else '—'}</strong></div>"
        for i, (label, value) in enumerate(items)
    )
    return f'<div class="jc-numbers">{cells}</div>'


def facts(items: Sequence[tuple[str, object]]) -> str:
    return (
        '<dl class="jc-facts">'
        + "".join(
            f"<div><dt>{escape(label)}</dt>"
            f"<dd>{escape(str(value)) if value is not None else '—'}</dd></div>"
            for label, value in items
        )
        + "</dl>"
    )


def steps(labels: Sequence[str], current: int, *, vertical: bool = False) -> str:
    items = ""
    for index, label in enumerate(labels):
        state = "done" if index < current else "now" if index == current else "next"
        mark = "✓" if index < current else str(index + 1)
        items += f'<li class="{state}"><b>{mark}</b><span>{escape(label)}</span></li>'
    return f'<ol class="jc-steps {"vertical" if vertical else ""}">{items}</ol>'


def _product(sku: str) -> str:
    """Decorative category icon. Keep the original identifier as the label."""
    if "T恤" in sku or sku.upper().startswith("TEE-"):
        colour = "#d45b61" if "-RD-" in sku.upper() else "#fff"
        art = f"""<rect width="44" height="44" rx="7" fill="#e7edf4"/>
        <path d="M11 10 17 8Q22 13 27 8L33 10 40 18 34 23 31 20V37H13V20L10 23 4 18Z"
        stroke="#a9b6c5" stroke-width=".7" fill="{colour}"/>
        <path d="M17 8Q22 17 27 8M13 20L14 15M31 20L30 15M14 35H30" fill="none"
        stroke="#526786" stroke-opacity=".4"/>"""
    else:
        art = """<rect width="44" height="44" rx="7" fill="#ecf4ff"/>
        <path d="M22 7 37 15 22 23 7 15Z" fill="#9ac4ff"/>
        <path d="M7 17 21 25V38L7 30Z" fill="#5a9af2"/>
        <path d="M23 25 37 17V30L23 38Z" fill="#286ed4"/>"""
    icon = svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 44 44">{art}</svg>')
    return f'<span class="jc-product"><img src="{icon}" alt="">{escape(sku)}</span>'


def grid(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    products: bool = False,
    stack_on_mobile: bool = False,
) -> str:
    """Scrollable, accessible table for short, read-only overviews."""
    header = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = []
    for row in rows:
        cells = []
        for i, value in enumerate(row):
            text = escape(str(value)) if value is not None else "—"
            if products and i == 0:
                text = _product(str(value))
            if text == "采购中":
                text = f'<span class="jc-tag">{text}</span>'
            elif text in ("需补货", "紧急", "已停止", "充足", "当前生效", "待核对", "可发起争议"):
                tone = (
                    "warn"
                    if text in ("需补货", "待核对")
                    else "alert"
                    if text in ("紧急", "已停止")
                    else "ok"
                )
                text = f'<span class="jc-tag {tone}">{text}</span>'
            label = f' data-label="{escape(headers[i])}"' if stack_on_mobile else ""
            cells.append(f"<td{label}>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    style = "jc-grid jc-stacked" if stack_on_mobile else "jc-grid"
    return (
        f'<div class="{style}" tabindex="0"><table><thead><tr>'
        + header
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def bars(items: Sequence[tuple[str, float, str]]) -> str:
    result = ""
    for label, percent, value in items:
        width = max(0.0, min(100.0, percent))
        result += (
            f'<div><span>{escape(label)}</span><i><b style="width:{width:.2f}%"></b></i>'
            f"<strong>{escape(value)}</strong></div>"
        )
    return f'<div class="jc-bars">{result}</div>'


def remember(label: str, *, attention: bool = False) -> None:
    """Record only an action label and its destination, never customer or form contents."""
    from datetime import datetime

    events = st.session_state.setdefault("jc_events", [])
    events.insert(
        0,
        (
            datetime.now().strftime("%m-%d %H:%M"),
            label,
            st.session_state.get("jc_module") or HOME,
            active_section() or HOME,
            attention,
        ),
    )
    del events[50:]


def download(
    label: str, filename: str, headers: Sequence[str], rows: Sequence[Sequence[object]]
) -> None:
    import csv
    import io

    def cell(value: object) -> str:
        text = "" if value is None else str(value)
        # Spreadsheet programs may interpret a user-supplied identifier as a formula.
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(headers)
    writer.writerows([cell(value) for value in row] for row in rows)
    st.download_button(
        label,
        output.getvalue().encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )


def notify(message: str, *, icon: str = ":material/check_circle:") -> None:
    try:
        st.toast(message, icon=icon)
    except StreamlitAPIException:
        st.toast(message)


def status_tag(text: str, tone: str = "info") -> str:
    return f'<span class="jc-tag {escape(tone)}">{escape(text)}</span>'


def skeleton(lines: int = 3) -> str:
    bars = '<span class="jc-skeleton-line"></span>' * max(0, lines)
    return f'<div class="jc-skeleton" role="status" aria-label="加载中">{bars}</div>'


def paginate(
    items: Sequence[T],
    *,
    key: str,
    default_size: int = 10,
    sizes: Sequence[int] = (10, 20, 50),
    label: str = "条记录",
) -> tuple[list[T], int, int]:
    options = list(dict.fromkeys(size for size in sizes if size > 0)) or [max(1, default_size)]
    index = options.index(default_size) if default_size in options else 0
    page_key = f"{key}_page"

    def select_page(number: int) -> None:
        st.session_state[page_key] = number

    with st.container(key=f"jc_pager_{key}", horizontal=True, vertical_alignment="center"):
        st.caption(f"共 {len(items)} {label}", width="content")
        size = st.selectbox(
            "每页条数",
            options,
            index=index,
            key=f"{key}_size",
            format_func=lambda n: f"{n} 条/页",
            label_visibility="collapsed",
            width=110,
            on_change=select_page,
            args=(1,),
        )
        pages = max(1, (len(items) + size - 1) // size)
        page = min(pages, max(1, st.session_state.get(page_key, 1)))
        select_page(page)
        st.button(
            "上一页", key=f"{key}_prev", disabled=page == 1, on_click=select_page, args=(page - 1,)
        )
        st.caption(f"{page} / {pages}", width="content")
        st.button(
            "下一页",
            key=f"{key}_next",
            disabled=page == pages,
            on_click=select_page,
            args=(page + 1,),
        )
    start = (page - 1) * size
    return list(items[start : start + size]), page, pages


def copy_field(label: str, value: str) -> None:
    with st.container():
        st.html(f'<span class="jc-copy-row">{escape(label)}</span>')
        st.code(value, language=None)
