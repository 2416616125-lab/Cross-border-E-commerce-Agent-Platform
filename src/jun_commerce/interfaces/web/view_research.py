import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from copy import copy
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from html import escape
from threading import Event, Lock, Thread
from time import monotonic
from types import ModuleType
from typing import Any, Protocol
from uuid import uuid4

import httpx
import streamlit as st

from jun_commerce.config import MAX_PAID_RESEARCH_REQUESTS
from jun_commerce.domain.product_research.intent import normalize_timeframe, parse_intent_rule_based
from jun_commerce.domain.product_research.models import PIPELINE_STAGE_ORDER, Marketplace, SizeTier
from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.scrapers.http_scrapers import ELASTIC_MAX_PAID_RESEARCH_REQUESTS
from jun_commerce.interfaces.api.schemas import (
    ProductResearchChatRequest,
    ProductResearchChatResponse,
    ResearchToolSelection,
)
from jun_commerce.interfaces.web import presentation
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.charts import (
    RESEARCH_STAGE_NAMES,
    build_competitor_price_chart,
    build_composite_score_radar,
    build_research_stages_chart,
    build_review_sentiment_chart,
    build_trend_series_chart,
)
from jun_commerce.interfaces.web.labels import option
from jun_commerce.interfaces.web.presentation import (
    RESEARCH,
    active_section,
    bars,
    facts,
    go,
    grid,
    numbers,
    panel,
    remember,
    summary,
    svg_uri,
)
from jun_commerce.interfaces.web.research_history import (
    ARCHIVABLE_KINDS,
    ArchivedChat,
    CustomTargetError,
    Record,
    RecordPage,
    SessionOnlyError,
    Snapshot,
    evaluate_terminal_status,
    is_safe_asin,
)


class History(Protocol):
    def save(self, item: Snapshot, kind: str, status: str) -> None: ...
    def read(self, record_id: str) -> Snapshot | None: ...
    def search(
        self,
        keyword: str,
        kind: str,
        market: str = "",
        *,
        number: int = 1,
        page_size: int | None = 10,
        current: Sequence[Record] = (),
    ) -> RecordPage: ...


def _price(value: object) -> str:
    if not isinstance(value, Mapping):
        return "—"
    price = Money.from_cents(value["cents"], value["currency"])
    return f"{price.currency} {price.to_display_str()}"


def _report_text(text: str) -> str:
    """Keep Markdown formatting without requesting embedded images from research sources."""
    return text.replace("![", "！[")


def _detail_text(value: object) -> str:
    text = str(value)
    if re.fullmatch(r"margin=-?[0-9]+(?:\.[0-9]+)?", text):
        return f"按所选费率计算的利润率为 {Decimal(text[7:]):.2%}。"
    return {
        "Incomplete scoring inputs": "评分依据不完整，请核对趋势、利润和供应商等阶段。",
        "Category not listed. Verify the referral rate before recalculating.": (
            "当前费率表未列出此类目，请核对佣金费率。"
        ),
    }.get(text, text)


def _market_summary(ui: ModuleType, data: object) -> None:
    if not isinstance(data, Mapping) or "total_product_count" not in data:
        return
    stats = data.get("price_stats")
    items = [
        ("关键词", data.get("keyword", "—")),
        ("站点", data.get("marketplace", "—")),
        ("商品样本", data["total_product_count"]),
    ]
    if stats:
        items.extend(
            [
                ("价格范围", f"{_price(stats.get('minimum'))} – {_price(stats.get('maximum'))}"),
                ("中位价", _price(stats.get("median"))),
                ("报价数", stats.get("sample_count", "—")),
            ]
        )
    else:
        items.append(("报价", "暂无站点币种报价"))
    ui.html(facts(items))


def _result_table(ui: ModuleType, label: str, rows: list[dict[str, Any]]) -> None:
    ui.dataframe(rows, hide_index=True)
    if ui is st:
        presentation.download(
            f"下载{label} CSV", f"{label}.csv", list(rows[0]), [list(row.values()) for row in rows]
        )


def _show_research_data(ui: ModuleType, data: object) -> None:
    if not isinstance(data, Mapping):
        return
    if data.get("offers") or data.get("unconverted_offers") or data.get("fx_note"):
        offers = data.get("offers") or ()
        pending = data.get("unconverted_offers") or ()
        if data.get("fx_note"):
            ui.caption(_report_text(data["fx_note"]))
        elif data.get("fx_rate"):
            ui.caption(f"汇率 {data['fx_rate']} · {data.get('fx_source')} · {data.get('fx_date')}")
        if pending:
            ui.info(f"缺少匹配汇率，另有 {len(pending)} 条报价未折算，未参与比价。")
        converted = any(o.get("converted_unit_price") for o in offers)
        if not offers and not pending:
            return
        ui.text(f"可用供应商报价 {len(offers)} 条")
        rows = []
        for index, offer in enumerate((*offers, *pending)):
            row = {
                "平台": offer.get("platform", "—"),
                "供应商": offer.get("supplier_name") or "—",
                "报价": _price(offer.get("unit_price")),
            }
            if converted or pending:
                row["折算参考价"] = (
                    "未折算"
                    if index >= len(offers)
                    else _price(offer.get("converted_unit_price") or offer.get("unit_price"))
                )
            row.update(
                {
                    "最小起订量": offer.get("moq", "—"),
                    "店铺评分": offer.get("store_rating"),
                    "预估营收": _price(offer.get("revenue_estimate")),
                    "联系信息": offer.get("contact_info"),
                    "商品链接": offer.get("url"),
                }
            )
            rows.append(row)
        _result_table(ui, "供应商", rows)
        return
    if data.get("keywords"):
        label = "预设扩展词" if data.get("used_fallback") else "建议关键词"
        if data.get("metrics_estimated"):
            ui.caption(data.get("estimation_note") or "搜索量、竞争度与建议 CPC 为估算值")
        ui.text(label + " · " + "、".join(item["keyword"] for item in data["keywords"]))
        return
    if "competitors" in data:
        if data["competitors"]:
            ui.text(f"竞品样本 {data.get('competitor_count', len(data['competitors']))} 条")
            _result_table(
                ui,
                "竞品",
                [
                    {
                        "ASIN": item["asin"],
                        "商品名称": item.get("title") or item.get("asin", "—"),
                        "价格": _price(item.get("price")),
                        "评分": item.get("rating"),
                        "评价数": item.get("review_count"),
                        "品牌": item.get("brand") or "—",
                        "畅销排名": item.get("bsr"),
                        "预估月销量": item.get("estimated_monthly_sales"),
                        "详情页质量分": item.get("listing_quality_score"),
                    }
                    for item in data["competitors"]
                ],
            )
        fig = build_competitor_price_chart(data["competitors"])
    elif "trend_data" in data:
        fig = build_trend_series_chart(data["trend_data"])
    elif "positive_ratio" in data:
        ui.text(f"评论样本 {data.get('total_reviews', data.get('review_count', '—'))} 条")
        fig = build_review_sentiment_chart(data)
    elif "dimension_scores" in data:
        fig = build_composite_score_radar(data)
    else:
        return
    if fig.data:
        ui.plotly_chart(fig, theme=None)


def _research_chat(
    client: WorkbenchApiClient, query: str, *, paid_request_limit: int = 0, use_llm: bool = True
) -> ProductResearchChatResponse:
    # 使用完整响应契约，避免精简的 Chat 类型过滤阶段数据。
    return client._request(
        "/api/v1/product-research/chat",
        ProductResearchChatResponse,
        ProductResearchChatRequest(
            query=query, paid_request_limit=paid_request_limit, use_llm=use_llm
        ),
    )


_STOP_LABELS = {
    "trend_down": "趋势下行",
    "trend_indeterminate": "趋势时间范围缺失或冲突",
    "profit_below_target": "利润率低于目标",
    "profit_indeterminate": "利润率无法确定，请核对成本与费率",
}
_MISSING_COSTS = "未提供成本参数，待补充成本"
_STAGE_GAPS = {
    "空样本": "无样本",
    "趋势数据不足": "数据不足",
    "无匹配评论数据": "无样本",
    "无匹配供应商": "无样本",
    _MISSING_COSTS: "待补成本",
    "Incomplete scoring inputs": "证据不足",
}


def _stage_label(row: Mapping[str, object]) -> str:
    if row.get("status") == "skipped":
        return "跳过"
    if row.get("status") != "completed":
        return _STAGE_GAPS.get(str(row.get("error")), "失败")
    data = row.get("data")
    if isinstance(data, Mapping) and data.get("used_fallback"):
        return "预设扩展"
    return "完成"


def _show_pipeline(ui: ModuleType, chat: ProductResearchChatResponse) -> None:
    stages = chat.pipeline_stage_results
    ui.caption(f"完整调研 · 已执行 {len(chat.pipeline_stages)}/{len(PIPELINE_STAGE_ORDER)} 步")
    if stop := chat.early_stop_reason:
        ui.warning(f"提前停止 · {_STOP_LABELS.get(stop, stop)}")
    for row in stages:
        if row["stage"] == "market_overview" and row["status"] == "completed":
            _market_summary(ui, row["data"])
    if any(row.get("error") == "趋势数据不足" for row in stages):
        ui.info("趋势序列不足，无法判断走势或计算综合评分。可换用目标站点的常用搜索词。")
    if any(row.get("error") == _MISSING_COSTS for row in stages):
        ui.info("缺少成本参数，无法测算利润。可在「单品利润测算」补充参数。")
    ui.plotly_chart(
        build_research_stages_chart(
            [{"stage": row["stage"], "status": _stage_label(row)} for row in stages]
        ),
        theme=None,
    )
    for row in stages:
        stage = str(row["stage"])
        if _stage_label(row) == "失败":
            ui.text(
                f"{RESEARCH_STAGE_NAMES.get(stage, stage)} · {row.get('error') or '工具执行失败'}"
            )
        if row["status"] == "completed":
            data = row["data"]
            if stage == "review" and isinstance(data, Mapping):
                data = data.get("analysis", data)
            _show_research_data(ui, data)


def _tool_details(ui: ModuleType, data: Mapping[str, object]) -> None:
    if isinstance(analysis := data.get("analysis"), Mapping):
        _show_research_data(ui, analysis)
        _tool_details(ui, analysis)
        return
    labels = {
        "direction": "趋势",
        "growth_rate": "增长率",
        "yoy_growth": "同比增长率",
        "brand_count": "品牌数",
        "brand_concentration": "品牌集中度",
        "new_product_count": "新品数",
        "average_rating": "平均评分",
        "category_name": "类目",
        "positive_ratio": "好评占比",
        "negative_ratio": "差评占比",
        "total_score": "综合评分",
        "grade": "等级",
        "recommended_action": "建议",
        "analysis_period": "分析周期",
        "profit_margin_pct": "利润率（%）",
        "fee_schedule_version": "费率版本",
        "note": "说明",
    }
    direction = {"up": "上升", "stable": "平稳", "down": "下降"}
    rows = []
    for key, label in labels.items():
        if key in data and not isinstance(data[key], (list, dict)):
            value = "未提供" if data[key] is None else str(data[key])
            if key == "direction":
                value = direction.get(value, value) if data.get("trend_data") else "数据不足"
            elif key == "recommended_action":
                value = {"caution": "谨慎", "go": "推荐", "abandon": "不建议"}.get(value, value)
            elif data[key] is not None:
                if key in ("brand_concentration", "positive_ratio", "negative_ratio"):
                    value = f"{Decimal(value):.2%}"
                elif key in ("growth_rate", "yoy_growth"):
                    value = f"{Decimal(value):.2f}%"
            rows.append(
                {
                    "指标": label,
                    "结果": value,
                }
            )
    for key, label in (
        ("praise_points", "好评要点"),
        ("pain_points", "主要问题"),
        ("improvement_suggestions", "改进建议"),
        ("advice", "建议"),
    ):
        items = data.get(key)
        if isinstance(items, list) and items:
            rows.append({"指标": label, "结果": "、".join(x for x in items if isinstance(x, str))})
    peaks = data.get("peak_months")
    if isinstance(peaks, list) and peaks:
        rows.append({"指标": "峰值月份", "结果": "、".join(p["label"] for p in peaks)})
    if rows:
        ui.dataframe(rows, hide_index=True)
    if "net_profit" in data:
        scope = {
            "selling_price": "售价",
            "cost_price": "采购成本",
            "referral_fee": "销售佣金",
            "fba_fulfillment": "配送费",
            "storage_fee": "仓储费",
            "shipping_fee": "头程运费",
            "import_duty": "进口关税",
            "total_fees": "费用合计",
            "net_profit": "净利润",
        }
        ui.subheader("扣费范围表", anchor=False)
        if data.get("referral_rate_estimated"):
            ui.caption("销售佣金按父类或站点默认费率估算，请核对具体商品费率。")
        ui.dataframe(
            [{"项目": label, "金额": _price(data.get(key))} for key, label in scope.items()],
            hide_index=True,
        )
    nodes = data.get("nodes")
    if isinstance(nodes, list) and nodes:
        categories = []
        pending = list(reversed(nodes))
        while pending:
            node = pending.pop()
            categories.append(
                {
                    "类目": node["name"],
                    "层级": node.get("level", "—"),
                    "畅销排名基准": node["bsr_baseline"],
                    "预估规模": node.get("estimated_size", "—"),
                }
            )
            pending.extend(reversed(node.get("children", [])))
        ui.dataframe(categories, hide_index=True)


_PROMPT = "例如「无线鼠标 竞品分析」或「什么是 FBA？」"
_COMPOSER = "research_composer"
_SESSION = "research_session"
_RESEARCH_ICON = svg_uri("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36"
    fill="none" stroke="#1677ff" stroke-width="2.4" stroke-linecap="round">
    <circle cx="15.5" cy="15.5" r="11.5"/><path d="M24 24l8 8"/>
    <path d="M10.5 19v-3m5 3v-8m5 8v-5"/></svg>""")


def synchronous(client: WorkbenchApiClient, ui: ModuleType, *, paid_request_limit: int = 0) -> None:
    query = ui.chat_input(_PROMPT)
    if query:
        with ui.spinner("正在调研…"):
            chat = _research_chat(client, query, paid_request_limit=paid_request_limit)
        _show_chat(ui, query, chat)


_SOURCES = {
    "golden.market": "市场样本",
    "golden.trends": "趋势样本",
    "golden.competitors": "竞品样本",
    "memory.categories": "类目目录",
    "memory.reviews": "评论样本",
    "memory.suppliers": "供应商目录",
    "memory.suggestions": "关键词库",
}


def _show_chat(ui: ModuleType, query: str, chat: ProductResearchChatResponse) -> None:
    ui.chat_message("user", avatar=":material/person:").text(query)
    with ui.chat_message("assistant", avatar=":material/travel_explore:"):
        source_label = ""
        if chat.intent_source:
            source_label = "大模型" if chat.intent_source == "llm" else "本地规则"
            if chat.intent != "qna":
                ui.caption(f"意图识别 · {source_label}")
        if chat.pipeline_stage_results:
            _show_pipeline(ui, chat)
        elif chat.intent == "qna":
            ui.caption("选品问答" + (f" · {source_label}识别" if source_label else ""))
        elif chat.mode == "qna" and not chat.tool_result:
            label = RESEARCH_STAGE_NAMES.get(chat.intent, chat.intent)
            ui.warning(f"{label}未返回可用结果，请核对查询条件和数据源。")
            if chat.intent == "profit":
                ui.info(
                    "仅有售价无法算出利润。请补齐采购成本、头程运费、关税税率、重量和尺寸档位。"
                )
                ui.button("去补充利润参数", on_click=_open_profit, args=(query, chat.marketplace))
                return
        else:
            ui.caption(RESEARCH_STAGE_NAMES.get(chat.intent, chat.intent))
        if tool := chat.tool_result:
            source, confidence = str(tool["source"]), str(tool["confidence"])
            ui.text(f"来源　{_SOURCES.get(source, source)}　　置信度　{option(confidence)}")
            if tool.get("cached"):
                ui.caption("已复用缓存，数据时间见下方依据。")
            if tool.get("partial_failure") or tool.get("error"):
                ui.warning("部分数据未能获取，请核对现有证据后再做判断。")
            _market_summary(ui, tool.get("data"))
            _show_research_data(ui, tool.get("data"))
            data = tool.get("data")
            if isinstance(data, dict):
                _tool_details(ui, data)
            with ui.expander("查看数据依据"):
                if tool.get("updated_at"):
                    ui.text(f"更新时间　{tool['updated_at']}")
                if tool.get("evidence"):
                    ui.text(f"证据　{_detail_text(tool['evidence'])}")
                ui.text(f"原始来源 {source} · 置信度 {confidence}")
        else:
            ui.markdown(_report_text(chat.report_markdown or chat.answer))


_SITES = {
    "US": "美国站（USD）",
    "UK": "英国站（GBP）",
    "DE": "德国站（EUR）",
    "JP": "日本站（JPY）",
    "CA": "加拿大站（CAD）",
}
_TIERS = {"small_standard": "小号标准", "large_standard": "大号标准", "oversize": "超尺寸"}
_SAMPLE = {
    "keyword": "ergonomic wireless mouse",
    "market": "US",
    "timeframe": "16m",
    "selling_price": "30",
    "cost_price": "8",
    "shipping_fee": "2",
    "duty_rate": "0.05",
    "weight_grams": "301",
    "size_tier": "small_standard",
    "category": "electronics",
    "target": "25",
}
_DIMENSIONS = {
    "demand": "需求潜力",
    "trend": "市场趋势",
    "competition": "竞争空间",
    "profit": "利润空间",
    "supply_chain": "供应链",
}
_PARAM_NAMES = (
    "selling_price",
    "cost_price",
    "shipping_fee",
    "duty_rate",
    "weight_grams",
    "size_tier",
    "category",
    "fee_schedule_version",
)


def _prefill(values: Mapping[str, str], standalone: bool = False) -> None:
    prefix = "calc_" if standalone else "rs_"
    fields: tuple[str, ...] = (*_PARAM_NAMES, "market", "target")
    if standalone:
        st.session_state.pop("rs_estimate", None)
    else:
        fields += ("keyword", "timeframe", "goal")
    for key in fields:
        st.session_state[prefix + key] = values.get(
            key,
            {
                "market": "US",
                "size_tier": None,
            }.get(key, ""),
        )


def _open_profit(query: str, marketplace: Marketplace | None) -> None:
    market = (marketplace or parse_intent_rule_based(query).marketplace).value
    values = {"market": market}
    prices = re.findall(
        r"(?<![A-Za-z])(?:US)?\$\s*([0-9]+(?:\.[0-9]{1,2})?)(?![\d.,])", query, re.I
    )
    if market == "US" and len(prices) == 1:
        values["selling_price"] = prices[0]
    _prefill(values, standalone=True)
    go(RESEARCH, "单品利润测算")


def _profit_fields(ui: ModuleType, *, standalone: bool = False) -> dict[str, str]:
    prefix = "calc_" if standalone else "rs_"
    note = "金额使用站点币种" if standalone else "选填，金额使用站点币种"
    ui.html(f'<div class="jc-form-heading"><b>利润测算参数</b><span>{note}</span></div>')
    a, b, c, d = ui.columns(4)
    fields = {
        "selling_price": a.text_input("售价", key=prefix + "selling_price", placeholder="预计售价"),
        "cost_price": b.text_input("采购成本", key=prefix + "cost_price", placeholder="采购单价"),
        "shipping_fee": c.text_input(
            "头程运费", key=prefix + "shipping_fee", placeholder="单件运费"
        ),
        "duty_rate": d.text_input("关税税率", key=prefix + "duty_rate", placeholder="0.05 表示 5%"),
    }
    a, b, c, d = ui.columns(4)
    fields.update(
        {
            "weight_grams": a.text_input(
                "重量（克）", key=prefix + "weight_grams", placeholder="商品重量"
            ),
            "size_tier": b.selectbox(
                "尺寸档位",
                [tier.value for tier in SizeTier],
                index=None,
                format_func=_TIERS.get,
                key=prefix + "size_tier",
                placeholder="请选择",
            ),
            "category": c.text_input(
                "佣金类目",
                key=prefix + "category",
                placeholder="如 electronics",
                help="可填写 electronics、home_kitchen 或 office_supplies 等费率表代码。",
            ),
            "target": d.text_input(
                "目标利润率（%）", key=prefix + "target", placeholder="留空使用服务默认值"
            ),
        }
    )
    with ui.expander("指定费率版本"):
        fields["fee_schedule_version"] = ui.text_input(
            "费率版本", key=prefix + "fee_schedule_version", placeholder="留空使用当前版本"
        )
    return {name: value.strip() for name, value in fields.items() if value and value.strip()}


@dataclass
class _Task:
    query: str
    stream: bool
    done: Event = field(default_factory=Event)
    chat: ProductResearchChatResponse | None = None
    events: tuple[dict[str, object], ...] = ()
    error: str = ""
    market: str = "US"
    timeframe: str = ""
    inputs: dict[str, str] = field(default_factory=dict)
    created: datetime = field(default_factory=lambda: datetime.now().astimezone())
    started: float = field(default_factory=monotonic)
    finished: float | None = None
    record_id: str = field(default_factory=lambda: uuid4().hex)
    storage_error: bool = False
    session_note: str = ""
    estimate: dict[str, object] | None = None

    @property
    def kind(self) -> str:
        if self.estimate is not None:
            return "单品利润测算"
        if self.pipeline:
            return "完整调研"
        return "选品问答" if self.chat and self.chat.intent == "qna" else "单项查询"

    def snapshot(self) -> Snapshot:
        return Snapshot(
            record_id=self.record_id,
            created=self.created,
            query=self.query if self.stream else "",
            stream=self.stream,
            market=self.market,
            timeframe=self.timeframe,
            inputs=self.inputs,
            elapsed=(self.finished or monotonic()) - self.started,
            chat=ArchivedChat.model_validate(self.chat) if self.chat else None,
            estimate=self.estimate,
            events=self.events,
            error=self.error,
        )

    @classmethod
    def restore(cls, result: Snapshot) -> "_Task":
        task = cls(
            result.query,
            result.stream,
            chat=ProductResearchChatResponse.model_validate(result.chat.model_dump())
            if result.chat
            else None,
            estimate=result.estimate,
            events=result.events,
            market=result.market,
            timeframe=result.timeframe,
            inputs=result.inputs,
            created=result.created,
            record_id=result.record_id,
            error=result.error,
        )
        task.finished = task.started + result.elapsed
        task.done.set()
        return task

    @property
    def stages(self) -> list[dict[str, Any]]:
        if self.chat:
            return self.chat.pipeline_stage_results
        return [
            event["data"]
            for event in self.events
            if event["event"] == "stage" and isinstance(event["data"], dict)
        ]

    @property
    def complete(self) -> dict[str, Any]:
        if self.events and self.events[-1]["event"] == "complete":
            content = self.events[-1]["data"]
            if isinstance(content, dict):
                return content
        return {}

    @property
    def report(self) -> str:
        if self.chat:
            return self.chat.report_markdown
        report = self.complete.get("report_markdown") or self.complete.get("report")
        if isinstance(report, dict):
            return json.dumps(report, ensure_ascii=False, indent=2)
        return report if isinstance(report, str) else ""

    @property
    def pipeline(self) -> bool:
        return self.stream or bool(
            self.chat and (self.stages or self.chat.pipeline_stages or self.report)
        )

    @property
    def has_report(self) -> bool:
        return self.done.is_set() and not self.error and bool(self.report)

    @property
    def destination(self) -> str:
        return "选品问答" if _is_question(self) else "调研记录与报告"

    @property
    def stop(self) -> str:
        reason = (
            self.chat.early_stop_reason if self.chat else self.complete.get("early_stop_reason")
        )
        return _STOP_LABELS.get(str(reason), str(reason)) if reason else ""

    @property
    def status(self) -> str:
        if not self.done.is_set():
            return "进行中"
        return self._final_status()

    def _final_status(self) -> str:
        label, _ = evaluate_terminal_status(
            self.error,
            self.estimate,
            ArchivedChat.model_validate(self.chat) if self.chat else None,
            self.pipeline,
            self.stages,
            self.complete,
            self.chat.early_stop_reason if self.chat else self.complete.get("early_stop_reason"),
        )
        return label

    def record(self, event: dict[str, object]) -> None:
        self.events += (event,)

    def run(
        self,
        client: WorkbenchApiClient,
        history: History | None,
        paid_request_limit: int,
        use_llm: bool,
    ) -> None:
        market, timeframe, params = self.market, self.timeframe, self.inputs
        # Never call Streamlit from the worker. A widget rerun can replace its script thread.
        try:
            if self.stream:
                client.research_pipeline_stream(
                    self.query,
                    market,
                    timeframe or None,
                    additional_params={key: params[key] for key in _PARAM_NAMES if key in params},
                    target_profit_margin=str(Decimal(params["target"]) / 100)
                    if "target" in params
                    else None,
                    include_details=True,
                    paid_request_limit=paid_request_limit,
                    use_llm=use_llm,
                    on_event=self.record,
                )
                if not self.events or self.events[-1]["event"] != "complete":
                    self.error = "调研进度连接中断，未收到完整报告。"
            elif "tool" in params:
                self.chat = client._request(
                    "/api/v1/product-research/chat",
                    ProductResearchChatResponse,
                    ProductResearchChatRequest(
                        query=self.query,
                        paid_request_limit=paid_request_limit,
                        use_llm=False,
                        tool=ResearchToolSelection.model_validate(
                            {
                                "stage": params["tool"],
                                "marketplace": market,
                                "params": {k: v for k, v in params.items() if k != "tool"},
                            }
                        ),
                    ),
                )
            else:
                self.chat = _research_chat(
                    client, self.query, paid_request_limit=paid_request_limit, use_llm=use_llm
                )
                if self.chat and self.chat.marketplace:
                    self.market = self.chat.marketplace.value
        except httpx.HTTPStatusError as exc:
            self.error = {
                401: "会话已过期，请重新登录。",
                403: "无权执行此操作。",
                422: "输入无效，请检查参数。",
            }.get(exc.response.status_code, "调研请求未完成。")
        except Exception:
            self.error = "未收到调研结果，请检查服务状态。"
        finally:
            self.finish(history)

    def finish(self, history: History | None) -> None:
        self.finished = monotonic()
        try:
            # Never save rejected inputs or raw exceptions.
            if history and not _is_question(self) and (self.chat or self.events or self.estimate):
                if (
                    self.chat
                    and self.query.strip().casefold() != self.chat.keyword.strip().casefold()
                ):
                    raise SessionOnlyError("返回的调研对象与提交内容不一致。")
                history.save(self.snapshot(), self.kind, self._final_status())
        except CustomTargetError:
            self.session_note = "自定义关键词结果仅在本次会话展示，不会写入历史记录" + (
                "；如需留存请点击「导出报告」。" if self.report else "。"
            )
        except SessionOnlyError:
            self.session_note = "本次结果仅在当前会话展示，不会写入历史记录。"
        except (httpx.HTTPError, sqlite3.Error, OSError, ValueError):
            self.storage_error = True
        finally:
            self.done.set()


def _is_question(task: _Task) -> bool:
    # The entry point, not the model's eventual choice of tool, determines retention.
    return not task.stream and "tool" not in task.inputs and task.estimate is None


@dataclass
class _ResearchSession:
    archive: History | None = None
    task: _Task | None = None
    lock: Lock = field(default_factory=Lock)
    history: list[_Task] = field(default_factory=list)

    def start(
        self,
        client: WorkbenchApiClient,
        query: str,
        stream: bool,
        market: str,
        timeframe: str,
        params: dict[str, str],
        paid_request_limit: int = 0,
        use_llm: bool = True,
    ) -> _Task:
        with self.lock:
            if self.task and not self.task.done.is_set():
                return self.task
            task = _Task(query, stream, market=market, timeframe=timeframe, inputs=params.copy())
            archive = None
            if not _is_question(task):
                self.history.insert(0, task)
                del self.history[8:]
                archive = self.archive
            # Snapshot this login's credentials before a later logout or account change.
            worker = Thread(
                target=task.run,
                args=(copy(client), archive, paid_request_limit, use_llm),
                daemon=True,
            )
            worker.start()
            self.task = task
            return task


def clear_question(ui: ModuleType) -> None:
    ui.session_state.pop(_COMPOSER, None)
    ui.session_state.pop("rs_chat_report", None)
    session = ui.session_state.get(_SESSION)
    if session and (task := session.task) and _is_question(task) and task.done.is_set():
        # A running task still guards against a second, possibly billable, submission.
        session.task = None


def clear_research_session(ui: ModuleType) -> None:
    ui.session_state.pop(_SESSION, None)
    clear_question(ui)


def _fill_prompt(example: str) -> None:
    st.session_state[_COMPOSER] = example


def _reset_question() -> None:
    clear_question(st)
    # The browser keeps unsubmitted text locally until the widget gets a new value.
    _fill_prompt("")


_TOOL_EXAMPLES = {
    "market_overview": ("storefront", "ergonomic wireless mouse 市场概览"),
    "trend": ("trending_up", "ergonomic wireless mouse 趋势分析 timeframe=16m"),
    "category": ("account_tree", "Electronics 类目分析 category_name=Electronics max_depth=3"),
    "competitor": ("compare_arrows", "ergonomic wireless mouse 竞品分析"),
    "review": ("reviews", "B0GOLD0000,B0GOLD0001 评论分析"),
    "keyword": ("key", "ergonomic wireless mouse 关键词分析 max_keywords=20"),
    "profit": (
        "calculate",
        "无线鼠标 利润测算 selling_price=30 cost_price=8 shipping_fee=2 duty_rate=0.05 "
        "weight_grams=301 size_tier=small_standard category=electronics",
    ),
    "supplier": ("local_shipping", "ergonomic wireless mouse 寻源"),
    "score": (
        "star_outline",
        "无线鼠标 综合评分 demand=85 trend=70 competition=60 profit=80 supply_chain=75",
    ),
}


def _examples(ui: ModuleType) -> None:
    with ui.container(horizontal=True, vertical_alignment="center", key="rs_examples"):
        ui.caption("点击示例填入问题，编辑后再发送。")
        for label, icon, query in (
            ("选品问答", "help_outline", "什么是 FBA？"),
            ("完整调研示例", "query_stats", "ergonomic wireless mouse 产品调研"),
        ):
            ui.button(
                label,
                icon=f":material/{icon}:",
                type="tertiary",
                on_click=_fill_prompt,
                args=(query,),
            )
    with ui.container(key="rs_tool_examples"):
        for stage in PIPELINE_STAGE_ORDER:
            icon, query = _TOOL_EXAMPLES[stage.value]
            label = "单品利润测算" if stage.value == "profit" else RESEARCH_STAGE_NAMES[stage.value]
            ui.button(
                label,
                icon=f":material/{icon}:",
                width="stretch",
                on_click=_fill_prompt,
                args=(query,),
            )


def _provider_name(provider: object) -> str:
    return {"deepseek": "DeepSeek", "openai": "OpenAI"}.get(str(provider), str(provider or ""))


@dataclass(frozen=True)
class _ResearchDefaults:
    quota: int = 0
    provider: str = ""

    def note(self, fallback: str) -> str:
        parts = []
        if self.quota:
            parts.append(f"按需付费检索，最多 {self.quota} 次")
        if self.provider:
            parts.append(
                "本地模型" if self.provider == "local_sft" else f"{self.provider} 可能单独计费"
            )
        return "　·　".join(parts) or fallback


def _access(
    client: WorkbenchApiClient, ui: ModuleType, *, single: bool = False
) -> _ResearchDefaults | None:
    if client.offline:
        return _ResearchDefaults()
    settings = client.health()["settings"]
    if settings.get("research_data_mode") != "http":
        ui.error("在线调研暂不可用，请稍后重试或联系管理员。")
        ui.button("重新检查")
        return None
    if settings.get("research_controls") is not True:
        ui.error("当前 API 不支持限制付费检索次数，已暂停提交。请更新并重启 API。")
        ui.button("重新检查")
        return None
    limit = settings.get("research_max_paid_requests")
    quota = 0
    if settings.get("paid_search_available") is True and type(limit) is int and limit > 0:
        raw_ceiling = settings.get("research_paid_request_ceiling")
        ceiling = (
            min(raw_ceiling, ELASTIC_MAX_PAID_RESEARCH_REQUESTS)
            if type(raw_ceiling) is int and raw_ceiling >= 0
            else MAX_PAID_RESEARCH_REQUESTS
        )
        quota = min(limit, ceiling)
    # The API owns the model configuration. Explicit tools bypass intent classification.
    provider = ""
    model = settings.get("llm_provider")
    if (
        not single
        and settings.get("llm_enabled") is True
        and model in ("deepseek", "openai", "local_sft")
    ):
        provider = _provider_name(model)
    return _ResearchDefaults(quota, provider)


def _choose(task: _Task) -> None:
    # Viewing history must not replace the worker used to guard concurrent submissions.
    if task.destination == "调研记录与报告":
        st.session_state["rs_detail"] = task.record_id
    go(RESEARCH, task.destination)


def _market(*, standalone: bool = False) -> str:
    return str(
        st.selectbox(
            "站点",
            [site.value for site in Marketplace],
            format_func=lambda code: _SITES.get(code, code),
            key="calc_market" if standalone else "rs_market",
        )
        or "US"
    )


def _conditions(
    busy: bool, offline: bool, defaults: _ResearchDefaults
) -> tuple[str, str, str, dict[str, str], bool]:
    with (
        panel("conditions", "调研条件", defaults.note("九步完整调研")),
        st.form("stream", border=False, enter_to_submit=False),
    ):
        left, middle, right = st.columns(3)
        keyword = left.text_input("调研关键词", placeholder="输入商品名称", key="rs_keyword")
        with middle:
            market = _market()
        timeframe = right.text_input(
            "时间范围", placeholder="默认 12 个月，如 16m", key="rs_timeframe"
        )
        goal = st.text_area(
            "调研目标",
            key="rs_goal",
            max_chars=500,
            height=68,
            placeholder="记录关注的需求、价格带和风险。仅本次会话可见，不参与采集。",
        )
        params = _profit_fields(st)
        if goal.strip():
            params["goal"] = goal.strip()
        with st.container(horizontal=True, vertical_alignment="center", key="rs_submit"):
            submitted = st.form_submit_button(
                "开始调研", type="primary", icon=":material/play_arrow:", disabled=busy
            )
            st.form_submit_button("重置", on_click=_prefill, args=({},), disabled=busy)
            if offline:
                st.form_submit_button(
                    "带入无线鼠标示例",
                    on_click=_prefill,
                    args=(_SAMPLE,),
                    icon=":material/edit_note:",
                    disabled=busy,
                )
            st.caption("趋势下行或利润率低于目标（默认 25%）时，调研将提前停止并保留原因。")
    return keyword.strip(), market, timeframe.strip(), params, submitted


def _valid_costs(params: dict[str, str], *, required_for_estimate: bool = False) -> bool:
    required = (
        "selling_price",
        "cost_price",
        "shipping_fee",
        "duty_rate",
        "weight_grams",
        "size_tier",
    )
    if (required_for_estimate or any(k in params for k in _PARAM_NAMES)) and not all(
        k in params for k in required
    ):
        st.warning("测算利润请填齐售价、采购成本、运费、关税税率、重量和尺寸档位。")
        return False
    try:
        for key in (
            "selling_price",
            "cost_price",
            "shipping_fee",
            "duty_rate",
            "weight_grams",
            "target",
        ):
            if key not in params:
                continue
            if key in ("selling_price", "cost_price", "shipping_fee") and not re.fullmatch(
                r"[0-9]+(?:\.[0-9]{1,2})?", params[key]
            ):
                st.error("售价、采购成本和头程运费请填写非负金额，最多保留两位小数。")
                return False
            if not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", params[key]):
                raise ValueError
            value = Decimal(params[key])
            if not value.is_finite() or value < 0:
                raise ValueError
            if (key == "target" and value > 100) or (key == "duty_rate" and value > 1):
                raise ValueError
            if key == "weight_grams" and (value <= 0 or not params[key].isdecimal()):
                raise ValueError
            if key == "selling_price" and not value:
                raise ValueError
    except (InvalidOperation, ValueError):
        st.error(
            "请核对金额、重量和费率。重量以正整数克填写，5% 关税填 0.05，目标利润率填 0 到 100。"
        )
        return False
    return True


def _evidence(row: dict[str, Any]) -> None:
    source = row.get("source", "")
    if source:
        st.html(
            facts(
                [
                    ("来源", _SOURCES.get(source, source)),
                    ("置信度", option(str(row.get("confidence") or "—"))),
                    ("更新时间", str(row.get("updated_at", "—")).replace("T", " ")[:19] + " UTC"),
                ]
            )
        )
    if row.get("cached"):
        st.caption("已复用缓存，以上时间为原始数据更新时间。")
    if row.get("evidence"):
        st.text(_detail_text(row["evidence"]))
    if row.get("partial_failure"):
        st.warning("部分来源不可用，请核对数据完整性。")


def _show_step(row: dict[str, Any]) -> None:
    data = row.get("data")
    if row.get("error"):
        st.warning(_detail_text(row["error"]))
    if isinstance(data, dict):
        if data.get("keywords"):
            if data.get("estimation_note"):
                st.caption(data["estimation_note"])
            headers = ["搜索词", "分组", "搜索量", "竞争度", "建议点击成本", "量价来源"]
            rows = [
                (
                    v.get("keyword"),
                    "长尾词" if v.get("is_long_tail") else "核心词",
                    v.get("search_volume"),
                    option(str(v.get("competition") or "—")),
                    _price(v.get("suggested_cpc")),
                    "站点估算" if v.get("metrics_estimated") else "样本",
                )
                for v in data["keywords"]
            ]
            st.html(grid(headers, rows))
            presentation.download("下载关键词 CSV", "关键词.csv", headers, rows)
        else:
            _market_summary(st, data)
            _show_research_data(st, data)
            _tool_details(st, data)
    _evidence(row)


def _stage_metric(row: dict[str, Any]) -> str:
    data = row.get("data") or {}
    if not isinstance(data, dict):
        data = {}
    if row.get("partial_failure") or data.get("used_fallback"):
        return "降级"
    if row.get("status") == "failed":
        return ""
    if data.get("metrics_estimated"):
        return "量价估算"
    if (median := (data.get("price_stats") or {}).get("median")) is not None:
        return "中位价 " + _price(median)
    if data.get("trend_data") and data.get("direction"):
        return {"up": "上升", "stable": "平稳", "down": "下降"}.get(data["direction"], "")
    if data.get("profit_margin_pct") is not None:
        return f"利润率 {data['profit_margin_pct']}%"
    if data.get("total_score") is not None:
        return f"{data['total_score']} / 100"
    if confidence := row.get("confidence"):
        return "置信度 " + option(str(confidence))
    return ""


@dataclass(frozen=True)
class _Node:
    stage: str
    state: str
    label: str
    metric: str = ""


_TERMINAL_STATUSES = ("completed", "failed", "stopped")


def _pipeline_nodes(task: _Task, rows: dict[str, dict[str, Any]]) -> list[_Node]:
    order = [stage.value for stage in PIPELINE_STAGE_ORDER]
    executed = [
        key for key in order if key in rows and rows[key].get("status") in _TERMINAL_STATUSES
    ]
    stop = executed[-1] if task.stop and executed else None
    finished = bool(
        task.stop
        or task.done.is_set()
        or any(event.get("event") in ("complete", "early_stop", "done") for event in task.events)
    )
    live = not (finished or task.error)
    nodes = []
    for key in order:
        if live and rows.get(key, {}).get("status") == "running":
            nodes.append(_Node(key, "running", "进行中"))
        elif key in executed:
            row = rows[key]
            label = "已停止" if row["status"] == "stopped" else _stage_label(row)
            state = "stopped" if key == stop or row["status"] in ("failed", "stopped") else "done"
            if key == stop:
                label = "提前停止"
            nodes.append(_Node(key, state, label, _stage_metric(row)))
        elif finished or rows.get(key, {}).get("status") == "skipped":
            nodes.append(_Node(key, "skipped", "已跳过"))
        else:
            nodes.append(_Node(key, "pending", "等待中"))
    return nodes


def _pipeline_html(nodes: list[_Node], selected: str | None) -> str:
    parts = ['<div class="jc-pipe"><div class="jc-pipe-track">']
    for i, node in enumerate(nodes, 1):
        if i > 1:
            # The stylesheet also animates the connector immediately after a running node.
            running = nodes[i - 2].state == "running" or (
                i == len(nodes) and node.state == "running"
            )
            active = " is-running" if running else ""
            parts.append(f'<span class="jc-pipe-arrow{active}" aria-hidden="true"></span>')
        state = f" is-{node.state}" if node.state else ""
        chosen = " is-selected" if selected == node.stage else ""
        metric = f"<br><small>{escape(node.metric)}</small>" if node.metric else ""
        parts.append(
            f'<div class="jc-pipe-node{state}{chosen}">'
            f"<b>{i} · {RESEARCH_STAGE_NAMES[node.stage]}</b><br>"
            f"{escape(node.label)}{metric}</div>"
        )
    return "".join(parts) + "</div></div>"


def _flow(task: _Task, rows: dict[str, dict[str, Any]]) -> tuple[list[_Node], str | None]:
    nodes = _pipeline_nodes(task, rows)
    executed = [node.stage for node in nodes if node.state in ("done", "stopped")]
    record, selected = st.session_state.get("rs_viewed", (None, None))
    if record != task.record_id or selected not in executed:
        selected = executed[-1] if executed else None
    st.html(_pipeline_html(nodes, selected))
    if task.done.is_set() and not task.error and rows:
        chart = build_research_stages_chart(
            [
                {"stage": node.stage, "status": "跳过" if node.state == "skipped" else node.label}
                for node in nodes
            ]
        )
        st.plotly_chart(chart.update_layout(height=260), theme=None)
    return nodes, selected


def _progress(task: _Task) -> None:
    by_stage = {row["stage"]: row for row in task.stages}
    completed = [row for row in by_stage.values() if row.get("status") in _TERMINAL_STATUSES]
    n = len(completed)
    elapsed = int((task.finished or monotonic()) - task.started)
    with panel("stage_status"):
        st.html(
            summary(
                task.query,
                "正在汇总报告" if n == 9 and not task.done.is_set() else task.status,
                [("调研进度", f"{n} / 9"), ("已用时间", f"{elapsed // 60:02}:{elapsed % 60:02}")],
            )
        )
        nodes, selected = _flow(task, by_stage)
        st.progress(n / 9)
        for node in nodes:
            if node.state == "running":
                st.caption(f"正在执行第 {n + 1} 步 · {RESEARCH_STAGE_NAMES[node.stage]}")
        if n:
            name = RESEARCH_STAGE_NAMES.get(str(completed[-1]["stage"]), "")
            st.text(f"已执行 {n}/9 · {name}")
        else:
            st.caption("正在等待第一步结果。" if not task.done.is_set() else "没有收到阶段明细。")
    if task.stop:
        st.warning("提前停止 · " + task.stop)
    if task.error:
        st.error(task.error + " 未自动重试。")
    a, b = st.columns([1, 3])
    with a, panel("process", "调研流程", "共 9 步"):
        for i, node in enumerate(nodes):
            label = node.label
            active = node.state == "running"
            enabled = node.state in ("done", "stopped")
            icon = (
                "check_circle"
                if label == "完成"
                else ("error" if enabled else "pending" if active else "radio_button_unchecked")
            )
            st.button(
                f"{i + 1}　{RESEARCH_STAGE_NAMES[node.stage]}　*{label}*",
                icon=f":material/{icon}:",
                key=f"rs_step_{node.stage}",
                type="primary" if selected == node.stage else "tertiary",
                disabled=not enabled,
                on_click=_view_stage,
                args=(task.record_id, node.stage),
                width="stretch",
            )
    title = RESEARCH_STAGE_NAMES[str(selected)] if selected else "阶段结果"
    with b, panel("step_details", title, "点击已执行的步骤查看依据"):
        if selected:
            _show_step(by_stage[selected])
        elif not task.done.is_set():
            st.info("调研正在进行，切换页面不会重复提交。")


def _view_stage(record_id: str, stage: str) -> None:
    # A restored snapshot gets a new monotonic start time on each rerun.
    st.session_state["rs_viewed"] = (record_id, stage)


@st.fragment(run_every=1)
def _pending(task: _Task, *, link: bool = False) -> None:
    if task.done.is_set():
        st.rerun()
    st.text(f"正在调研 · {task.query}")
    st.caption("可切换工作台页面，返回后继续查看。请勿刷新浏览器或退出登录。")
    if link:
        st.button("查看进行中的调研", on_click=_choose, args=(task,))
    elif task.stream:
        _progress(task)
    elif "tool" in task.inputs:
        st.status(f"正在查询{RESEARCH_STAGE_NAMES[task.inputs['tool']]}…", state="running")


def _decision_note(score: dict[str, Any], cost: dict[str, Any], target: str | None) -> str:
    notes = [f"选品建议　{score['advice']}"] if score.get("advice") else []
    if target and cost.get("profit_margin_pct") is not None:
        delta = Decimal(str(cost["profit_margin_pct"])) - Decimal(target)
        if delta:
            direction = "高于" if delta > 0 else "低于"
            notes.append(f"预计利润率{direction}目标 {abs(delta):.2f} 个百分点")
        else:
            notes.append("预计利润率与目标持平")
    scores = score.get("dimension_scores") or {}
    available = [
        (Decimal(str(scores[k])), label) for k, label in _DIMENSIONS.items() if k in scores
    ]
    if len(available) > 1 and min(available)[0] < max(available)[0]:
        value, label = min(available)
        notes.append(f"{label}得分最低，为 {value:.1f} 分")
    return "。".join(notes) + "。" if notes else ""


def _overview(data: dict[str, dict[str, Any]], target: str | None = None) -> None:
    score, cost = data.get("score", {}), data.get("profit", {})
    left, right = st.columns([1.9, 1])
    with left:
        comps = data.get("competitor", {}).get("competitors") or []
        with panel(
            "competition",
            "同类商品对比",
            f"共 {len(comps)} 条，展示前 5 条" if len(comps) > 5 else "",
        ):
            if comps:
                st.html(
                    grid(
                        ["商品", "参考售价", "评分", "评价数", "预估月销量"],
                        [
                            (
                                v["title"][:64].rstrip() + "…"
                                if len(v.get("title") or "") > 64
                                else v.get("title") or v.get("asin", "—"),
                                _price(v.get("price")),
                                v.get("rating"),
                                v.get("review_count"),
                                v.get("estimated_monthly_sales"),
                            )
                            for v in comps[:5]
                        ],
                    )
                )
            else:
                st.caption("没有可比的竞品样本。")
            _market_summary(st, data.get("market_overview"))
        with panel("feedback", "评论与关键词"):
            review = data.get("review", {})
            review = review.get("analysis", review)
            keyword_data = data.get("keyword", {})
            if keyword_data.get("estimation_note"):
                st.caption(keyword_data["estimation_note"])
            words = [v["keyword"] for v in keyword_data.get("keywords", [])]
            tags = words[:5] + list(review.get("pain_points", []))[:4]
            if tags:
                st.html(
                    '<div class="jc-tags">'
                    + "".join(f"<span>{escape(v)}</span>" for v in tags)
                    + "</div>"
                )
            for item in review.get("improvement_suggestions", []):
                st.text(item)
            if not tags:
                st.caption("本次没有可用的评论或关键词。")
    with right:
        grade = score.get("grade")
        with panel("scores", "五维评分", f"等级 {grade}" if grade else ""):
            scores = score.get("dimension_scores", {})
            if scores:
                st.html(
                    bars(
                        [
                            (v, float(scores[k]), f"{Decimal(scores[k]):.1f} 分")
                            for k, v in _DIMENSIONS.items()
                            if k in scores
                        ]
                    )
                )
                weights = score.get("weights", {})
                if weights:
                    st.caption(
                        "权重　"
                        + "　".join(
                            f"{v} {Decimal(weights[k]):.0%}"
                            for k, v in _DIMENSIONS.items()
                            if k in weights
                        )
                    )
            else:
                st.caption("证据不足，暂不评分。")
        with panel("costs", "测算依据"):
            if "net_profit" in cost:
                amounts = [
                    (name, _price(cost.get(k)))
                    for k, name in (
                        ("cost_price", "采购成本"),
                        ("total_fees", "费用合计"),
                        ("net_profit", "单件净利润"),
                    )
                ]
                if target:
                    amounts.append(("目标利润率", f"{Decimal(target):.2f}%"))
                st.html(facts(amounts))
            else:
                st.caption("没有利润测算结果，请核对成本和费率。")


_ENGINES = {
    "amazon_search": "亚马逊搜索",
    "google_trends": "Google 趋势",
    "amazon_product": "商品评论",
    "search_1688": "1688 报价",
    "alibaba_search": "阿里巴巴报价",
}
_OUTCOMES = {
    "success": "有可用数据",
    "empty": "无可用数据",
    "failed": "请求或解析失败",
    "pending": "未完成",
}


def _usage(task: _Task) -> None:
    if task.session_note:
        st.caption(task.session_note)
    elif task.storage_error:
        st.warning("这条记录未能写入历史记录，仅在当前会话可见。请及时导出。")
    result = task.chat.model_dump() if task.chat else task.complete
    if result.get("research_data_mode") == "golden":
        st.caption("离线样本 · 未发起在线采集，仅供演练。")
    elif result.get("research_data_mode") == "http" and all(
        result.get(key) is not None
        for key in (
            "paid_attempts",
            "paid_limit",
            "direct_attempts",
            "llm_attempts",
            "paid_limited",
        )
    ):
        count, limit = result["paid_attempts"], result["paid_limit"]
        cached = sum(bool(r.get("cached")) for r in task.stages) + result.get("cache_hits", 0)
        if task.chat and task.chat.tool_result:
            cached += int(bool(task.chat.tool_result.get("cached")))
        direct = result["direct_attempts"]
        source = f"免费直连 {direct} 次" if direct or count else "本次未发起外部采集"
        if cached:
            source += f" · 缓存命中 {cached} 项"
        model = _provider_name(result.get("llm_provider"))
        paid = f"{count}/{limit} 次" if limit else "未授权 · 0 次"
        st.caption(
            f"{source}　｜　付费检索 {paid}　｜　模型调用 {result['llm_attempts']} 次 {model}"
        )
        if requests := result.get("paid_requests"):
            usable = sum(item["outcome"] == "success" for item in requests)
            if usable < len(requests):
                st.warning(
                    f"付费检索中有 {len(requests) - usable} 次未取得可用数据，服务商仍可能计费。"
                )
            with st.expander("付费检索明细 · 按请求尝试统计，实际扣费以服务商为准"):
                st.html(
                    grid(
                        ["次数", "来源", "结果"],
                        [
                            (
                                str(i),
                                _ENGINES.get(row["source"], row["source"]),
                                _OUTCOMES.get(row["outcome"], "未确认"),
                            )
                            for i, row in enumerate(requests, 1)
                        ],
                    )
                )
        if result["paid_limited"] and limit:
            st.caption("已达到授权上限，未再请求付费数据源。")
        if task.pipeline and not any(
            row.get("status") == "completed"
            and row.get("stage") in ("market_overview", "trend", "competitor", "review")
            for row in task.stages
        ):
            st.warning(
                "未取得可用的市场、趋势、竞品或评论依据。请先核对站点和当地搜索词，暂缓选品判断。"
            )
    else:
        st.caption("本次没有收到完整的采集和模型调用记录，无法确认费用。")
    if task.has_report and result.get("report_source"):
        if result["report_source"] == "fallback":
            st.warning(result["report_reason"])
        elif result["report_source"] == "rules":
            st.caption("规则报告 · " + result["report_reason"])


def _early_summary(task: _Task, data: dict[str, dict[str, Any]]) -> None:
    trend = data.get("trend", {})
    cost = data.get("profit", {})
    reached = len({r["stage"] for r in task.stages if r.get("status") in _TERMINAL_STATUSES})
    with panel("stop_detail", "停止依据", f"已执行 {reached} 步，跳过 {9 - reached} 步"):
        if cost.get("net_profit"):
            st.html(
                numbers(
                    [
                        ("预计售价", _price(cost.get("selling_price"))),
                        ("费用合计", _price(cost.get("total_fees"))),
                        ("单件净利润", _price(cost.get("net_profit"))),
                        (
                            "预计利润率",
                            f"{Decimal(cost['profit_margin_pct']):.2f}%"
                            if cost.get("profit_margin_pct") is not None
                            else None,
                        ),
                    ]
                )
            )
            if note := _decision_note({}, cost, task.inputs.get("target")):
                st.text(note)
            st.caption("可返回调研调整成本，使用「仅测算利润」复算，无需重新采集。")
        elif task.stop == _STOP_LABELS["trend_down"]:
            evidence = trend.get("trend_evidence") or {}
            growth = trend.get("growth_rate")
            if evidence.get("earlier_avg") is not None and evidence.get("recent_avg") is not None:
                st.html(
                    numbers(
                        [
                            ("前期平均热度", f"{Decimal(evidence['earlier_avg']):.2f}"),
                            ("近期平均热度", f"{Decimal(evidence['recent_avg']):.2f}"),
                            ("热度变化", f"{Decimal(growth):.2f}%" if growth is not None else None),
                        ]
                    )
                )
            st.text("搜索热度下行，已停止后续采集和评分。请结合季节性和促销周期复核。")
            _market_summary(st, data.get("market_overview"))
        else:
            st.text("请返回调研核对时间范围、成本参数和适用费率。")
        if reached:
            _evidence(task.stages[reached - 1])


def _report(task: _Task) -> None:
    if task.error:
        st.error(task.error + " 未自动重试。")
        return
    stages = task.stages
    data = {row["stage"]: row["data"] for row in stages if isinstance(row.get("data"), dict)}
    profit = data.get("profit", {})
    overview = data.get("market_overview", {})
    market = overview.get("marketplace", task.market)
    score = data.get("score", {}).get("total_score")
    margin = profit.get("profit_margin_pct")
    executed = [r for r in stages if r.get("status") in _TERMINAL_STATUSES]
    metrics: list[tuple[str, object]] = [("已执行", f"{len(executed)} / 9")]
    if task.stop and executed:
        metrics.append(("停止阶段", RESEARCH_STAGE_NAMES[executed[-1]["stage"]]))
    elif score is None and margin is None:
        stats = overview.get("price_stats") or {}
        metrics.extend(
            [
                ("商品样本", overview.get("total_product_count")),
                ("中位价", _price(stats.get("median"))),
            ]
        )
    else:
        metrics = [
            ("综合评分", f"{score} / 100" if score is not None else "证据不足"),
            ("预计利润率", f"{margin}%" if margin is not None else None),
            ("预计售价", _price(profit.get("selling_price"))),
        ]
    with panel("report_header"):
        st.html(
            summary(
                str(overview.get("keyword") or task.query),
                f"{task.status}　·　{_SITES.get(market, market)}",
                metrics,
            )
        )
        if task.inputs.get("goal"):
            st.text("调研目标　" + task.inputs["goal"])
        _flow(task, {row["stage"]: row for row in stages})
        if stages:
            st.caption("切换至「九步依据」可逐步查看数据来源、置信度和更新时间。")
    scoring = next((row for row in stages if row["stage"] == "score"), {})
    if score is not None and (scoring.get("partial_failure") or scoring.get("confidence") == "low"):
        st.warning("评分依据不完整，当前分数仅供参考。请先核实缺失数据，暂缓选品判断。")
    elif not task.stop and (
        note := _decision_note(data.get("score", {}), profit, task.inputs.get("target"))
    ):
        st.html(f'<div class="jc-notice">{escape(note)}</div>')
    if task.stop:
        st.warning("提前停止 · " + task.stop)
    elif any(row.get("status") == "failed" for row in stages):
        gaps = [
            RESEARCH_STAGE_NAMES[row["stage"]] + "（" + _stage_label(row) + "）"
            for row in stages
            if row.get("status") == "failed"
        ]
        st.warning("需补充依据　" + "、".join(gaps) + "。请在「九步依据」中核对。")
    result = task.chat.model_dump() if task.chat else task.complete
    if result.get("report_fallback_used"):
        st.warning("报告排版失败，已保留结构化结果供核对和导出。")
        if not data:
            st.json(task.report)
            return
    if not data:
        st.markdown(_report_text(task.report))
        return
    if result.get("narrative_summary"):
        with panel("interpretation", "模型解读", "指标和评分由调研工具计算，可在九步依据中复核"):
            st.text(result["narrative_summary"])
            st.text("建议下一步　" + result["narrative_action"])
    if not task.stop and score is None:
        if any(row.get("error") == _MISSING_COSTS for row in stages):
            st.info("缺少成本参数，尚不能判断利润率。可在「单品利润测算」补齐参数，无需再次采集。")
        else:
            st.info("现有依据不足以评分，请在「九步依据」核对缺失数据。")
    if task.stop:
        _early_summary(task, data)
    else:
        _overview(data, task.inputs.get("target"))


def _back_to_research(task: _Task | None) -> None:
    if task and task.estimate is not None:
        _prefill({"market": task.market, **task.inputs}, standalone=True)
        st.session_state["rs_estimate"] = (task.market, task.inputs, task.estimate)
        go(RESEARCH, "单品利润测算")
        return
    if task and "tool" in task.inputs:
        stage = task.inputs["tool"]
        st.session_state["single_kw_" + stage] = (
            task.query if stage != "category" else task.inputs.get("category_name", "")
        )
        st.session_state["single_site_" + stage] = task.market
        st.session_state["single_defaults_" + stage] = task.inputs
        go(RESEARCH, RESEARCH_STAGE_NAMES[stage])
        return
    if task and task.stream:
        _prefill(
            {
                **task.inputs,
                "keyword": task.query,
                "market": task.market,
                "timeframe": task.timeframe,
            }
        )
    go(RESEARCH, "选品问答" if task and not task.stream else "完整调研")


def _estimate(
    client: WorkbenchApiClient, market: str, params: dict[str, str], session: _ResearchSession
) -> None:
    st.session_state.pop("rs_estimate", None)
    if not _valid_costs(params, required_for_estimate=True):
        return
    if not all(analyze_privacy(text).original_export_allowed for text in params.values()):
        st.warning("请移除个人信息后再测算。")
        return
    try:
        with st.spinner("正在测算单件利润…"):
            row = client.research_profit(
                market, {k: params[k] for k in _PARAM_NAMES if k in params}
            )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 404:
            raise
        st.warning("当前服务尚未提供独立测算，请联系维护人员更新服务。")
        return
    label = f"售价 {params['selling_price']} · 采购成本 {params['cost_price']}"
    item = _Task(label, False, market=market, inputs=params.copy(), estimate=row)
    item.finish(session.archive)
    if item.session_note:
        st.caption(item.session_note)
    elif item.storage_error or not session.archive:
        st.warning("本次测算未能写入历史记录，仅在当前会话可见。")
    else:
        st.caption("已保存至「调研记录与报告」。")
    st.session_state["rs_estimate"] = (market, params, row)
    remember("已核对单件利润", attention=bool(row.get("error")))


def _show_estimate(market: str, params: dict[str, str], row: dict[str, Any]) -> None:
    cost = row.get("data") or {}
    with panel("estimate", "单件利润测算结果", _SITES[market] + "　未发起在线采集"):
        if row.get("error") or cost.get("profit_margin_pct") is None:
            st.warning("无法计算完整利润，请核对站点、佣金类目及费率版本。")
            return
        st.html(
            numbers(
                [
                    ("售价", _price(cost.get("selling_price"))),
                    ("单件净利润", _price(cost.get("net_profit"))),
                    ("利润率", f"{Decimal(cost['profit_margin_pct']):.2f}%"),
                ],
                accent=1,
            )
        )
        if note := _decision_note({}, cost, params.get("target")):
            st.text(note)
        with st.expander("查看扣费与依据", expanded=True):
            _show_step(row)


def _use_estimate(market: str, params: dict[str, str]) -> None:
    _prefill({"market": market, **params})
    go(RESEARCH, "完整调研")


def _handoff_id(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()
    # Letter-only IDs cannot be mistaken for telephone or payment numbers.
    return (
        hashlib.sha256(encoded)
        .hexdigest()[:32]
        .translate(str.maketrans("0123456789", "ghijklmnop"))
    )


def _to_cents(amount: str) -> int:
    value = Decimal(amount)
    if not value.is_finite() or not 0 < value <= 10_000_000:
        raise ValueError
    return int((value * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _build_handoff_draft(
    keyword: str,
    market: str,
    inputs: Mapping[str, str],
    profit: Mapping[str, Any],
    sourcing: Mapping[str, Any],
    kind: str = "full_pipeline",
) -> dict[str, Any]:
    name = sourcing.get("product_name") or keyword
    suppliers: list[dict[str, Any]] = []
    offers = [*(sourcing.get("offers") or []), *(sourcing.get("unconverted_offers") or [])]
    for offer in offers:
        price = offer.get("unit_price") or {}
        if (
            price.get("currency") not in ("USD", "CNY")
            or not offer.get("supplier_name")
            or not price.get("cents")
            or not offer.get("moq")
        ):
            continue
        platform = offer.get("platform")
        supplier = dict(
            supplier_name=offer["supplier_name"],
            platform=platform if platform in ("1688", "Alibaba") else "other",
            currency=price["currency"],
            unit_price_cents=price["cents"],
            moq=offer["moq"],
        )
        supplier["supplier_code"] = "RS-" + _handoff_id([platform, supplier["supplier_name"]])
        if all(q["supplier_code"] != supplier["supplier_code"] for q in suppliers):
            suppliers.append(supplier)
    cost = profit.get("cost_price") or {}
    currency = cost.get("currency") or (profit.get("selling_price") or {}).get("currency")
    currency = currency or ("USD" if market == "US" else None)
    cents = cost.get("cents") if currency in ("CNY", "USD") else None
    if not cents and inputs.get("cost_price") and currency in ("CNY", "USD"):
        with suppress(InvalidOperation, ValueError):
            cents = _to_cents(inputs["cost_price"])
    if not cents and suppliers:
        currency, cents = suppliers[0]["currency"], suppliers[0]["unit_price_cents"]
    margin = profit.get("profit_margin_pct")
    draft: dict[str, Any] = dict(
        product_name=name,
        sku="RS-" + _handoff_id([market, name, inputs, suppliers])[:12].upper(),
        marketplace=market,
        source_kind=kind,
        suppliers=suppliers,
        cost_currency=currency if currency in ("CNY", "USD") else "CNY",
        cost_cents=cents or 0,
    )
    if margin is not None and 0 <= Decimal(str(margin)) <= 100:
        draft["gross_margin_rate"] = str(Decimal(str(margin)) / 100)
    draft["idempotency_key"] = _handoff_id(draft)
    draft["_omitted"] = len(offers) - len(suppliers)
    return draft


def _estimate_handoff(
    client: WorkbenchApiClient, market: str, params: dict[str, str], row: dict[str, Any]
) -> None:
    _render_handoff_panel(
        client,
        _build_handoff_draft(
            params.get("product_name", ""),
            market,
            params,
            row.get("data") or {},
            {},
            "profit_estimate",
        ),
    )


def _render_handoff_panel(
    client: WorkbenchApiClient, draft: dict[str, Any], ui: ModuleType = st
) -> None:
    with ui.expander("一键立项 / 导入供应链"):
        with ui.form("rs_handoff_" + draft["idempotency_key"], enter_to_submit=False):
            name = ui.text_input("商品名称", value=draft["product_name"])
            sku = ui.text_input("立项 SKU", value=draft["sku"])
            currencies = ["CNY", "USD"]
            currency = ui.selectbox(
                "成本与预算币种", currencies, index=currencies.index(draft["cost_currency"])
            )
            cents = draft["cost_cents"]
            cost = ui.text_input(
                "参考成本（元）", value=f"{Decimal(cents) / 100:.2f}" if cents else ""
            )
            budget = ui.text_input(
                "采购预算（元）",
                value=str(cents) if cents else "",
                help="默认按参考成本的 100 倍估算，可修改。",
            )
            rate = draft.get("gross_margin_rate")
            margin = ui.text_input(
                "毛利率（%）",
                value=str(Decimal(rate) * 100) if rate else "",
                help="由测算利润率预填，请核对。",
            )
            suppliers = draft["suppliers"]
            if draft.get("_omitted"):
                ui.caption(f"已略过 {draft['_omitted']} 条重复、币种不支持或归档信息不全的报价。")
            if suppliers:
                ui.dataframe(suppliers, hide_index=True)
                by_code = {q["supplier_code"]: q for q in suppliers}
                selected = ui.multiselect(
                    "导入供应商（最多 20 家）",
                    list(by_code),
                    default=list(by_code)[:20],
                    format_func=lambda code: by_code[code]["supplier_name"],
                    max_selections=20,
                )
                suppliers = [by_code[code] for code in selected]
            ui.caption("导入供应商默认为 pending，需在供应链合规维护中审核通过后方可下单。")
            if not ui.form_submit_button("确认立项"):
                return
        try:
            payload = dict(
                draft,
                product_name=name.strip(),
                suppliers=suppliers,
                sku=sku.strip(),
                cost_currency=currency,
                cost_cents=_to_cents(cost),
                budget_currency=currency,
                budget_cents=_to_cents(budget),
                gross_margin_rate=str(Decimal(margin) / 100) if margin.strip() else None,
            )
            payload.pop("_omitted", None)
            payload["idempotency_key"] = _handoff_id([draft["idempotency_key"], payload["sku"]])
            receipt = client.research_handoff(payload)
        except (ValueError, ArithmeticError):
            ui.error("请核对成本、预算和毛利率。")
            return
        except httpx.HTTPStatusError as exc:
            ui.error(
                {
                    403: "需要调研及采购计划或采购执行权限。",
                    409: "SKU、供应商编码或立项请求冲突，请核对已有记录。",
                    422: "请核对商品、金额及供应商信息，移除敏感内容。",
                }.get(exc.response.status_code, "立项失败，请检查登录状态后重试。")
            )
            return
        except httpx.HTTPError:
            ui.error("未收到立项结果，可用相同参数重试。")
            return
        if receipt["idempotent_replay"]:
            ui.info("幂等重放，已返回原立项记录，未重复导入。")
        ui.success(
            f"已立项 SKU {receipt['sku']}，"
            f"待合规审核供应商 {receipt['pending_compliance_count']} 家。"
        )


def _calculator(client: WorkbenchApiClient, session: _ResearchSession) -> None:
    with (
        panel("conditions", "按站点费率测算", "按单件计算，不发起在线采集"),
        st.form("estimate_profit", border=False, enter_to_submit=False),
    ):
        market = _market(standalone=True)
        params = _profit_fields(st, standalone=True)
        with st.container(horizontal=True):
            estimate = st.form_submit_button(
                "仅测算利润", type="primary", icon=":material/calculate:"
            )
            st.form_submit_button("重置", on_click=_prefill, args=({}, True))
    if client.offline:
        st.button("带入无线鼠标示例", on_click=_prefill, args=(_SAMPLE, True))
    if estimate:
        _estimate(client, market, params, session)
    if preview := st.session_state.get("rs_estimate"):
        _show_estimate(*preview)
        if not preview[2].get("error"):
            _estimate_handoff(client, *preview)
            st.button("将测算参数带入完整调研", on_click=_use_estimate, args=preview[:2])


_HISTORY_FILTERS = ("rs_find_keyword", "rs_find_kind", "rs_find_market")
_ALL_RECORDS = ("", "全部", "全部")


def _filter_records(reset: bool = False) -> None:
    if reset:
        st.session_state.update(dict(zip(_HISTORY_FILTERS, _ALL_RECORDS, strict=True)))
    st.session_state["rs_filters"] = tuple(st.session_state[k] for k in _HISTORY_FILTERS)
    st.session_state["rs_page"] = 1


def _record_filters() -> tuple[str, str, str]:
    # Keep the last submitted filters independent of the widgets removed on detail pages.
    keyword, kind, market = st.session_state.get("rs_filters", _ALL_RECORDS)
    kinds = ["全部", *ARCHIVABLE_KINDS]
    if kind not in kinds or st.session_state.get("rs_find_kind", kind) not in kinds:
        kind = "全部"
        st.session_state["rs_filters"] = (keyword, kind, market)
        st.session_state["rs_find_kind"] = kind
        st.session_state["rs_page"] = 1
    for key, value in zip(_HISTORY_FILTERS, (keyword, kind, market), strict=True):
        st.session_state.setdefault(key, value)
    with (
        st.form("rs_find", border=False),
        st.container(horizontal=True, vertical_alignment="bottom", key="rs_filters_row"),
    ):
        st.text_input(
            "搜索历史",
            placeholder="输入关键词或原问题",
            icon=":material/search:",
            key="rs_find_keyword",
        )
        st.selectbox(
            "调研类型",
            kinds,
            key="rs_find_kind",
            width=160,
        )
        st.selectbox(
            "站点",
            ["全部", *_SITES],
            format_func=lambda code: _SITES.get(code, code),
            key="rs_find_market",
            width=160,
        )
        st.form_submit_button(
            "查询", type="primary", icon=":material/search:", on_click=_filter_records
        )
        st.form_submit_button("重置", on_click=_filter_records, args=(True,))
    return keyword.strip(), "" if kind == "全部" else kind, "" if market == "全部" else market


def _record_page(session: _ResearchSession, keyword: str, kind: str, market: str) -> RecordPage:
    current = [
        Record(
            record_id=item.record_id,
            query=item.query,
            created=item.created,
            kind=item.kind,
            market=item.market,
            status=item.status,
        )
        for item in session.history
    ]
    if session.archive:
        try:
            return session.archive.search(
                keyword, kind, market, number=st.session_state.get("rs_page", 1), current=current
            )
        except (httpx.HTTPError, sqlite3.Error, OSError, ValueError):
            st.warning("暂时无法读取历史记录，仅显示当前会话。")
    else:
        st.warning("账号信息不完整，结果仅保留在本次会话。")
    # Session history is capped at eight entries and is already newest first.
    rows = [
        r
        for r in current
        if keyword.casefold() in r.query.casefold()
        and (not kind or r.kind == kind)
        and (not market or r.market == market)
    ]
    return RecordPage(rows, len(rows), 1, 1)


def _record_row(row: Record) -> None:
    tone = "ok"
    if row.status in ("提前停止", "部分数据缺失", "需补充信息"):
        tone = "warning"
    elif row.status == "未完成":
        tone = "error"
    elif row.status == "进行中":
        tone = "running"
    query = escape(row.query)
    with st.container(horizontal=True, vertical_alignment="center", wrap=False):
        st.html(
            f'<div class="jc-record"><b title="{query}">{query}</b>'
            f"<span>{escape(row.kind)}</span>"
            f"<span>{escape(_SITES.get(row.market, row.market))}</span>"
            f"<time>{row.created:%Y-%m-%d %H:%M:%S}</time>"
            f'<span class="jc-status {tone}">{escape(row.status)}</span></div>'
        )
        st.button(
            "查看详情",
            type="tertiary",
            key=f"rs_open_{row.record_id}",
            on_click=st.session_state.update,
            args=({"rs_detail": row.record_id},),
        )


def _jump_to_page() -> None:
    st.session_state["rs_page"] = st.session_state["rs_jump"]


def _record_list(session: _ResearchSession) -> None:
    filters = _record_filters()
    page = _record_page(session, *filters)
    st.session_state["rs_page"] = page.number
    if not page.rows:
        if any(filters):
            st.info("没有符合条件的记录，请更换搜索条件或重置筛选。")
        else:
            st.info("还没有调研记录。这里会保存完整调研、单项查询和单品利润测算。")
            st.button("去完整调研", type="primary", on_click=go, args=(RESEARCH, "完整调研"))
        return
    with panel("records", "调研记录", f"共 {page.total} 条"):
        with st.container(key="rs_rows"):
            st.html(
                '<div class="jc-record-head"><b>关键词或原问题</b><b>调研类型</b>'
                "<b>站点</b><b>调研时间</b><b>状态</b><b>操作</b></div>"
            )
            for row in page.rows:
                _record_row(row)
        if page.pages > 1:
            with st.container(
                horizontal=True,
                vertical_alignment="center",
                horizontal_alignment="right",
                key="rs_pages",
            ):
                st.caption(f"第 {page.number} / {page.pages} 页")
                for label, dest in (("上一页", page.number - 1), ("下一页", page.number + 1)):
                    st.button(
                        label,
                        disabled=not 1 <= dest <= page.pages,
                        on_click=st.session_state.update,
                        args=({"rs_page": dest},),
                    )
                st.session_state["rs_jump"] = page.number
                st.number_input(
                    "跳至页码",
                    1,
                    page.pages,
                    key="rs_jump",
                    width=104,
                    on_change=_jump_to_page,
                    label_visibility="collapsed",
                    help="输入页码跳转",
                )


def _records(session: _ResearchSession, client: WorkbenchApiClient) -> None:
    selected = st.session_state.get("rs_detail")
    if not selected:
        _record_list(session)
        return
    st.button(
        "返回列表",
        icon=":material/arrow_back:",
        type="tertiary",
        on_click=st.session_state.pop,
        args=("rs_detail", None),
    )
    task = next((item for item in session.history if item.record_id == selected), None)
    live_task = task
    if session.archive and (
        task is None or (task.done.is_set() and not task.session_note and not task.storage_error)
    ):
        task = None
        try:
            snapshot = session.archive.read(selected)
            if snapshot:
                task = _Task.restore(snapshot)
                if task.kind != "选品问答":
                    st.caption(
                        "归档保留结构化指标与来源依据，外部商品文案和评论原文仅在运行会话中展示。"
                    )
        except (httpx.HTTPError, sqlite3.Error, OSError, ValueError):
            pass
    if task is None:
        st.warning("暂时无法打开此记录，未重新提交调研。")
        return
    if not task.done.is_set():
        _pending(task)
        return
    _record_detail(task)
    _task_handoff(client, live_task or task)


def _task_handoff(client: WorkbenchApiClient, task: _Task) -> None:
    if task.error:
        return
    if task.estimate is not None:
        if not task.estimate.get("error"):
            _estimate_handoff(client, task.market, task.inputs, task.estimate)
    elif task.has_report or task.stream:
        data = {r["stage"]: r["data"] for r in task.stages if isinstance(r.get("data"), dict)}
        if data:
            _render_handoff_panel(
                client,
                _build_handoff_draft(
                    task.query,
                    task.market,
                    task.inputs,
                    data.get("profit", {}),
                    data.get("supplier", {}),
                ),
            )
    elif (
        task.chat
        and task.chat.intent == "supplier"
        and task.chat.tool_result
        and isinstance(sourcing := task.chat.tool_result.get("data"), dict)
    ):
        _render_handoff_panel(
            client,
            _build_handoff_draft(
                task.query, task.market, task.inputs, {}, sourcing, "supplier_sourcing"
            ),
        )


def _record_detail(task: _Task, *, from_question: bool = False) -> None:
    with st.container(key="record_actions", horizontal=True, vertical_alignment="center"):
        if task.has_report:
            view = st.segmented_control(
                "报告内容",
                ["决策概览", "九步依据", "报告原文"],
                default="决策概览",
                key=f"rs_content_{task.record_id}",
                label_visibility="collapsed",
            )
        else:
            view = None
        if from_question:
            st.button(
                "返回问答",
                icon=":material/arrow_back:",
                on_click=st.session_state.pop,
                args=("rs_chat_report", None),
            )
        else:
            st.button(
                "返回调研", icon=":material/arrow_back:", on_click=_back_to_research, args=(task,)
            )
        if task.has_report:
            is_json = (
                task.chat.report_fallback_used
                if task.chat
                else task.complete.get("report_fallback_used")
            )
            suffix = "json" if is_json else "md"
            st.download_button(
                "导出报告",
                task.report,
                file_name=f"选品报告_{task.market}_{task.created:%Y%m%d_%H%M%S}.{suffix}",
                mime="application/json" if is_json else "text/markdown",
                icon=":material/download:",
                type="primary",
                on_click="ignore",
            )
    if from_question:
        st.caption("这份报告仅在当前问答中可见。请在离开前导出。")
    else:
        presentation.copy_field("记录编号", task.record_id)
    if task.estimate is not None:
        _show_estimate(task.market, task.inputs, task.estimate)
        return
    _usage(task)
    if task.has_report:
        if view == "九步依据":
            _progress(task)
        elif view == "报告原文":
            if task.report.lstrip().startswith("{"):
                st.json(task.report)
            else:
                st.markdown(_report_text(task.report))
        else:
            _report(task)
    elif task.chat and task.chat.intent in RESEARCH_STAGE_NAMES and task.chat.tool_result:
        with panel("single_result", RESEARCH_STAGE_NAMES[task.chat.intent], _SITES[task.market]):
            st.text(task.query)
            _show_step(task.chat.tool_result)
    elif task.chat:
        _show_chat(st, task.query, task.chat)
    elif task.stream:
        _progress(task)
    elif task.error:
        st.error(task.error + " 未自动重试。")


def _research_inputs_allowed(keyword: str, params: dict[str, str], offline: bool) -> bool:
    def allowed(value: str, identifier: bool) -> bool:
        return analyze_privacy(value).original_export_allowed or (
            offline and identifier and is_safe_asin(value)
        )

    return allowed(keyword, True) and all(
        allowed(value, key == "asins") for key, value in params.items()
    )


def _full_research(
    client: WorkbenchApiClient, session: _ResearchSession, busy: bool, defaults: _ResearchDefaults
) -> None:
    keyword, market, timeframe, params, submitted = _conditions(busy, client.offline, defaults)
    if not submitted or busy:
        return
    if not keyword:
        st.warning("请输入调研关键词。")
        return
    if timeframe and not normalize_timeframe(timeframe):
        st.warning("时间范围请填写正整数和单位，例如 12m 或 12 个月。尚未提交调研。")
        return
    if not _valid_costs(params):
        return
    if not _research_inputs_allowed(keyword, params, client.offline):
        st.warning("请移除个人信息后再调研。")
        return
    task = session.start(
        client, keyword, True, market, timeframe, params, defaults.quota, bool(defaults.provider)
    )
    remember("已提交完整调研")
    st.session_state["rs_detail"] = task.record_id
    st.session_state["jc_target"] = "调研记录与报告"
    st.rerun()


def _question_result(task: _Task) -> None:
    if not task.done.is_set():
        _pending(task)
        return
    if task.error:
        st.chat_message("user", avatar=":material/person:").text(task.query)
        st.error(task.error + " 未自动重试。")
    elif task.chat:
        if task.has_report:
            st.chat_message("user", avatar=":material/person:").text(task.query)
            with st.chat_message("assistant", avatar=":material/travel_explore:"):
                st.caption(f"{task.status} · 已执行 {len(task.chat.pipeline_stages)}/9 步")
                if task.stop:
                    st.warning("提前停止 · " + task.stop)
                if task.chat.narrative_summary:
                    st.text(task.chat.narrative_summary)
                st.button(
                    "查看完整报告",
                    type="primary",
                    on_click=st.session_state.update,
                    args=({"rs_chat_report": task.record_id},),
                )
        else:
            _show_chat(st, task.query, task.chat)
        _usage(task)


def _quick_research(
    client: WorkbenchApiClient, session: _ResearchSession, busy: bool, defaults: _ResearchDefaults
) -> None:
    task = session.task if session.task and _is_question(session.task) else None
    if task and task.has_report and st.session_state.get("rs_chat_report") == task.record_id:
        _record_detail(task, from_question=True)
        _task_handoff(client, task)
        return
    with panel("quick_search", "咨询选品问题"):
        # Mount a fresh scroll area so a long previous result cannot hide the new answer.
        with st.container(key=f"rs_dialog_{task.record_id if task else 'empty'}"):
            if task:
                _question_result(task)
                if busy and task.done.is_set():
                    st.rerun()
            else:
                st.html(
                    f'<div class="jc-question-start"><img src="{_RESEARCH_ICON}" alt="">'
                    "<h2>想调研哪款商品？</h2>"
                    "<p>每次独立作答，问答仅保留在当前会话。请勿输入客户信息。</p></div>"
                )
                if client.offline:
                    st.info("当前使用离线样本，分析结果仅供参考。", icon=":material/info:")
        if task:
            with st.container(
                horizontal=True, vertical_alignment="center", key="rs_question_actions"
            ):
                st.caption("发送新问题会替换当前问答，不会引用上文。")
                st.button(
                    "清空问答",
                    type="tertiary",
                    icon=":material/delete_sweep:",
                    on_click=_reset_question,
                    disabled=busy,
                )
        elif not busy:
            _examples(st)
        feedback = st.empty()
        query = st.chat_input(_PROMPT, key=_COMPOSER, height=108, disabled=busy)
    if query and query.strip() and not busy:
        if not analyze_privacy(query).original_export_allowed:
            feedback.warning("请移除个人信息后再调研。问题未发送。")
            return
        started = session.start(
            client, query, False, "US", "", {}, defaults.quota, bool(defaults.provider)
        )
        started.done.wait(0.2)
        st.rerun()


def _single_inputs(stage: str, offline: bool) -> tuple[str, str, dict[str, str]]:
    """Only the selected dimension contributes parameters to the request."""
    params: dict[str, str] = {}
    saved: dict[str, str] = st.session_state.get("single_defaults_" + stage, {})
    left, right = st.columns([2, 1])
    default = _SAMPLE["keyword"] if offline else ""
    label = "商品关键词"
    if stage == "category":
        label, default = "类目节点（留空查询根类目）", ""
    elif stage == "review":
        label, default = "商品 ASIN（多个用逗号分隔）", "B0GOLD0000,B0GOLD0001" if offline else ""
    elif stage == "competitor":
        label = "商品关键词（可改用下方 ASIN）"
    keyword = left.text_input(label, value=default, key="single_kw_" + stage).strip()
    market = right.selectbox(
        "目标站点", list(_SITES), format_func=_SITES.__getitem__, key="single_site_" + stage
    )
    if stage == "trend":
        params["timeframe"] = st.text_input(
            "时间范围",
            saved.get("timeframe", "16m" if offline else "12m"),
            help="例如 12m 表示近十二个月",
        ).strip()
    elif stage == "category":
        if keyword:
            params["category_name"] = keyword
        keyword = keyword or "根类目"
        params["max_depth"] = str(
            st.number_input("下钻层数", 1, 10, int(saved.get("max_depth", 3)))
        )
    elif stage in ("competitor", "review"):
        asins = (
            keyword
            if stage == "review"
            else st.text_input("指定竞品 ASIN（选填，最多 20 个）", saved.get("asins", ""))
        )
        if asins.strip():
            params["asins"] = ",".join(
                dict.fromkeys(a.upper() for a in re.split(r"[,，\s]+", asins.strip()) if a)
            )
            keyword = keyword or params["asins"]
        if stage == "review":
            params["max_reviews"] = str(
                st.number_input("最多分析评论数", 1, 500, int(saved.get("max_reviews", 100)))
            )
    elif stage == "keyword":
        params["max_keywords"] = str(
            st.number_input("最多返回关键词数", 1, 100, int(saved.get("max_keywords", 20)))
        )
    elif stage == "supplier":
        a, b, c = st.columns(3)
        platforms = ["1688,Alibaba", "1688", "Alibaba"]
        params["platforms"] = a.selectbox(
            "寻源平台",
            platforms,
            index=platforms.index(saved.get("platforms", platforms[0])),
            format_func=lambda x: x.replace(",", " / "),
        )
        params["currency"] = b.selectbox(
            "报价币种", ["USD", "CNY"], index=int(saved.get("currency") == "CNY")
        )
        moq = c.number_input(
            "可接受的最高起订量",
            1,
            10000000,
            value=int(saved["max_moq"]) if "max_moq" in saved else None,
        )
        if moq:
            params["max_moq"] = str(moq)
        low, high = st.columns(2)
        for param_key, value in (
            ("min_price", low.text_input("最低单价（选填）", saved.get("min_price", ""))),
            ("max_price", high.text_input("最高单价（选填）", saved.get("max_price", ""))),
        ):
            if value.strip():
                params[param_key] = value.strip()
    elif stage == "score":
        st.caption("按五项依据分别填写 0–100 分。分数越高越有利，五项填齐后再计算综合分。")
        for column, (param_key, title), weight in zip(
            st.columns(5), _DIMENSIONS.items(), (30, 15, 25, 20, 10), strict=True
        ):
            score = column.number_input(
                f"{title}（{weight}%）",
                0,
                100,
                value=int(saved[param_key]) if param_key in saved else None,
            )
            if score is not None:
                params[param_key] = str(score)
    return keyword, market, params


def _single_research(
    client: WorkbenchApiClient, session: _ResearchSession, stage: str, busy: bool
) -> None:
    label = RESEARCH_STAGE_NAMES[stage]
    defaults = _ResearchDefaults() if stage == "score" else _access(client, st, single=True)
    if defaults is None:
        return
    with (
        panel("research_tool", label, defaults.note("只运行当前工具")),
        st.form("single_" + stage, border=False, enter_to_submit=False),
    ):
        keyword, market, params = _single_inputs(stage, client.offline)
        submit = st.form_submit_button("开始" + label, type="primary", disabled=busy)
    if submit and not busy:
        if not keyword:
            st.warning("请先填写商品关键词或 ASIN。")
            return
        if not _research_inputs_allowed(keyword, params, client.offline):
            st.warning("请移除个人信息后再调研。")
            return
        try:
            ResearchToolSelection.model_validate(
                {"stage": stage, "marketplace": market, "params": params}
            )
        except ValueError:
            st.warning(
                {
                    "trend": "请填写有效时间范围，例如 12m。",
                    "score": "请补齐五项评分。",
                    "supplier": "请核对价格区间与起订量。",
                }.get(stage, "请核对 ASIN 和分析参数。")
            )
            return
        task = session.start(
            client, keyword, False, market, "", {"tool": stage, **params}, defaults.quota, False
        )
        st.session_state["rs_detail"] = task.record_id
        remember("已提交" + label)
        st.session_state["jc_target"] = "调研记录与报告"
        st.rerun()
    if busy and session.task:
        _pending(session.task, link=True)
    elif client.offline:
        st.caption("离线示例数据，仅供核对。")


_TOOL_GROUPS = {
    "市场与趋势": ("市场概览", "趋势分析", "类目穿透"),
    "竞品与评论": ("竞品分析", "评论分析", "关键词研究"),
    "利润与寻源": ("单品利润测算", "供应商寻源", "综合评分"),
}
_TOOL_GROUP = {tool: group for group, tools in _TOOL_GROUPS.items() for tool in tools}


def _tool_selector(ui: ModuleType) -> str:
    state = ui.session_state
    target = state.get("jc_target")
    targeted = target in _TOOL_GROUP
    if targeted:
        state["rs_tool"] = state.pop("jc_target")
    current = state.get("rs_tool")
    sync = targeted or state.get("_rs_synced_tool") != current

    def selection_default(key: str, value: str) -> str | None:
        # Let Streamlit initialize new widgets. Restore existing ones before rendering.
        if key not in state:
            return value
        if sync or state[key] is None:
            state[key] = value
        return None

    group = _TOOL_GROUP.get(current, "市场与趋势")
    chosen = (
        ui.segmented_control(
            "调研方向",
            list(_TOOL_GROUPS),
            key="rs_tool_group",
            default=selection_default("rs_tool_group", group),
        )
        or group
    )
    tools = _TOOL_GROUPS[chosen]
    default = current if current in tools else tools[0]
    key = f"rs_tool_pick_{chosen}"
    tool = (
        ui.segmented_control("调研工具", tools, key=key, default=selection_default(key, default))
        or default
    )
    state["rs_tool"] = tool
    state["_rs_synced_tool"] = tool
    return tool


def research(
    client: WorkbenchApiClient, ui: ModuleType = st, *, archive: History | None = None
) -> None:
    session: _ResearchSession = ui.session_state.setdefault(_SESSION, _ResearchSession())
    # A live Streamlit session may still have the previous class and its old retention policy.
    if not isinstance(session, _ResearchSession):
        session = ui.session_state[_SESSION] = _ResearchSession(
            task=session.task,
            lock=session.lock,
            history=[item for item in session.history if not _is_question(item)],
        )
    session.archive = archive
    section = active_section() or "选品问答"
    if section != "选品问答":
        clear_question(ui)
    if section == "调研记录与报告":
        _records(session, client)
        return
    ui.session_state.pop("rs_detail", None)
    if section == "单项调研":
        section = _tool_selector(ui)
    elif section in _TOOL_GROUP:
        ui.session_state["rs_tool"] = section
    if section == "单品利润测算":
        _calculator(client, session)
        return
    quick = section == "选品问答"
    task = session.task
    busy = task is not None and not task.done.is_set()
    for stage, label in RESEARCH_STAGE_NAMES.items():
        if section == label:
            _single_research(client, session, stage, busy)
            return
    defaults = _access(client, ui)
    if defaults is None:
        return
    if task and busy and (not _is_question(task) or not quick):
        _pending(task, link=True)
    if quick:
        _quick_research(client, session, busy, defaults)
    else:
        _full_research(client, session, busy, defaults)
