from collections.abc import Mapping
from types import ModuleType

import streamlit as st

from jun_commerce.interfaces.api.schemas import (
    ProductResearchChatRequest,
    ProductResearchChatResponse,
)
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.charts import (
    build_competitor_price_chart,
    build_composite_score_radar,
    build_research_stages_chart,
    build_review_sentiment_chart,
    build_trend_series_chart,
)


def _research_chart(ui: ModuleType, data: object) -> None:
    if not isinstance(data, Mapping):
        return
    if "competitors" in data:
        fig = build_competitor_price_chart(data["competitors"])
    elif "trend_data" in data:
        fig = build_trend_series_chart(data["trend_data"])
    elif "positive_ratio" in data:
        fig = build_review_sentiment_chart(data)
    elif "dimension_scores" in data:
        fig = build_composite_score_radar(data)
    else:
        return
    if fig.data:
        ui.plotly_chart(fig)


def _research_chat(client: WorkbenchApiClient, query: str) -> ProductResearchChatResponse:
    # 使用完整响应契约，避免精简的 Chat 类型过滤阶段数据。
    return client._request(
        "/api/v1/product-research/chat",
        ProductResearchChatResponse,
        ProductResearchChatRequest(query=query),
    )


def synchronous(client: WorkbenchApiClient, ui: ModuleType) -> None:
    query = ui.chat_input("例如：无线鼠标 完整调研")
    if not query:
        return
    ui.chat_message("user").text(query)
    with ui.chat_message("assistant"):
        with ui.spinner("正在调研…"):
            chat = _research_chat(client, query)
        ui.caption(f"{chat.intent} · {chat.mode}")
        stop = chat.early_stop_reason
        if stop:
            ui.warning(f"提前停止 · {stop}")
        if stages := chat.pipeline_stage_results:
            labels = {"completed": "完成", "failed": "失败", "skipped": "跳过"}
            ui.plotly_chart(
                build_research_stages_chart(
                    [
                        {"stage": row["stage"], "status": labels[str(row["status"])]}
                        for row in stages
                    ]
                )
            )
            for row in stages:
                if row["status"] == "completed" and row["stage"] in (
                    "trend",
                    "competitor",
                    "review",
                    "score",
                ):
                    data = row["data"]
                    if row["stage"] == "review" and isinstance(data, Mapping):
                        data = data.get("analysis", data)
                    _research_chart(ui, data)
        if tool := chat.tool_result:
            ui.text(f"来源 {tool['source']} · 置信度 {tool['confidence']}")
            _research_chart(ui, tool.get("data"))
            ui.json(tool)
        else:
            ui.markdown(chat.report_markdown or chat.answer)


def research(client: WorkbenchApiClient, ui: ModuleType = st) -> None:
    sync, live = ui.tabs(["同步对话与九阶段分析", "流式调研进度"])
    with sync:
        synchronous(client, ui)
    with live, ui.form("stream"):
        keyword = ui.text_input("调研关键词")
        market = ui.text_input("站点", "US")
        timeframe = ui.text_input("时间范围", placeholder="16m")
        if ui.form_submit_button("开始流式调研"):
            progress = ui.progress(0)

            def display(event: dict[str, object]) -> None:
                data = event["data"]
                if not isinstance(data, dict):
                    return
                if event["event"] == "stage":
                    progress.progress(int(data["index"]) / 9, text=str(data["stage"]))
                    ui.text(f"{data['index']} · {data['stage']}")
                elif event["event"] == "complete":
                    if data.get("early_stop"):
                        ui.warning(f"提前停止 · {data.get('early_stop_reason')}")
                    ui.text(data.get("report_markdown", ""))
                else:
                    ui.error("调研中断")

            client.research_pipeline_stream(keyword, market, timeframe or None, on_event=display)
