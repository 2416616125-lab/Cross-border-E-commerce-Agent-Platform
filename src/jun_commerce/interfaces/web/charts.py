"""Plotly views of server-calculated metrics."""

from collections.abc import Mapping, Sequence
from decimal import Decimal

import plotly.graph_objects as go  # type: ignore[import-untyped]

from jun_commerce.domain.product_research.models import PIPELINE_STAGE_ORDER


def build_profit_bridge_waterfall(bridge_payload: Mapping[str, object]) -> go.Figure:
    labels = ["净实收"]
    amounts = [Decimal(str(bridge_payload["net_sales"]))]
    measures = ["absolute"]
    scope = bridge_payload["deduction_scope"]
    if not isinstance(scope, Mapping):
        raise ValueError("缺少扣费范围表")
    for row in scope["items"]:
        # Net sales already reflect the discount and refund.
        if row["item_name"] in ("discount", "refund") or row["status"] != "included":
            continue
        if row["amount"] is not None:
            labels.append(row["item_name"])
            amounts.append(-Decimal(str(row["amount"])))
            measures.append("relative")
    profit = bridge_payload["contribution_profit"]
    if profit is not None:
        labels.append("贡献利润")
        amounts.append(Decimal(str(profit)))
        measures.append("absolute")
    fig = go.Figure(
        go.Waterfall(
            x=labels,
            y=amounts,
            measure=measures,
            text=[str(v) for v in amounts],
            textposition="auto",
            name="利润桥",
        )
    )
    if profit is None:
        fig.add_annotation(
            text="贡献利润待核定", xref="paper", yref="paper", x=1, y=1, showarrow=False
        )
    fig.update_layout(yaxis_title=str(bridge_payload["currency"]))
    return fig


def build_ads_funnel_bar(groups: Sequence[Mapping[str, object]]) -> go.Figure:
    labels = [f"{g['currency']} · {g['attribution_window_days']} 天" for g in groups]
    fig = go.Figure()
    for key, name in (("spend", "广告花费"), ("attributed_sales", "归因销售")):
        fig.add_bar(name=name, x=labels, y=[Decimal(str(g[key])) for g in groups])
    fig.update_layout(barmode="group", yaxis_title="金额（各组原币）")
    return fig


def build_research_stages_chart(stages: Sequence[Mapping[str, object]]) -> go.Figure:
    statuses = {str(row["stage"]): str(row.get("status", "完成")) for row in stages}
    names = [stage.value for stage in PIPELINE_STAGE_ORDER]
    values = [statuses.get(name, "跳过") for name in names]
    colors = {"完成": "#087f71", "早停": "#bf6200", "运行中": "#2364aa", "失败": "#bb3045"}
    fig = go.Figure(
        go.Bar(
            x=[1] * len(names),
            y=names,
            orientation="h",
            text=values,
            marker_color=[colors.get(v, "#dae2eb") for v in values],
            textposition="inside",
            hovertemplate="%{y} · %{text}<extra></extra>",
            name="调研进度",
        )
    )
    fig.update_layout(xaxis_visible=False, yaxis_autorange="reversed", height=360)
    return fig


def build_competitor_price_chart(competitors: Sequence[Mapping[str, object]]) -> go.Figure:
    asins: list[str] = []
    prices: list[Decimal] = []
    currency = ""
    for item in competitors:
        price = item.get("price")
        if not isinstance(price, Mapping) or price.get("cents") is None:
            continue
        currency = str(price["currency"])
        asins.append(str(item["asin"]))
        prices.append(Decimal(str(price["cents"])).scaleb(-2))
    fig = go.Figure()
    if prices:
        fig.add_bar(x=asins, y=prices, name="竞品价格", marker_color="#087f71")
        fig.update_layout(title="竞品价格对比", yaxis_title=currency)
    return fig


def build_trend_series_chart(points: Sequence[Mapping[str, object]]) -> go.Figure:
    fig = go.Figure()
    if points:
        fig.add_scatter(
            x=[point["label"] for point in points],
            y=[Decimal(str(point["value"])) for point in points],
            mode="lines+markers",
            name="搜索热度",
        )
        fig.update_layout(title="搜索趋势", yaxis_title="搜索热度")
    return fig


def build_review_sentiment_chart(review_data: Mapping[str, object]) -> go.Figure:
    fig = go.Figure()
    ratios = [review_data.get(f"{key}_ratio") for key in ("positive", "neutral", "negative")]
    if None not in ratios:
        fig.add_pie(
            labels=["正面", "中性", "负面"],
            values=[Decimal(str(value)) for value in ratios],
            marker_colors=["#087f71", "#91a3b0", "#bb3045"],
            hole=0.4,
            sort=False,
        )
        fig.update_layout(title="评论情感分布")
    return fig


def build_composite_score_radar(score_data: Mapping[str, object]) -> go.Figure:
    fig = go.Figure()
    scores = score_data.get("dimension_scores")
    keys = ("demand", "trend", "competition", "profit", "supply_chain")
    if isinstance(scores, Mapping) and all(scores.get(key) is not None for key in keys):
        fig.add_trace(
            go.Scatterpolar(
                theta=["需求", "趋势", "竞争", "利润", "供应链"],
                r=[Decimal(str(scores[key])) for key in keys],
                fill="toself",
                name="维度得分",
            )
        )
        fig.update_layout(title="五维综合评分", polar_radialaxis_range=[0, 100])
    return fig


def _number(value: object) -> Decimal | None:
    try:
        number = Decimal(str(value))
    except ArithmeticError:
        return None
    return number if number.is_finite() else None


def build_profit_sensitivity_chart(scenarios: Sequence[Mapping[str, object]] | None) -> go.Figure:
    fig = go.Figure()
    if scenarios:
        for key, label in (("baseline_profit", "基准利润"), ("adjusted_profit", "调整后利润")):
            fig.add_bar(
                name=label,
                x=[str(row.get("factor", "")) for row in scenarios],
                y=[_number(row.get(key)) for row in scenarios],
            )
        fig.update_layout(barmode="group", title="利润敏感性")
    return fig


def build_returns_four_metrics_chart(summary: Mapping[str, object] | None) -> go.Figure:
    fig = go.Figure()
    if summary:
        rate = summary.get("return_rate")
        if isinstance(rate, Mapping):
            rate = rate.get("return_rate")
        values = [
            _number(value)
            for value in (
                rate,
                summary.get("refund_rate"),
                summary.get("restock_rate"),
                summary.get("defect_rate", summary.get("quality_rate")),
            )
        ]
        labels = ["退货率", "退款率", "回补率", "缺陷率"]
        fig.add_bar(x=labels, y=values)
        for label, value in zip(labels, values, strict=True):
            fig.add_annotation(
                x=label,
                y=value if value is not None else 0,
                text="N/A" if value is None else f"{value:.2%}",
                showarrow=False,
                yshift=12,
            )
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    return fig


def build_supply_audit_chart(dashboard: Mapping[str, object] | None) -> go.Figure:
    fig = go.Figure()
    if not dashboard:
        return fig
    for key, title in (
        ("by_outcome", "裁决"),
        ("by_risk_level", "风险等级"),
        ("by_policy_version", "策略版本"),
    ):
        counts = dashboard.get(key)
        if isinstance(counts, Mapping) and counts:
            fig.add_bar(name=title, x=list(counts), y=[_number(v) for v in counts.values()])
    return fig
