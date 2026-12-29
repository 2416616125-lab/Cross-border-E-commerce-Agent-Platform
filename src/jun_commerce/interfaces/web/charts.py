"""Plotly views of server-calculated metrics."""

from collections.abc import Mapping, Sequence
from decimal import Decimal

import plotly.graph_objects as go  # type: ignore[import-untyped]

from jun_commerce.domain.product_research.models import PIPELINE_STAGE_ORDER
from jun_commerce.interfaces.web.labels import option


def _styled(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=["#1677ff", "#77adff", "#ff9850", "#37b897"],
        font=dict(family="PingFang SC, Microsoft YaHei, sans-serif", color="#475467", size=13),
        legend=dict(orientation="h", y=1.03, x=0),
        margin=dict(l=20, r=20, t=56 if fig.layout.title.text else 36, b=24),
        height=fig.layout.height or 340,
        hoverlabel=dict(
            bgcolor="#ffffff", bordercolor="#d4dae4", font=dict(color="#171b23", size=13)
        ),
    )
    fig.update_xaxes(automargin=True, showgrid=False)
    fig.update_yaxes(automargin=True, gridcolor="#eef2f7")
    return fig


def _stock_field(item: object, name: str) -> object:
    return item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)


def build_inventory_comparison_chart(items: Sequence[object]) -> go.Figure:
    axes = {
        "on_hand": "本地可售",
        "fba": "平台可售",
        "reserved": "预留库存",
        "unavailable": "不可用库存",
        "in_transit": "确认在途",
    }
    fig = _styled(go.Figure())
    for item in items:
        sku = _stock_field(item, "sku")
        if (
            not sku
            or _stock_field(item, "stop_reason")
            or _stock_field(item, "status") == "stopped"
        ):
            continue
        values = [_stock_field(item, field) for field in axes]
        if any(type(value) is not int or value < 0 for value in values):
            continue
        fig.add_scatterpolar(
            name=str(sku),
            theta=list(axes.values()),
            r=values,
            mode="lines+markers",
            fill="toself",
            hovertemplate="%{theta}: %{r:,} 件<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(rangemode="tozero", gridcolor="#eef2f7", tickformat=",d"),
            angularaxis=dict(rotation=90, direction="clockwise", gridcolor="#eef2f7"),
        ),
        margin=dict(l=64, r=64, t=48, b=32),
        legend=dict(y=1.18),
    )
    return fig


def build_profit_bridge_waterfall(bridge_payload: Mapping[str, object]) -> go.Figure:
    labels = ["净销售"]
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
            labels.append(option(row["item_name"]))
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
            textposition="outside",
            name="利润桥",
            decreasing_marker_color="#ff9850",
            increasing_marker_color="#3184ff",
            totals_marker_color="#3184ff",
            connector_line=dict(color="#9cabc2", dash="dot", width=1),
            hovertemplate="%{x}　%{text}<extra></extra>",
            cliponaxis=False,
        )
    )
    if profit is None:
        fig.add_annotation(
            text="贡献利润待核定", xref="paper", yref="paper", x=1, y=1, showarrow=False
        )
    fig.update_layout(waterfallgap=0.3, yaxis_title=str(bridge_payload["currency"]), height=313)
    return _styled(fig)


def build_ads_funnel_bar(groups: Sequence[Mapping[str, object]]) -> go.Figure:
    labels = [f"{g['currency']} · {g['attribution_window_days']} 天" for g in groups]
    fig = go.Figure()
    for key, name in (("spend", "广告花费"), ("attributed_sales", "归因销售")):
        fig.add_bar(name=name, x=labels, y=[Decimal(str(g[key])) for g in groups])
    fig.update_layout(barmode="group", yaxis_title="金额（各组原币）")
    return _styled(fig)


RESEARCH_STAGE_NAMES = {
    "market_overview": "市场概览",
    "trend": "趋势分析",
    "category": "类目穿透",
    "competitor": "竞品分析",
    "review": "评论分析",
    "keyword": "关键词研究",
    "profit": "利润测算",
    "supplier": "供应商寻源",
    "score": "综合评分",
}


def build_research_stages_chart(stages: Sequence[Mapping[str, object]]) -> go.Figure:
    statuses = {str(row["stage"]): str(row.get("status", "完成")) for row in stages}
    names = [stage.value for stage in PIPELINE_STAGE_ORDER]
    values = [statuses.get(name, "跳过") for name in names]
    colors = {"完成": "#1677ff", "跳过": "#687585", "运行中": "#58a3ff", "失败": "#bb3045"}
    fig = go.Figure(
        go.Bar(
            x=[1] * len(names),
            y=[RESEARCH_STAGE_NAMES[name] for name in names],
            orientation="h",
            text=values,
            marker_color=[colors.get(v, "#a55b07") for v in values],
            textposition="inside",
            insidetextanchor="start",
            textfont_color="white",
            hovertemplate="%{y} · %{text}<extra></extra>",
            name="调研进度",
        )
    )
    fig.update_layout(
        xaxis_visible=False,
        yaxis_autorange="reversed",
        height=320,
        margin=dict(l=8, r=8, t=8, b=8),
    )
    return _styled(fig)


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
        fig.add_bar(x=asins, y=prices, name="竞品价格", marker_color="#1677ff")
        fig.update_layout(title="竞品价格对比", yaxis_title=currency)
    return _styled(fig)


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
    return _styled(fig)


def build_review_sentiment_chart(review_data: Mapping[str, object]) -> go.Figure:
    fig = go.Figure()
    ratios = [review_data.get(f"{key}_ratio") for key in ("positive", "neutral", "negative")]
    if None not in ratios:
        fig.add_pie(
            labels=["正面", "中性", "负面"],
            values=[Decimal(str(value)) for value in ratios],
            marker_colors=["#1677ff", "#91a3b0", "#bb3045"],
            hole=0.4,
            sort=False,
        )
        fig.update_layout(title="评论情感分布")
    return _styled(fig)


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
    return _styled(fig)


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
                x=[option(str(row.get("factor", ""))) for row in scenarios],
                y=[_number(row.get(key)) for row in scenarios],
            )
        fig.update_layout(barmode="group", title="利润敏感性")
    return _styled(fig)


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
    return _styled(fig)


def build_supply_audit_chart(dashboard: Mapping[str, object] | None) -> go.Figure:
    fig = go.Figure()
    if not dashboard:
        return _styled(fig)
    for key, title in (
        ("by_outcome", "裁决"),
        ("by_risk_level", "风险等级"),
        ("by_policy_version", "策略版本"),
    ):
        counts = dashboard.get(key)
        if isinstance(counts, Mapping) and counts:
            fig.add_bar(name=title, x=list(counts), y=[_number(v) for v in counts.values()])
    return _styled(fig)


def build_ad_trend(rows: Sequence[Mapping[str, object]]) -> go.Figure:
    fig = go.Figure()
    for field, label, color in (("spend", "花费", "#f5943e"), ("sales", "归因销售", "#1677ff")):
        fig.add_trace(
            go.Scatter(
                x=[r["label"] for r in rows],
                y=[Decimal(str(r[field])) / 100 for r in rows],
                mode="lines+markers",
                name=label,
                line={"color": color},
                hovertemplate="%{y:,.2f}",
            )
        )
    fig.update_layout(height=264, hovermode="x unified")
    return _styled(fig)


def build_profit_change(previous: int, changes: Mapping[str, int], current: int) -> go.Figure:
    labels = ["上期利润", "净销售", "商品成本", "平台与履约", "广告费", "本期利润"]
    values = [previous, *(changes[k] for k in ("net", "cost", "fees", "ad")), current]
    fig = go.Figure(
        go.Waterfall(
            x=labels,
            measure=["absolute", *["relative"] * 4, "total"],
            y=[n / 100 for n in values],
            text=[
                format(Decimal(n) / 100, ",.2f" if i in (0, 5) else "+,.2f").removesuffix(".00")
                for i, n in enumerate(values)
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}　%{text}<extra></extra>",
            decreasing={"marker": {"color": "#e25855"}},
            increasing={"marker": {"color": "#12a582"}},
            totals={"marker": {"color": "#2476ee"}},
            connector={"line": {"color": "#bdc9dc", "dash": "dot"}},
        )
    )
    fig.update_layout(height=280, showlegend=False, waterfallgap=0.35)
    return _styled(fig)
