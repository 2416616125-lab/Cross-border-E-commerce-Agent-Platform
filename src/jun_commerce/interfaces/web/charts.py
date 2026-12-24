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
