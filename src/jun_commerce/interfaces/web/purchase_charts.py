"""Interactive purchase analysis. Units never mix currencies, batches and SKU counts."""

from collections import Counter
from collections.abc import Mapping
from decimal import Decimal
from html import escape
from typing import Any

import plotly.graph_objects as go  # type: ignore[import-untyped]
import streamlit as st

from jun_commerce.interfaces.api.schemas import StockPreview
from jun_commerce.interfaces.web.charts import _styled
from jun_commerce.interfaces.web.presentation import numbers, panel
from jun_commerce.interfaces.web.view_home import cover

_BLUE = "#1677ff"
_GREEN = "#16a68d"
_GOLD = "#eb982e"
_RED = "#e45c53"
_GREY = "#98a6ba"
_COVERAGE = {
    "不足 7 天": _RED,
    "7 至不足 15 天": _GOLD,
    "15 至不足 30 天": _BLUE,
    "30 天及以上": _GREEN,
    "暂无销量": _GREY,
    "待核实": "#8561cc",
}
_PROGRESS = {
    "draft": _GREY,
    "submitted": "#6f9fea",
    "withdrawn": "#c7d1e1",
    "pending_approval": _GOLD,
    "approved": _BLUE,
    "scheduled": "#545ed7",
    "arrived": _GREEN,
    "rejected": _RED,
    "failed": "#af3741",
}


def _coverage(item: StockPreview) -> str:
    days = cover(item)
    if days is None:
        return "暂无销量" if item.daily_avg == 0 and not item.stop_reason else "待核实"
    if days < 7:
        return "不足 7 天"
    if days < 15:
        return "7 至不足 15 天"
    return "15 至不足 30 天" if days < 30 else "30 天及以上"


def _ring(counts: Counter[str], colors: Mapping[str, str], unit: str) -> go.Figure:
    labels = [label for label in colors if counts[label]]
    chart = go.Figure(
        go.Pie(
            labels=labels,
            values=[counts[label] for label in labels],
            sort=False,
            hole=0.68,
            direction="clockwise",
            marker=dict(
                colors=[colors[label] for label in labels], line=dict(width=2, color="white")
            ),
            textinfo="value",
            textposition="inside",
            insidetextorientation="horizontal",
            textfont=dict(size=13, color="white"),
            hovertemplate="%{label}<br>%{value} " + unit + " · %{percent}<extra></extra>",
        )
    )
    chart.add_annotation(
        text=f"<b>{sum(counts.values()):,}</b><br>{unit}",
        showarrow=False,
        font=dict(size=18, color="#172b46"),
        x=0.5,
        y=0.5,
    )
    return _styled(chart).update_layout(
        transition_duration=180,
        height=315,
        margin=dict(t=12, l=8, r=8, b=8),
        legend=dict(
            y=-0.06,
            yanchor="top",
            x=0.5,
            xanchor="center",
            font_size=12,
            itemclick=False,
            itemdoubleclick=False,
        ),
    )


def _ranking(rows: list[StockPreview], metric: str, top: int) -> go.Figure | None:
    days = metric == "可售天数"
    values = []
    for item in rows:
        value = (
            cover(item)
            if days
            else (item.open_purchase_qty if metric == "采购中" else item.suggested_qty)
        )
        if value is not None and (days or value > 0):
            values.append((item, value))
    if not values:
        return None
    pairs = sorted(values, key=lambda pair: pair[1], reverse=not days)[:top]
    unit = "天" if days else "件"
    chart = go.Figure(
        go.Bar(
            x=[float(value) for _, value in pairs],
            y=[escape(item.sku) for item, _ in pairs],
            customdata=[
                [escape(item.product_name or item.sku), _coverage(item)] for item, _ in pairs
            ],
            orientation="h",
            marker_color=[_COVERAGE[_coverage(item)] for item, _ in pairs],
            text=[f"{value:,.1f}" if days else f"{value:,}" for _, value in pairs],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{customdata[0]}<br>%{y} · %{customdata[1]}<br>"
            + metric
            + " %{text} "
            + unit
            + "<extra></extra>",
        )
    )
    _styled(chart).update_layout(
        transition_duration=180,
        height=max(315, len(pairs) * 30),
        margin=dict(t=8, b=8, l=4, r=45),
        bargap=0.42,
        xaxis=dict(
            title=metric + "（" + unit + "）",
            rangemode="tozero",
            showgrid=True,
            gridcolor="#eef2f7",
        ),
        yaxis=dict(type="category", autorange="reversed", showgrid=False, tickfont_size=12),
    )
    return chart


def stock_analysis(items: list[StockPreview]) -> None:
    if not items:
        return
    with panel(
        "stock_analysis",
        "库存与补货优先级",
        "、".join(dict.fromkeys(i.stock_source for i in items)),
    ):
        a, b, c = st.columns([2, 1.35, 1.2])
        query = (
            a.text_input(
                "筛选商品", placeholder="商品名称或 SKU", icon=":material/search:", key="rank_query"
            )
            .strip()
            .casefold()
        )
        metric = b.selectbox("排行指标", ["建议补货", "可售天数", "采购中"], key="rank_metric")
        top = c.selectbox(
            "显示数量", [8, 15, 30], format_func=lambda n: f"前 {n} 款", key="rank_limit"
        )
        selected = [i for i in items if query in (i.sku + " " + i.product_name).casefold()]
        if not selected:
            st.caption("没有匹配的商品，请调整搜索词。")
            return
        counts = Counter(_coverage(i) for i in selected)
        valid = [i for i in selected if i.suggested_qty is not None and not i.stop_reason]
        st.html(
            numbers(
                [
                    ("可售不足 7 天", f"{counts['不足 7 天']:,} 款"),
                    (
                        "需补货商品",
                        f"{sum(bool(i.suggested_qty) for i in valid):,} 款" if valid else None,
                    ),
                    (
                        "建议补货",
                        f"{sum(i.suggested_qty or 0 for i in valid):,} 件" if valid else None,
                    ),
                    ("采购中", f"{sum(i.open_purchase_qty for i in selected):,} 件"),
                ],
                accent=2,
            )
        )
        left, right = st.columns([1.1, 1.8])
        with left:
            st.markdown("**库存可售天数分布**")
            st.plotly_chart(_ring(counts, _COVERAGE, "款商品"), theme=None, key="coverage_ring")
        with right:
            st.markdown("**" + metric + ("最短" if metric == "可售天数" else "最多") + "的商品**")
            ranking = _ranking(selected, metric, top)
            if ranking is None:
                st.caption(f"所选商品当前没有可排行的{metric}数据。")
            else:
                st.plotly_chart(ranking, theme=None, key="stock_ranking")
        earliest, latest = min(i.as_of for i in selected), max(i.as_of for i in selected)
        dates = str(earliest) if earliest == latest else f"{earliest} 至 {latest}"
        st.caption(f"库存日期 {dates}　·　颜色按可售天数分组，建议量已考虑采购中数量。")


def batch_analysis(plans: list[dict[str, Any]], states: dict[str, str]) -> None:
    lines = [line for p in plans for line in p["lines"]]
    if not lines:
        return
    counts = Counter(states[r["status"]] for r in lines)
    left, right = st.columns([1.1, 1.8])
    with left:
        st.markdown("**采购批次进度**")
        colors = {states[k]: v for k, v in _PROGRESS.items()}
        st.plotly_chart(_ring(counts, colors, "批次"), theme=None, key="batch_ring")
    with right:
        st.markdown("**按计划下单日统计金额**")
        active = [
            r for r in lines if r["status"] not in {"draft", "withdrawn", "failed", "rejected"}
        ]
        currencies = sorted({r["unit_price"]["currency"] for r in active})
        if not currencies:
            st.caption("所选计划中暂无有效提交金额。")
            return
        currency = (
            st.selectbox("金额币种", currencies, key="chart_currency")
            if len(currencies) > 1
            else currencies[0]
        )
        totals: Counter[tuple[str, str]] = Counter()
        for row in active:
            if row["unit_price"]["currency"] == currency:
                totals[row["status"], row["order_date"]] += (
                    row["order_qty"] * row["unit_price"]["cents"]
                )
        dates = sorted({day for _, day in totals})
        chart = go.Figure()
        for state, color in _PROGRESS.items():
            if any((state, d) in totals for d in dates):
                chart.add_bar(
                    x=dates,
                    y=[Decimal(totals[state, d]) / 100 for d in dates],
                    name=states[state],
                    marker_color=color,
                    hovertemplate="%{x}<br>%{fullData.name} · "
                    + currency
                    + " %{y:,.2f}<extra></extra>",
                )
        chart.update_layout(
            transition_duration=180,
            barmode="stack",
            height=285,
            xaxis_type="category",
            yaxis_title=currency,
            bargap=0.45,
        )
        st.plotly_chart(_styled(chart), theme=None, key="purchase_dates")
        st.caption("计划金额按批次状态拆分，不计草稿、撤回、驳回及执行失败的批次。")
