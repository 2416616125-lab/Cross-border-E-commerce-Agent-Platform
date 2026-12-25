from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared.money import Money

from .models import (
    PIPELINE_STAGE_ORDER,
    CategoryNode,
    CategoryTreeAnalysis,
    CompetitorAnalysis,
    CompositeScoreAnalysis,
    EarlyStopDecision,
    KeywordResearchAnalysis,
    MarketOverview,
    Marketplace,
    PipelineStage,
    ProfitBreakdown,
    ReviewAnalysis,
    SnapshotLimit,
    SupplierSourcingAnalysis,
    ToolResult,
    TrendAnalysis,
    _renderable_integer,
    _SetSnapshot,
)

Results = Mapping[PipelineStage, ToolResult[object]]
_ZH = (
    "市场概览",
    "趋势分析",
    "类目穿透",
    "竞品分析",
    "评论洞察",
    "关键词策略",
    "利润测算",
    "供应商信息",
    "综合评分与建议",
)
_EN = (
    "Market Overview",
    "Trend Analysis",
    "Category Analysis",
    "Competitor Analysis",
    "Review Insights",
    "Keyword Strategy",
    "Profit Analysis",
    "Supplier Information",
    "Overall Score and Recommendations",
)


def _timestamp(value: datetime) -> str:
    """保留无时区或超出 UTC 可表示范围的原始时间。"""
    try:
        if value.utcoffset() is not None:
            return value.astimezone(UTC).isoformat()
    except OverflowError:
        return value.isoformat()
    return value.isoformat()


def _plain(value: object, seen: frozenset[int] = frozenset(), *, strict: bool = False) -> object:
    if id(value) in seen:
        value = SnapshotLimit.CIRCULAR
    elif len(seen) >= 16:
        value = SnapshotLimit.TRUNCATED
    if isinstance(value, SnapshotLimit):
        if strict and value is not SnapshotLimit.UNSUPPORTED:
            raise ValueError("unsafe report structure")
        return value.value
    if isinstance(value, Money):
        return f"{value.to_display_str()} {value.currency}"
    if isinstance(value, datetime):
        return _timestamp(value)

    def child(item: object) -> object:
        return _plain(item, seen | {id(value)}, strict=strict)

    if isinstance(value, Enum):
        return child(value.value)
    if isinstance(value, Mapping):
        entries = [(child(k), type(k).__name__, child(v)) for k, v in value.items()]
        if len({str(key) for key, _, _ in entries}) != len(entries):
            return [{"key": key, "key_type": kind, "value": item} for key, kind, item in entries]
        return {str(key): item for key, _, item in entries}
    if isinstance(value, _SetSnapshot):
        return sorted((child(item) for item in value.members), key=repr)
    if isinstance(value, (set, frozenset)):
        return sorted((child(item) for item in value), key=repr)
    if isinstance(value, (tuple, list)):
        return [child(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: child(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, int) and not isinstance(value, bool):
        return value if _renderable_integer(value) else SnapshotLimit.UNSUPPORTED.value
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (Decimal, float)):
        return str(value)
    return "[unsupported]"


def build_report_fallback_payload(
    keyword: str,
    marketplace: Marketplace,
    stage_results: Results,
    *,
    early_stop: EarlyStopDecision | None = None,
    error: str | None = None,
    language: str = "zh",
) -> dict[str, object]:
    stages = _plain(stage_results)
    stop = _plain(early_stop)
    if language == "en":
        if early_stop and isinstance(stop, dict):
            stop["message"], stop["recommendation"] = _english_stop(early_stop, stage_results)
        if isinstance(stages, dict):
            for stage, result in stages.items():
                if not isinstance(result, dict):
                    continue
                for key in ("evidence", "error"):
                    value = result.get(key)
                    if isinstance(value, str):
                        result[key] = _english_evidence(value)
                data = result.get("data")
                if stage in {"market_overview", "trend", "profit"} and isinstance(data, dict):
                    note = data.get("note")
                    if isinstance(note, str):
                        data["note"] = _english_evidence(note)
    return {
        "keyword": keyword,
        "marketplace": marketplace.value,
        "stage_results": stages,
        "early_stop": stop,
        "error": error,
    }


def _cell(value: object) -> str:
    text = " ".join(str(value).splitlines()).strip()
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\\", "&#92;")
        .replace("|", "\\|")
        .replace("`", "&#96;")
        .replace("~", "&#126;")
        .replace("[", "&#91;")
        .replace("]", "&#93;")
    )
    # 用字符实体保留标记的字面显示，避免段落被解析成标题、分隔线或列表。
    prefix = re.match(r"^(?:#|[-*+_](?=[\s*_-]|$)|\d{1,9}[.)](?=\s|$))", escaped)
    if prefix:
        pos = prefix.end() - 1
        return escaped[:pos] + f"&#{ord(escaped[pos])};" + escaped[pos + 1 :]
    return escaped


def _describe(data: object, en: bool) -> str:
    missing = "Unknown/missing (not zero)" if en else "未知/缺失（未按 0 处理）"

    def show(value: object) -> str:
        return str(_plain(value, strict=True)) if value is not None else missing

    if isinstance(data, CategoryTreeAnalysis):

        def branch(node: CategoryNode) -> str:
            size = "size" if en else "规模"
            label = (
                f"{node.name} ({node.node_id}, BSR {node.bsr_baseline}, "
                f"{size} {node.estimated_size})"
            )
            if node.children:
                label += " → (" + ", ".join(branch(c) for c in node.children) + ")"
            return label

        return " / ".join(branch(n) for n in data.nodes) or "—"
    if isinstance(data, ReviewAnalysis):
        review_labels = (
            (
                "Reviews",
                "Mean",
                "Stars",
                "Positive / neutral / negative",
                "Praise",
                "Issues",
                "Improvements",
            )
            if en
            else ("评论数", "均分", "星级分布", "正面 / 中性 / 负面", "卖点", "痛点", "改进")
        )
        ratios = " / ".join(
            f"{v:.1%}" if v is not None else "—"
            for v in (data.positive_ratio, data.neutral_ratio, data.negative_ratio)
        )
        review_values = (
            str(data.total_reviews),
            show(data.average_rating),
            ", ".join(f"{star}★ {count}" for star, count in data.rating_distribution.items()),
            ratios,
            ", ".join(data.praise_points),
            ", ".join(data.pain_points),
            ", ".join(data.improvement_suggestions),
        )
        return " · ".join(
            f"{k} {v or '—'}" for k, v in zip(review_labels, review_values, strict=True)
        )
    if isinstance(data, KeywordResearchAnalysis):
        volume = "volume" if en else "搜索量"
        tail = "long tail" if en else "长尾"
        core = "core" if en else "核心"
        return (
            " / ".join(
                f"{m.keyword} ({tail if m.is_long_tail else core}, {volume} {m.search_volume}, "
                f"{m.competition.value}, CPC {show(m.suggested_cpc)})"
                for m in data.keywords
            )
            or "—"
        )
    if isinstance(data, SupplierSourcingAnalysis):
        revenue = "est. revenue" if en else "预估营收"
        return (
            " / ".join(
                f"{o.supplier_name} ({o.platform}) {show(o.unit_price)} MOQ {o.moq} "
                f"★{o.store_rating} {revenue} {show(o.revenue_estimate)} "
                f"{o.contact_info} {o.url}"
                for o in data.offers
            )
            or "—"
        )
    if isinstance(data, CompositeScoreAnalysis):
        factors = ", ".join(
            f"{k} {v} × {data.weights[k]:.0%}" for k, v in data.dimension_scores.items()
        )
        advice = _english_evidence(data.advice) if en else data.advice
        return (
            f"{data.total_score} · {data.grade.value} · "
            f"{data.recommended_action.value} · {advice} · {factors}"
        )
    if isinstance(data, TrendAnalysis):
        ev = data.trend_evidence
        if not ev:
            return "Insufficient trend data" if en else "趋势数据不足"
        labels = (
            ("Direction", "Growth", "Earlier mean", "Recent mean", "Peak months")
            if en
            else ("方向", "增长率", "前期均值", "近期均值", "峰值月份")
        )
        growth = f"{data.growth_rate}%" if data.growth_rate is not None else "—"
        peaks = ", ".join(p.label for p in data.peak_months) or "—"
        return " · ".join(
            (
                f"{labels[0]} {data.direction.value}",
                f"{labels[1]} {growth}",
                f"{labels[2]} {ev.earlier_avg}",
                f"{labels[3]} {ev.recent_avg}",
                f"{labels[4]} {peaks}",
            )
        )
    if isinstance(data, MarketOverview):
        stats = data.price_stats
        prices = f"{show(stats.minimum)} – {show(stats.maximum)}" if stats else "—"
        concentration = (
            show(data.brand_concentration) if data.brand_concentration is not None else "—"
        )
        if en:
            return f"Products {data.total_product_count} · {prices} · Concentration {concentration}"
        return f"商品数 {data.total_product_count} · 价格带 {prices} · 品牌集中度 {concentration}"
    if isinstance(data, CompetitorAnalysis):
        return " / ".join(f"{i.asin} {i.title} {show(i.price)}" for i in data.competitors) or "—"
    if isinstance(data, ProfitBreakdown):
        fee_labels = (
            (
                "Fee version",
                "Price",
                "Cost",
                "Referral",
                "FBA",
                "Storage",
                "Shipping",
                "Duty",
                "Total fees",
                "Net profit",
                "Margin",
            )
            if en
            else (
                "费率版本",
                "售价",
                "采购成本",
                "佣金",
                "FBA 配送费",
                "仓储费",
                "头程运费",
                "关税",
                "总费用",
                "净利润",
                "利润率",
            )
        )
        values = (
            data.fee_schedule_version,
            data.selling_price,
            data.cost_price,
            data.referral_fee,
            data.fba_fulfillment,
            data.storage_fee,
            data.shipping_fee,
            data.import_duty,
            data.total_fees,
            data.net_profit,
            data.profit_margin,
        )
        return " · ".join(f"{label} {show(v)}" for label, v in zip(fee_labels, values, strict=True))
    if isinstance(data, Mapping) and not data:
        return "No results" if en else "暂无结果"
    return show(data)


_EN_EVIDENCE = {
    "类目树，BSR 与规模为估计值": "Category tree with estimated BSR and size",
    "未找到类目": "No matching category",
    "按星级统计情感并匹配评论关键词": "Sentiment by rating and review keyword matches",
    "无匹配评论数据": "No matching reviews",
    "使用预设扩展词估算": "Estimated from fallback terms",
    "搜索建议，按词长估算竞争度": "Search suggestions with competition by word count",
    "无建议词及扩展词": "No suggestions or fallback terms",
    "按平台、价格与起订量筛选报价": "Offers filtered by platform, price and MOQ",
    "无匹配供应商": "No matching suppliers",
    "需求、趋势、竞争、利润与供应链五维加权": "Five weighted scores",
    "强烈推荐": "Strongly recommended",
    "推荐": "Recommended",
    "谨慎": "Proceed with caution",
    "不建议": "Not recommended",
    "扩展工具返回不受支持的数据类型": "Extension tool returned unsupported data",
    "缺少唯一适用费率表": "No unique fee schedule available",
    "无有效商品样本": "No valid product samples",
    "前半段均值为零，增长率不可计算": "Growth unavailable because the first-half mean is zero",
    "工具失败": "Tool failed",
    "趋势数据不足": "Insufficient trend data",
    "空样本": "No samples",
    "未提供成本参数，待补充成本": "Cost inputs were not supplied",
    "利润参数站点不一致": "Profit inputs refer to a different marketplace",
    "缺少费率表": "Fee schedule unavailable",
    "售价非正，利润率不可计算": "Margin unavailable for a nonpositive price",
    "P1 工具未注册": "P1 tool unavailable",
}


def _english_evidence(text: str) -> str:
    for prefix, translation in (
        ("P1 未注册评论工具，ASIN:", "P1 review tool unavailable, ASIN:"),
        ("缺少费率表版本 ", "Missing fee schedule version "),
    ):
        if text.startswith(prefix):
            return translation + text.removeprefix(prefix)
    stage, marker, detail = text.partition(" 采集或参数处理失败 ")
    if marker and stage in {item.value for item in PipelineStage}:
        return f"{stage} data collection or input processing failed {detail}"
    return _EN_EVIDENCE.get(text, text)


def _english_stop(stop: EarlyStopDecision, results: Results) -> tuple[str, str]:
    result = results.get(stop.stage)
    data = result.data if result else None
    if stop.reason_code == "trend_down":
        metrics = _describe(data, True) if isinstance(data, TrendAnalysis) else "Downward trend"
        return f"{metrics}.", "Do not proceed with this product."
    target = stop.target_profit_margin
    threshold = f"Target margin {target}." if target is not None else ""
    if stop.reason_code == "profit_below_target":
        actual = "The profit margin is below target."
        if isinstance(data, ProfitBreakdown) and data.net_profit is not None:
            actual = (
                f"Profit margin {data.profit_margin} "
                f"({data.net_profit.cents}/{data.selling_price.cents}) is below target."
            )
        return f"{actual} {threshold}".strip(), "Adjust the price or drop the product."
    if stop.reason_code == "profit_indeterminate":
        price = (
            f" Selling price {_plain(data.selling_price)}."
            if isinstance(data, ProfitBreakdown)
            else ""
        )
        return (
            f"Profit margin cannot be determined.{price} {threshold}".strip(),
            "Verify the price, costs and fee schedule before recalculating.",
        )
    return "Research stopped.", "Review the evidence before proceeding."


def render_research_report(
    keyword: str,
    marketplace: Marketplace,
    stage_results: Results,
    *,
    early_stop: EarlyStopDecision | None = None,
    language: str = "zh",
    narrative_summary: str | None = None,
) -> str:
    en = language == "en"
    titles = dict(zip(PIPELINE_STAGE_ORDER, _EN if en else _ZH, strict=True))
    header = (
        "| Source | Evidence | Confidence | Updated At |"
        if en
        else "| 来源 | 证据 | 置信度 | 数据更新时间 |"
    )
    lines = [f"# {_cell(keyword)} ({marketplace.value})"]

    def section(title: str, body: str, results: Results) -> None:
        lines.extend(["", f"## {title}", "", _cell(body), "", header, "| --- | --- | --- | --- |"])
        for stage, r in results.items():
            detail = _english_evidence(r.evidence) if en else r.evidence
            evidence = f"{titles[stage]} · {detail}"
            if r.error and r.error != r.evidence:
                evidence += " · " + (_english_evidence(r.error) if en else r.error)
            lines.append(
                f"| {_cell(r.source)} | {_cell(evidence)} | "
                f"{r.confidence.value} | {_timestamp(r.updated_at)} |"
            )
        if not results:
            lines.append("| — | — | low | — |")

    if early_stop:
        prefix = "Stopped at" if en else "提前终止于"
        explanation = (
            " ".join(_english_stop(early_stop, stage_results))
            if en
            else f"{early_stop.message} · {early_stop.recommendation}"
        )
        summary = f"{prefix} {titles[early_stop.stage]} ({early_stop.reason_code}) · {explanation}"
        action = summary
    else:
        summary = (
            f"Stages executed: {len(stage_results)}"
            if en
            else f"已执行 {len(stage_results)} 个阶段"
        )
        action = "Verify low-confidence findings." if en else "复核低置信度数据与来源。"
        profit = stage_results.get(PipelineStage.PROFIT)
        if profit and profit.data is None:
            note = " Supply missing costs." if en else " 待补充成本，尚未验证利润率。"
            summary += note
            action += note
    section(
        "Executive Summary" if en else "执行摘要",
        summary + " " + (narrative_summary or ""),
        stage_results,
    )
    for stage, title in titles.items():
        result = stage_results.get(stage)
        if result is None:
            skipped = "Not executed due to early stop" if en else "因提前终止未执行"
            lines.extend(["", f"## {title}", "", skipped if early_stop else "—"])
        else:
            section(title, _describe(result.data, en), {stage: result})
    section("Next Steps" if en else "下一步行动建议", action, stage_results)
    return "\n".join(lines)
