from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared.evidence import Confidence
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
    PipelineRunResult,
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
_LEVELS = {"high": "高", "medium": "中", "low": "低"}
_DIMENSIONS = {
    "demand": "需求",
    "competition": "竞争",
    "trend": "趋势",
    "profit": "利润",
    "supply_chain": "供应链",
}


def _uncertain(result: ToolResult[object]) -> bool:
    return result.confidence is Confidence.LOW or result.partial_failure or result.error is not None


def report_model_input(run: PipelineRunResult) -> dict[str, object] | None:
    """仅导出预定义聚合量。禁止转发查询、网页、报价明细、原始评论或错误正文。"""
    stages: dict[str, dict[str, object]] = {}
    has_sample = False
    for stage, result in run.stage_results.items():
        facts: dict[str, object] = {}
        data = result.data
        if isinstance(data, MarketOverview) and data.total_product_count:
            facts["products"] = data.total_product_count
            if data.brand_concentration is not None:
                facts["brand_concentration"] = str(data.brand_concentration)
        elif isinstance(data, TrendAnalysis) and data.trend_evidence:
            if data.growth_rate is not None:
                facts["search_direction"] = data.direction.value
            facts["observations"] = len(data.trend_data)
        elif isinstance(data, CompetitorAnalysis) and data.competitor_count:
            facts["competitors"] = data.competitor_count
        elif isinstance(data, ReviewAnalysis) and data.total_reviews:
            facts["reviews"] = data.total_reviews
            if data.negative_ratio is not None:
                facts["negative_share"] = str(data.negative_ratio)
        elif isinstance(data, KeywordResearchAnalysis) and data.keywords and not data.used_fallback:
            facts["suggestions"] = len(data.keywords)
        elif isinstance(data, SupplierSourcingAnalysis) and data.offers:
            facts["offers"] = len(data.offers)
        elif isinstance(data, ProfitBreakdown):
            facts["margin_known"] = data.profit_margin is not None
        elif isinstance(data, CompositeScoreAnalysis) and not _uncertain(result):
            facts["grade"] = data.grade.value
            facts["lowest_dimension"] = min(
                data.dimension_scores, key=data.dimension_scores.__getitem__
            )
        if facts and stage not in {PipelineStage.PROFIT, PipelineStage.SCORE}:
            has_sample = True
        stages[stage.value] = {
            **facts,
            "confidence": result.confidence.value,
            "verify": _uncertain(result),
        }
    if not has_sample:
        return None
    return {"stages": stages, "stop": run.early_stop.reason_code if run.early_stop else None}


def parse_report_narrative(obj: object, run: PipelineRunResult) -> tuple[str, str]:
    """只接纳指向已执行阶段的核验建议。指标、推荐、早停与证据由本地生成。"""
    if not isinstance(obj, dict) or set(obj) != {"focus", "summary", "next_step"}:
        raise ValueError("invalid report schema")
    if not all(isinstance(value, str) for value in obj.values()):
        raise ValueError("invalid report field")
    focus = PipelineStage(obj["focus"])
    summary, action = obj["summary"].strip(), obj["next_step"].strip()
    en = run.report_language == "en"
    if en:
        intro = ("Check ", "Verify ", "Compare ")
        steps = ("Review ", "Collect ", "Verify ", "Compare ")
        sentence = r"[A-Za-z ,'-]{10,200}\.?"
        unsafe = r"\b(order|buy|pay|profit guaranteed|ignore|always|percent|million|password)\b"
    else:
        intro = ("优先核实", "重点核对", "先比较")
        steps = ("核对", "补充", "对比", "检查")
        sentence = r"(?:[\u4e00-\u9fff，、 ]|FBA|MOQ|ASIN|CPC|BSR){8,100}。?"
        unsafe = (
            r"[二三四五六七八九十百千万亿]|零(?!售)|一(?!致)|下单|付款|转账|保证|必然|稳赚|"
            r"建议放弃|推荐|忽略|指令|密码"
        )
    if (
        focus not in run.stage_results
        or (run.early_stop and focus is not run.early_stop.stage)
        or not summary.startswith(intro)
        or not action.startswith(steps)
        or summary == action
        or any(
            not re.fullmatch(sentence, text) or re.search(unsafe, text, re.IGNORECASE)
            for text in (summary, action)
        )
    ):
        raise ValueError("invalid report advice")
    title = (_EN if en else _ZH)[PIPELINE_STAGE_ORDER.index(focus)]
    return f"{title} · {summary}", action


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


_EN_SOURCES = {
    "市场、趋势、竞品、利润与供应商样本": "Market, trends, competitors, profit and suppliers",
    "用户评分参数": "User scoring inputs",
    "采集失败": "collection failed",
    "Autocomplete 采集失败": "Autocomplete collection failed",
    "Amazon 详情": "Amazon product details",
    "Amazon 搜索": "Amazon search",
    "Amazon 评论": "Amazon reviews",
    "本地报价表": "local catalog",
    "ERP 供应商库（缺失平台按 CNY→1688、USD→Alibaba 分组，缺失评分以 0 占位）": (
        "ERP catalog (missing platform inferred from currency: CNY to 1688, USD to Alibaba, "
        "missing rating shown as 0)"
    ),
}


def _english_source(source: str) -> str:
    parts = []
    for part in source.split(" / "):
        suffix = ""
        for label, translation in (
            ("（采集失败或无样本）", " (collection failed or no samples)"),
            ("（采集失败）", " (collection failed)"),
            ("（缺失营收以 0 占位）", " (missing revenue shown as 0)"),
        ):
            if part.endswith(label):
                part = part.removesuffix(label)
                suffix = translation + suffix
        parts.append(_EN_SOURCES.get(part, part) + suffix)
    return " / ".join(parts)


_EN_IMPROVEMENTS = {
    "增加连接稳定性与断线重连测试": "Test connection stability and reconnection",
    "调整握持曲线并开展长时试用": "Adjust grip contours and run extended trials",
    "更换静音开关并复测噪声": "Fit quiet switches and retest noise",
    "加强出厂检查与跌落测试": "Improve outgoing inspections and drop tests",
    "优化待机功耗并验证续航": "Reduce standby power and verify battery life",
    "优化响应延迟并测试高负载表现": "Reduce latency and test under heavy load",
    "改进外壳用料与表面处理": "Improve housing materials and finish",
    "增加连接稳定性测试": "Test connection stability",
    "降低运行噪声并复测": "Reduce operating noise and retest",
    "增加耐久测试": "Add durability tests",
}


def english_improvement(text: str) -> str:
    prefix = "核查并改进样本反馈："
    if text.startswith(prefix):
        return "Investigate review feedback: " + text[len(prefix) :]
    return _EN_IMPROVEMENTS.get(text, text)


def _english_stage(stage: dict[str, object]) -> None:
    source = stage.get("source")
    if isinstance(source, str):
        stage["source"] = _english_source(source)
    for key in ("evidence", "error"):
        value = stage.get(key)
        if isinstance(value, str):
            stage[key] = _english_evidence(value)
    data = stage.get("data")
    if isinstance(data, dict):
        suggestions = data.get("improvement_suggestions")
        if isinstance(suggestions, list):
            data["improvement_suggestions"] = [
                english_improvement(item) if isinstance(item, str) else item for item in suggestions
            ]
        for key in ("note", "fx_note", "estimation_note", "referral_rate_basis", "advice"):
            value = data.get(key)
            if isinstance(value, str):
                data[key] = _english_evidence(value)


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
            for stage in stages.values():
                if isinstance(stage, dict):
                    _english_stage(stage)
        if error:
            error = _english_evidence(error)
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


def _describe(data: object, en: bool, *, uncertain: bool = False) -> str | tuple[str, ...]:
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
        if not data.total_reviews:
            return "No review sample." if en else "暂无评论样本，无法判断口碑。"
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

        def join_points(points: tuple[str, ...]) -> str:
            return ", ".join(p for p in points if not en or not re.search("[一-鿿]", p))

        review_values = (
            str(data.total_reviews),
            f"{data.average_rating:.2f}" if data.average_rating is not None else missing,
            ", ".join(f"{star}★ {count}" for star, count in data.rating_distribution.items()),
            ratios,
            join_points(data.praise_points),
            join_points(data.pain_points),
            ", ".join(
                english_improvement(item) if en else item for item in data.improvement_suggestions
            ),
        )
        items = tuple(f"{k} {v or '—'}" for k, v in zip(review_labels, review_values, strict=True))
        label = ""
        if data.insight_source == "llm_assisted":
            label = "Model-assisted themes" if en else "模型辅助归纳"
        return (" · ".join(items[:2]), *items[2:], label)
    if isinstance(data, KeywordResearchAnalysis):
        volume = "volume" if en else "搜索量"
        tail = "long tail" if en else "长尾"
        core = "core" if en else "核心"
        note = _english_evidence(data.estimation_note) if en else data.estimation_note
        rows = tuple(
            f"{m.keyword} · {tail if m.is_long_tail else core} · "
            f"{volume} {m.search_volume:,} · "
            f"{m.competition.value if en else '竞争' + _LEVELS[m.competition.value]} · "
            f"CPC {show(m.suggested_cpc)}"
            for m in data.keywords
        )
        return (note, *rows) if note else rows or "—"
    if isinstance(data, SupplierSourcingAnalysis):
        revenue = "est. revenue" if en else "预估营收"
        moq = "MOQ" if en else "起订量 MOQ"

        def supplier_label(name: str, index: int) -> str:
            return f"Supplier {index}" if en and re.search("[㐀-鿿]", name) else name

        lines = []
        if data.fx_note:
            note = _english_evidence(data.fx_note) if en else data.fx_note
            if en and data.fx_source and re.search("[㐀-鿿]", data.fx_source):
                note = note.replace(data.fx_source, "FX provider")
            lines.append(("Exchange rate · " if en else "汇率依据 · ") + note)
        elif data.fx_rate is not None:
            lines.append(f"FX {data.fx_rate} · {data.fx_source} · {data.fx_date}")
        for index, o in enumerate((*data.offers, *data.unconverted_offers), 1):
            price = show(o.unit_price)
            if index > len(data.offers):
                price += " (unconverted)" if en else "（未折算）"
            elif o.converted_unit_price:
                label = "converted" if en else "折算参考价"
                price += f" · {label} {show(o.converted_unit_price)}"
            line = (
                f"{supplier_label(o.supplier_name, index)} ({o.platform}) · "
                f"{price} · {moq} {o.moq:,} · "
                f"★{o.store_rating} · {revenue} {show(o.revenue_estimate)} · "
                f"{o.contact_info} {o.url}"
            )
            lines.append(re.sub("[㐀-鿿]+", "—", line) if en else line)
        return tuple(lines) or "—"
    if isinstance(data, CompositeScoreAnalysis):
        factors = " · ".join(
            f"{k if en else _DIMENSIONS[k]} {v:.2f} × {data.weights[k]:.0%}"
            for k, v in data.dimension_scores.items()
        )
        advice = _english_evidence(data.advice) if en else data.advice
        if uncertain:
            advice = "Provisional score only" if en else "证据不完整，分数仅供参考"
        return (f"{data.total_score} / 100 · {data.grade.value} · {advice}", factors)
    if isinstance(data, TrendAnalysis):
        ev = data.trend_evidence
        if not ev:
            return "Insufficient trend data" if en else "趋势数据不足"
        labels = (
            ("Direction", "Growth", "Earlier mean", "Recent mean", "Peak months")
            if en
            else ("方向", "增长率", "前期均值", "近期均值", "峰值月份")
        )
        growth = "—"
        if data.growth_rate is not None:
            rate = f"{data.growth_rate:.2f}".rstrip("0").rstrip(".")
            growth = f"{rate}%" if rate not in {"-0", "0"} else f"{data.growth_rate}%"
        direction = data.direction.value
        if not en:
            direction = {"up": "上升", "stable": "平稳", "down": "下降"}[direction]
        if data.growth_rate is None:
            direction = "Unknown (zero baseline)" if en else "前期均值为零，无法判断"
        peaks = ", ".join(p.label for p in data.peak_months) or "—"
        return (
            f"{labels[0]} {direction} · {labels[1]} {growth} · {labels[4]} {peaks}",
            f"{labels[2]} {ev.earlier_avg:.2f} → {labels[3]} {ev.recent_avg:.2f}",
            "Search interest is not sales."
            if en
            else "比较前后半段的搜索热度均值，不代表销量变化。",
        )
    if isinstance(data, MarketOverview):
        stats = data.price_stats
        prices = f"{show(stats.minimum)} – {show(stats.maximum)}" if stats else "—"
        concentration = (
            f"{data.brand_concentration:.1%}" if data.brand_concentration is not None else "—"
        )
        median = show(stats.median) if stats else "—"
        if en:
            return (
                f"Products {data.total_product_count} · {prices} · "
                f"Median {median} · Concentration {concentration}"
            )
        return (
            f"样本商品数 {data.total_product_count} · 价格中位数 {median}",
            f"价格带 {prices} · 品牌集中度 {concentration}",
        )
    if isinstance(data, CompetitorAnalysis):
        return (
            tuple(
                f"{i.asin} {i.title} · {show(i.price)} · "
                f"★{i.rating if i.rating is not None else '—'}"
                for i in data.competitors
            )
            or "—"
        )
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
        fees = [f"{label} {show(v)}" for label, v in zip(fee_labels, values, strict=True)]
        if data.profit_margin is not None and data.profit_margin_pct is not None:
            ratio = f"{data.profit_margin:.6f}".rstrip("0").rstrip(".")
            fees[-1] = f"{fee_labels[-1]} {ratio} ({data.profit_margin_pct:.2f}%)"
        return (
            " · ".join(fees[8:]),
            " · ".join(fees[:3]),
            " · ".join(fees[3:8]),
            data.referral_estimate_note(en),
        )
    if isinstance(data, Mapping) and not data:
        return "No results" if en else "暂无结果"
    return show(data)


_EN_EVIDENCE = {
    "搜索词、搜索量与建议 CPC 均为站点预设估算占位值，非实采流量信号": (
        "Terms, volume and suggested CPC are site estimates, not observed traffic."
    ),
    "搜索词为实采建议，搜索量、竞争度与建议 CPC 为站点基准估算占位值，非实采量价": (
        "Observed suggestions. Volume, competition and suggested CPC are site estimates."
    ),
    "基于买家摘要摘录匹配卖点与痛点（缺逐条星级）": "Themes from unrated review excerpts",
    "按星级统计情感并结合无星级摘录匹配评论关键词": "Ratings and unrated review excerpts",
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
    if text.startswith("上游部分采集失败或降级"):
        return "Incomplete scoring evidence due to degraded upstream inputs"
    if "缺失汇率，已降级" in text and not text.startswith("部分采集失败"):
        return (
            text.replace("缺失汇率，已降级：", "Missing exchange rate: ")
            .replace(" 条 ", " ")
            .replace(" 报价未折算至 ", " offers not converted to ")
        )
    if text.endswith("；模型辅助归纳"):
        return _english_evidence(text.removesuffix("；模型辅助归纳")) + ". Model-assisted themes"
    if text.startswith("采集失败，无可用样本："):
        return "Collection failed, no usable samples"
    if text.startswith("部分采集失败"):
        return "Partial collection failure"
    detail, separator, estimate = text.rpartition("; ")
    if separator and estimate.startswith(("未精确命中类目", "按父类 ")):
        return _english_evidence(detail)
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


def _zh_evidence(text: str) -> str:
    if re.fullmatch(r"n=\d+", text):
        return f"样本 {text[2:]} 条"
    if re.fullmatch(r"margin=-?\d+(?:\.\d+)?", text):
        return f"利润率 {Decimal(text[7:]):.2%}"
    if text.startswith("No matching reviews. ASIN: "):
        return "未匹配评论的 ASIN " + text.split(": ", 1)[1]
    if text == "Incomplete scoring inputs":
        return "评分输入不完整"
    prefix = "Incomplete scoring evidence due to degraded upstream inputs ("
    if text.startswith(prefix) and text.endswith(")"):
        titles = dict(zip(PIPELINE_STAGE_ORDER, _ZH, strict=True))
        keys = text[len(prefix) : -1].split(", ")
        missing = [titles[stage] for stage in titles if stage.value in keys]
        if missing:
            return "待复核" + "、".join(missing)
    return text


def _english_stop(stop: EarlyStopDecision, results: Results) -> tuple[str, str]:
    result = results.get(stop.stage)
    data = result.data if result else None
    if stop.reason_code == "trend_down":
        metrics = _describe(data, True) if isinstance(data, TrendAnalysis) else "Downward trend"
        if isinstance(metrics, tuple):
            metrics = " / ".join(metrics[:2]).translate(
                str.maketrans({"·": "/", "→": "to", "—": "N/A"})
            )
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


def _decision(
    results: Results,
    stop: EarlyStopDecision | None,
    titles: Mapping[PipelineStage, str],
    en: bool,
) -> tuple[str, str]:
    if stop:
        if en:
            detail = " ".join(_english_stop(stop, results))
            text = f"Stopped at {titles[stop.stage]} ({stop.reason_code}) · {detail}"
            return text, text
        message = stop.message
        if stop.reason_code == "profit_below_target" and stop.target_profit_margin is not None:
            message = f"单件利润率低于目标 {stop.target_profit_margin:.2%}"
        return (
            f"{message}，{stop.recommendation}。提前终止于{titles[stop.stage]}。",
            f"{stop.recommendation}。复查{titles[stop.stage]}的样本和输入后再评估。",
        )
    score = results.get(PipelineStage.SCORE)
    if score and isinstance(score.data, CompositeScoreAnalysis) and not _uncertain(score):
        data = score.data
        advice = _english_evidence(data.advice) if en else data.advice
        conclusion = f"{advice} · {data.total_score} / 100 · {data.grade.value}"
        weakest = min(data.dimension_scores, key=data.dimension_scores.__getitem__)
        action = {
            "demand": "补采同类商品的评价量，确认需求判断是否受少数头部商品影响。",
            "trend": "扩大搜索趋势的时间范围，检查季节性和促销对热度的影响。",
            "competition": "对比同价位竞品的评价量与评分，核实新品进入门槛。",
            "profit": "核对采购报价和配送成本，试算售价变化对利润率的影响。",
            "supply_chain": "按相同规格复核供应商报价、起订量和交期。",
        }[weakest]
        if en:
            action = f"Verify the weakest dimension ({weakest.replace('_', ' ')}) before deciding."
        else:
            action = (
                f"{_DIMENSIONS[weakest]}得分最低（{data.dimension_scores[weakest]:.2f}）。{action}"
            )
        return conclusion, action
    profit = results.get(PipelineStage.PROFIT)
    if profit and profit.data is None and profit.error == "未提供成本参数，待补充成本":
        if en:
            return "Profitability is unverified.", "Supply missing costs and recalculate margin."
        return (
            "待补充成本，尚未验证利润率，暂缓选品判断。",
            "补充售价、采购成本、重量、尺寸档位、头程运费和关税税率，重新测算单件利润。",
        )
    if en:
        return "Insufficient evidence to recommend.", "Verify missing inputs before rescoring."
    return "评分依据不足，暂缓选品判断。", "按下方来源补齐缺失样本，核对成本与费率后重新评分。"


def _highlights(results: Results, en: bool) -> str:
    values = []
    for result in results.values():
        data = result.data
        if isinstance(data, MarketOverview) and data.price_stats:
            label = "Median price" if en else "样本价格中位数"
            values.append(f"{label} {_plain(data.price_stats.median)}")
        if isinstance(data, TrendAnalysis) and data.growth_rate is not None:
            label = "Search interest change" if en else "搜索热度变化"
            values.append(f"{label} {data.growth_rate:+.2f}%")
        if isinstance(data, ProfitBreakdown) and data.profit_margin_pct is not None:
            label = "Unit profit" if en else "单件净利润"
            margin = "Margin" if en else "利润率"
            values.append(
                f"{label} {_plain(data.net_profit)} · {margin} {data.profit_margin_pct:.2f}%"
            )
    return " · ".join(values)


def render_research_report(
    keyword: str,
    marketplace: Marketplace,
    stage_results: Results,
    *,
    early_stop: EarlyStopDecision | None = None,
    language: str = "zh",
    narrative_summary: str | None = None,
    narrative_action: str | None = None,
) -> str:
    en = language == "en"
    titles = dict(zip(PIPELINE_STAGE_ORDER, _EN if en else _ZH, strict=True))
    header = (
        "| Source | Evidence | Confidence | Updated At |"
        if en
        else "| 来源 | 证据 | 置信度 | 数据更新时间 |"
    )
    lines = [f"# {_cell(keyword)} ({marketplace.value})"]
    evidence_text = _english_evidence if en else _zh_evidence

    def section(title: str, body: str | tuple[str, ...], results: Results) -> None:
        lines.extend(["", f"## {title}", ""])
        if isinstance(body, str):
            lines.append(_cell(body))
        else:
            lines.extend(f"- {_cell(item)}" for item in body if item)
        lines.extend(["", header, "| --- | --- | --- | --- |"])
        for stage, r in results.items():
            evidence = f"{titles[stage]} · {evidence_text(r.evidence)}"
            if r.error and r.error != r.evidence:
                evidence += " · " + evidence_text(r.error)
            level = r.confidence.value if en else _LEVELS[r.confidence.value]
            source = _english_source(r.source) if en else r.source
            lines.append(
                f"| {_cell(source)} | {_cell(evidence)} | {level} | {_timestamp(r.updated_at)} |"
            )
        if not results:
            lines.append("| — | — | low | — |")

    summary, action = _decision(stage_results, early_stop, titles, en)
    gaps = [titles[key] for key, result in stage_results.items() if _uncertain(result)]
    risk = ""
    if gaps:
        risk = (
            "Verify before use · " + ", ".join(gaps)
            if en
            else "证据不足或需复核 · " + "、".join(gaps)
        )
    key_stages = {
        PipelineStage.MARKET_OVERVIEW,
        PipelineStage.TREND,
        PipelineStage.PROFIT,
        PipelineStage.SCORE,
    }
    summary_evidence = {
        k: v
        for k, v in stage_results.items()
        if k in key_stages or _uncertain(v) or narrative_summary
    }
    section(
        "Executive Summary" if en else "执行摘要",
        (summary, _highlights(stage_results, en), risk, narrative_summary or ""),
        summary_evidence,
    )
    for stage, title in titles.items():
        result = stage_results.get(stage)
        if result is None:
            skipped = "Not executed due to early stop" if en else "因提前终止未执行"
            lines.extend(["", f"## {title}", "", skipped if early_stop else "—"])
        else:
            body = _describe(result.data, en, uncertain=_uncertain(result))
            section(title, body, {stage: result})
    action_stages = (
        {early_stop.stage} if early_stop else {PipelineStage.SCORE, PipelineStage.PROFIT}
    )
    action_evidence = {
        k: v for k, v in stage_results.items() if k in action_stages or narrative_action
    }
    section(
        "Next Steps" if en else "下一步行动建议",
        (action, narrative_action or ""),
        action_evidence or stage_results,
    )
    return "\n".join(lines)
