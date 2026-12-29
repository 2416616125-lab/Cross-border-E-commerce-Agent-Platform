"""Private, per-account snapshots on the Streamlit host. No HTTP clients or credentials."""

import json
import math
import os
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import RFC_4122, UUID

from pydantic import BaseModel

from jun_commerce.domain.product_research.intent import normalize_timeframe
from jun_commerce.domain.product_research.models import (
    RESEARCH_PARAM_KEYS,
    SCORE_DIMENSIONS,
    Marketplace,
    PipelineStage,
    SizeTier,
)
from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.domain.shared.numeric_spans import isolated_identifier
from jun_commerce.interfaces.api.schemas import ProductResearchChatResponse


class Snapshot(BaseModel):
    record_id: str
    query: str
    created: datetime
    stream: bool
    market: str
    timeframe: str
    inputs: dict[str, str]
    elapsed: float
    chat: ProductResearchChatResponse | None = None
    estimate: dict[str, object] | None = None
    events: tuple[dict[str, object], ...] = ()
    error: str = ""


TERMINAL_STAGE_STATUSES = frozenset({"completed", "stopped", "skipped", "failed"})
_STAGES = {stage.value for stage in PipelineStage}
_PARAMS = RESEARCH_PARAM_KEYS | {"target", "tool"}
_CATEGORY_TREE = (
    Path(__file__).resolve().parents[4] / "data/golden/product_research/categories.json"
)

_SOURCES = {
    *_STAGES,
    "calculator.profit",
    "pipeline",
    "local.fee_schedule",
    "SearchApi (Amazon Search)",
    "SearchApi (Amazon Product)",
    "SearchApi (Google Trends)",
    "SearchApi (1688)",
    "SearchApi (Alibaba)",
    "SearchApi (1688 / Alibaba)",
    "用户评分参数",
    "市场、趋势、竞品、利润与供应商样本",
    "memory.suggestions / keyword_fallbacks",
    *(
        f"{prefix}.{name}"
        for prefix in ("memory", "golden", "http")
        for name in (
            "market",
            "trends",
            "competitors",
            "categories",
            "reviews",
            "suggestions",
            "suppliers",
        )
    ),
}
_STOPS = {
    "trend_down",
    "trend_indeterminate",
    "profit_below_target",
    "profit_indeterminate",
    "趋势下行",
    "利润率低于目标",
}
_MESSAGES = _STOPS | {
    "空样本",
    "趋势数据不足",
    "无匹配评论数据",
    "无匹配供应商",
    "未提供成本参数，待补充成本",
}
_ENUMS = {
    "marketplace": {m.value for m in Marketplace},
    "currency": {"USD", "GBP", "JPY", "CAD", "EUR", "CNY"},
    "stage": _STAGES,
    "tool_name": _STAGES,
    "status": {*TERMINAL_STAGE_STATUSES, "running"},
    "confidence": {"low", "medium", "high", "Low", "Medium", "High"},
    "direction": {"up", "down", "stable"},
    "grade": set("ABCD"),
    "recommended_action": {"go", "caution", "abandon"},
    "recommendation": {"go", "caution", "abandon"},
    "size_tier": {t.value for t in SizeTier},
    "platform": {"1688", "Alibaba"},
    "fulfillment": {"FBA", "FBM", "Amazon"},
    "research_data_mode": {"golden", "http"},
    "report_source": {"llm", "rules", "fallback"},
    "source": _SOURCES,
    "early_stop_reason": _STOPS,
    "stop_reason": _STOPS,
    "note": _MESSAGES,
    "error": _MESSAGES,
    "evidence": _MESSAGES,
    "report_reason": _MESSAGES,
}
_USAGE = {
    "research_data_mode",
    "direct_attempts",
    "cache_hits",
    "paid_attempts",
    "paid_limit",
    "paid_limited",
    "llm_attempts",
    "report_source",
    "early_stop_reason",
    "report_reason",
}
_RESULT = {
    "stage",
    "index",
    "status",
    "tool_name",
    "source",
    "evidence",
    "confidence",
    "updated_at",
    "cached",
    "error",
    "partial_failure",
}
_FEES = (
    "selling_price",
    "cost_price",
    "referral_fee",
    "fba_fulfillment",
    "storage_fee",
    "shipping_fee",
    "import_duty",
    "total_fees",
    "net_profit",
)
_REVIEW = {
    "positive_ratio",
    "neutral_ratio",
    "negative_ratio",
    "review_count",
    "average_rating",
    "total_reviews",
}
_METRICS = {
    "keyword",
    "root_query",
    "seed_keyword",
    "marketplace",
    "currency",
    "timeframe",
    "size_tier",
    "total_product_count",
    "brand_count",
    "brand_concentration",
    "new_product_count",
    "new_product_ratio",
    "note",
    "direction",
    "growth_rate",
    "yoy_growth",
    "competitor_count",
    "avg_rating",
    "profit_margin",
    "profit_margin_pct",
    "fee_schedule_version",
    "max_depth",
    "is_estimated",
    "used_fallback",
    "total_score",
    "grade",
    "recommended_action",
    "recommendation",
    "failed",
    "stop_reason",
    *_REVIEW,
}
_COMPETITOR = {
    "asin",
    "rating",
    "review_count",
    "bsr",
    "listing_quality_score",
    "monthly_sales",
    "estimated_monthly_sales",
    "is_prime",
    "fulfillment",
}
_OFFER = {"platform", "moq", "rating", "store_rating", "estimated_revenue", "lead_time_days"}
_KEYWORD = {"keyword", "search_volume", "cpc", "competition_score", "opportunity_score"}
_STATS = {"mean", "median", "minimum", "maximum", "std_dev"}
_POINT = {"label", "value", "month", "year", "rank"}
_FLAGS = {
    "cached",
    "partial_failure",
    "failed",
    "paid_limited",
    "is_prime",
    "is_estimated",
    "used_fallback",
}
_RATINGS = {"rating", "store_rating", "avg_rating", "average_rating"}
_RATIOS = {
    "positive_ratio",
    "neutral_ratio",
    "negative_ratio",
    "brand_concentration",
    "new_product_ratio",
}
_SCORES = {"total_score", "competition_score", "opportunity_score", "listing_quality_score"}
_VALUES = {"value", "earlier_avg", "recent_avg", "cpc", "estimated_revenue"}
_GROWTH = {"growth_rate", "yoy_growth"}
_DECIMALS = {
    *_STATS,
    *SCORE_DIMENSIONS,
    *_RATINGS,
    *_RATIOS,
    *_SCORES,
    *_VALUES,
    *_GROWTH,
    "profit_margin",
    "profit_margin_pct",
}
_COUNTS = {
    "total_product_count",
    "brand_count",
    "new_product_count",
    "competitor_count",
    "review_count",
    "total_reviews",
    "sample_count",
    "search_volume",
    "monthly_sales",
    "estimated_monthly_sales",
    "estimated_size",
}
_ATTEMPTS = {"direct_attempts", "cache_hits", "paid_attempts", "paid_limit", "llm_attempts"}
_BOUNDS: dict[str, tuple[int, int]] = {
    **dict.fromkeys(_RATINGS, (0, 5)),
    **dict.fromkeys(_RATIOS, (0, 1)),
    **dict.fromkeys(_SCORES, (0, 100)),
    **dict.fromkeys(_VALUES | _COUNTS, (0, 100_000_000)),
    **dict.fromkeys(_GROWTH, (-100, 1000)),
    **dict.fromkeys(_ATTEMPTS, (0, 10_000)),
    "profit_margin": (-100, 100),
    "profit_margin_pct": (-10_000, 10_000),
    "index": (0, 20),
    "level": (0, 10),
    "max_depth": (1, 10),
    "month": (1, 12),
    "year": (1900, 2100),
    "rank": (1, 1000),
    "lead_time_days": (0, 3650),
    "moq": (1, 10_000_000),
    "bsr": (1, 100_000_000),
}


def _valid_date(value: str) -> bool:
    # Only wire-format dates. fromisoformat alone accepts arbitrary separators.
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}(?:-[0-9]{2}(?:T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-5][0-9])?)?)?",
        value,
    ):
        return False
    try:
        datetime.fromisoformat((value + "-01" if len(value) == 7 else value).replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


class SessionOnlyError(ValueError):
    """The result is available for viewing but cannot be archived."""


class CustomTargetError(SessionOnlyError):
    """The submitted target is outside the trusted catalog."""


def _category_names(nodes: list[dict[str, Any]]) -> Iterator[str]:
    for node in nodes:
        yield node["name"]
        yield from _category_names(node.get("children", []))


@cache
def _catalog() -> dict[str, str]:
    def load(name: str) -> Any:
        return json.loads((_CATEGORY_TREE.parent / name).read_text(encoding="utf-8"))

    names = list(_category_names(load("categories.json")))
    for row in [*load("scenarios.json")["scenarios"], *load("p1_scenarios.json")]:
        names.append(row["keyword"])
        names.extend(entry["text"] for entry in row.get("suggestions", []))
    # Suffix templates cannot authorize arbitrary seeds or stand alone as keywords.
    for fallback in load("keyword_fallbacks.json").values():
        if "keyword" in fallback:
            names.append(fallback["keyword"])
    return {name.casefold(): name for name in names}


def is_safe_asin(value: str) -> bool:
    if not value.isascii() or not re.fullmatch(r"[A-Z0-9]{10}", value.upper()):
        return False
    privacy = analyze_privacy(value)
    if privacy.original_export_allowed:
        return True
    # A mixed ASIN can contain an ambiguous digit run. Never exempt a phone
    # match, a standalone number, or digits that fit a regional numbering plan.
    digits = "".join(c for c in value if c.isdigit())
    return (
        privacy.detected_types == ("private_number",)
        and len(digits) < len(value)
        and isolated_identifier(digits, 0, len(digits), other_matches=False)
    )


def _target(value: str) -> str:
    value = value.strip()
    canonical = _catalog().get(value.casefold())
    if canonical:
        return canonical
    if is_safe_asin(value):
        return value.upper()
    raise CustomTargetError("自定义关键词仅在当前会话展示。")


@cache
def _fee_options() -> dict[str, set[str]]:
    rows = json.loads((_CATEGORY_TREE.parent / "fee_schedule.json").read_text(encoding="utf-8"))
    return {
        "category": {key for row in rows for key in row["category_referral_rates"]},
        "fee_schedule_version": {row["version"] for row in rows},
    }


def _safe_timeframe(value: str) -> str | None:
    if not analyze_privacy(value).original_export_allowed:
        return None
    period = normalize_timeframe(value)
    if period is None or len(period) > 5 or int(period[:-1]) > 3650:
        return None
    return period if analyze_privacy(period).original_export_allowed else None


def _parameter(key: str, value: str) -> str:
    if key == "asins":
        codes = value.split(",")
        if len(codes) <= 20 and all(is_safe_asin(code) for code in codes):
            return value.upper()
        raise SessionOnlyError("无效的商品编号。")
    if key == "timeframe":
        if period := _safe_timeframe(value):
            return period
        raise SessionOnlyError("时间范围无法安全归档。")
    if not analyze_privacy(value).original_export_allowed:
        raise SessionOnlyError("参数无法安全归档。")
    if key == "category_name":
        return _target(value)
    if key == "size_tier":
        return SizeTier(value).value
    elif key in {"category", "fee_schedule_version"}:
        if value in _fee_options()[key]:
            return value
    elif key == "tool":
        if value in _STAGES:
            return value
    elif key == "currency":
        if value in {"USD", "CNY"}:
            return value
    elif key == "platforms":
        if value in {"1688", "Alibaba", "1688,Alibaba"}:
            return value
    elif re.fullmatch(r"[0-9]+(?:[.][0-9]+)?|[.][0-9]+", value):
        return value
    raise SessionOnlyError("参数不属于可归档的结构化输入。")


def _parameters(values: dict[str, str]) -> dict[str, str]:
    return {k: _parameter(k, v) for k, v in values.items() if k in _PARAMS and v}


def _number(key: str, value: object, bounds: tuple[int, int]) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    if isinstance(value, str) and not re.fullmatch(
        r"[+-]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)(?:[Ee][+-]?[0-9]+)?", value
    ):
        return None
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite() or not bounds[0] <= d <= bounds[1]:
        return None
    if key not in _DECIMALS and key != "elapsed" and d != d.to_integral_value():
        return None
    # Bound fixed-point expansion before formatting scientific notation.
    if d and d.adjusted() < -4096:
        return None
    # normalize() rounds to the active precision before removing trailing zeros.
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, len(d.as_tuple().digits))
        norm = d.normalize()
    plain = format(norm, "f")
    frac = plain.partition(".")[2]
    if len(frac) <= 4:
        if not analyze_privacy(plain).original_export_allowed:
            return None
        if key in _DECIMALS and isinstance(value, str):
            # Check the fixed-point scale before expanding inputs such as 0E-999999.
            exponent = d.as_tuple().exponent
            if isinstance(exponent, int) and exponent >= -4:
                orig_plain = format(d, "f")
                if analyze_privacy(orig_plain).original_export_allowed:
                    return d
        return norm
    if key not in {"profit_margin", "profit_margin_pct"}:
        return None
    if analyze_privacy(plain).detected_types not in ((), ("private_number",)):
        return None
    return norm if _exact_margin(norm) else None


def _exact_margin(value: Decimal) -> bool:
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, len(value.as_tuple().digits))
        ratio = Fraction(value.normalize()).limit_denominator(10_000)
    return Decimal(ratio.numerator) / Decimal(ratio.denominator) == value


def _fields(
    raw: dict[str, Any], keys: set[str], bounds: tuple[int, int] | None = None
) -> dict[str, Any]:
    """Select scalar values by field type. Containers require their own schema."""
    out: dict[str, Any] = {}
    for key in sorted(keys & raw.keys()):
        value = raw[key]
        if key in _ENUMS:
            if isinstance(value, str) and value in _ENUMS[key]:
                out[key] = value
        elif key in _FLAGS:
            if type(value) is bool:
                out[key] = value
        elif key in {"keyword", "seed_keyword", "root_query", "asin"}:
            if isinstance(value, str):
                if key != "asin" and (canonical := _catalog().get(value.casefold())):
                    out[key] = canonical
                elif key != "seed_keyword" and is_safe_asin(value):
                    out[key] = value.upper()
        elif key in {"updated_at", "created_at", "label"}:
            if isinstance(value, str) and _valid_date(value):
                out[key] = value
        elif key == "timeframe":
            if isinstance(value, str) and (period := _safe_timeframe(value)):
                out[key] = period
        elif key == "fee_schedule_version":
            if isinstance(value, str) and value in _fee_options()[key]:
                out[key] = value
        elif (limits := bounds or _BOUNDS.get(key)) and (
            number := _number(key, value, limits)
        ) is not None:
            if key in _DECIMALS and isinstance(value, str):
                out[key] = format(number, "f")
            elif key in _DECIMALS and isinstance(value, float):
                out[key] = float(format(number, "f"))
            else:
                out[key] = int(number)
    return out


def _amounts(raw: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in keys:
        if key not in raw:
            continue
        amount = raw[key]
        if amount is None:
            result[key] = None
            continue
        if isinstance(amount, str):
            number, _, currency = amount.partition(" ")
            if not re.fullmatch(r"-?[0-9]+[.][0-9]{2}", number):
                continue
            # Convert exact display money to cents without Decimal context rounding.
            amount = {"currency": currency, "cents": number.replace(".", "")}
        if isinstance(amount, dict):
            code = amount.get("currency")
            minimum = -100_000_000 if key == "net_profit" else 0
            cents = _number("cents", amount.get("cents"), (minimum, 100_000_000))
            if isinstance(code, str) and code in _ENUMS["currency"] and cents is not None:
                result[key] = {"cents": int(cents), "currency": code}
    return result


def _rows(value: object) -> Iterator[dict[str, Any]]:
    if isinstance(value, list):
        for row in value:
            if isinstance(row, dict):
                yield row


@cache
def _categories() -> set[tuple[str, str, int]]:
    def walk(nodes: object) -> Iterator[tuple[str, str, int]]:
        for node in _rows(nodes):
            yield node["node_id"], node["name"], node["bsr_baseline"]
            yield from walk(node.get("children"))

    return set(walk(json.loads(_CATEGORY_TREE.read_text(encoding="utf-8"))))


def _nodes(value: object) -> list[dict[str, Any]]:
    result = []
    for node in _rows(value):
        code, name, bsr = node.get("node_id"), node.get("name"), node.get("bsr_baseline")
        if (
            isinstance(code, str)
            and isinstance(name, str)
            and type(bsr) is int
            and (code, name, bsr) in _categories()
        ):
            result.append(
                {
                    "node_id": code,
                    "name": name,
                    "bsr_baseline": bsr,
                    **_fields(node, {"level", "estimated_size"}),
                    "children": _nodes(node.get("children")),
                }
            )
    return result


def _review(raw: dict[str, Any]) -> dict[str, Any]:
    result = _fields(raw, _REVIEW)
    if isinstance(codes := raw.get("asins"), list):
        result["asins"] = [
            code.upper() for code in codes if isinstance(code, str) and is_safe_asin(code)
        ]
    return result


def _metrics(raw: dict[str, Any], stage: str, source: object) -> dict[str, Any]:
    if stage == "review":
        review = _review(raw)
        if isinstance(analysis := raw.get("analysis"), dict):
            review["analysis"] = _review(analysis)
        return review
    result = _fields(raw, _METRICS) | _amounts(
        raw, (*_FEES, "price_min", "price_max", "min_price", "max_price")
    )
    for key, upper in (("weights", 1), ("dimension_scores", 100)):
        if isinstance(scores := raw.get(key), dict):
            result[key] = _fields(scores, set(SCORE_DIMENSIONS), (0, upper))
    for key in ("price_stats", "rating_stats", "review_stats"):
        if isinstance(stats := raw.get(key), dict):
            result[key] = _fields(stats, {"sample_count", "currency"})
            if key == "price_stats":
                result[key].update(_amounts(stats, sorted(_STATS)))
            else:
                upper = 5 if key == "rating_stats" else 100_000_000
                result[key].update(_fields(stats, _STATS, (0, upper)))
    for key in ("trend_data", "peak_months"):
        if key in raw:
            points = (_fields(point, _POINT) for point in _rows(raw[key]))
            result[key] = [p for p in points if "label" in p and "value" in p]
    if isinstance(trend := raw.get("trend_evidence"), dict):
        result["trend_evidence"] = _fields(trend, {"earlier_avg", "recent_avg"})
    if stage == "category":
        if source == "memory.categories":
            result["nodes"] = _nodes(raw.get("nodes"))
        elif "nodes" in raw:
            result["nodes"] = []
    if "competitors" in raw:
        result["competitors"] = [
            item | _amounts(row, ("price",))
            for row in _rows(raw["competitors"])
            if "asin" in (item := _fields(row, _COMPETITOR))
        ]
    for key in ("offers", "suppliers"):
        if key in raw:
            result[key] = [
                _fields(row, _OFFER)
                | _amounts(row, ("unit_price", "estimated_revenue", "revenue_estimate"))
                for row in _rows(raw[key])
            ]
    if "keywords" in raw:
        result["keywords"] = [
            item | _amounts(row, ("cpc", "suggested_cpc"))
            for row in _rows(raw["keywords"])
            if (item := _fields(row, _KEYWORD)).get("keyword", "").casefold() in _catalog()
        ]
    return result


def _stage(row: dict[str, Any]) -> dict[str, Any]:
    result = _fields(row, _RESULT)
    if "stage" not in result:
        raise ValueError("未知调研阶段。")
    if (
        result["stage"] == "profit"
        and isinstance(version := row.get("source"), str)
        and version in _fee_options()["fee_schedule_version"]
    ):
        result["source"] = version
    if isinstance(data := row.get("data"), dict):
        result["data"] = _metrics(data, result["stage"], result.get("source"))
    if "status" in row and "status" not in result:
        raise SessionOnlyError("存在未完成的调研阶段。")
    if row.get("error"):
        result.setdefault("error", "阶段异常")
    if stage_has_failure(row) and not stage_has_failure(result):
        result["partial_failure"] = True
    return result


def _metric_lines(data: dict[str, Any], indent: str = "") -> Iterator[str]:
    """Render only projected fields. The order is independent of the input JSON."""
    for key, value in sorted(data.items()):
        label = f"{indent}- {key}"
        if isinstance(value, dict) and "cents" in value:
            yield f"{label} · {value['cents']} 分 ({value['currency']})"
        elif isinstance(value, dict):
            yield label
            yield from _metric_lines(value, indent + "  ")
        elif isinstance(value, list):
            for index, entry in enumerate(value, 1):
                if isinstance(entry, dict):
                    yield f"{label} {index}"
                    yield from _metric_lines(entry, indent + "  ")
                else:
                    yield f"{label} · {entry}"
        else:
            yield f"{label} · {value if value is not None else '未提供'}"


def _build_archived_markdown(
    title: str, market: str, rows: Sequence[dict[str, Any]], stop: object
) -> str:
    lines = [f"# {title} · {market}", ""]
    if stop:
        lines.extend([f"提前停止 · {stop}", ""])
    lines.extend(["| 阶段 | 状态 | 来源 | 证据 | 置信度 | 更新时间 |", "|---|---|---|---|---|---|"])
    for row in rows:
        evidence = (
            row.get("error")
            or row.get("evidence")
            or ("见下方结构化指标" if row.get("data") else "—")
        )
        lines.append(
            f"| {row['stage']} | {row.get('status', '—')} | {row.get('source', '—')} | "
            f"{evidence} | {row.get('confidence', '—')} | {row.get('updated_at', '—')} |"
        )
    for row in rows:
        data = row.get("data")
        if not data:
            continue
        lines.extend(["", f"## {row['stage']}", ""])
        if row["stage"] == "profit":
            lines.extend(["### 扣费范围表（分）", "", "| 项目 | 金额 |", "|---|---|"])
            for key in _FEES:
                amount = data.get(key)
                price = f"{amount['cents']} {amount['currency']}" if amount else "未提供"
                lines.append(f"| {key} | {price} |")
            data = {k: v for k, v in data.items() if k not in _FEES}
            lines.append("")
            if "profit_margin" in data:
                lines.append(f"- 利润率 {data.pop('profit_margin')}")
        lines.extend(_metric_lines(data))
    return "\n".join(lines)


def stage_has_failure(row: Mapping[str, Any]) -> bool:
    data = row.get("data")
    return (
        row.get("status") == "failed"
        or bool(row.get("partial_failure"))
        or bool(row.get("error"))
        or (isinstance(data, Mapping) and bool(data.get("failed")))
    )


def stage_is_terminal(row: Mapping[str, Any]) -> bool:
    status = row.get("status")
    return isinstance(status, str) and status in TERMINAL_STAGE_STATUSES


def _report_object(complete: Mapping[str, Any]) -> dict[str, Any]:
    report = complete.get("report_markdown") or complete.get("report")
    if isinstance(report, str) and report.lstrip().startswith("{"):
        try:
            report = json.loads(report)
        except (ValueError, RecursionError):
            return {}
    return report if isinstance(report, dict) else {}


def resolve_pipeline_stages(
    stage_rows: Sequence[Mapping[str, Any]], complete: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Combine evidence without mutating live events or replacing streamed progress."""
    rows = [dict(row) for row in stage_rows]
    details = _report_object(complete).get("stage_results")
    if not isinstance(details, dict):
        return rows
    seen = {row["stage"]: row for row in rows if isinstance(row.get("stage"), str)}
    for name, detail in details.items():
        if not isinstance(detail, dict):
            continue
        existing = seen.get(name)
        if existing is None:
            row = {**detail, "stage": name}
            # Metrics alone cannot establish that a stage finished.
            if "status" not in row and stage_has_failure(row):
                row["status"] = "failed"
            rows.append(row)
            continue
        if "status" in detail and detail["status"] != existing.get("status"):
            # Keep both observations so non-terminal and failed states take precedence.
            rows.append({**detail, "stage": name})
            if all(stage_is_terminal(r) and not stage_has_failure(r) for r in (existing, detail)):
                existing["status"] = None
            continue
        for flag in ("error", "partial_failure"):
            if detail.get(flag):
                existing[flag] = detail[flag]
        if isinstance(data := detail.get("data"), dict):
            live_data = existing.get("data")
            if not live_data:
                existing["data"] = data
            elif data.get("failed"):
                existing["data"] = (
                    {**live_data, "failed": data["failed"]}
                    if isinstance(live_data, Mapping)
                    else data
                )
    return rows


def _stop_code(complete: Mapping[str, Any]) -> str | None:
    stop = _report_object(complete).get("early_stop")
    code = stop.get("reason_code") if isinstance(stop, dict) else None
    return code if isinstance(code, str) and code in _ENUMS["early_stop_reason"] else None


def _completion(
    data: dict[str, Any], title: str, market: str, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    result = _fields(data, _USAGE)
    report = data.get("report_markdown") or data.get("report")
    if (
        not report
        or not isinstance(report, (str, dict))
        or (isinstance(report, str) and not report.strip())
    ):
        raise SessionOnlyError("缺少可保存的调研结果。")
    if reason := _stop_code(data):
        result["early_stop_reason"] = reason
    if not all(stage_is_terminal(row) for row in rows):
        raise SessionOnlyError("存在未完成的调研阶段。")
    if not any(row.get("status") in {"completed", "stopped"} for row in rows):
        if any(stage_has_failure(row) for row in rows):
            raise SessionOnlyError("调研存在失败阶段。")
        raise SessionOnlyError("缺少已完成的调研阶段。")
    result["report_markdown"] = _build_archived_markdown(
        title, market, rows, result.get("early_stop_reason")
    )
    result["report_reason"] = "归档摘要根据结构化结果重建。"
    return result


def _completed_result(row: Mapping[str, Any]) -> bool:
    data = row.get("data")
    return (
        not stage_has_failure(row)
        and isinstance(data, Mapping)
        and bool(data)
        and row.get("status", "completed") == "completed"
    )


def evaluate_terminal_status(
    error: str,
    estimate: Mapping[str, Any] | None,
    chat: ProductResearchChatResponse | None,
    pipeline: bool,
    stages: Sequence[Mapping[str, Any]],
    complete: Mapping[str, Any],
    early_stop_reason: str | None,
) -> tuple[str, bool]:
    if error or (pipeline and complete.get("error")):
        return "未完成", False
    if estimate is not None:
        if "status" in estimate:
            if estimate.get("status") == "failed":
                return "需补充信息", False
            if estimate.get("status") != "completed":
                return "未完成", False
        data = estimate.get("data")
        if stage_has_failure(estimate) or not isinstance(data, Mapping) or not data:
            return "需补充信息", False
        return "已测算", True
    if not pipeline:
        if chat is None:
            return "未完成", False
        if (
            chat.tool_result
            and "status" in chat.tool_result
            and not stage_is_terminal(chat.tool_result)
        ):
            return "未完成", False
        if chat.intent == "qna":
            return "问答已完成", False
        if chat.tool_result and stage_has_failure(chat.tool_result):
            return "部分数据缺失", False
        if chat.mode == "qna":
            return "需补充信息", False
        if not chat.tool_result or not _completed_result(chat.tool_result):
            return "未完成", False
        return "查询已完成", True

    rows = resolve_pipeline_stages(stages, complete)
    reason = early_stop_reason or _stop_code(complete)
    if not rows:
        if chat is not None and chat.report_markdown:
            return ("提前停止" if reason else "调研完成"), False
        return "未完成", False
    if not all(stage_is_terminal(row) for row in rows):
        return "未完成", False
    if any(stage_has_failure(row) for row in rows):
        return "部分数据缺失", False
    states = {row["status"] for row in rows}
    if reason:
        if states & {"completed", "stopped"} and states <= {"completed", "stopped", "skipped"}:
            return "提前停止", True
    elif "completed" in states and states <= {"completed", "skipped"}:
        return "调研完成", True
    return "未完成", False


def _chat_result(chat: ProductResearchChatResponse) -> ProductResearchChatResponse:
    if chat.intent not in _STAGES or chat.mode != "single_tool" or not chat.tool_result:
        raise ValueError("单项调研缺少可保存的结果。")
    title = _target(chat.keyword)
    tool = _stage({**chat.tool_result, "stage": chat.intent})
    if not isinstance(tool, dict) or not _completed_result(tool):
        raise ValueError("单项调研缺少可保存的结果。")
    usage = _fields(chat.model_dump(), _USAGE)
    usage.setdefault("early_stop_reason", None)
    return ProductResearchChatResponse(
        intent=chat.intent,
        intent_source=chat.intent_source,
        keyword=title,
        marketplace=chat.marketplace,
        additional_params=_parameters(chat.additional_params),
        mode=chat.mode,
        answer="",
        tool_result=tool,
        pipeline_stages=[],
        report_markdown="",
        **usage,
    )


def _valid_record_id(value: str) -> str:
    if not isinstance(value, str) or len(value) != 32 or value != value.lower():
        raise ValueError("记录编号无效。")
    try:
        parsed = UUID(hex=value)
    except ValueError as exc:
        raise ValueError("记录编号无效。") from exc
    if parsed.hex != value or parsed.version != 4 or parsed.variant != RFC_4122:
        raise ValueError("记录编号无效。")
    return value


def _authorized_scalar(path: tuple[str, ...], text: str) -> bool:
    if path == ("created",) and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})?", text
    ):
        try:
            datetime.fromisoformat(text)
            return True
        except ValueError:
            return False
    privacy = analyze_privacy(text)
    if privacy.original_export_allowed:
        return True
    key = path[-1]
    if path == ("inputs", "asins"):
        return all(is_safe_asin(code) for code in text.split(","))
    if key in {"query", "keyword", "asin"} or path[-2:] == ("asins", "[]"):
        return is_safe_asin(text)
    if path[-3:] == ("nodes", "[]", "node_id"):
        return any(code == text for code, _, _ in _categories())
    if key in {"profit_margin", "profit_margin_pct"} and privacy.detected_types in (
        (),
        ("private_number",),
    ):
        try:
            value = Decimal(text)
        except InvalidOperation:
            return False
        lower, upper = _BOUNDS[key]
        return (
            value.is_finite()
            and lower <= value <= upper
            and value.adjusted() >= -4096
            and _exact_margin(value)
        )
    return False


def _authorize_snapshot_leaves(projected: Snapshot) -> None:
    def walk(value: object, path: tuple[str, ...]) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if not path and key == "record_id":
                    continue
                if path == ("events", "[]", "data") and key == "report_markdown":
                    continue
                walk(child, (*path, key))
        elif isinstance(value, list):
            for child in value:
                walk(child, (*path, "[]"))
        elif (
            value is not None
            and not isinstance(value, bool)
            and not _authorized_scalar(path, str(value))
        ):
            raise SessionOnlyError("归档内容未通过隐私授权校验。")

    walk(projected.model_dump(mode="json"), ())


def project_safe_record(item: Snapshot) -> Snapshot:
    return _project_record(item, _valid_record_id(item.record_id))


def _project_record(item: Snapshot, record_id: str) -> Snapshot:
    """Build a fresh record. Only the full research form supplies a keyword as its query."""
    if item.error:
        raise SessionOnlyError("调研未完成。")
    if (
        isinstance(item.elapsed, bool)
        or not 0 <= item.elapsed <= 86400
        or not math.isfinite(item.elapsed)
    ):
        raise SessionOnlyError("调研耗时无效。")
    elapsed = round(float(item.elapsed), 3)
    if _number("elapsed", elapsed, (0, 86400)) is None:
        raise SessionOnlyError("调研耗时无效。")
    inputs = _parameters(item.inputs)
    chat = None
    estimate = None
    events: list[dict[str, object]] = []
    if item.chat is not None:
        if (
            item.stream
            or item.estimate is not None
            or item.chat.answer
            or item.chat.intent_source is not None
            or inputs.get("tool") != item.chat.intent
        ):
            raise ValueError("选品问答仅保留在当前会话。")
        chat = _chat_result(item.chat)
        title = chat.keyword
    elif item.estimate is not None:
        price, cost = inputs.get("selling_price", ""), inputs.get("cost_price", "")
        if not all(re.fullmatch(r"\d+(?:\.\d+)?", x) for x in (price, cost)):
            raise ValueError("测算缺少有效的售价或采购成本。")
        title = f"售价 {price} · 采购成本 {cost}"
        estimate = _stage({**item.estimate, "stage": "profit"})
        if item.stream or not estimate or not _completed_result(estimate):
            raise ValueError("缺少测算结果。")
    elif item.stream:
        if not item.events or item.events[-1].get("event") != "complete":
            raise SessionOnlyError("调研未完成。")
        terminal = item.events[-1].get("data")
        if not isinstance(terminal, dict) or terminal.get("error"):
            raise SessionOnlyError("调研未完成。")
        title = _target(item.query)
        stages = []
        for event in item.events[:-1]:
            name, data = event.get("event"), event.get("data")
            if name in ("complete", "error"):
                raise SessionOnlyError("调研事件状态不一致。")
            if name == "stage" and isinstance(data, dict):
                stages.append(data)

        stages = [_stage(row) for row in resolve_pipeline_stages(stages, terminal)]

        completion = _completion(terminal, title, Marketplace(item.market).value, stages)
        events.extend({"event": "stage", "data": row} for row in stages)
        events.append({"event": "complete", "data": completion})
    else:
        raise ValueError("缺少结构化调研结果。")
    projected = Snapshot(
        record_id=record_id,
        created=item.created,
        query=title,
        stream=item.stream,
        market=Marketplace(item.market).value,
        timeframe=_parameter("timeframe", item.timeframe) if item.timeframe else "",
        inputs=inputs,
        elapsed=elapsed,
        chat=chat,
        estimate=estimate,
        events=tuple(events),
    )
    _authorize_snapshot_leaves(projected)
    return projected


class Record(BaseModel):
    record_id: str
    created: datetime
    query: str
    kind: str
    status: str
    market: str


@dataclass(frozen=True)
class RecordPage:
    rows: list[Record]
    total: int
    number: int
    pages: int


@dataclass(frozen=True)
class ResearchHistory:
    directory: Path
    owner: str

    @classmethod
    def for_account(cls, endpoint: str | None, account_id: str, username: str) -> "ResearchHistory":
        scope = json.dumps([endpoint, account_id, username]).encode()
        directory = Path(os.environ.get("JUN_COMMERCE_HISTORY_DIR", "output/research"))
        return cls(directory, sha256(scope).hexdigest())

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.directory / "history.sqlite3"
        if not path.exists():
            path.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=3.0)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS research_v1(
                owner TEXT NOT NULL, record_id TEXT NOT NULL, created TEXT NOT NULL,
                query TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
                market TEXT NOT NULL, snapshot TEXT NOT NULL,
                PRIMARY KEY(owner, record_id))""")
            db.execute("CREATE INDEX IF NOT EXISTS recent ON research_v1(owner, created DESC)")
            yield db

    def save(self, item: Snapshot, kind: str, status: str) -> None:
        try:
            item = project_safe_record(item)
            expected_kind = "完整调研"
            if item.chat is not None:
                expected_kind = "单项查询"
            elif item.estimate is not None:
                expected_kind = "单品利润测算"
            rows = [data for event in item.events[:-1] if isinstance(data := event["data"], dict)]
            terminal = item.events[-1]["data"] if item.events else {}
            if not isinstance(terminal, dict):
                raise SessionOnlyError("调研未完成。")
            label, archivable = evaluate_terminal_status(
                item.error,
                item.estimate,
                item.chat,
                item.stream,
                rows,
                terminal,
                terminal.get("early_stop_reason"),
            )
            if label == "部分数据缺失":
                raise SessionOnlyError("调研存在失败阶段。")
            alias = kind == "单品利润测算" and status == "单品测算完成" and label == "已测算"
            if not archivable or kind != expected_kind or (status != label and not alias):
                raise SessionOnlyError("仅归档已完成的调研。")
        except SessionOnlyError:
            raise
        except (ValueError, TypeError) as exc:
            raise SessionOnlyError("结果无法安全归档。") from exc
        with self._connect() as db:
            db.execute(
                "INSERT INTO research_v1 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.owner,
                    item.record_id,
                    item.created.isoformat(),
                    item.query,
                    kind,
                    status,
                    item.market,
                    item.model_dump_json(),
                ),
            )

    def records(self, keyword: str, kind: str) -> list[Record]:
        return self.search(keyword, kind, page_size=None).rows

    def search(
        self,
        keyword: str,
        kind: str,
        market: str = "",
        *,
        number: int = 1,
        page_size: int | None = 10,
        current: Sequence[Record] = (),
    ) -> RecordPage:
        """Page summaries only. A running or unsaved task can also be in the current session."""
        if page_size is not None and page_size < 1:
            raise ValueError("Invalid page size")
        columns = "record_id,created,query,kind,status,market"
        source = f"SELECT {columns} FROM research_v1 WHERE owner=?"
        params = [self.owner]
        if current:
            # Resolve duplicates before counting and paging, even if a worker just saved a row.
            values = ",".join("(?,?,?,?,?,?)" for _ in current)
            source = (
                f"WITH live({columns}) AS (VALUES {values}) "
                f"{source} AND record_id NOT IN (SELECT record_id FROM live) "
                f"UNION ALL SELECT {columns} FROM live"
            )
            params = [
                field
                for r in current
                for field in (
                    r.record_id,
                    r.created.isoformat(),
                    r.query,
                    r.kind,
                    r.status,
                    r.market,
                )
            ] + params
        results = f"FROM ({source}) WHERE 1=1"
        for condition, value in (
            ("instr(lower(query),lower(?))>0", keyword),
            ("kind=?", kind),
            ("market=?", market),
        ):
            if value:
                results += f" AND {condition}"
                params.append(value)
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            total = db.execute(f"SELECT count(*) {results}", params).fetchone()[0]
            size = page_size or max(1, total)
            pages = max(1, (total + size - 1) // size)
            number = min(max(1, number), pages)
            rows = db.execute(
                f"SELECT {columns} {results} ORDER BY created DESC,record_id DESC LIMIT ? OFFSET ?",
                (*params, size, (number - 1) * size),
            )
            return RecordPage([Record.model_validate(dict(r)) for r in rows], total, number, pages)

    def read(self, record_id: str) -> Snapshot | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT snapshot FROM research_v1 WHERE owner=? AND record_id=?",
                (self.owner, record_id),
            ).fetchone()
        if not row:
            return None
        item = Snapshot.model_validate_json(row[0])
        # Older research rows may still contain original copy. Never export it on replay.
        if item.stream or item.estimate is not None or "tool" in item.inputs:
            return _project_record(item, item.record_id)
        return item
