"""Private, per-account snapshots on the Streamlit host. No HTTP clients or credentials."""

import json
import os
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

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


_STAGES = {stage.value for stage in PipelineStage}
_PARAMS = RESEARCH_PARAM_KEYS | {"target", "tool"}
_USAGE = frozenset(
    [
        "research_data_mode",
        "direct_attempts",
        "cache_hits",
        "paid_attempts",
        "paid_limit",
        "paid_limited",
        "paid_requests",
        "llm_provider",
        "llm_attempts",
        "report_source",
        "report_reason",
        "narrative_summary",
        "narrative_action",
        "report_fallback_used",
        "early_stop",
        "early_stop_reason",
        "report_markdown",
    ]
)
_RESULT = frozenset(
    [
        "stage",
        "index",
        "status",
        "tool_name",
        "data",
        "source",
        "evidence",
        "confidence",
        "updated_at",
        "cached",
        "error",
        "partial_failure",
    ]
)
_DATA = frozenset(
    [
        "keyword",
        "marketplace",
        "total_product_count",
        "price_stats",
        "rating_stats",
        "review_stats",
        "brand_count",
        "brand_concentration",
        "top_brands",
        "new_product_count",
        "new_product_ratio",
        "note",
        "currency",
        "cents",
        "mean",
        "median",
        "minimum",
        "maximum",
        "std_dev",
        "sample_count",
        "brand",
        "product_count",
        "share",
        "timeframe",
        "direction",
        "growth_rate",
        "yoy_growth",
        "peak_months",
        "trend_data",
        "trend_evidence",
        "earlier_period",
        "recent_period",
        "earlier_avg",
        "recent_avg",
        "formula",
        "rank",
        "year",
        "month",
        "label",
        "value",
        "competitors",
        "competitor_count",
        "price_min",
        "price_max",
        "avg_rating",
        "asins",
        "asin",
        "title",
        "price",
        "rating",
        "review_count",
        "bsr",
        "estimated_monthly_sales",
        "listing_quality_score",
        "selling_price",
        "cost_price",
        "referral_fee",
        "fba_fulfillment",
        "storage_fee",
        "shipping_fee",
        "import_duty",
        "total_fees",
        "net_profit",
        "profit_margin",
        "profit_margin_pct",
        "fee_schedule_version",
        "root_query",
        "max_depth",
        "nodes",
        "is_estimated",
        "node_id",
        "name",
        "level",
        "bsr_baseline",
        "estimated_size",
        "children",
        "total_reviews",
        "average_rating",
        "rating_distribution",
        "positive_ratio",
        "neutral_ratio",
        "negative_ratio",
        "praise_points",
        "pain_points",
        "improvement_suggestions",
        "seed_keyword",
        "keywords",
        "core_keywords",
        "long_tail_keywords",
        "low_competition_keywords",
        "used_fallback",
        "word_count",
        "search_volume",
        "competition",
        "suggested_cpc",
        "is_long_tail",
        "product_name",
        "platforms",
        "offers",
        "min_price",
        "max_price",
        "supplier_name",
        "platform",
        "unit_price",
        "moq",
        "store_rating",
        "revenue_estimate",
        "url",
        "total_score",
        "dimension_scores",
        "weights",
        "grade",
        "recommended_action",
        "advice",
        "failed",
    ]
)
# Decimal fields use the API's exact decimal serialization. Free text, including
# evidence and report prose, always goes through the shared privacy check.
_DECIMALS = {
    "mean",
    "median",
    "minimum",
    "maximum",
    "std_dev",
    "share",
    "brand_concentration",
    "new_product_ratio",
    "growth_rate",
    "yoy_growth",
    "earlier_avg",
    "recent_avg",
    "value",
    "rating",
    "avg_rating",
    "profit_margin",
    "profit_margin_pct",
    "average_rating",
    "positive_ratio",
    "neutral_ratio",
    "negative_ratio",
    "store_rating",
    "total_score",
    *SCORE_DIMENSIONS,
}
_CATEGORY_TREE = (
    Path(__file__).resolve().parents[4] / "data/golden/product_research/categories.json"
)
_ISO_TIMESTAMP = re.compile(
    r"(?<!\w)[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})?(?!\w|[.+-][0-9])"
)
_CREDENTIAL = re.compile(
    r"(?i)(?:password|passwd|secret|token|api[ _-]?key|authorization|bearer\s+|\bsk-)"
)


def _valid_timestamp(value: str) -> bool:
    if not _ISO_TIMESTAMP.fullmatch(value):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _safe_text(value: str) -> bool:
    return not _CREDENTIAL.search(value) and analyze_privacy(value).original_export_allowed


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
    if _CREDENTIAL.search(value):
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
    if canonical and _safe_text(value) and _safe_text(canonical):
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


def _parameter(key: str, value: str) -> str:
    if key == "asins":
        codes = value.split(",")
        if len(codes) <= 20 and all(is_safe_asin(code) for code in codes):
            return value.upper()
        raise SessionOnlyError("无效的商品编号。")
    if not _safe_text(value):
        raise SessionOnlyError("参数无法安全归档。")
    if key == "category_name":
        return _target(value)
    if key == "timeframe":
        if period := normalize_timeframe(value):
            return period
    elif key == "size_tier":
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


def _project(
    value: Any,
    allowed: frozenset[str],
    *,
    stage: str = "",
    catalog: frozenset[tuple[str, str]] = frozenset(),
) -> Any:
    """Copy only result fields understood by the replay view, including nested lists."""
    if isinstance(value, dict):
        result: dict[str, object] = {}
        if stage == "category" and value.get("source") == "memory.categories":
            catalog = frozenset(
                _category_ids(json.loads(_CATEGORY_TREE.read_text(encoding="utf-8")))
            )
        for key, child in value.items():
            if key not in allowed:
                continue
            keys = _DATA
            if key == "data" and stage == "review":
                keys = _DATA | {"reviews"}
            elif key == "reviews":
                keys = frozenset({"asin", "rating", "text", "marketplace", "sentiment", "aspect"})
            elif key in ("weights", "dimension_scores"):
                keys = frozenset(SCORE_DIMENSIONS)
            elif key == "rating_distribution":
                keys = frozenset("12345")
            elif key == "paid_requests":
                keys = frozenset({"source", "outcome"})
            if key in ("node_id", "asin") and isinstance(child, int):
                child = str(child)
            if isinstance(child, str):
                if key in _DECIMALS and re.fullmatch(r"-?\d{1,8}\.\d+(?:E[+-]?\d+)?", child):
                    result[key] = child
                    continue
                if _CREDENTIAL.search(child):
                    if key not in {
                        "evidence",
                        "note",
                        "report_reason",
                        "narrative_summary",
                        "narrative_action",
                    }:
                        raise ValueError("结果含有无法安全归档的内容。")
                    result[key] = "内容未归档"
                elif key == "updated_at" and _valid_timestamp(child):
                    result[key] = child
                else:
                    pair = (child, str(value.get("bsr_baseline")))
                    if (
                        key == "node_id"
                        and type(value.get("bsr_baseline")) is int
                        and pair in catalog
                    ):
                        result[key] = child
                    else:
                        result[key] = analyze_privacy(child).redacted_text
                continue
            result[key] = _project(
                child,
                keys,
                catalog=catalog if key in ("data", "nodes", "children") else frozenset(),
            )
        return result
    if isinstance(value, list):
        return [_project(child, allowed, catalog=catalog) for child in value]
    if isinstance(value, str) and not _safe_text(value):
        raise ValueError("结果含有无法安全归档的内容。")
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    raise ValueError("不支持的结果格式。")


def _stage(row: dict[str, object]) -> dict[str, object]:
    stage = row.get("stage")
    if not isinstance(stage, str) or stage not in _STAGES:
        raise ValueError("未知调研阶段。")
    return dict(_project(row, _RESULT, stage=stage))


def _category_ids(nodes: object) -> Iterator[tuple[str, str]]:
    if not isinstance(nodes, list):
        return
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_id, bsr = node.get("node_id"), node.get("bsr_baseline")
        if isinstance(node_id, str) and isinstance(bsr, int):
            yield node_id, str(bsr)
        yield from _category_ids(node.get("children"))


def _report_text(report: str, stages: Sequence[dict[str, object]]) -> str:
    if _CREDENTIAL.search(report):
        raise ValueError("结果含有无法安全归档的内容。")
    categories: set[tuple[str, str]] = set()
    timestamps: set[str] = set()
    for row in stages:
        updated_at = row.get("updated_at")
        if isinstance(updated_at, str) and _valid_timestamp(updated_at):
            timestamps.add(updated_at)
        data = row.get("data")
        if (
            row.get("stage") == "category"
            and row.get("source") == "memory.categories"
            and isinstance(data, dict)
        ):
            categories.update(_category_ids(data.get("nodes")))

    spans: list[tuple[int, int]] = [
        match.span() for match in _ISO_TIMESTAMP.finditer(report) if match[0] in timestamps
    ]
    for match in re.finditer(r"\(([0-9]+)(?=, BSR ([0-9]+), )", report):
        if (match[1], match[2]) not in categories:
            continue
        if analyze_privacy(match[1]).detected_types != ("private_number",):
            continue
        spans.append(match.span(1))

    parts: list[str] = []
    start = 0
    for left, right in sorted(spans):
        if left < start:
            continue
        parts.append(analyze_privacy(report[start:left]).redacted_text)
        parts.append(report[left:right])
        start = right
    parts.append(analyze_privacy(report[start:]).redacted_text)
    return "".join(parts)


def _completion(
    data: dict[str, object], title: str, market: str, rows: Sequence[dict[str, object]]
) -> dict[str, Any]:
    """Project the fallback JSON separately so its keys and values follow the result schema."""
    report = data.get("report_markdown", "")
    if not isinstance(report, str):
        raise ValueError("无法归档此报告格式。")
    if not data.get("report_fallback_used"):
        result = dict(_project(data, _USAGE - {"report_markdown"}))
        if "report_markdown" in data:
            result["report_markdown"] = _report_text(report, rows)
        return result
    payload = json.loads(report)
    if not isinstance(payload, dict) or not isinstance(payload.get("stage_results"), dict):
        raise ValueError("缺少可供归档的报告明细。")
    stages = {
        name: _project(row, _RESULT, stage=name)
        for name, row in payload["stage_results"].items()
        if name in _STAGES and isinstance(row, dict)
    }
    if not stages:
        raise ValueError("缺少可供归档的报告明细。")
    stop_keys = frozenset(
        {"stage", "reason_code", "message", "recommendation", "target_profit_margin"}
    )
    result = dict(_project(data, _USAGE - {"report_markdown"}))
    result["report_markdown"] = json.dumps(
        {
            "keyword": title,
            "marketplace": market,
            "stage_results": stages,
            "early_stop": _project(payload.get("early_stop"), stop_keys),
            "error": _project(payload.get("error"), frozenset()),
        },
        ensure_ascii=False,
        indent=2,
    )
    return result


def _completed_result(row: dict[str, object]) -> bool:
    data = row.get("data")
    return (
        isinstance(data, dict)
        and bool(data)
        and not data.get("failed")
        and not row.get("error")
        and row.get("status", "completed") == "completed"
    )


def _chat_result(chat: ProductResearchChatResponse) -> ProductResearchChatResponse:
    if chat.intent not in _STAGES or chat.mode != "single_tool" or not chat.tool_result:
        raise ValueError("单项调研缺少可保存的结果。")
    title = _target(chat.keyword)
    tool = _project(chat.tool_result, _RESULT, stage=chat.intent)
    if not isinstance(tool, dict) or not _completed_result(tool):
        raise ValueError("单项调研缺少可保存的结果。")
    metadata = chat.model_dump(include=set(_USAGE))
    metadata["report_markdown"] = ""
    usage = _completion(metadata, title, chat.marketplace.value if chat.marketplace else "", ())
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
        **usage,
    )


def project_safe_record(item: Snapshot) -> Snapshot:
    """Build a fresh record. Only the full research form supplies a keyword as its query."""
    if item.error:
        raise SessionOnlyError("调研未完成。")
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
        estimate = _project(item.estimate, _RESULT)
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
                row = _stage(data)
                stages.append(row)
                events.append({"event": name, "data": row})
        completion = _completion(terminal, title, item.market, stages)
        if not completion.get("report_markdown", "").strip():
            raise SessionOnlyError("缺少可保存的调研结果。")
        events.append({"event": "complete", "data": completion})
    else:
        raise ValueError("缺少结构化调研结果。")
    if not re.fullmatch(r"[0-9a-f]{32}", item.record_id) and (
        not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", item.record_id) or not _safe_text(item.record_id)
    ):
        raise ValueError("无效的记录编号。")
    return Snapshot(
        record_id=item.record_id,
        created=item.created,
        query=title,
        stream=item.stream,
        market=Marketplace(item.market).value,
        timeframe=_parameter("timeframe", item.timeframe) if item.timeframe else "",
        inputs=inputs,
        elapsed=item.elapsed,
        chat=chat,
        estimate=estimate,
        events=tuple(events),
    )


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
        if item.chat is not None:
            completed = kind == "单项查询" and status == "查询已完成"
        elif item.estimate is not None:
            completed = kind == "单品利润测算" and status in {"已测算", "单品测算完成"}
        else:
            completed = kind == "完整调研" and status in {"调研完成", "提前停止"}
        try:
            item = project_safe_record(item)
            if not completed:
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
        return Snapshot.model_validate_json(row[0]) if row else None
