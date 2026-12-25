from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from typing import TYPE_CHECKING, Any, cast

from jun_commerce.domain.product_research.calculators import (
    compute_category_tree,
    compute_competitor_analysis,
    compute_composite_score,
    compute_keyword_research,
    compute_market_overview,
    compute_profit_breakdown,
    compute_review_analysis,
    compute_supplier_sourcing,
    compute_trend_analysis,
    evaluate_stage,
)
from jun_commerce.domain.product_research.intent import (
    COST_KEYS,
    build_intent_messages,
    coerce_parsed_intent,
    detect_language,
    is_invalid_zero_timeframe,
    normalize_timeframe,
    parse_intent_rule_based,
    query_message,
)
from jun_commerce.domain.product_research.models import (
    PIPELINE_STAGE_ORDER,
    CompetitorAnalysis,
    CompositeScoreInput,
    EarlyStopDecision,
    MarketOverview,
    Marketplace,
    ParsedIntent,
    PipelineRunResult,
    PipelineStage,
    ProfitBreakdown,
    ProfitInput,
    ResearchIntent,
    ResearchResponse,
    ReviewAnalysis,
    SizeTier,
    SupplierSourcingAnalysis,
    ToolResult,
    TrendAnalysis,
    contains_unsupported,
    validate_target,
)
from jun_commerce.domain.product_research.ports import (
    CategoryDataPort,
    CompetitorDataPort,
    KeywordDataPort,
    MarketDataPort,
    ResearchFeeSchedulePort,
    ResearchToolPort,
    ReviewDataPort,
    SupplierSourcingPort,
    TrendDataPort,
)
from jun_commerce.domain.product_research.prompts import build_research_qna_system_prompt
from jun_commerce.domain.product_research.report import (
    build_report_fallback_payload,
    render_research_report,
)
from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.shared.ports import LLMMessage, LLMPort

if TYPE_CHECKING:
    from jun_commerce.infrastructure.scrapers.cache import ResearchTTLCache

_PIPELINE_RESULTS: ContextVar[Mapping[PipelineStage, ToolResult[object]] | None] = ContextVar(
    "research_pipeline_results", default=None
)
_DIMENSIONS = ("demand", "trend", "competition", "profit", "supply_chain")
_TOOL_PARAMS = {
    "category_name",
    "max_depth",
    "max_reviews",
    "max_keywords",
    "platforms",
    "min_price",
    "max_price",
    "max_moq",
    *_DIMENSIONS,
    *(name + "_score" for name in _DIMENSIONS),
}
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


def _score_input(
    keyword: str, results: Mapping[PipelineStage, ToolResult[object]]
) -> CompositeScoreInput | None:
    market = results[PipelineStage.MARKET_OVERVIEW].data
    trend = results[PipelineStage.TREND].data
    competitors = results[PipelineStage.COMPETITOR].data
    profit = results[PipelineStage.PROFIT].data
    supply = results[PipelineStage.SUPPLIER].data
    if not (
        isinstance(market, MarketOverview)
        and market.total_product_count
        and isinstance(trend, TrendAnalysis)
        and trend.trend_evidence
        and isinstance(competitors, CompetitorAnalysis)
        and competitors.competitor_count
        and isinstance(profit, ProfitBreakdown)
        and profit.profit_margin is not None
        and isinstance(supply, SupplierSourcingAnalysis)
        and supply.offers
    ):
        return None
    # 样本量与报价数采用饱和曲线，竞争按平均星级反向映射，利润按实际百分比。
    with localcontext() as ctx:
        ctx.prec = 28
        demand = Decimal(market.total_product_count)
        count = Decimal(len(supply.offers))
        competition = (
            Decimal(100) - competitors.avg_rating * 20
            if competitors.avg_rating is not None
            else Decimal(100) / (1 + competitors.competitor_count)
        )
        return CompositeScoreInput(
            keyword,
            100 * demand / (demand + 1),
            Decimal({"up": 100, "stable": 50, "down": 0}[trend.direction.value]),
            competition,
            min(Decimal(100), max(Decimal(0), profit.profit_margin * 100)),
            100 * count / (count + 1),
        )


_MISSING_SCHEDULE = "missing_fee_schedule"
_UNLISTED_CATEGORY = "unlisted_referral_category"
_INVALID_WINDOW = "empty or duplicate timeframe"


def _invalid_category(params: Mapping[str, str]) -> bool:
    return "category" in params and not params["category"].strip()


def _profit_requested(params: Mapping[str, str], profit: ProfitInput | None) -> bool:
    return profit is not None or bool(params.keys() & COST_KEYS) or _invalid_category(params)


_COST_CONFLICT = "Missing or conflicting explicit cost parameters"


def _profit_input(
    params: Mapping[str, str], marketplace: Marketplace, currency: str, profit: ProfitInput | None
) -> ProfitInput:
    code = params.get("currency", currency).strip().upper()
    if profit is not None and "currency" in params and code != profit.selling_price.currency:
        raise ValueError(_COST_CONFLICT)

    def money(key: str) -> Money:
        if not re.fullmatch(r"-?\d+(?:\.\d{1,2})?", params[key]):
            raise ValueError("invalid money")
        return Money.from_str(params[key], code)

    if "weight_grams" in params and not re.fullmatch(r"[0-9]+", params["weight_grams"]):
        raise ValueError("invalid weight")
    if "duty_rate" in params and not re.fullmatch(
        r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", params["duty_rate"]
    ):
        raise ValueError("invalid duty rate")
    shipping = money("shipping_fee") if "shipping_fee" in params else None
    duty = Decimal(params["duty_rate"]) if "duty_rate" in params else None
    if profit is None:
        return ProfitInput(
            money("selling_price"),
            money("cost_price"),
            int(params["weight_grams"]),
            SizeTier(params["size_tier"]),
            marketplace,
            params.get("category"),
            shipping,
            duty,
        )

    for key in ("selling_price", "cost_price"):
        if key in params and money(key) != getattr(profit, key):
            raise ValueError(_COST_CONFLICT)
    if (
        ("weight_grams" in params and int(params["weight_grams"]) != profit.weight_grams)
        or ("size_tier" in params and SizeTier(params["size_tier"]) != profit.size_tier)
        or (shipping is not None and profit.shipping_fee not in (None, shipping))
        or (duty is not None and profit.duty_rate not in (None, duty))
    ):
        raise ValueError(_COST_CONFLICT)
    return replace(
        profit,
        shipping_fee=profit.shipping_fee if shipping is None else shipping,
        duty_rate=profit.duty_rate if duty is None else duty,
    )


class ProductResearchService:
    def __init__(
        self,
        market_data: MarketDataPort,
        trend_data: TrendDataPort,
        competitor_data: CompetitorDataPort,
        fee_schedule_port: ResearchFeeSchedulePort,
        llm: LLMPort | None = None,
        extra_tools: Mapping[ResearchIntent, ResearchToolPort[object]] | None = None,
        clock: Callable[[], datetime] | None = None,
        target_profit_margin: Decimal = Decimal("0.25"),
        report_renderer: Callable[..., str] | None = None,
        category_data: CategoryDataPort | None = None,
        review_data: ReviewDataPort | None = None,
        keyword_data: KeywordDataPort | None = None,
        supplier_data: SupplierSourcingPort | None = None,
        cache: ResearchTTLCache | None = None,
        keyword_fallbacks: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.cache = cache
        self.category_data = category_data or cast(CategoryDataPort, market_data)
        self.review_data = review_data or cast(ReviewDataPort, market_data)
        self.keyword_data = keyword_data or cast(KeywordDataPort, market_data)
        self.supplier_data = supplier_data or cast(SupplierSourcingPort, market_data)
        self.keyword_fallbacks = keyword_fallbacks or {}
        self.market_data = market_data
        self.trend_data = trend_data
        self.competitor_data = competitor_data
        self.fees = fee_schedule_port
        self.llm = llm
        self.tools = dict(extra_tools or {})
        self.clock = clock or (lambda: datetime.now(UTC))
        self.target = validate_target(target_profit_margin)
        self.renderer = report_renderer or render_research_report

    def cache_stats(self) -> dict[str, int]:
        return (
            self.cache.stats() if self.cache else dict(entries=0, hits=0, misses=0, ttl_seconds=0)
        )

    def clear_cache(self) -> int:
        return self.cache.clear() if self.cache else 0

    def classify_intent(self, user_input: str) -> ParsedIntent:
        if self.llm:
            try:
                content = self.llm.complete(
                    build_intent_messages(user_input), temperature=0.0
                ).content.strip()
                match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.I | re.S)
                payload = json.loads(match[1] if match else content, parse_float=Decimal)
                if isinstance(payload, dict):
                    parsed = coerce_parsed_intent(payload, user_input)
                    grounded = {
                        k: v
                        for k, v in parsed.additional_params.items()
                        if k not in _TOOL_PARAMS or v.casefold() in user_input.casefold()
                    }
                    return replace(parsed, additional_params=grounded)
            except Exception:
                pass
        parsed = parse_intent_rule_based(user_input)
        params = dict(parsed.additional_params)
        for token in user_input.split():
            name, sep, value = token.partition("=")
            if sep and name in _TOOL_PARAMS:
                params[name] = value
        return replace(parsed, additional_params=params)

    def answer_qna(self, user_input: str) -> str:
        lang = detect_language(user_input)
        if self.llm:
            try:
                system = LLMMessage("system", build_research_qna_system_prompt(lang))
                answer = self.llm.complete((system, query_message(user_input))).content.strip()
                if answer:
                    return answer
            except Exception:
                pass
        return {
            "zh": "选品时可先核查需求趋势和竞品，再核对成本。请提供商品关键词与目标站点。",
            "en": "Check demand and costs. Please share a keyword and marketplace.",
            "ja": "商品のキーワードと対象のマーケットを教えてください。",
        }[lang]

    def handle_query(
        self,
        user_input: str,
        *,
        profit_input: ProfitInput | None = None,
        target_profit_margin: Decimal | None = None,
        report_language: str | None = None,
    ) -> ResearchResponse:
        parsed = self.classify_intent(user_input)
        if parsed.intent is ResearchIntent.QNA:
            return ResearchResponse(parsed, "qna", answer=self.answer_qna(user_input))
        params = parsed.additional_params
        if parsed.intent is ResearchIntent.FULL_PIPELINE:
            run = self.run_full_pipeline(
                parsed.keyword,
                parsed.marketplace,
                additional_params=params,
                profit_input=profit_input,
                target_profit_margin=target_profit_margin,
                report_language=report_language or detect_language(user_input),
            )
            return ResearchResponse(parsed, "full_pipeline", pipeline_result=run)
        result = self._execute(PipelineStage(parsed.intent.value), parsed, profit_input)
        if result.error is not None:
            reason = result.error
            if parsed.intent is ResearchIntent.SUPPLIER and isinstance(
                result.data, SupplierSourcingAnalysis
            ):
                # 兼容既有空供应商问答回退码。
                reason = "P1 工具未注册"
            return ResearchResponse(
                parsed,
                "qna",
                answer=self.answer_qna(user_input),
                fallback_from=parsed.intent,
                fallback_reason=reason,
            )
        return ResearchResponse(parsed, "single_tool", tool_result=result)

    def run_full_pipeline(
        self,
        keyword: str,
        marketplace: Marketplace = Marketplace.US,
        *,
        additional_params: Mapping[str, str] | None = None,
        profit_input: ProfitInput | None = None,
        target_profit_margin: Decimal | None = None,
        report_language: str = "zh",
    ) -> PipelineRunResult:
        target = validate_target(
            self.target if target_profit_margin is None else target_profit_margin
        )
        params = {k: v for k, v in (additional_params or {}).items() if k != "asins"}
        profit_requested = _profit_requested(params, profit_input)
        results: dict[PipelineStage, ToolResult[object]] = {}
        asins: tuple[str, ...] = ()
        stop = None
        for stage in PIPELINE_STAGE_ORDER:
            current = (
                {**params, "asins": ",".join(asins)} if stage is PipelineStage.REVIEW else params
            )
            request = ParsedIntent(ResearchIntent(stage.value), keyword, marketplace, current)
            token = _PIPELINE_RESULTS.set(results)
            try:
                result = self._execute(stage, request, profit_input)
            finally:
                _PIPELINE_RESULTS.reset(token)
            results[stage] = result
            if stage is PipelineStage.TREND and result.error == _INVALID_WINDOW:
                stop = EarlyStopDecision(
                    stage, "trend_indeterminate", "趋势时间窗口缺失或冲突", "核对趋势时间窗口后重试"
                )
                break
            if stage is PipelineStage.COMPETITOR and isinstance(result.data, CompetitorAnalysis):
                asins = result.data.asins
            stop = evaluate_stage(
                stage,
                result.data,
                target,
                profit_requested=profit_requested
                or result.error in {_UNLISTED_CATEGORY, _MISSING_SCHEDULE},
                failed=result.error is not None,
            )
            if stop:
                break
        review = results.get(PipelineStage.REVIEW)
        report_results = results.copy()
        if report_language == "en" and review and isinstance(review.data, ReviewAnalysis):
            suggestions = tuple(
                _EN_IMPROVEMENTS.get(item, item) for item in review.data.improvement_suggestions
            )
            report_results[PipelineStage.REVIEW] = replace(
                review, data=replace(review.data, improvement_suggestions=suggestions)
            )
        run = PipelineRunResult(
            keyword,
            marketplace,
            target,
            tuple(results),
            report_results,
            stop,
            report_language=report_language,
        )
        fallback = False
        try:
            report = self.renderer(
                keyword, marketplace, run.stage_results, early_stop=stop, language=report_language
            )
            if not isinstance(report, str) or not report.strip():
                raise ValueError("empty report")
        except Exception as exc:
            fallback = True
            payload = build_report_fallback_payload(
                keyword,
                marketplace,
                report_results,
                early_stop=stop,
                error=type(exc).__name__,
                language=report_language,
            )
            report = json.dumps(
                payload, ensure_ascii=report_language == "en", indent=2, allow_nan=False
            )
        # 报告使用领域模型，对外保留既有评论 ASIN 映射。
        if review and isinstance(review.data, ReviewAnalysis):
            payload_review: dict[str, object] = {"asins": review.data.asins}
            if review.data.total_reviews:
                payload_review["analysis"] = review.data
            else:
                payload_review["reviews"] = ()
            results[PipelineStage.REVIEW] = replace(review, data=payload_review)
        return replace(
            run, stage_results=results, report_markdown=report, report_fallback_used=fallback
        )

    def _execute(
        self,
        stage: PipelineStage,
        request: ParsedIntent,
        profit: ProfitInput | None,
    ) -> ToolResult[object]:
        previous = _PIPELINE_RESULTS.get()
        score = None
        if stage is PipelineStage.SCORE and previous is not None:
            try:
                score = _score_input(request.keyword, previous)
            except (ArithmeticError, ValueError, TypeError):
                score = None
            if request.intent not in self.tools:
                request = replace(request, additional_params={})
        if not self.cache:
            return self._run_tool(stage, request, profit, score)
        key = self.cache.make_cache_key(
            stage.value,
            request.marketplace.value,
            {
                "keyword": request.keyword,
                "params": dict(request.additional_params),
                "profit": profit if stage is PipelineStage.PROFIT else None,
                "score": score,
                "pipeline": previous is not None and stage is PipelineStage.SCORE,
            },
        )
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        result = self._run_tool(stage, request, profit, score)
        self.cache.set(key, result)
        return result

    def _run_tool(
        self,
        stage: PipelineStage,
        request: ParsedIntent,
        profit: ProfitInput | None,
        score: CompositeScoreInput | None,
    ) -> ToolResult[object]:
        key, market, params = request.keyword, request.marketplace, request.additional_params
        raw_period = params.get("timeframe", "12m")
        timeframe = normalize_timeframe(raw_period) or raw_period.strip().casefold()

        def low(data: object, reason: str) -> ToolResult[object]:
            return ToolResult(
                stage.value, data, stage.value, reason, Confidence.LOW, self.clock(), error=reason
            )

        try:
            data: object
            if stage is PipelineStage.MARKET_OVERVIEW:
                rows, source, stamp = self.market_data.fetch_market_listings(key, market)
                overview = compute_market_overview(key, market, rows)
                data, count = overview, overview.total_product_count
            elif stage is PipelineStage.TREND:
                if not timeframe or is_invalid_zero_timeframe(raw_period):
                    error_reason = "invalid zero timeframe" if timeframe else _INVALID_WINDOW
                    return low(
                        compute_trend_analysis(key, market, (), timeframe=timeframe), error_reason
                    )
                points, source, stamp = self.trend_data.fetch_trend_series(key, market, timeframe)
                trend = compute_trend_analysis(key, market, points, timeframe=timeframe)
                data, count = trend, len(trend.trend_data)
                if not trend.trend_evidence:
                    return ToolResult(
                        stage.value,
                        data,
                        source,
                        "趋势数据不足",
                        Confidence.LOW,
                        stamp,
                        error="趋势数据不足",
                    )
            elif stage is PipelineStage.COMPETITOR:
                if "asins" in params:
                    filter_asins = tuple(a.strip() for a in params["asins"].split(",") if a.strip())
                    if not filter_asins:
                        return low(
                            compute_competitor_analysis(key, market, ()),
                            "empty or conflicting asins",
                        )
                    rows, source, stamp = self.competitor_data.fetch_competitors(
                        key, market, filter_asins
                    )
                else:
                    rows, source, stamp = self.competitor_data.fetch_competitors(key, market)
                competitors = compute_competitor_analysis(key, market, rows)
                data, count = competitors, competitors.competitor_count
            elif stage is PipelineStage.PROFIT:
                requested = _profit_requested(params, profit)
                if not requested and not params.keys() & {"category", "fee_schedule_version"}:
                    return low(None, "未提供成本参数，待补充成本")
                version = params.get("fee_schedule_version")
                try:
                    fees = (
                        None
                        if version is not None and not version.strip()
                        else self.fees.get_fee_schedule(market, version)
                    )
                except Exception as exc:
                    if version is None:
                        raise
                    return ToolResult(
                        stage.value,
                        None,
                        stage.value,
                        f"Fee schedule {version or 'default'} unavailable ({type(exc).__name__})",
                        Confidence.LOW,
                        self.clock(),
                        error=_MISSING_SCHEDULE,
                    )
                if fees is None:
                    return ToolResult(
                        stage.value,
                        None,
                        stage.value,
                        "缺少唯一适用费率表" if version is None else f"缺少费率表版本 {version}",
                        Confidence.LOW,
                        self.clock(),
                        error=_MISSING_SCHEDULE,
                    )
                if _invalid_category(params):
                    return low(None, "Missing or ambiguous referral fee category")
                if profit and profit.marketplace != market:
                    return low(None, "利润参数站点不一致")
                if any(not params[k].strip() for k in params.keys() & COST_KEYS):
                    return low(None, _COST_CONFLICT)
                category = params.get("category")
                if profit is not None:
                    if category is not None:
                        category = category.strip()
                        if profit.category is not None and profit.category.strip() != category:
                            return low(None, "Conflicting referral fee categories")
                        profit = replace(profit, category=category)
                    category = profit.category
                if (
                    fees.category_referral_rates
                    and category is not None
                    and category.strip() not in dict(fees.category_referral_rates)
                ):
                    return ToolResult(
                        stage.value,
                        None,
                        fees.version,
                        "Category not listed. Verify the referral rate before recalculating.",
                        Confidence.LOW,
                        self.clock(),
                        error=_UNLISTED_CATEGORY,
                    )
                if not requested:
                    return low(None, "未提供成本参数，待补充成本")
                try:
                    inputs = _profit_input(params, market, fees.currency, profit)
                except (TypeError, ValueError):
                    return low(None, _COST_CONFLICT)
                breakdown = compute_profit_breakdown(inputs, fees)
                error = breakdown.note
                return ToolResult(
                    stage.value,
                    breakdown,
                    fees.version,
                    error or f"margin={breakdown.profit_margin}",
                    Confidence.LOW if error else Confidence.HIGH,
                    self.clock(),
                    error=error,
                )
            else:
                tool = self.tools.get(request.intent)
                if tool is None:
                    return self._additional_tool(stage, request, score)
                result = tool.run(request)
                if contains_unsupported(result.data):
                    return replace(
                        result,
                        confidence=Confidence.LOW,
                        error=result.error or "扩展工具返回不受支持的数据类型",
                    )
                return low({}, result.error or "工具失败") if result.error is not None else result
            reason = None if count else "空样本"
            return ToolResult(
                stage.value,
                data,
                source,
                reason or f"n={count}",
                Confidence.HIGH if count else Confidence.LOW,
                stamp,
                error=reason,
            )
        except Exception as exc:
            reason = f"{stage.value} 采集或参数处理失败 ({type(exc).__name__})"
            if stage is PipelineStage.MARKET_OVERVIEW:
                return low(compute_market_overview(key, market, ()), reason)
            if stage is PipelineStage.TREND:
                return low(compute_trend_analysis(key, market, (), timeframe=timeframe), reason)
            if stage is PipelineStage.COMPETITOR:
                return low(compute_competitor_analysis(key, market, ()), reason)
            return low(None if stage is PipelineStage.PROFIT else {}, reason)

    def _additional_tool(
        self, stage: PipelineStage, request: ParsedIntent, score: CompositeScoreInput | None
    ) -> ToolResult[Any]:
        key, market, params = request.keyword, request.marketplace, request.additional_params
        if stage is PipelineStage.CATEGORY:
            category = params.get("category_name") or params.get("category")
            depth = int(params.get("max_depth", "3"))
            nodes, source, stamp = self.category_data.fetch_category_tree(category, depth)
            return compute_category_tree(
                nodes, category_name=category, max_depth=depth, source=source, updated_at=stamp
            )
        if stage is PipelineStage.REVIEW:
            asins = tuple(a.strip() for a in params.get("asins", key).split(",") if a.strip())
            reviews, source, stamp = (
                self.review_data.fetch_reviews(asins, market, int(params.get("max_reviews", "100")))
                if asins
                else ((), "competitor", self.clock())
            )
            review = compute_review_analysis(asins, reviews, source=source, updated_at=stamp)
            if not review.data.total_reviews:
                return replace(
                    review,
                    error=review.evidence,
                    evidence=f"No matching reviews. ASIN: {','.join(asins)}",
                )
            return review
        if stage is PipelineStage.KEYWORD:
            limit = int(params.get("max_keywords", "20"))
            try:
                suggestions, source, stamp = self.keyword_data.fetch_keyword_suggestions(
                    key, market, limit
                )
            except Exception:
                suggestions, source, stamp = (), "Autocomplete 采集失败", self.clock()
            templates = self.keyword_data.get_keyword_fallbacks(market) if not suggestions else ()
            if (
                not suggestions
                and not templates
                and cast(object, self.keyword_data) is not cast(object, self.market_data)
                and hasattr(self.market_data, "get_keyword_fallbacks")
            ):
                templates = self.market_data.get_keyword_fallbacks(market)
            suffixes = self.keyword_fallbacks.get(market.value)
            if suffixes and templates:
                templates = tuple(replace(templates[0], text=s) for s in suffixes)
            words = compute_keyword_research(
                key,
                market,
                suggestions,
                templates,
                max_keywords=limit,
                source=source if suggestions else source + " / keyword_fallbacks",
                updated_at=stamp,
            )
            return words if words.data.keywords else replace(words, error=words.evidence)
        if stage is PipelineStage.SUPPLIER:
            platforms = tuple(p.strip() for p in params.get("platforms", "1688,Alibaba").split(","))
            currency = params.get("currency", "USD")
            minimum = (
                Money.from_str(params["min_price"], currency) if "min_price" in params else None
            )
            maximum = (
                Money.from_str(params["max_price"], currency) if "max_price" in params else None
            )
            moq = int(params["max_moq"]) if "max_moq" in params else None
            offers, source, stamp = self.supplier_data.fetch_suppliers(
                key, platforms, minimum, maximum, moq
            )
            if len({o.unit_price.currency for o in offers}) > 1:
                offers = tuple(o for o in offers if o.unit_price.currency == currency)
                source += f"（仅列 {currency} 报价，其他币种未折算）"
            supply = compute_supplier_sourcing(
                key,
                offers,
                platforms=platforms,
                min_price=minimum,
                max_price=maximum,
                max_moq=moq,
                source=source,
                updated_at=stamp,
            )
            return supply if supply.data.offers else replace(supply, error=supply.evidence)
        if score is None:
            if not all(name in params or name + "_score" in params for name in _DIMENSIONS):
                return ToolResult(
                    "score",
                    {},
                    "pipeline",
                    "Incomplete scoring inputs",
                    Confidence.LOW,
                    self.clock(),
                    error="Incomplete scoring inputs",
                )
            values = [
                Decimal(params.get(name + "_score", params.get(name, ""))) for name in _DIMENSIONS
            ]
            score = CompositeScoreInput(key, *values)
            return compute_composite_score(score, source="用户评分参数", updated_at=self.clock())
        return compute_composite_score(
            score, source="市场、趋势、竞品、利润与供应商样本", updated_at=self.clock()
        )
