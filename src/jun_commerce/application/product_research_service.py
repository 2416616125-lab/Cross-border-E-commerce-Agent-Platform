from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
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
    degraded_score_inputs,
    derive_composite_score_input,
    evaluate_stage,
    merge_review_insights,
    review_samples,
    wrap_review_data,
)
from jun_commerce.domain.product_research.intent import (
    build_intent_messages,
    coerce_parsed_intent,
    detect_language,
    is_invalid_zero_timeframe,
    normalize_timeframe,
    parse_intent_rule_based,
    query_message,
)
from jun_commerce.domain.product_research.models import (
    COST_KEYS,
    PIPELINE_STAGE_ORDER,
    SCORE_DIMENSIONS,
    AmbiguousReferralCategoryError,
    CategoryNode,
    CompetitorAnalysis,
    CompositeScoreInput,
    EarlyStopDecision,
    IncompleteRows,
    Marketplace,
    ParsedIntent,
    PipelineRunResult,
    PipelineStage,
    ProfitInput,
    ResearchIntent,
    ResearchResponse,
    ReviewAnalysis,
    ReviewSample,
    SizeTier,
    SupplierSourcingAnalysis,
    ToolResult,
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
from jun_commerce.domain.product_research.prompts import (
    build_research_qna_system_prompt,
    build_research_report_system_prompt,
    build_review_insight_system_prompt,
)
from jun_commerce.domain.product_research.report import (
    build_report_fallback_payload,
    parse_report_narrative,
    render_research_report,
    report_model_input,
)
from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.shared.ports import LLMMessage, LLMPort
from jun_commerce.domain.shared.text import unwrap_json_fence

if TYPE_CHECKING:
    from jun_commerce.infrastructure.scrapers.cache import ResearchTTLCache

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


def _collection_result(
    result: ToolResult[Any], rows: Sequence[object], count: int
) -> ToolResult[Any]:
    if not isinstance(rows, IncompleteRows):
        return result
    details = "、".join(f"{name}（{reason}）" for name, reason in rows.failures)
    reason = f"部分采集失败，保留 {count} 条样本" if count else "采集失败，无可用样本"
    evidence = f"{reason}：{details}"
    return replace(
        result,
        confidence=Confidence.LOW,
        partial_failure=count > 0,
        evidence=evidence,
        error=None if count else evidence,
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
        fx_resolver: Callable[[date | None], ExchangeRate | None] | None = None,
    ) -> None:
        self.fx_resolver = fx_resolver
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
        # CLI and direct callers do not pass through the HTTP privacy check.
        if not analyze_privacy(user_input).original_export_allowed:
            return ParsedIntent(ResearchIntent.QNA, "")
        if self.llm:
            try:
                content = self.llm.complete(
                    build_intent_messages(user_input), temperature=0.0
                ).content
                payload = json.loads(unwrap_json_fence(content), parse_float=Decimal)
                if isinstance(payload, dict):
                    parsed = coerce_parsed_intent(payload, user_input)
                    if analyze_privacy(parsed.keyword).original_export_allowed:
                        return parsed
            except Exception:
                pass
        return parse_intent_rule_based(user_input)

    def answer_qna(self, user_input: str) -> str:
        if not analyze_privacy(user_input).original_export_allowed:
            return "请移除个人信息后再调研。"
        lang = detect_language(user_input)
        if self.llm:
            try:
                system = LLMMessage("system", build_research_qna_system_prompt(lang))
                answer = self.llm.complete((system, query_message(user_input))).content.strip()
                if answer:
                    return answer
            except Exception:
                pass
        if lang == "zh":
            if "fba" in user_input.casefold():
                return (
                    "FBA 是亚马逊物流。卖家备货到亚马逊仓库，由亚马逊负责拣货、包装和配送。"
                    "在「专项调研」中填写尺寸档位和重量，可按适用费率核对配送费和仓储费。"
                )
            if "利润" in user_input:
                return (
                    "选品测算的单件净利润为售价减去采购成本、佣金、配送费、仓储费、"
                    "头程运费和关税。利润率是净利润除以售价。请用同一站点币种填写金额。"
                )
            if "趋势" in user_input:
                return (
                    "趋势分析比较前后两个时段的平均搜索热度，热度变化不能直接当作销量变化。"
                    "建议同时核对峰值月份、促销和样本完整性。"
                )
        return {
            "zh": "选品时可先核查需求趋势和竞品，再核对成本。请提供商品关键词与目标站点。",
            "en": "Check demand and costs. Please share a keyword and marketplace.",
            "ja": "商品のキーワードと対象のマーケットを教えてください。",
        }[lang]

    def _assist_reviews(
        self, result: ToolResult[ReviewAnalysis], reviews: Sequence[ReviewSample]
    ) -> ToolResult[ReviewAnalysis]:
        if self.llm is None or not result.data.total_reviews:
            return result
        try:
            samples = review_samples(result.data, reviews)
            if not samples:
                return result
            rows = [
                {"index": i, "polarity": polarity, "text": text}
                for i, (polarity, text) in enumerate(samples)
            ]
            messages = (
                LLMMessage("system", build_review_insight_system_prompt()),
                LLMMessage("user", wrap_review_data(json.dumps(rows, ensure_ascii=False))),
            )
            reply = self.llm.complete(messages, temperature=0.0, max_tokens=1200)
            merged = merge_review_insights(result.data, samples, json.loads(reply.content))
            if merged.insight_source == "llm_assisted":
                return replace(result, data=merged, evidence=result.evidence + "；模型辅助归纳")
        except Exception:
            return result
        return result

    def estimate_profit(
        self, marketplace: Marketplace, params: Mapping[str, str]
    ) -> ToolResult[object]:
        """Run only the deterministic fee calculation, without intent parsing or collection."""
        request = ParsedIntent(ResearchIntent.PROFIT, "FBA", marketplace, params)
        return self._execute(PipelineStage.PROFIT, request, None)

    def run_single_tool(
        self,
        stage: PipelineStage,
        keyword: str,
        marketplace: Marketplace,
        params: Mapping[str, str],
    ) -> ResearchResponse:
        request = ParsedIntent(ResearchIntent(stage.value), keyword, marketplace, params)
        return ResearchResponse(
            request, "single_tool", tool_result=self._execute(stage, request, None)
        )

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
            return ResearchResponse(
                parsed,
                "qna",
                answer=self.answer_qna(user_input),
                fallback_from=parsed.intent,
                fallback_reason=result.error,
                tool_result=result if isinstance(result.data, SupplierSourcingAnalysis) else None,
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
            result = self._execute(stage, request, profit_input, results)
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
        run = self._report_narrative(run)
        narrative = {}
        if run.report_source == "llm":
            narrative = {
                "narrative_summary": run.narrative_summary,
                "narrative_action": run.narrative_action,
            }
        try:
            report = self.renderer(
                keyword,
                marketplace,
                run.stage_results,
                early_stop=stop,
                language=report_language,
                **narrative,
            )
            if not isinstance(report, str) or not report.strip():
                raise ValueError("empty report")
        except Exception as exc:
            run = replace(
                run,
                report_source="fallback",
                report_reason=run.report_reason + "报告排版失败，已返回原始数据汇总。",
                report_fallback_used=True,
                narrative_summary="",
                narrative_action="",
            )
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
        return replace(run, stage_results=results, report_markdown=report)

    def _report_narrative(self, run: PipelineRunResult) -> PipelineRunResult:
        if self.llm is None:
            return run
        try:
            payload = report_model_input(run)
        except (ValueError, ArithmeticError, TypeError):
            return replace(run, report_reason="无法整理调研样本，未调用报告模型，使用规则生成。")
        if not payload:
            return replace(run, report_reason="可用样本不足，未调用报告模型，使用规则生成。")
        messages = (
            LLMMessage("system", build_research_report_system_prompt(run.report_language)),
            LLMMessage("user", json.dumps(payload)),
        )
        try:
            reply = self.llm.complete(messages, temperature=0.0, max_tokens=320).content
        except Exception:
            reason = "报告模型调用失败，已改用规则生成。"
        else:
            try:
                summary, action = parse_report_narrative(json.loads(unwrap_json_fence(reply)), run)
            except (ValueError, TypeError, AttributeError, RecursionError):
                reason = "模型输出未通过格式或内容校验，已改用规则生成。"
            else:
                return replace(
                    run,
                    report_source="llm",
                    report_reason="模型已生成摘要解读与核验建议，数值和结论来自调研工具。",
                    narrative_summary=summary,
                    narrative_action=action,
                )
        return replace(run, report_source="fallback", report_reason=reason)

    def _execute(
        self,
        stage: PipelineStage,
        request: ParsedIntent,
        profit: ProfitInput | None,
        previous: Mapping[PipelineStage, ToolResult[object]] | None = None,
    ) -> ToolResult[object]:
        score = None
        if stage is PipelineStage.SCORE and previous is not None:
            try:
                score = derive_composite_score_input(request.keyword, previous)
            except (ArithmeticError, ValueError, TypeError):
                score = None
            if request.intent not in self.tools:
                request = replace(request, additional_params={})
            # 上游证据降级时，即使维度值相同也不能复用完整评分。
            if degraded := degraded_score_inputs(previous):
                result = self._run_tool(stage, request, profit, score)
                names = ", ".join(degraded)
                evidence = (
                    f"Incomplete scoring evidence due to degraded upstream inputs ({names})"
                    if score is None
                    else f"上游部分采集失败或降级（{names}），评分证据不完整。{result.evidence}"
                )
                return replace(
                    result,
                    confidence=Confidence.LOW,
                    partial_failure=True,
                    evidence=evidence,
                )
        if not self.cache or (stage is PipelineStage.REVIEW and self.llm is not None):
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
        if self.cache.is_cacheable(result):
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
            samples: Sequence[object]
            if stage is PipelineStage.MARKET_OVERVIEW:
                rows, source, stamp = self.market_data.fetch_market_listings(key, market)
                samples = rows
                overview = compute_market_overview(key, market, rows)
                data, count = overview, overview.total_product_count
            elif stage is PipelineStage.TREND:
                if not timeframe or is_invalid_zero_timeframe(raw_period):
                    error_reason = "invalid zero timeframe" if timeframe else _INVALID_WINDOW
                    return low(
                        compute_trend_analysis(key, market, (), timeframe=timeframe), error_reason
                    )
                points, source, stamp = self.trend_data.fetch_trend_series(key, market, timeframe)
                samples = points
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
                samples = rows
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
                if category is not None and not category.strip():
                    return low(None, _UNLISTED_CATEGORY)
                if not requested:
                    return low(None, "未提供成本参数，待补充成本")
                try:
                    inputs = _profit_input(params, market, fees.currency, profit)
                except (TypeError, ValueError):
                    return low(None, _COST_CONFLICT)
                nodes: Sequence[CategoryNode] = ()
                if fees.resolve_referral_rate(category).estimated:
                    try:
                        nodes, _, _ = self.category_data.fetch_category_tree(None, 3)
                    except Exception:
                        nodes = ()
                breakdown = compute_profit_breakdown(inputs, fees, nodes)
                error = breakdown.note
                evidence = error or f"margin={breakdown.profit_margin}"
                confidence = Confidence.HIGH
                if estimate := breakdown.referral_estimate_note():
                    evidence += f"; {estimate}"
                    confidence = Confidence.MEDIUM
                return ToolResult(
                    stage.value,
                    breakdown,
                    fees.version,
                    evidence,
                    Confidence.LOW if error else confidence,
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
            collected = ToolResult(
                stage.value,
                data,
                source,
                reason or f"n={count}",
                Confidence.HIGH if count else Confidence.LOW,
                stamp,
                error=reason,
            )
            return _collection_result(collected, samples, count)
        except AmbiguousReferralCategoryError as exc:
            return low(None, str(exc))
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
            if isinstance(reviews, IncompleteRows):
                review = _collection_result(review, reviews, review.data.total_reviews)
                return self._assist_reviews(review, reviews)
            if not review.data.total_reviews:
                return replace(
                    review,
                    error=review.evidence,
                    evidence=f"No matching reviews. ASIN: {','.join(asins)}",
                )
            return self._assist_reviews(review, reviews)
        if stage is PipelineStage.KEYWORD:
            limit = int(params.get("max_keywords", "20"))
            try:
                suggestions, source, stamp = self.keyword_data.fetch_keyword_suggestions(
                    key, market, limit
                )
            except Exception:
                suggestions, source, stamp = (), "Autocomplete 采集失败", self.clock()
            need_template = not suggestions or any(isinstance(v, str) for v in suggestions)
            templates = self.keyword_data.get_keyword_fallbacks(market) if need_template else ()
            if (
                need_template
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
            currency = params.get("currency", "USD").strip().upper()
            minimum = (
                Money.from_str(params["min_price"], currency) if "min_price" in params else None
            )
            maximum = (
                Money.from_str(params["max_price"], currency) if "max_price" in params else None
            )
            moq = int(params["max_moq"]) if "max_moq" in params else None
            offers, source, stamp = self.supplier_data.fetch_suppliers(
                key, platforms, None, None, moq
            )
            currencies = {o.unit_price.currency for o in offers}
            explicit = "currency" in params or minimum is not None or maximum is not None
            target = currency if explicit or len(currencies) > 1 else None
            fx = None
            if target and currencies - {target} and self.fx_resolver:
                try:
                    fx = self.fx_resolver(stamp.date())
                except Exception:
                    # Keep raw offers available when the rate provider is unavailable.
                    fx = None
            supply = compute_supplier_sourcing(
                key,
                offers,
                platforms=platforms,
                min_price=minimum,
                max_price=maximum,
                max_moq=moq,
                target_currency=target,
                fx=fx,
                allow_partial_fx=True,
                source=source,
                updated_at=stamp,
            )
            if not supply.data.offers and not supply.data.unconverted_offers:
                supply = replace(supply, error=supply.evidence)
            count = len(supply.data.offers) + len(supply.data.unconverted_offers)
            collected = _collection_result(supply, offers, count)
            if collected is not supply and supply.partial_failure:
                collected = replace(collected, evidence=f"{collected.evidence}；{supply.evidence}")
            return collected
        if score is None:
            if not all(name in params or name + "_score" in params for name in SCORE_DIMENSIONS):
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
                Decimal(params.get(name + "_score", params.get(name, "")))
                for name in SCORE_DIMENSIONS
            ]
            score = CompositeScoreInput(key, *values)
            return compute_composite_score(score, source="用户评分参数", updated_at=self.clock())
        return compute_composite_score(
            score, source="市场、趋势、竞品、利润与供应商样本", updated_at=self.clock()
        )
