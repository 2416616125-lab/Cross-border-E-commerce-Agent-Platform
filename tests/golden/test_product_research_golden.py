from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from jun_commerce.application import ProductResearchService
from jun_commerce.domain.product_research.calculators import compute_profit_breakdown
from jun_commerce.domain.product_research.models import (
    PIPELINE_STAGE_ORDER,
    BrandShare,
    CategoryTreeAnalysis,
    CompetitorAnalysis,
    CompositeScoreAnalysis,
    KeywordResearchAnalysis,
    MarketOverview,
    Marketplace,
    NumericStats,
    PeakMonth,
    PipelineRunResult,
    PriceStats,
    ProfitBreakdown,
    ResearchIntent,
    ReviewAnalysis,
    ReviewSample,
    SupplierSourcingAnalysis,
    ToolResult,
    TrendAnalysis,
    TrendEvidence,
)
from jun_commerce.domain.product_research.models import PipelineStage as Stage
from jun_commerce.domain.shared import Confidence, Money
from jun_commerce.infrastructure.llm import StubLLMAdapter
from jun_commerce.infrastructure.scrapers import (
    DEFAULT_PRODUCT_RESEARCH_GOLDEN_DIR,
    GoldenScenario,
    HttpResearchDataProvider,
    InMemoryResearchDataProvider,
    ResearchTTLCache,
    load_golden_fee_schedules,
    load_golden_research_provider,
    load_golden_research_scenarios,
)

MOUSE, SPINNER, CASE, LAMP = load_golden_research_scenarios().scenarios


def _service(llm: StubLLMAdapter | None) -> ProductResearchService:
    p = load_golden_research_provider()
    return ProductResearchService(p, p, p, p, llm, clock=lambda: p.updated_at)


def _run(
    s: GoldenScenario, language: str = "en", service: ProductResearchService | None = None
) -> PipelineRunResult:
    params = {"timeframe": s.timeframe}
    if s.profit:
        params["fee_schedule_version"] = s.profit.version
    reply = json.dumps(dict(intent="full_pipeline", keyword=s.keyword, additional_params=params))
    service = service or _service(StubLLMAdapter(reply))
    query = " ".join([s.keyword, *params.values()])
    response = service.handle_query(
        query, profit_input=s.profit.inputs if s.profit else None, report_language=language
    )
    assert response.route == "full_pipeline" and response.pipeline_result
    return response.pipeline_result


@pytest.mark.parametrize("intent", [*ResearchIntent, "invalid"])
def test_acc_001_classification(intent: str) -> None:
    """ACC-001 结构化分类和默认站点。"""
    stub = StubLLMAdapter(json.dumps({"intent": intent, "keyword": MOUSE.keyword}))
    query = "inspect " + MOUSE.keyword
    parsed = _service(stub).classify_intent(query)
    assert len(ResearchIntent) == 11 and len(stub.calls) == 1
    assert parsed.intent == ("qna" if intent == "invalid" else intent)
    assert parsed.marketplace is Marketplace.US
    assert parsed.keyword == (query if intent == "invalid" else MOUSE.keyword)


def test_acc_001_offline() -> None:
    parsed = _service(None).classify_intent("趋势 mouse marketplace=UK timeframe=6m")
    assert parsed.intent is ResearchIntent.TREND and parsed.marketplace is Marketplace.UK
    assert parsed.keyword == "mouse" and parsed.additional_params["timeframe"] == "6m"


def _assert_english_system_fields(payload):
    fields = [payload["early_stop"], payload["error"]]
    for stage in payload["stage_results"].values():
        fields.extend(stage[key] for key in ("source", "evidence", "error"))
        data = stage["data"]
        if isinstance(data, dict):
            fields.extend(
                data.get(key)
                for key in ("note", "fx_note", "estimation_note", "referral_rate_basis", "advice")
            )
    system_text = json.dumps(fields, ensure_ascii=False)
    assert not re.search("[㐀-鿿]", system_text)
    assert "[untranslated]" not in system_text


def test_acc_002_006_pipeline() -> None:
    """ACC-002 / ACC-006 九阶段、竞品复用与综合评分。"""
    run = _run(MOUSE)
    assert run.executed_stages == PIPELINE_STAGE_ORDER and len(run.executed_stages) == 9
    assert run.early_stop is None and run.report_markdown.startswith("# " + MOUSE.keyword)
    competitors = run.stage_results[Stage.COMPETITOR].data
    review = run.stage_results[Stage.REVIEW].data
    assert isinstance(competitors, CompetitorAnalysis) and isinstance(review, Mapping)
    assert review["asins"] == competitors.asins == ("B0GOLD0000", "B0GOLD0001")
    assert run.stage_results[Stage.PROFIT].confidence is Confidence.HIGH
    profit = run.stage_results[Stage.PROFIT].data
    assert isinstance(profit, ProfitBreakdown) and profit.profit_margin == Decimal("0.43")
    category = run.stage_results[Stage.CATEGORY].data
    assert isinstance(category, CategoryTreeAnalysis) and category.nodes
    analysis = review["analysis"]
    assert isinstance(analysis, ReviewAnalysis)
    assert analysis.asins == competitors.asins and analysis.total_reviews == 5
    keywords = run.stage_results[Stage.KEYWORD].data
    assert isinstance(keywords, KeywordResearchAnalysis) and not keywords.used_fallback
    assert MOUSE.keyword in [item.keyword for item in keywords.keywords]
    supply = run.stage_results[Stage.SUPPLIER].data
    assert isinstance(supply, SupplierSourcingAnalysis)
    assert [offer.unit_price.cents for offer in supply.offers] == [520, 630, 850]
    score = run.stage_results[Stage.SCORE].data
    assert isinstance(score, CompositeScoreAnalysis)
    assert score.total_score == Decimal("60.60")
    assert (score.grade.value, score.recommended_action.value) == ("C", "caution")
    assert "| Source | Evidence | Confidence | Updated At |" in run.report_markdown


def test_f0004_asins_across_us_buckets() -> None:
    result = _service(None).handle_query("competitor asins=B0GOLD0000,B0GOLD0031").tool_result
    assert result and isinstance(result.data, CompetitorAnalysis)
    assert result.data.marketplace is Marketplace.US
    assert result.data.asins == ("B0GOLD0000", "B0GOLD0031")


def test_fr_016_single_tool_cache() -> None:
    p = load_golden_research_provider()
    service = ProductResearchService(p, p, p, p, cache=ResearchTTLCache())
    query = f"trend {MOUSE.keyword} timeframe={MOUSE.timeframe}"
    first = service.handle_query(query).tool_result
    second = service.handle_query(query).tool_result
    assert first and first.cached is False
    assert second and second.cached is True
    assert second == replace(first, cached=True)


@pytest.mark.parametrize(
    ("scenario", "count", "reason"),
    [
        (SPINNER, 2, "trend_down"),
        (CASE, 7, "profit_below_target"),
        (LAMP, 7, "profit_indeterminate"),
    ],
)
def test_acc_002_007_stop(scenario: GoldenScenario, count: int, reason: str) -> None:
    """ACC-002 / ACC-007 英文早停报告。"""
    run = _run(scenario)
    assert run.executed_stages == PIPELINE_STAGE_ORDER[:count]
    assert run.early_stop and run.early_stop.stage is run.executed_stages[-1]
    assert run.early_stop.reason_code == reason and reason in run.report_markdown
    assert "Stopped at" in run.report_markdown and not re.search("[㐀-鿿]", run.report_markdown)

    with patch(
        "jun_commerce.application.product_research_service.render_research_report",
        side_effect=RuntimeError,
    ):
        fallback = _run(scenario)
    assert fallback.report_fallback_used
    payload = json.loads(
        fallback.report_markdown, parse_float=pytest.fail, parse_constant=pytest.fail
    )
    assert not re.search("[㐀-鿿]", fallback.report_markdown)
    _assert_english_system_fields(payload)
    stop = payload["early_stop"]
    assert stop["reason_code"] == reason
    assert stop["message"] and stop["message"] in run.report_markdown
    assert stop["recommendation"] and stop["recommendation"] in run.report_markdown


@pytest.mark.parametrize("versions", [(), ("v1", "v2"), ("v2", "v1")])
def test_acc_002_005_008_schedule_selection(versions: tuple[str, ...]) -> None:
    assert MOUSE.profit
    p = load_golden_research_provider()
    base = p.get_fee_schedule(MOUSE.marketplace)
    assert base
    fees = InMemoryResearchDataProvider(p.updated_at)
    for version in versions:
        fees.set_fee_schedule(
            replace(
                base, version=version, min_referral_fee=Money(600 if version == "v2" else 30, "USD")
            )
        )
    service = ProductResearchService(p, p, p, fees, None, clock=lambda: p.updated_at)
    inputs = MOUSE.profit.inputs
    run = service.run_full_pipeline(MOUSE.keyword, profit_input=inputs)
    assert run.executed_stages == PIPELINE_STAGE_ORDER[:7]
    assert run.early_stop and run.early_stop.reason_code == "profit_indeterminate"
    assert run.stage_results[Stage.PROFIT].data is None
    assert (
        service.handle_query("profit mouse", profit_input=inputs).fallback_reason
        == "missing_fee_schedule"
    )
    plain = service.run_full_pipeline(MOUSE.keyword)
    assert plain.executed_stages == PIPELINE_STAGE_ORDER
    assert "未提供成本参数" in plain.stage_results[Stage.PROFIT].evidence
    for version in versions:
        run = service.run_full_pipeline(
            MOUSE.keyword, profit_input=inputs, additional_params={"fee_schedule_version": version}
        )
        data = run.stage_results[Stage.PROFIT].data
        assert isinstance(data, ProfitBreakdown) and data.fee_schedule_version == version
        assert data.referral_fee == Money(600 if version == "v2" else 300, "USD")


def test_acc_002_unlisted_category() -> None:
    assert MOUSE.profit
    inputs = replace(MOUSE.profit.inputs, category="unlisted")
    run = _run(replace(MOUSE, profit=replace(MOUSE.profit, inputs=inputs)))
    result = run.stage_results[Stage.PROFIT]
    assert result.error is None and result.confidence == Confidence.MEDIUM
    assert isinstance(result.data, ProfitBreakdown)
    assert result.data.referral_rate_applied == Decimal("0.15")
    assert result.data.referral_rate_estimated and result.data.note is None
    assert "默认佣金率 15%" in result.evidence
    assert "default referral rate 15%" in run.report_markdown
    assert not re.search("[一-鿿]", run.report_markdown)


def test_parent_rate_evidence() -> None:
    assert MOUSE.profit
    inputs = replace(MOUSE.profit.inputs, category="Mice")
    run = _run(replace(MOUSE, profit=replace(MOUSE.profit, inputs=inputs)))
    result = run.stage_results[Stage.PROFIT]
    assert result.confidence == Confidence.MEDIUM and not result.error
    assert "computers_accessories" in result.evidence
    assert "parent category computers_accessories" in run.report_markdown
    assert isinstance(result.data, ProfitBreakdown)
    assert result.data.referral_fee == Money(300, "USD")


def test_site_catalog_rates_and_fallbacks() -> None:
    provider = load_golden_research_provider()
    nodes, _, _ = provider.fetch_category_tree()
    assert len(nodes) >= 12 and all(node.children for node in nodes)
    schedules = load_golden_fee_schedules()
    assert {f.marketplace for f in schedules} == set(Marketplace)
    for fees in schedules:
        assert 6 <= len(provider.get_keyword_fallbacks(fees.marketplace)) <= 8
        assert len(fees.category_referral_rates) >= 16
        assert fees.resolve_referral_rate("electronics").match_kind == "exact"
        assert fees.resolve_referral_rate("Home & Kitchen").match_kind == "normalized"
        assert fees.resolve_referral_rate(None).match_kind == "default"
        parent = fees.resolve_referral_rate("Mice", nodes)
        assert parent.match_kind == "parent" and parent.estimated
        assert parent.parent == "computers_accessories"
        assert parent.rate == dict(fees.category_referral_rates)["computers_accessories"]


def test_acc_003_market() -> None:
    """ACC-003 市场统计。"""
    data = _run(MOUSE).stage_results[Stage.MARKET_OVERVIEW].data
    assert isinstance(data, MarketOverview)
    assert data.total_product_count == 5
    assert data.price_stats == PriceStats(
        "USD",
        Money(3200, "USD"),
        Money(3000, "USD"),
        Money(2000, "USD"),
        Money(5000, "USD"),
        Money(1030, "USD"),
        5,
    )
    assert data.rating_stats == NumericStats(
        Decimal("4.4"), Decimal("4.4"), Decimal(4), Decimal("4.8"), 5
    )
    assert data.review_stats == NumericStats(Decimal(40), Decimal(30), Decimal(10), Decimal(100), 5)
    assert data.brand_count == 4 and data.brand_concentration == Decimal("0.8")
    assert data.top_brands == (
        BrandShare("Arc", 2, Decimal("0.4")),
        BrandShare("Beam", 1, Decimal("0.2")),
        BrandShare("Core", 1, Decimal("0.2")),
    )
    assert data.new_product_count == 2 and data.new_product_ratio == Decimal("0.4")


@pytest.mark.parametrize(
    ("scenario", "direction", "growth"),
    [(MOUSE, "up", 80), (SPINNER, "down", -50), (CASE, "stable", 0)],
)
def test_acc_004_trends(scenario: GoldenScenario, direction: str, growth: int) -> None:
    """ACC-004 半期增长、跨年同比和峰值。"""
    data = _run(scenario).stage_results[Stage.TREND].data
    assert isinstance(data, TrendAnalysis)
    assert data.direction == direction and data.growth_rate == Decimal(growth)
    if scenario is MOUSE:
        assert data.yoy_growth == Decimal(150)
        assert data.peak_months == (
            PeakMonth(1, 2026, 2, "2026-02", Decimal(56)),
            PeakMonth(2, 2026, 1, "2026-01", Decimal(52)),
            PeakMonth(3, 2025, 12, "2025-12", Decimal(48)),
        )
        assert data.trend_evidence == TrendEvidence(
            scenario.trend[:8],
            scenario.trend[8:],
            Decimal(25),
            Decimal(45),
            "((recent_avg - earlier_avg) / earlier_avg) * 100",
        )
    else:
        assert data.yoy_growth is None


@pytest.mark.parametrize(
    ("site", "currency", "amounts", "percent"),
    [
        ("US", "USD", "30 8 3 3.50 0.20 2 0.40 9.10 12.90", "43.00"),
        ("UK", "GBP", "2 1 0.25 2 0.10 0.50 0.05 2.90 -1.90", "-95.00"),
        ("DE", "EUR", "40 10 6 6 0.25 3 0.50 15.75 14.25", "35.63"),
        ("JP", "JPY", "5000 1200 600 1225 20 400 60 2305 1495", "29.90"),
        ("CA", "CAD", "60 15 6 4 0.30 4 0.75 15.05 29.95", "49.92"),
    ],
)
def test_acc_005_profit(site: str, currency: str, amounts: str, percent: str) -> None:
    """ACC-005 UK 触发最低佣金，US 和 JP 向上取整超重单位。"""
    case = load_golden_research_scenarios().profit_cases[site]
    version = f"amz-{site.lower()}-2026-v1"
    reply = json.dumps(
        {
            "intent": "profit",
            "marketplace": site,
            "additional_params": {"fee_schedule_version": version},
        }
    )
    result = (
        _service(StubLLMAdapter(reply))
        .handle_query(f"profit {site} {version}", profit_input=case.inputs)
        .tool_result
    )
    assert result and isinstance(result.data, ProfitBreakdown)
    b = result.data
    assert b.fee_schedule_version == case.version == version
    expected = [Money.from_str(v, currency) for v in amounts.split()]
    assert [
        b.selling_price,
        b.cost_price,
        b.referral_fee,
        b.fba_fulfillment,
        b.storage_fee,
        b.shipping_fee,
        b.import_duty,
        b.total_fees,
        b.net_profit,
    ] == expected
    assert b.profit_margin == Decimal(expected[-1].cents) / expected[0].cents
    assert b.profit_margin_pct == Decimal(percent)


@pytest.mark.parametrize("missing", ["shipping fee", "duty rate"])
def test_acc_005_unknown(missing: str) -> None:
    assert MOUSE.profit
    inputs = MOUSE.profit.inputs
    partial = (
        replace(inputs, shipping_fee=None)
        if missing == "shipping fee"
        else replace(inputs, duty_rate=None)
    )
    schedule = load_golden_research_provider().get_fee_schedule(
        inputs.marketplace, MOUSE.profit.version
    )
    assert schedule
    b = compute_profit_breakdown(partial, schedule)
    assert b.note and missing in b.note
    assert b.total_fees is b.net_profit is b.profit_margin is b.profit_margin_pct is None


@pytest.mark.parametrize(
    ("lang", "headings", "header"),
    [
        (
            "zh",
            "执行摘要|市场概览|趋势分析|类目穿透|竞品分析|评论洞察|关键词策略|利润测算|供应商信息|综合评分与建议|下一步行动建议",
            "来源 | 证据 | 置信度 | 数据更新时间",
        ),
        (
            "en",
            "Executive Summary|Market Overview|Trend Analysis|Category Analysis|"
            "Competitor Analysis|"
            "Review Insights|Keyword Strategy|Profit Analysis|Supplier Information|"
            "Overall Score and Recommendations|Next Steps",
            "Source | Evidence | Confidence | Updated At",
        ),
    ],
)
def test_acc_007_markdown(lang: str, headings: str, header: str) -> None:
    """ACC-007 FR-013 双语章节和证据表。"""
    run = _run(MOUSE, lang)
    assert not run.report_fallback_used
    if lang == "en":
        assert not re.search("[㐀-鿿]", run.report_markdown)
    sections = run.report_markdown.split("\n## ")[1:]
    for section, title in zip(sections, headings.split("|"), strict=True):
        assert section.startswith(title + "\n")
        assert f"| {header} |\n| --- | --- | --- | --- |\n| " in section
        assert "2026-03-01T00:00:00+00:00" in section


def test_english_partial_score_evidence():
    from jun_commerce.domain.product_research.report import render_research_report

    score = _run(MOUSE).stage_results[Stage.SCORE]
    degraded = replace(
        score,
        partial_failure=True,
        confidence=Confidence.LOW,
        evidence="上游部分采集失败或降级（趋势、竞品），评分证据不完整。",
    )
    report = render_research_report(
        MOUSE.keyword, MOUSE.marketplace, {Stage.SCORE: degraded}, language="en"
    )
    assert "degraded upstream inputs" in report
    assert not re.search("[㐀-鿿]", report)


def test_english_fallback_translates_score_and_preserves_external_text():
    from jun_commerce.domain.product_research.report import build_report_fallback_payload

    results = _run(MOUSE).stage_results
    external = "外部说明：采集或参数处理失败"
    payload = build_report_fallback_payload(
        MOUSE.keyword,
        MOUSE.marketplace,
        {
            Stage.SCORE: results[Stage.SCORE],
            Stage.CATEGORY: replace(results[Stage.CATEGORY], evidence=external, error=external),
        },
        language="en",
    )
    stages = json.loads(json.dumps(payload))["stage_results"]
    assert stages["score"]["source"] == "Market, trends, competitors, profit and suppliers"
    assert stages["score"]["data"]["advice"] == "Proceed with caution"
    assert stages["category"]["evidence"] == stages["category"]["error"] == external


def test_english_review_feedback_on_renderer_failure() -> None:
    from jun_commerce.domain.product_research.report import (
        build_report_fallback_payload,
        render_research_report,
    )

    p = load_golden_research_provider()
    asin = MOUSE.competitors[0].asin
    p.reviews[:] = [ReviewSample(asin, Decimal(1), "转轴松动", Marketplace.US)]
    stub = StubLLMAdapter(json.dumps({"pain_indices": [0]}))
    renderer = Mock(side_effect=RuntimeError)
    service = ProductResearchService(
        p, p, p, p, stub, report_renderer=renderer, clock=lambda: p.updated_at
    )
    expected = ["Investigate review feedback: 转轴松动"]
    run = service.run_full_pipeline(
        MOUSE.keyword, additional_params={"timeframe": MOUSE.timeframe}, report_language="en"
    )
    assert run.report_fallback_used
    rendered = renderer.call_args.args[2][Stage.REVIEW].data
    assert rendered.improvement_suggestions == tuple(expected)
    review = json.loads(run.report_markdown)["stage_results"]["review"]["data"]
    assert review["insight_source"] == "llm_assisted"
    assert review["improvement_suggestions"] == expected
    result = service.run_single_tool(Stage.REVIEW, asin, Marketplace.US, {}).tool_result
    stages = {Stage.REVIEW: result}
    payload = build_report_fallback_payload("mouse", Marketplace.US, stages, language="en")
    assert payload["stage_results"]["review"]["data"]["improvement_suggestions"] == expected
    report = render_research_report("mouse", Marketplace.US, stages, language="en")
    assert expected[0] in report


def test_acc_007_degradation() -> None:
    p = load_golden_research_provider()
    p.errors["market_overview"] = TimeoutError()

    def broken(*args: object, **kwargs: object) -> str:
        raise RuntimeError

    stub = StubLLMAdapter(
        json.dumps(
            {
                "intent": "full_pipeline",
                "keyword": MOUSE.keyword,
                "additional_params": {"timeframe": MOUSE.timeframe},
            }
        )
    )
    service = ProductResearchService(
        p, p, p, p, stub, report_renderer=broken, clock=lambda: p.updated_at
    )
    run = _run(MOUSE, service=service)
    assert run.report_fallback_used and run.executed_stages == PIPELINE_STAGE_ORDER
    result = run.stage_results[Stage.MARKET_OVERVIEW]
    assert result.confidence is Confidence.LOW and result.error and "TimeoutError" in result.error
    assert isinstance(result.data, MarketOverview) and result.data.total_product_count == 0
    payload = json.loads(run.report_markdown, parse_float=pytest.fail, parse_constant=pytest.fail)
    assert not re.search("[㐀-鿿]", run.report_markdown)
    _assert_english_system_fields(payload)
    stages = payload["stage_results"]
    assert "TimeoutError" in stages["market_overview"]["error"]
    assert [row["supplier_name"] for row in stages["supplier"]["data"]["offers"]] == [
        "南湾外设",
        "东岭电子",
        "Delta Input",
    ]
    assert payload["error"] == "RuntimeError"
    assert payload["stage_results"]["profit"]["data"]["net_profit"] == "12.90 USD"


@pytest.mark.parametrize(
    ("intent", "kind"),
    [
        ("market_overview", MarketOverview),
        ("trend", TrendAnalysis),
        ("competitor", CompetitorAnalysis),
        ("profit", ProfitBreakdown),
    ],
)
def test_acc_008_single(intent: str, kind: type[object]) -> None:
    """ACC-008 单工具结果。"""
    assert MOUSE.profit
    reply = json.dumps(
        {"intent": intent, "keyword": MOUSE.keyword, "additional_params": {"timeframe": "16m"}}
    )
    response = _service(StubLLMAdapter(reply)).handle_query(
        MOUSE.keyword + " 16m", profit_input=MOUSE.profit.inputs
    )
    assert response.route == "single_tool" and isinstance(response.tool_result, ToolResult)
    assert response.tool_result.tool_name == intent and isinstance(response.tool_result.data, kind)


@pytest.mark.parametrize("intent", ["market_overview", "supplier"])
def test_acc_008_fallback(intent: str) -> None:
    stub = StubLLMAdapter(
        responses=[json.dumps({"intent": intent}), "Please provide more details."]
    )
    response = _service(stub).handle_query("unknown sample")
    assert response.route == "qna" and response.answer == "Please provide more details."
    assert response.fallback_from == intent and response.fallback_reason == (
        "空样本" if intent == "market_overview" else "无匹配供应商"
    )


@pytest.mark.parametrize(
    ("query", "lang", "answer", "fallback"),
    [
        ("如何开始？", "zh", "先核查需求。", "选品时"),
        ("Where to start?", "en", "Review demand.", "Check demand"),
    ],
)
def test_acc_009_qna(query: str, lang: str, answer: str, fallback: str) -> None:
    """ACC-009 问答语言和调用异常兜底。"""
    stub = StubLLMAdapter(responses=['{"intent":"qna"}', answer])
    service = _service(stub)
    response = service.handle_query(query)
    assert response.route == "qna" and response.answer == answer
    assert f"({lang})" in stub.calls[-1].messages[0].content
    with patch.object(stub, "complete", side_effect=TimeoutError):
        assert service.answer_qna(query).startswith(fallback)


@pytest.mark.parametrize(
    ("filename", "before", "after"),
    [
        ("fee_schedule.json", '"0.15"', "0.15"),
        ("scenarios.json", '"review_count": 10', '"review_count": true'),
        ("scenarios.json", '"has_video": true', '"has_video": 1'),
        ("scenarios.json", "+00:00", "+08:00"),
    ],
)
def test_invalid_golden(filename: str, before: str, after: str) -> None:
    raw = (DEFAULT_PRODUCT_RESEARCH_GOLDEN_DIR / filename).read_text(encoding="utf-8")
    assert before in raw
    with (
        patch.object(Path, "read_text", return_value=raw.replace(before, after, 1)),
        pytest.raises(ValueError),
    ):
        if filename == "fee_schedule.json":
            load_golden_fee_schedules()
        else:
            load_golden_research_scenarios()


@pytest.mark.parametrize(
    "params",
    [{}, {"fee_schedule_version": "amz-us-2026-v1"}, {"cost_price": "8"}],
)
def test_acc_002_005_mouse_explicit_defaults(params: dict[str, str]) -> None:
    assert MOUSE.profit
    fields = {"timeframe": MOUSE.timeframe, **params}
    reply = json.dumps(
        dict(intent="full_pipeline", keyword=MOUSE.keyword, additional_params=fields)
    )
    query = MOUSE.keyword + " " + " ".join(f"{k}={v}" for k, v in fields.items())
    run = (
        _service(StubLLMAdapter(reply))
        .handle_query(query, profit_input=MOUSE.profit.inputs)
        .pipeline_result
    )
    assert run and run.executed_stages == PIPELINE_STAGE_ORDER and run.early_stop is None
    data = run.stage_results[Stage.PROFIT].data
    assert isinstance(data, ProfitBreakdown)
    assert data.fee_schedule_version == "amz-us-2026-v1"
    assert data.profit_margin == Decimal("0.43")


@pytest.mark.parametrize("explicit", [True, False])
def test_acc_002_005_mouse_category_threshold(explicit: bool) -> None:
    assert MOUSE.profit
    inputs = replace(MOUSE.profit.inputs, cost_price=Money.from_str("12.50", "USD"), category=None)
    params = {"timeframe": MOUSE.timeframe}
    if explicit:
        params["category"] = "electronics"
    reply = json.dumps(
        dict(intent="full_pipeline", keyword=MOUSE.keyword, additional_params=params)
    )
    query = MOUSE.keyword + " " + " ".join(f"{k}={v}" for k, v in params.items())
    run = _service(StubLLMAdapter(reply)).handle_query(query, profit_input=inputs).pipeline_result
    assert run
    data = run.stage_results[Stage.PROFIT].data
    assert isinstance(data, ProfitBreakdown)
    if explicit:
        assert data.referral_fee == Money(300, "USD") and data.net_profit == Money(817, "USD")
        assert data.profit_margin_pct == Decimal("27.23")
        assert run.executed_stages == PIPELINE_STAGE_ORDER and run.early_stop is None
    else:
        assert data.referral_fee == Money(450, "USD")
        assert data.profit_margin_pct == Decimal("22.23")
        assert run.executed_stages == PIPELINE_STAGE_ORDER[:7]
        assert run.early_stop and run.early_stop.reason_code == "profit_below_target"


@pytest.mark.parametrize("window", ["4m", "04m"])
def test_acc_004_explicit_spinner_window(window: str) -> None:
    reply = json.dumps(
        dict(
            intent="full_pipeline", keyword=SPINNER.keyword, additional_params={"timeframe": window}
        )
    )
    run = (
        _service(StubLLMAdapter(reply))
        .handle_query(f"完整调研 {SPINNER.keyword} timeframe=4m")
        .pipeline_result
    )
    assert run and run.executed_stages == PIPELINE_STAGE_ORDER[:2]
    assert run.early_stop and run.early_stop.reason_code == "trend_down"


@pytest.mark.parametrize(
    ("fields", "reported"),
    [
        ("timeframe=4m", {}),
        ("timeframe=4m", {"timeframe": "12m"}),
        ('timeframe=""', {}),
        ('timeframe=""', None),
        ("timeframe=4m timeframe=12m", {"timeframe": "12m"}),
        ("timeframe=4m timeframe=12m", None),
    ],
)
def test_acc_004_invalid_spinner_window(fields: str, reported: dict[str, str] | None) -> None:
    for intent, prefix in (("full_pipeline", "完整调研"), ("trend", "趋势")):
        query = f"{prefix} {SPINNER.keyword} {fields}"
        reply = json.dumps(dict(intent=intent, keyword=SPINNER.keyword, additional_params=reported))
        stub = StubLLMAdapter(reply) if reported is not None else None
        response = _service(stub).handle_query(query, report_language="en")
        assert response.parsed_intent.additional_params["timeframe"] == ""
        if intent == "trend":
            assert response.route == "qna" and response.tool_result is None
            assert response.fallback_from == ResearchIntent.TREND
            assert response.fallback_reason == "empty or duplicate timeframe"
            continue
        run = response.pipeline_result
        assert run and run.executed_stages == PIPELINE_STAGE_ORDER[:2]
        assert run.early_stop and run.early_stop.reason_code == "trend_indeterminate"
        assert run.stage_results[Stage.TREND].error == "empty or duplicate timeframe"
        assert not run.report_fallback_used and not re.search("[㐀-鿿]", run.report_markdown)
        with patch(
            "jun_commerce.application.product_research_service.render_research_report",
            side_effect=RuntimeError,
        ):
            fallback = _service(stub).handle_query(query, report_language="en").pipeline_result
        assert fallback and fallback.report_fallback_used
        assert not re.search("[㐀-鿿]", fallback.report_markdown)
        payload = json.loads(fallback.report_markdown)
        _assert_english_system_fields(payload)
        assert payload["early_stop"]["reason_code"] == "trend_indeterminate"


@pytest.mark.parametrize("offline", [True, False])
def test_acc_008_competitor_filter(offline: bool) -> None:
    reply = json.dumps(
        dict(intent="competitor", keyword=MOUSE.keyword, additional_params={"asins": "B0GOLD0000"})
    )
    query = f"竞品 {MOUSE.keyword}" + (" asins=B0GOLD0000" if offline else " 只看 B0GOLD0000")
    response = _service(None if offline else StubLLMAdapter(reply)).handle_query(query)
    assert response.route == "single_tool" and response.tool_result
    data = response.tool_result.data
    assert isinstance(data, CompetitorAnalysis) and data.asins == ("B0GOLD0000",)


@pytest.mark.parametrize("available", [True, False])
def test_supplier_fx_report_and_archive(available):
    from uuid import uuid4

    from jun_commerce.application.research_history import Snapshot, validate_archivable
    from jun_commerce.domain.product_research.report import (
        _plain,
        build_report_fallback_payload,
        render_research_report,
    )
    from jun_commerce.domain.shared.fx import ExchangeRate
    from jun_commerce.interfaces.api.deps import build_default_container

    container = build_default_container()
    service = container.product_research_service
    provider = service.supplier_data
    assert isinstance(provider, InMemoryResearchDataProvider)
    key = MOUSE.keyword.casefold()
    rows, _, _ = provider.fetch_suppliers(key)
    cny = replace(rows[0], unit_price=Money(5883, "CNY"), supplier_name="工厂")
    provider.offers[key] = (cny, rows[-1])
    rates = Mock()
    container.procurement_v2_service.fx_port = rates
    if available:
        rates.get_rate.return_value = ExchangeRate.create(
            "7.20", provider.updated_at.date(), "fixture"
        )
    else:
        rates.get_rate.side_effect = TimeoutError
    result = service.run_single_tool(
        Stage.SUPPLIER, key, Marketplace.US, {"max_price": "9.00"}
    ).tool_result
    assert result and isinstance(result.data, SupplierSourcingAnalysis)
    rates.get_rate.assert_called_once_with("USD", "CNY", provider.updated_at.date())
    en = render_research_report(key, Marketplace.US, {Stage.SUPPLIER: result}, language="en")
    zh = render_research_report(key, Marketplace.US, {Stage.SUPPLIER: result})
    assert not re.search("[㐀-鿿]", en)
    source = (
        "本地报价表 / ERP 供应商库（缺失平台按 CNY→1688、USD→Alibaba 分组，缺失评分以 0 占位）"
        "（缺失营收以 0 占位）（采集失败）"
    )
    payload = build_report_fallback_payload(
        key, Marketplace.US, {Stage.SUPPLIER: replace(result, source=source)}, language="en"
    )
    _assert_english_system_fields(payload)
    supplier = json.loads(json.dumps(payload))["stage_results"]["supplier"]
    assert "local catalog / ERP catalog" in supplier["source"]
    assert "missing revenue shown as 0" in supplier["source"]
    assert "collection failed" in supplier["source"]
    offers = supplier["data"]["offers" if available else "unconverted_offers"]
    assert any(row["supplier_name"] == "工厂" for row in offers)
    assert "58.83 CNY" in en and "58.83 CNY" in zh
    if not available:
        assert "Missing exchange rate" in supplier["data"]["fx_note"]
        assert result.partial_failure and result.data.unconverted_offers == (cny,)
        assert "unconverted" in en and "未折算" in zh
        return
    assert "8.17 USD" in en and "折算参考价" in zh
    assert "fixture" in en and result.data.fx_date in en
    snapshot = Snapshot(
        record_id=uuid4().hex,
        query=key,
        created=result.updated_at,
        stream=True,
        market="US",
        timeframe="",
        inputs={},
        elapsed=1,
        events=(
            {
                "event": "stage",
                "data": {"stage": "supplier", "status": "completed", "data": _plain(result.data)},
            },
            {"event": "complete", "data": {"report_markdown": zh}},
        ),
    )
    saved = validate_archivable(snapshot, "完整调研", "调研完成")
    archived = saved.events[0]["data"]["data"]
    assert archived["fx_date"] == result.data.fx_date
    assert archived["offers"][0]["converted_unit_price"] == {"currency": "USD", "cents": 817}
    assert "contact_info" not in archived["offers"][0]


def test_acc_006_020_023_supplier_score_recovery() -> None:
    p = load_golden_research_provider()
    rows, _, _ = p.fetch_competitors(MOUSE.keyword, MOUSE.marketplace)
    # 固定竞争维度，使供应商恢复后跨过 B 级阈值。
    p.set_competitors(
        MOUSE.keyword, MOUSE.marketplace, [replace(row, rating=Decimal("3.12")) for row in rows]
    )
    offer = dict(price="$5", moq=10, rating=4, url="/mouse")
    first = (200, json.dumps([dict(offer, title="A")]))
    second = (200, json.dumps([dict(offer, title="B"), dict(offer, title="C")]))
    transport = Mock(side_effect=[first, (403, ""), first, second])
    http = HttpResearchDataProvider(transport=transport, delay_seconds=0)
    service = ProductResearchService(p, p, p, p, supplier_data=http, cache=ResearchTTLCache())
    profit = MOUSE.profit
    assert profit

    def pipeline() -> Mapping[Stage, ToolResult[object]]:
        return service.run_full_pipeline(
            MOUSE.keyword,
            MOUSE.marketplace,
            additional_params={
                "timeframe": MOUSE.timeframe,
                "fee_schedule_version": profit.version,
            },
            profit_input=profit.inputs,
        ).stage_results

    failed = pipeline()
    assert failed[Stage.SUPPLIER].partial_failure
    partial = failed[Stage.SCORE]
    assert partial.partial_failure and not partial.cached
    assert partial.confidence is Confidence.LOW and "评分证据不完整" in partial.evidence
    assert isinstance(partial.data, CompositeScoreAnalysis)
    assert partial.data.total_score == Decimal("63.00")
    assert service.cache_stats()["entries"] == 7 and transport.call_count == 2
    recovered = pipeline()
    supply = recovered[Stage.SUPPLIER].data
    assert isinstance(supply, SupplierSourcingAnalysis) and len(supply.offers) == 3
    score = recovered[Stage.SCORE]
    assert score.confidence is Confidence.HIGH and not score.partial_failure and not score.cached
    assert isinstance(score.data, CompositeScoreAnalysis)
    assert score.data.total_score == Decimal("65.50")
    assert (score.data.grade.value, score.data.recommended_action.value) == ("B", "go")
    assert transport.call_count == 4
    assert pipeline()[Stage.SCORE] == replace(score, cached=True)
    assert transport.call_count == 4
