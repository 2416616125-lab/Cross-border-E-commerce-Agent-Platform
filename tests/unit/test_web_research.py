from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jun_commerce.domain.product_research.intent import parse_intent_rule_based
from jun_commerce.domain.product_research.models import ResearchIntent
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.view_research import synchronous


@pytest.mark.parametrize(
    ("query", "keyword"),
    [
        ("维生素AD产品调研", "维生素AD"),
        ("维生素AD 产品调研", "维生素AD"),
        ("产品调研 desk lamp marketplace=UK", "desk lamp"),
        ("水杯 完整调研", "水杯"),
        ("产品包装 调研", "产品包装"),
    ],
)
def test_acc_001_research_keyword(query: str, keyword: str) -> None:
    intent = parse_intent_rule_based(query)
    assert intent.intent is ResearchIntent.FULL_PIPELINE
    assert intent.keyword == keyword


def test_acc_010_020_missing_samples_are_distinct_from_failure_and_skip() -> None:
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        ui = MagicMock()
        ui.chat_input.return_value = "维生素AD 产品调研"
        synchronous(client, ui)
        chart = ui.plotly_chart.call_args_list[0].args[0].data[0]
        assert list(chart.text) == [
            "无样本",
            "数据不足",
            "完成",
            "无样本",
            "无样本",
            "预设扩展",
            "待补成本",
            "无样本",
            "证据不足",
        ]
        assert "9/9" in str(ui.caption.call_args_list)
        assert "维生素AD (US)" in ui.markdown.call_args.args[0]
        assert "未提供成本参数" in ui.markdown.call_args.args[0]
        assert "未按 0 处理" in ui.markdown.call_args.args[0]
        assert ui.plotly_chart.call_count == 1
        assert "预设扩展词" in str(ui.text.call_args_list)
        assert "趋势序列不足" in str(ui.info.call_args_list)


def test_acc_008_009_unavailable_single_query_preserves_intent_and_fallback() -> None:
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        ui = MagicMock()
        ui.chat_input.return_value = "趋势分析 维生素AD"
        synchronous(client, ui)
        assert "趋势分析未返回可用结果" in ui.warning.call_args.args[0]
        assert ui.markdown.call_args.args[0] and not ui.plotly_chart.called
        ui.reset_mock()
        ui.chat_input.return_value = "问答 如何评估商品？"
        synchronous(client, ui)
        assert not ui.warning.called and "选品问答" in ui.caption.call_args.args[0]


@pytest.fixture
def offline_workbench(monkeypatch):
    from jun_commerce.infrastructure.repositories.research_history import (
        InMemoryResearchHistoryStore,
    )

    monkeypatch.setattr(
        "jun_commerce.interfaces.api.app.build_research_history_store", InMemoryResearchHistoryStore
    )
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")


def test_all_nine_question_examples_route_to_their_tool_without_a_model():
    from jun_commerce.interfaces.web import view_research

    examples = view_research._TOOL_EXAMPLES
    assert list(examples) == [stage.value for stage in view_research.PIPELINE_STAGE_ORDER]
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        for stage, (_, query) in examples.items():
            chat = view_research._research_chat(client, query, use_llm=False)
            assert chat.mode == "single_tool" and chat.intent == stage
            assert chat.tool_result and not chat.tool_result.get("error")
            assert not chat.paid_attempts and not chat.llm_attempts


@pytest.mark.parametrize(
    ("limit", "available", "expected"),
    [
        (4, True, 4),
        (2, True, 2),
        (8, True, 4),
        (0, True, 0),
        (-1, True, 0),
        ("4", True, 0),
        (True, True, 0),
        (None, True, 0),
        (4, "false", 0),
        (4, False, 0),
    ],
)
def test_research_automatic_budget_requires_configured_paid_source(limit, available, expected):
    from jun_commerce.interfaces.web import view_research

    client, ui = MagicMock(offline=False), MagicMock()
    settings = {
        "research_controls": True,
        "research_data_mode": "http",
        "research_max_paid_requests": limit,
        "paid_search_available": available,
        "llm_enabled": True,
        "llm_provider": "deepseek",
    }
    client.health.return_value = {"settings": settings}
    access = view_research._access
    assert access(client, ui) == view_research._ResearchDefaults(expected, "DeepSeek")
    assert access(client, ui, single=True) == view_research._ResearchDefaults(expected)
    settings["llm_enabled"] = False
    assert access(client, ui) == view_research._ResearchDefaults(expected)
    ui.toggle.assert_not_called()
    ui.selectbox.assert_not_called()


def test_research_unavailable_and_offline_modes_do_not_enable_paid_calls():
    from jun_commerce.interfaces.web import view_research

    client, ui = MagicMock(offline=True), MagicMock()
    assert view_research._access(client, ui) == view_research._ResearchDefaults()
    client.health.assert_not_called()
    client.offline = False
    for settings in ({"research_data_mode": "http"}, {"research_data_mode": "golden"}):
        client.health.return_value = {"settings": settings}
        assert view_research._access(client, ui) is None
    assert ui.error.call_count == 2


@pytest.mark.usefixtures("offline_workbench")
def test_acc_010_web_research_form_and_early_stop() -> None:
    from streamlit.testing.v1 import AppTest

    from jun_commerce.interfaces.web import app

    page = AppTest.from_file(app.__file__, default_timeout=10).run()
    page.main.text_input[0].input("ops_demo")
    page.main.text_input[1].input("ops_demo-demo")
    page.form_submit_button[0].click().run()
    assert not page.exception and not page.error
    page.sidebar.radio[0].set_value("选品调研").run()
    page.sidebar.radio[1].set_value("选品问答").run()
    assert "离线样本" in page.info[0].value
    page.chat_input[0].set_value("维生素AD 产品调研").run()
    assert not page.exception and not page.error
    assert any("已执行 9/9" in item.value for item in page.caption)
    page.sidebar.radio[1].set_value("完整调研").run()
    fields = {w.label: w for w in page.main.text_input}
    for label, value in {
        "调研关键词": "ergonomic wireless mouse",
        "时间范围": "16m",
        "售价": "30",
        "采购成本": "8",
        "头程运费": "2",
        "重量（克）": "301",
        "关税税率": "0.05",
        "佣金类目": "electronics",
    }.items():
        fields[label].input(value)
    page.selectbox[1].select("small_standard")
    page.form_submit_button[0].click().run()
    assert not page.exception and not page.error
    assert page.sidebar.radio[1].value == "调研记录与报告"
    assert page.session_state["research_session"].task.done.wait(3)
    page.run()
    assert page.get("download_button")
    page.segmented_control[0].set_value("九步依据").run()
    assert any("已执行 9/9" in text.value for text in page.main.text)
    page.segmented_control[0].set_value("报告原文").run()
    assert page.sidebar.radio[1].value == "调研记录与报告"
    assert "利润率 0.43" in page.main.markdown[-1].value
    assert "60.60" in page.main.markdown[-1].value
    next(b for b in page.button if b.label == "返回调研").click().run()
    fields = {w.label: w for w in page.main.text_input}
    fields["采购成本"].input("18")
    page.form_submit_button[0].click().run()
    assert not page.exception and not page.error
    assert page.session_state["research_session"].task.done.wait(3)
    page.run()
    assert "利润率低于目标" in page.warning[0].value
    page.segmented_control[0].set_value("九步依据").run()
    assert any("已执行 7/9" in text.value for text in page.main.text)
    assert not page.button(key="rs_step_profit").disabled
    assert page.button(key="rs_step_supplier").disabled
    assert page.button(key="rs_step_score").disabled


def test_acc_023_shared_search_expiry_isolation_and_recovery(monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import Mock

    from jun_commerce.domain.product_research.models import Marketplace
    from jun_commerce.infrastructure.scrapers import HttpResearchDataProvider, http_scrapers

    clock = Mock(return_value=0)
    monkeypatch.setattr(http_scrapers.time, "monotonic", clock)
    result = (200, '[{"asin":"B0TEST0001","title":"Sample","price":10,"rating":4}]')
    transport = Mock(side_effect=[(503, ""), (200, "[]"), result, result, result, result])
    provider = HttpResearchDataProvider(
        delay_seconds=0, max_retries=0, transport=transport, product_cache_ttl_seconds=60
    )
    for _ in range(2):
        assert not provider.fetch_market_listings("desk", Marketplace.US)[0]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(
            pool.map(lambda _: provider.fetch_market_listings("desk", Marketplace.US), range(4))
        )
    assert transport.call_count == 3
    assert all(sample == rows[0] and sample[0] for sample in rows)
    assert provider.fetch_competitors("desk", Marketplace.US) == rows[0]
    assert transport.call_count == 3
    assert provider.fetch_market_listings("desk", Marketplace.UK)[0]
    assert provider.fetch_market_listings("lamp", Marketplace.US)[0]
    assert transport.call_count == 5
    clock.return_value = 60
    assert provider.fetch_market_listings("desk", Marketplace.US)[0]
    assert transport.call_count == 6


@pytest.mark.parametrize(
    ("site", "currency"),
    [("US", "USD"), ("UK", "GBP"), ("DE", "EUR"), ("JP", "JPY"), ("CA", "CAD")],
)
def test_acc_003_008_request_site_currency_only_on_amazon(site, currency):
    from jun_commerce.domain.product_research.models import Marketplace
    from jun_commerce.infrastructure.scrapers import HttpResearchDataProvider

    transport = MagicMock(return_value=(200, '[{"asin":"A1","title":"Lamp","price":10}]'))
    provider = HttpResearchDataProvider(
        delay_seconds=0, transport=transport, searchapi_api_key="test"
    )
    market = Marketplace(site)
    rows, source, _ = provider.fetch_market_listings("lamp", market)
    assert rows[0].price.currency == currency and source == "Amazon 搜索"
    assert provider.fetch_competitors("", market, ["A1"])[0]
    assert transport.call_count == 2
    for call in transport.call_args_list:
        assert call.args[1]["Cookie"] == f"i18n-prefs={currency}"
        assert "Authorization" not in call.args[1]


@pytest.mark.parametrize(
    "backup",
    [
        '{"organic_results":[]}',
        '{"error":"unavailable"}',
        '{"organic_results":[{"asin":"B2","title":"B","price":"AUD 12.00","extracted_price":12}]}',
        '{"organic_results":[{"asin":"B2","title":"Other","currency":"AUD","extracted_price":12}]}',
    ],
)
def test_acc_003_008_unpriced_results_keep_direct_sample_when_backup_unusable(backup):
    from jun_commerce.domain.product_research.models import Marketplace
    from jun_commerce.infrastructure.scrapers import HttpResearchDataProvider

    direct = '[{"asin":"A1","title":"Lamp","price":"AUD 22.00"}]'
    transport = MagicMock(side_effect=[(200, direct), (200, backup)])
    provider = HttpResearchDataProvider(
        delay_seconds=0, transport=transport, searchapi_api_key="test"
    )
    rows, source, _ = provider.fetch_market_listings("lamp", Marketplace.US)
    assert transport.call_count == 2
    assert source.startswith("Amazon 搜索") and len(rows) == 1
    assert rows[0].asin == "A1" and rows[0].price is None


@pytest.mark.parametrize(
    ("label", "text", "expected"),
    [
        ("9,124 ratings", "(9.1K)", 9124),
        ("1 review", "1", 1),
        ("0 ratings", "", 0),
        ("", "(1,234)", 1234),
        ("", "(9.1K)", None),
        ("", "", None),
    ],
)
def test_acc_003_008_amazon_price_fragments_are_not_reviews(label, text, expected):
    from jun_commerce.domain.product_research.models import Marketplace
    from jun_commerce.infrastructure.scrapers import HttpResearchDataProvider

    html = f"""<div data-component-type="s-search-result" data-asin="B0TEST0001">
        <h2>Sample</h2>
        <a class="s-underline-text" aria-label="{label}">
          <span class="s-underline-text">{text}</span>
        </a>
        <a class="s-underline-text"><span class="a-price">
          <span class="a-offscreen">$22.97</span>
          <span class="a-price-whole">22</span><span class="a-price-fraction">97</span>
        </span></a></div>"""
    provider = HttpResearchDataProvider(
        delay_seconds=0, transport=MagicMock(return_value=(200, html))
    )
    (item,), _, _ = provider.fetch_market_listings("Sample", Marketplace.US)
    assert item.price.cents == 2297
    assert item.review_count == expected


def _workbench_page():
    from streamlit.testing.v1 import AppTest

    from jun_commerce.interfaces.web import app

    page = AppTest.from_file(app.__file__, default_timeout=5).run()
    page.main.text_input[0].input("ops_demo")
    page.main.text_input[1].input("ops_demo-demo")
    page.form_submit_button[0].click().run()
    assert not page.exception and not page.error
    page.sidebar.radio[0].set_value("选品调研").run()
    page.sidebar.radio[1].set_value("选品问答").run()
    return page


def _leave_and_return(page):
    page.sidebar.radio[0].set_value("供应链计划与审批审计").run()
    assert not page.exception and not page.chat_input
    page.sidebar.radio[0].set_value("选品调研").run()
    page.sidebar.radio[1].set_value("选品问答").run()
    assert not page.exception and not page.error


@pytest.mark.usefixtures("offline_workbench")
@pytest.mark.parametrize("stream", [False, True])
def test_acc_010_023_workbench_navigation_keeps_one_pending_run(monkeypatch, stream):
    from threading import Event

    from jun_commerce.interfaces.web import view_research

    page = _workbench_page()
    entered, release, finished = Event(), Event(), Event()
    calls = []
    chat = view_research._research_chat

    def delayed(client, query, *args, **kwargs):
        calls.append(query)
        if stream:
            kwargs["on_event"](
                {
                    "event": "stage",
                    "data": {"stage": "market_overview", "index": 1, "status": "completed"},
                }
            )
        entered.set()
        try:
            assert release.wait(8)
            if stream:
                event = {"event": "complete", "data": {"report_markdown": "测试报告已完成"}}
                kwargs["on_event"](event)
                return [event]
            return chat(client, query)
        finally:
            finished.set()

    if stream:
        monkeypatch.setattr(WorkbenchApiClient, "research_pipeline_stream", delayed)
    else:
        monkeypatch.setattr(view_research, "_research_chat", delayed)
    try:
        if stream:
            page.sidebar.radio[1].set_value("完整调研").run()
            page.text_input(key="rs_keyword").input("维生素AD")
            page.form_submit_button[0].click().run()
        else:
            page.chat_input[0].set_value("维生素AD产品调研").run()
        assert entered.wait(1)
        _leave_and_return(page)
        assert page.chat_input[0].disabled
        if not stream:
            assert any("维生素AD" in item.value for item in page.main.text)
        page.sidebar.radio[1].set_value("完整调研").run()
        assert page.form_submit_button[0].disabled
        if stream:
            page.sidebar.radio[1].set_value("调研记录与报告").run()
            assert not page.progress
            next(b for b in page.button if b.label == "查看详情").click().run()
            assert any("维生素AD" in item.value for item in page.main.text)
            assert any("市场概览" in item.value for item in page.main.text)
            assert any("jc-pipe-node is-pending" in h.proto.body for h in page.get("html"))
            assert not any(
                '<div class="jc-pipe-track">' in h.proto.body and "is-running" in h.proto.body
                for h in page.get("html")
            )
            assert page.button(key="rs_step_trend").disabled
            page.sidebar.radio[0].set_value("供应链计划与审批审计").run()
        else:
            page.sidebar.radio[1].set_value("选品问答").run()
    finally:
        release.set()
    assert finished.wait(2)
    # The mock signals the end of HTTP, before the worker commits the snapshot.
    assert page.session_state["research_session"].task.done.wait(3)
    page.run()
    if stream:
        page.sidebar.radio[0].set_value("选品调研").run()
        page.sidebar.radio[1].set_value("选品问答").run()
    for _ in range(2 if stream else 1):
        assert not page.exception and not page.error and not page.chat_input[0].disabled
        if stream:
            page.sidebar.radio[1].set_value("调研记录与报告").run()
            assert not page.main.markdown
            next(b for b in page.button if b.label == "查看详情").click().run()
        else:
            next(b for b in page.button if b.label == "查看完整报告").click().run()
            page.segmented_control[0].set_value("报告原文").run()
        assert any(
            ("测试报告已完成" if stream else "维生素AD (US)") in item.value
            for item in page.main.markdown
        )
        if not stream:
            assert page.sidebar.radio[1].value == "选品问答" and page.get("download_button")
            assert any("报告仅在当前问答中可见" in c.value for c in page.caption)
            next(b for b in page.button if b.label == "返回问答").click().run()
            assert page.chat_input and len(page.chat_message) == 2
            session = page.session_state["research_session"]
            assert not session.history and not session.archive.records("", "")
        _leave_and_return(page)
        if not stream:
            assert not page.chat_message and not page.get("download_button")
            assert page.session_state["research_session"].task is None
    assert len(calls) == 1
    page.sidebar.button[0].click().run()
    page.main.text_input[0].input("ops_demo")
    page.main.text_input[1].input("ops_demo-demo")
    page.form_submit_button[0].click().run()
    assert not page.chat_message and not page.main.markdown


@pytest.mark.usefixtures("offline_workbench")
def test_acc_010_020_failed_job_persists_without_auto_retry(monkeypatch):
    from jun_commerce.interfaces.web import view_research

    page = _workbench_page()
    failed = MagicMock(side_effect=TimeoutError("synthetic-private-marker"))
    monkeypatch.setattr(view_research, "_research_chat", failed)
    page.chat_input[0].set_value("台灯 产品调研").run()
    for _ in range(2):
        assert len(page.error) == 1 and "未自动重试" in page.error[0].value
        assert "synthetic-private-marker" not in page.error[0].value
        assert not page.chat_input[0].disabled
        page.run()
    assert failed.call_count == 1
    page.chat_input[0].set_value("便携灯 产品调研").run()
    assert failed.call_count == 2


def test_acc_023_duplicate_submit_and_credentials_are_isolated(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from jun_commerce.interfaces.web import view_research

    entered, release = Event(), Event()
    calls = []

    def wait_for_release(client, query, **options):
        entered.set()
        assert release.wait(5)
        calls.append((client.bearer_token, query))
        return None

    monkeypatch.setattr(view_research, "_research_chat", wait_for_release)
    with WorkbenchApiClient(bearer_token="first-marker") as client:
        session = view_research._ResearchSession()
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = list(
                    pool.map(lambda i: session.start(client, "商品", False, "US", "", {}), range(4))
                )
            assert entered.wait(1)
            assert all(job is jobs[0] for job in jobs)
            assert session.start(client, "商品", True, "US", "", {}) is jobs[0]
            client.set_token("second-marker")
        finally:
            release.set()
        assert jobs[0].done.wait(2)
        assert calls == [("first-marker", "商品")]


def test_acc_008_023_review_limit_reuses_paid_cache_and_keeps_partial_evidence():
    from jun_commerce.domain.product_research.models import IncompleteRows, Marketplace
    from jun_commerce.infrastructure.scrapers import HttpResearchDataProvider

    transport = MagicMock(
        side_effect=[
            (200, "[]"),
            (200, '{"top_reviews":[{"rating":5,"body":"Cached"}]}'),
            (200, "[]"),
            (200, '{"top_reviews":[{"rating":4,"body":"New"}]}'),
        ]
    )
    provider = HttpResearchDataProvider(
        transport=transport, searchapi_api_key="test", delay_seconds=0
    )
    try:
        assert provider.fetch_reviews(["B0OLD"], Marketplace.US)[0]
        rows = provider.fetch_reviews(["B0NEW", "B0OLD", "B0SKIP"], Marketplace.US)[0]
        assert [r.text for r in rows] == ["New", "Cached"]
        assert isinstance(rows, IncompleteRows) and "评论抽样" in dict(rows.failures)
        assert transport.call_count == 4
    finally:
        provider.clear_product_cache()


@pytest.mark.parametrize("mode", ["golden", None, "unknown"])
def test_acc_020_online_research_rejects_unconfirmed_sources(mode) -> None:
    from jun_commerce.interfaces.web import view_research

    client = MagicMock(offline=False)
    client.health.return_value = {"settings": {"research_data_mode": mode}}
    ui = MagicMock()
    ui.session_state = {}
    view_research.research(client, ui)
    assert "在线调研暂不可用" in ui.error.call_args.args[0]
    ui.chat_input.assert_not_called()
    ui.form_submit_button.assert_not_called()
    client.health.assert_called_once_with()
    client._request.assert_not_called()
    client.research_pipeline_stream.assert_not_called()


def test_pipeline_tracks_stream_and_early_stop_without_scoring():
    from jun_commerce.interfaces.web import view_research as view

    task = view._Task("lamp", True)

    def diagram():
        rows = {row["stage"]: row for row in task.stages}
        return view._pipeline_html(view._pipeline_nodes(task, rows), "market_overview")

    initial = view._pipeline_nodes(task, {})
    assert [(node.state, node.label) for node in initial] == [("pending", "等待中")] * 9
    assert "is-running" not in diagram()
    task.record({"event": "stage", "data": {"stage": "market_overview", "status": "running"}})
    assert 'is-running is-selected"><b>1 · 市场概览' in diagram()
    task.record({"event": "stage", "data": {"stage": "market_overview", "status": "completed"}})
    live = diagram()
    assert live.count("jc-pipe-node") == 9 and live.count("jc-pipe-arrow") == 8
    assert "jc-pipe-node is-done is-selected" in live
    assert 'jc-pipe-node is-pending"><b>2 · 趋势分析' in live
    assert "is-running" not in live
    task.record({"event": "stage", "data": {"stage": "trend", "status": "running"}})
    live = diagram()
    assert 'jc-pipe-node is-running"><b>2 · 趋势分析' in live
    assert live.count("jc-pipe-arrow is-running") == 1
    task.record(
        {
            "event": "stage",
            "data": {"stage": "trend", "status": "completed", "data": {"direction": "down"}},
        }
    )
    rows = {row["stage"]: row for row in task.stages}
    category = view._pipeline_nodes(task, rows)[2]
    assert not task.done.is_set()
    assert (category.stage, category.state, category.label) == ("category", "pending", "等待中")
    assert "is-running" not in diagram() and "进行中" not in diagram()
    task.record(
        {"event": "complete", "data": {"early_stop": True, "early_stop_reason": "trend_down"}}
    )
    assert view._pipeline_nodes(task, rows)[2].state == "skipped"
    task.finish(None)
    stopped = diagram()
    assert 'jc-pipe-node is-stopped"><b>2 · 趋势分析' in stopped
    assert "提前停止" in stopped and stopped.count("is-skipped") == 7
    assert "is-running" not in stopped and "/ 100" not in stopped


def test_pipeline_requires_explicit_status_and_skips_unexecuted_stages():
    from jun_commerce.interfaces.web import view_research

    task = view_research._Task("lamp", True)
    rows = {"market_overview": {}, "trend": {"status": "failed"}, "category": {"status": "stopped"}}
    nodes = view_research._pipeline_nodes(task, rows)
    assert [node.state for node in nodes[:3]] == ["pending", "stopped", "stopped"]
    task.finish(None)
    assert [node.state for node in view_research._pipeline_nodes(task, rows)].count("skipped") == 7


def test_pipeline_keeps_real_zero_score_and_escapes_metrics():
    from jun_commerce.interfaces.web import view_research as view

    task = view._Task("lamp", True)
    rows = {s.value: {"status": "completed"} for s in view.PIPELINE_STAGE_ORDER}
    rows["score"]["data"] = {"total_score": 0}
    rows["profit"]["data"] = {"profit_margin_pct": "<bad>"}
    rows["keyword"]["partial_failure"] = True
    task.finish(None)
    html = view._pipeline_html(view._pipeline_nodes(task, rows), "score")
    assert html.count("is-done") == 9 and "is-running" not in html
    assert "0 / 100" in html and "降级" in html
    assert "&lt;bad&gt;" in html and "<bad>" not in html


def test_global_motion_uses_only_compositor_properties():
    from jun_commerce.interfaces.web import view_research

    css = Path(view_research.__file__).with_name("workbench.css").read_text()
    motion = css.split("@media (prefers-reduced-motion: no-preference)")[1:]
    rule = next(
        block for block in motion if "transition-property:" in block and ".jc-pipe-node" in block
    )
    properties = rule.split("transition-property:", 1)[1].split(";", 1)[0]
    assert [prop.strip() for prop in properties.split(",")] == ["transform", "opacity"]
    assert "@media (prefers-reduced-motion: reduce)" in css


@pytest.mark.parametrize("currency", ["CNY", "USD"])
def test_handoff_draft_and_repeated_submission(currency):
    from jun_commerce.application.research_handoff import ResearchHandoffRequest
    from jun_commerce.interfaces.web.view_research import (
        _build_handoff_draft,
        _render_handoff_panel,
    )

    offer = dict(
        supplier_name="灯具工厂",
        platform="1688",
        moq=100,
        unit_price={"currency": "CNY", "cents": 1200},
        contact_info="omitted",
    )
    args = (
        "灯",
        "US",
        {"cost_price": "12.345"},
        {"selling_price": {"currency": currency}, "profit_margin_pct": "25.5"},
        {"product_name": "台灯", "offers": [offer]},
    )
    draft = _build_handoff_draft(*args)
    assert draft == _build_handoff_draft(*args)
    assert draft["cost_cents"] == 1235 and draft["cost_currency"] == currency
    assert draft["product_name"] == "台灯" and draft["sku"]
    assert draft["gross_margin_rate"] == "0.255"
    assert "contact_info" not in draft["suppliers"][0]
    ui = MagicMock()
    ui.text_input.side_effect = lambda label, value, **kwargs: value
    ui.selectbox.return_value = currency
    ui.multiselect.return_value = [draft["suppliers"][0]["supplier_code"]]
    client = MagicMock()
    client.research_handoff.return_value = dict(
        sku=draft["sku"], pending_compliance_count=1, idempotent_replay=True
    )
    for _ in range(2):
        _render_handoff_panel(client, draft, ui)
    first, second = client.research_handoff.call_args_list
    assert first == second
    request = ResearchHandoffRequest.model_validate(first.args[0])
    assert request.cost_cents == 1235 and request.suppliers[0].supplier_name == "灯具工厂"
    assert "合规维护" in ui.caption.call_args.args[0]
    assert "待合规审核供应商 1 家" in ui.success.call_args.args[0]
    assert "幂等重放" in ui.info.call_args.args[0]


@pytest.mark.parametrize("status,hint", [(403, "权限"), (409, "冲突"), (422, "敏感")])
def test_handoff_rejection_uses_safe_hint(status, hint):
    import httpx

    from jun_commerce.interfaces.web.view_research import (
        _build_handoff_draft,
        _render_handoff_panel,
    )

    draft = _build_handoff_draft("台灯", "US", {"cost_price": "12.50"}, {}, {}, "profit_estimate")
    client = MagicMock()
    client.research_handoff.side_effect = httpx.HTTPStatusError(
        "private", request=httpx.Request("POST", "/"), response=httpx.Response(status)
    )
    ui = MagicMock()
    ui.text_input.side_effect = lambda label, value, **kwargs: value
    ui.selectbox.return_value = "USD"
    _render_handoff_panel(client, draft, ui)
    message = ui.error.call_args.args[0]
    assert hint in message and "private" not in message
    ui.success.assert_not_called()


@pytest.mark.parametrize("ceiling,expected", [(12, 12), (99, 12), (0, 0), (True, 4), ("12", 4)])
def test_research_health_ceiling(ceiling, expected):
    from jun_commerce.interfaces.web import view_research

    client = MagicMock(offline=False)
    client.health.return_value = {
        "settings": dict(
            research_controls=True,
            research_data_mode="http",
            research_max_paid_requests=99,
            research_paid_request_ceiling=ceiling,
            paid_search_available=True,
        )
    }
    assert view_research._access(client, MagicMock()).quota == expected
