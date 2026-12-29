"""Replay is read-only and belongs to the same authenticated deployment and account."""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.interfaces.web import app, view_research
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.research_history import Record, ResearchHistory, Snapshot, _stage


def _page(monkeypatch):
    app.st.cache_resource.clear()
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    page = AppTest.from_file(app.__file__, default_timeout=12).run()
    page.text_input[0].input("ops_demo")
    page.text_input[1].input("ops_demo-demo")
    page.form_submit_button[0].click().run()
    page.sidebar.radio[0].set_value("选品调研").run()
    page.sidebar.radio[1].set_value("选品问答").run()
    assert not page.error and not page.exception
    return page


def _click(page, label):
    next(b for b in page.button if b.label == label and not b.disabled).click().run()
    assert not page.error and not page.exception


def _open_rows(page):
    return [b.key.removeprefix("rs_open_") for b in page.button if b.label == "查看详情"]


def _snapshot(index, market="US"):
    return Snapshot(
        record_id=f"record-{index:03d}",
        query="smart desk lamp",
        created=datetime(2026, 1, 15, 12, 30),
        stream=True,
        market=market,
        timeframe="",
        inputs={},
        elapsed=3,
        events=({"event": "complete", "data": {"report_markdown": f"已保存的报告 {index}"}},),
    )


def test_page_orders_ties_filters_and_merges_unsaved_records_before_slicing(tmp_path):
    archive = ResearchHistory(tmp_path, "me")
    peer = ResearchHistory(tmp_path, "other")
    for i in range(23):
        archive.save(_snapshot(i), "完整调研", "调研完成")
    peer.save(_snapshot(99), "完整调研", "调研完成")
    archive.save(_snapshot(98, "UK"), "完整调研", "调研完成")
    with pytest.raises(ValueError):
        archive.save(_snapshot(97), "选品问答", "调研完成")
    current = [
        Record(
            record_id=f"record-{i:03d}",
            query=_snapshot(i).query,
            created=_snapshot(i).created,
            market="US",
            kind="完整调研",
            status="进行中",
        )
        for i in (22, 23)
    ]
    pages = [
        archive.search("LAMP", "完整调研", "US", number=n, current=current) for n in (1, 2, 999)
    ]
    assert all(p.total == 24 and p.pages == 3 for p in pages)
    assert pages[2].number == 3 and len(pages[2].rows) == 4
    assert [r.record_id for p in pages for r in p.rows] == [
        f"record-{i:03d}" for i in reversed(range(24))
    ]
    assert pages[0].rows[1].status == "进行中"
    assert archive.search("", "", "UK").total == 1
    assert archive.search("%", "").total == 0
    assert archive.search("' OR 1=1 --", "").total == 0


def test_history_page_query_back_jump_and_reset_never_start_research(monkeypatch):
    page = _page(monkeypatch)
    archive = page.session_state["research_session"].archive
    for i in range(26):
        archive.save(_snapshot(i, "UK" if i == 25 else "US"), "完整调研", "调研完成")
    with patch.object(view_research._ResearchSession, "start") as start:
        page.sidebar.radio[1].set_value("调研记录与报告").run()
        assert len(_open_rows(page)) == 10 and _open_rows(page)[0] == "record-025"
        page.text_input(key="rs_find_keyword").input("desk")
        page.selectbox(key="rs_find_kind").select("完整调研")
        page.selectbox(key="rs_find_market").select("US")
        _click(page, "查询")
        assert _open_rows(page)[0] == "record-024"
        _click(page, "下一页")
        assert _open_rows(page)[0] == "record-014"
        page.button(key="rs_open_record-012").click().run()
        assert not page.exception and not _open_rows(page)
        assert any("已保存的报告 12" in item.value for item in page.markdown)
        _click(page, "返回列表")
        assert page.text_input(key="rs_find_keyword").value == "desk"
        assert page.selectbox(key="rs_find_market").value == "US"
        assert _open_rows(page)[0] == "record-014"
        page.number_input(key="rs_jump").set_value(3).run()
        assert len(_open_rows(page)) == 5 and _open_rows(page)[-1] == "record-000"
        _click(page, "上一页")
        assert _open_rows(page)[0] == "record-014"
        _click(page, "重置")
        assert _open_rows(page)[0] == "record-025"
        assert page.number_input(key="rs_jump").value == 1
        _click(page, "查看详情")
        page.sidebar.button(key="jc_home").click().run()
        page.sidebar.radio[0].set_value("选品调研").run()
        page.sidebar.radio[1].set_value("调研记录与报告").run()
        assert len(_open_rows(page)) == 10 and not page.get("download_button")
        start.assert_not_called()
    app.st.cache_resource.clear()


def test_history_keeps_more_than_eight_and_never_writes_credentials(monkeypatch):
    archive = ResearchHistory.for_account("server-a", "id-1", "ops")
    session = view_research._ResearchSession(archive=archive)
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        token = client.bearer_token
        for _ in range(10):
            task = session.start(
                client,
                "ergonomic wireless mouse",
                False,
                "US",
                "",
                {"tool": "market_overview"},
            )
            assert task.done.wait(3) and not task.storage_error
    assert len(session.history) == 8
    rows = archive.records("mouse", "单项查询")
    assert len(rows) == 10 and rows[-1].query == "ergonomic wireless mouse"
    first = archive.read(rows[-1].record_id)
    assert first and first.chat and first.chat.intent == "market_overview"
    for peer in (
        ResearchHistory.for_account("server-b", "id-1", "ops"),
        ResearchHistory.for_account(None, "id-1", "ops"),
        ResearchHistory.for_account("server-a", "id-2", "ops"),
        ResearchHistory.for_account("server-a", "id-1", "different"),
    ):
        assert not peer.records("", "") and peer.read(first.record_id) is None
    contents = (archive.directory / "history.sqlite3").read_bytes()
    assert token and token.encode() not in contents and b"ops_demo-demo" not in contents


def test_new_login_recalls_each_result_without_recollection(monkeypatch):
    page = _page(monkeypatch)
    page.chat_input[0].set_value("什么是 FBA？").run()
    session = page.session_state["research_session"]
    assert session.task.done.wait(5)
    assert not session.history and not session.archive.records("", "")
    # Simulate a record created by a release that still archived chat questions.
    task = session.task
    legacy = _snapshot(77).model_copy(
        update={"query": task.query, "stream": False, "events": (), "chat": task.chat}
    )
    with session.archive._connect() as db:
        db.execute(
            "INSERT INTO research_v1 VALUES (?,?,?,?,?,?,?,?)",
            (
                session.archive.owner,
                legacy.record_id,
                legacy.created.isoformat(),
                legacy.query,
                task.kind,
                task.status,
                legacy.market,
                legacy.model_dump_json(),
            ),
        )

    page.sidebar.radio[1].set_value("单项调研").run()
    page.segmented_control[0].set_value("利润与寻源").run()
    assert page.segmented_control[1].value == "单品利润测算"
    next(b for b in page.button if b.label == "带入无线鼠标示例").click().run()
    next(b for b in page.button if b.label == "仅测算利润").click().run()
    page.sidebar.radio[1].set_value("完整调研").run()
    next(b for b in page.button if b.label == "带入无线鼠标示例").click().run()
    page.form_submit_button[0].click().run()
    task = page.session_state["research_session"].task
    assert task.done.wait(5) and task.has_report and not task.storage_error
    page.sidebar.button(key="jc_logout").click().run()
    with (
        patch.object(view_research, "_research_chat") as chat,
        patch.object(WorkbenchApiClient, "research_pipeline_stream") as stream,
        patch.object(WorkbenchApiClient, "research_profit") as profit,
    ):
        page = _page(monkeypatch)
        with patch.object(ResearchHistory, "read", side_effect=AssertionError("eager read")):
            page.sidebar.radio[1].set_value("调研记录与报告").run()
            assert not page.exception and not page.error and not page.get("download_button")
            assert len(_open_rows(page)) == 3
            assert not any("选择记录" in item.label for item in page.selectbox)
        page.button(key=f"rs_open_{task.record_id}").click().run()
        assert page.get("download_button") and not _open_rows(page)
        page.segmented_control[0].set_value("九步依据").run()
        page.button(key="rs_step_market_overview").click().run()
        assert any("<h3>市场概览</h3>" in h.proto.body for h in page.get("html"))
        reopened = session.archive.read(task.record_id)
        report = view_research._Task.restore(reopened).report
        with patch.object(view_research.st, "download_button") as download:
            page.segmented_control[0].set_value("报告原文").run()
            assert any(c.args[:2] == ("导出报告", report) for c in download.call_args_list)
        assert "sales@nanwan.example" not in report
        assert "sales@dongling.example" not in report
        assert page.markdown[-1].value == report
        _click(page, "返回列表")
        page.selectbox(key="rs_find_kind").select("单品利润测算")
        _click(page, "查询")
        assert len(_open_rows(page)) == 1
        _click(page, "查看详情")
        assert not page.get("download_button")
        assert any("单件净利润" in item.proto.body for item in page.get("html"))
        _click(page, "返回列表")
        assert page.selectbox(key="rs_find_kind").value == "单品利润测算"
        page.selectbox(key="rs_find_kind").select("选品问答")
        _click(page, "查询")
        _click(page, "查看详情")
        assert any("亚马逊物流" in item.value for item in page.markdown)
        _click(page, "返回列表")
        page.text_input(key="rs_find_keyword").input("没有匹配的内容")
        _click(page, "查询")
        assert "没有符合条件" in page.info[0].value
        _click(page, "重置")
        assert len(_open_rows(page)) == 3
        chat.assert_not_called()
        stream.assert_not_called()
        profit.assert_not_called()
    app.st.cache_resource.clear()


def test_storage_failure_keeps_visible_result_and_does_not_retry(monkeypatch, tmp_path: Path):
    path = tmp_path / "unwritable"
    path.write_text("file")
    monkeypatch.setenv("JUN_COMMERCE_HISTORY_DIR", str(path))
    page = _page(monkeypatch)
    with patch.object(
        ResearchHistory, "save", autospec=True, side_effect=ResearchHistory.save
    ) as save:
        page.sidebar.radio[1].set_value("单项调研").run()
        page.text_input(key="single_kw_market_overview").input("ergonomic wireless mouse")
        page.form_submit_button[0].click().run()
        assert page.session_state["research_session"].task.done.wait(5)
        page.run()
        assert any("未能写入" in note.value for note in page.warning)
        assert any("ergonomic wireless mouse" in item.value for item in page.main.text)
        assert save.call_count == 1
    app.st.cache_resource.clear()


@pytest.mark.parametrize(
    "query",
    [
        "维生素AD 产品调研",
        "完整调研 ergonomic wireless mouse 我的密码是合成测试标记",
        "完整调研 ergonomic wireless mouse password=synthetic-pw-marker",
        "ergonomic wireless mouse 市场概览",
    ],
)
def test_question_is_session_only_even_for_structured_results(monkeypatch, query):
    page = _page(monkeypatch)
    session = page.session_state["research_session"]
    with patch.object(ResearchHistory, "save") as save:
        page.chat_input[0].set_value(query).run()
        task = session.task
        assert task.done.wait(5) and task.chat
        page.run()
        assert not any(b.label == "保存到调研记录" for b in page.button)
        if task.has_report:
            with patch.object(view_research.st, "download_button") as download:
                _click(page, "查看完整报告")
                assert any(c.args[:2] == ("导出报告", task.report) for c in download.call_args_list)
            assert not any(b.label == "保存到调研记录" for b in page.button)
        else:
            assert task.chat.tool_result
        save.assert_not_called()
    assert not session.history
    item = _snapshot(1).model_copy(update={"stream": False, "events": (), "chat": task.chat})
    with pytest.raises(ValueError):
        session.archive.save(item, task.kind, task.status)
    with session.archive._connect() as db:
        assert db.execute("SELECT count(*) FROM research_v1").fetchone() == (0,)


def test_unstructured_question_cannot_be_archived(monkeypatch):
    page = _page(monkeypatch)
    query = "帮我分析 ergonomic wireless mouse password=synthetic-pw-marker"
    page.chat_input[0].set_value(query).run()
    session = page.session_state["research_session"]
    task = session.task
    assert task.done.wait(5)
    page.run()
    assert task.chat.intent == "qna"
    assert not any(b.label == "保存到调研记录" for b in page.button)
    item = _snapshot(1).model_copy(
        update={"stream": False, "query": query, "chat": task.chat, "events": ()}
    )
    with pytest.raises(ValueError):
        session.archive.save(item, task.kind, task.status)
    assert not session.archive.records("", "")


@pytest.mark.parametrize(
    "text",
    [
        "Bearer synthetic-marker",
        "authorization:synthetic-marker",
        "sk-synthetic-marker",
    ],
)
def test_direct_save_rejects_unsafe_report_before_sqlite(tmp_path, text):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1).model_copy(
        update={"events": ({"event": "complete", "data": {"report_markdown": f"Report {text}"}},)}
    )
    with pytest.raises(ValueError):
        archive.save(item, "完整调研", "调研完成")
    with pytest.raises(ValueError):
        archive.save(_snapshot(2).model_copy(update={"query": "  "}), "完整调研", "调研完成")
    assert not (tmp_path / "history.sqlite3").exists()


def test_direct_save_filters_tool_and_estimate_fields(tmp_path):
    archive = ResearchHistory(tmp_path, "owner")
    marker = "passwd=synthetic-marker"
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        chat = view_research._research_chat(
            client, "ergonomic wireless mouse 市场概览", use_llm=False
        )
        structured = view_research._Task(
            "ergonomic wireless mouse", False, inputs={"tool": "market_overview"}
        )
        structured.run(client, None, 0, False)
    inputs = {"tool": "market_overview"}
    item = _snapshot(1).model_copy(
        update={"stream": False, "events": (), "query": marker, "chat": chat, "inputs": inputs}
    )
    assert chat.intent_source is not None
    with pytest.raises(ValueError):
        archive.save(item, "单项查询", "查询已完成")
    chat = structured.chat
    assert chat and chat.intent_source is None and not chat.answer
    item.chat = chat
    chat.answer = "我的密码是合成测试标记"
    with pytest.raises(ValueError):
        archive.save(item, "单项查询", "查询已完成")
    assert not (tmp_path / "history.sqlite3").exists()
    chat.answer = ""
    with pytest.raises(ValueError):
        archive.save(item.model_copy(update={"inputs": {}}), "单项查询", "查询已完成")
    chat.tool_result["data"]["query"] = marker
    chat.tool_result["data"]["top_brands"] = [{"brand": "Clean", "prompt": marker}]
    chat.tool_result["evidence"] = "secret=synthetic-marker"
    archive.save(item, "单项查询", "查询已完成")
    saved = archive.read(item.record_id)
    assert saved.query == chat.keyword and saved.chat.tool_result["data"]["top_brands"] == [
        {"brand": "Clean"}
    ]
    estimate = {
        "data": {
            "profit_margin_pct": "20.50",
            "net_profit": {"cents": 205, "currency": "USD", "question": marker},
        }
    }
    inputs = {"selling_price": "10", "cost_price": "5", "prompt": marker}
    calc = _snapshot(2).model_copy(
        update={
            "stream": False,
            "events": (),
            "query": marker,
            "inputs": inputs,
            "estimate": estimate,
        }
    )
    archive.save(calc, "单品利润测算", "已测算")
    restored = view_research._Task.restore(archive.read(calc.record_id))
    assert restored.query == "售价 10 · 采购成本 5"
    assert restored.estimate["data"]["net_profit"] == {"cents": 205, "currency": "USD"}
    with archive._connect() as db:
        rows = db.execute("SELECT query,snapshot FROM research_v1").fetchall()
    assert len(rows) == 2 and "synthetic-marker" not in str(rows)


def test_category_projection_preserves_only_structured_numbers():
    node_id = "165793011"
    nodes = [
        {"node_id": node_id, "name": node_id, "bsr_baseline": 9000},
        {"node_id": "synthetic@example.test"},
        {"node_id": "+1 (415) 555-0123"},
    ]
    stage = _stage({"stage": "category", "source": "memory.categories", "data": {"nodes": nodes}})
    saved = stage["data"]["nodes"]
    assert saved[0]["node_id"] == node_id
    assert saved[0]["name"] == "[private_number]"
    assert saved[1]["node_id"] == "[email]"
    assert "415" not in saved[2]["node_id"]


@pytest.mark.parametrize("value", ["token-165793011", "secret.165793011", "api_key:165793011"])
def test_category_projection_rejects_credentials_in_structured_ids(value):
    with pytest.raises(ValueError, match="无法安全归档"):
        _stage({"stage": "category", "data": {"nodes": [{"node_id": value}]}})


def test_report_and_stage_privacy_projection_preserves_business_metrics(tmp_path):
    archive = ResearchHistory(tmp_path, "owner")
    ratio = "0.3333333333333333333333333333"
    contact = "synthetic-marker@example.test / +1 (415) 555-0123"
    events = (
        {
            "event": "stage",
            "data": {
                "stage": "profit",
                "status": "completed",
                "data": {"profit_margin": ratio, "note": contact},
            },
        },
        {
            "event": "complete",
            "data": {"report_markdown": f"Desk lamp\n{contact}", "question": contact},
        },
    )
    item = _snapshot(1).model_copy(update={"events": events})
    archive.save(item, "完整调研", "调研完成")
    task = view_research._Task.restore(archive.read(item.record_id))
    assert task.stages[0]["data"]["profit_margin"] == ratio
    assert task.report.startswith("Desk lamp")
    with archive._connect() as db:
        [(query, body)] = db.execute("SELECT query,snapshot FROM research_v1").fetchall()
    for text in (query, body, task.report):
        assert "synthetic-marker" not in text and "415" not in text and "0123" not in text


@pytest.mark.parametrize(
    "source,bsr,trusted",
    [
        ("external", 9000, False),
        ("memory.categories", 9001, False),
        ("memory.categories", 9000, True),
    ],
)
def test_archive_checks_catalog_before_preserving_identifiers(tmp_path, source, bsr, trusted):
    archive = ResearchHistory(tmp_path, "owner")
    phone = "4155550123"
    stamp = "2026-01-15T12:30:00+08:00"
    stage = {
        "stage": "category",
        "source": source,
        "updated_at": stamp,
        "status": "completed",
        "data": {
            "nodes": [
                {"node_id": "165793011", "bsr_baseline": bsr},
                {
                    "node_id": phone,
                    "bsr_baseline": 9000,
                    "asin": phone,
                    "children": [{"node_id": phone, "bsr_baseline": 500}],
                },
            ]
        },
    }
    report = f"{stamp}\n(165793011, BSR {bsr}, 规模 420000)\n({phone}, BSR 9000, 规模 420000)"
    events = (
        {"event": "stage", "data": stage},
        {"event": "complete", "data": {"report_markdown": report}},
    )
    item = _snapshot(1).model_copy(update={"events": events})
    archive.save(item, "完整调研", "调研完成")
    with archive._connect() as db:
        [(title, body)] = db.execute("SELECT query,snapshot FROM research_v1").fetchall()
    assert phone not in title + body
    task = view_research._Task.restore(archive.read(item.record_id))
    nodes = task.stages[0]["data"]["nodes"]
    assert nodes[1]["node_id"] == analyze_privacy(phone).redacted_text
    assert (nodes[0]["node_id"] == "165793011") is trusted
    assert ("165793011" in task.report) is trusted
    assert task.stages[0]["updated_at"] == stamp and stamp in task.report
    with pytest.raises(ValueError):
        archive.save(_snapshot(2).model_copy(update={"query": phone}), "完整调研", "调研完成")
    assert archive.search("Desk", "完整调研", "US", page_size=1).total == 1


def test_fallback_json_export_uses_projected_stages(tmp_path):
    archive = ResearchHistory(tmp_path, "owner")
    events = (
        {
            "event": "stage",
            "data": {
                "stage": "trend",
                "status": "completed",
                "data": {"direction": "down", "query": "raw-marker"},
            },
        },
        {
            "event": "complete",
            "data": {
                "report_fallback_used": True,
                "early_stop_reason": "trend_down",
                "report_markdown": json.dumps(
                    {
                        "question": "raw-marker",
                        "early_stop": {"reason_code": "trend_down", "prompt": "raw-marker"},
                        "stage_results": {
                            "trend": {"data": {"direction": "down", "query": "raw-marker"}}
                        },
                    }
                ),
            },
        },
    )
    archive.save(_snapshot(1).model_copy(update={"events": events}), "完整调研", "提前停止")
    task = view_research._Task.restore(archive.read("record-001"))
    report = json.loads(task.report)
    assert report["keyword"] == task.query and report["early_stop"] == {"reason_code": "trend_down"}
    assert report["stage_results"]["trend"]["data"] == {"direction": "down"}
    assert "raw-marker" not in task.report


_MOUSE = "ergonomic wireless mouse"
_CUSTOM = _MOUSE + " 我的密码是合成测试标记"


@pytest.mark.parametrize(
    ("keyword", "outcome"),
    [
        (_CUSTOM, "markdown"),
        (_CUSTOM, "fallback"),
        (_CUSTOM, "interrupted"),
        (_MOUSE, "interrupted"),
        ("ordinary custom product", "markdown"),
    ],
)
def test_stream_session_only_before_insert(tmp_path, keyword, outcome):
    archive = ResearchHistory(tmp_path, "owner")
    stage = {"stage": "market_overview", "status": "completed", "data": {"keyword": keyword}}
    report = (
        json.dumps(
            {"keyword": keyword, "stage_results": {"market_overview": stage}}, ensure_ascii=False
        )
        if outcome == "fallback"
        else f"# {keyword}"
    )

    def stream(query, *args, on_event, **kwargs):
        assert query == keyword
        on_event({"event": "stage", "data": stage})
        if outcome != "interrupted":
            on_event(
                {
                    "event": "complete",
                    "data": {
                        "report_markdown": report,
                        "report_fallback_used": outcome == "fallback",
                    },
                }
            )

    task = view_research._Task(keyword, True)
    with (
        patch.object(WorkbenchApiClient, "research_pipeline_stream", side_effect=stream) as run,
        WorkbenchApiClient() as client,
    ):
        task.run(client, archive, 0, False)
    run.assert_called_once()
    assert task.done.is_set() and not task.storage_error and task.session_note
    assert task.stages == [stage]
    if outcome == "interrupted":
        assert task.status == "未完成" and not task.has_report
    else:
        assert task.has_report and task.report == report and "导出报告" in task.session_note
    with pytest.raises(ValueError):
        archive.save(task.snapshot(), "完整调研", "调研完成")
    assert not (tmp_path / "history.sqlite3").exists()
    with archive._connect() as db:
        assert db.execute("SELECT count(*) FROM research_v1").fetchone() == (0,)


@pytest.mark.parametrize("status", ["未完成", "失败", "进行中", "部分数据缺失", "已测算"])
def test_storage_requires_matching_terminal_status(tmp_path, status):
    archive = ResearchHistory(tmp_path, "owner")
    with pytest.raises(ValueError):
        archive.save(_snapshot(1), "完整调研", status)
    assert not (tmp_path / "history.sqlite3").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"events": ({"event": "stage", "data": {"stage": "trend"}},)},
        {"events": ({"event": "complete", "data": {"error": "interrupted"}},)},
        {"error": "interrupted"},
        {"inputs": {"category": _CUSTOM}},
        {"inputs": {"fee_schedule_version": _CUSTOM}},
        {"timeframe": _CUSTOM},
        {"query": "B000000001X"},
        {"query": "B00000000"},
        {"query": "B00000000ß"},
    ],
)
def test_completed_label_cannot_override_invalid_snapshot(tmp_path, changes):
    archive = ResearchHistory(tmp_path, "owner")
    with pytest.raises(ValueError):
        archive.save(_snapshot(1).model_copy(update=changes), "完整调研", "调研完成")
    assert not (tmp_path / "history.sqlite3").exists()


@pytest.mark.parametrize(
    "canonical",
    [
        _MOUSE,
        "fidget spinner",
        "silicone phone case",
        "smart desk lamp",
        "B000000001",
        "Home & Kitchen",
    ],
)
def test_canonical_target_reopens_with_report(tmp_path, canonical):
    archive = ResearchHistory(tmp_path, "owner")
    task = view_research._Task("  " + canonical.swapcase() + "  ", True, events=_snapshot(1).events)
    task.finish(archive)
    assert not task.storage_error and not task.session_note
    page = archive.search(canonical, "完整调研", "US", page_size=1)
    assert page.total == 1 and page.rows[0].query == canonical
    restored = view_research._Task.restore(archive.read(task.record_id))
    assert restored.query == canonical and restored.has_report and restored.report == task.report


@pytest.mark.parametrize("keyword", [_MOUSE, _CUSTOM])
def test_single_tool_retention(tmp_path, keyword):
    archive = ResearchHistory(tmp_path, "owner")
    task = view_research._Task(keyword, False, inputs={"tool": "market_overview"})
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        task.run(client, archive, 0, False)
    assert task.chat and not task.error and not task.storage_error
    if keyword == _CUSTOM:
        assert task.session_note and not archive.records("", "")
    else:
        assert len(archive.records(keyword, "单项查询")) == 1
        assert archive.read(task.record_id).chat.keyword == keyword


def test_asin_is_local_and_never_exempts_phone_or_other_fields():
    allowed = view_research._research_inputs_allowed
    assert allowed("B000000001", {"asins": "B000000001"}, True)
    assert not allowed("B000000001", {}, False)
    assert not allowed("4155550123", {}, True)
    assert not allowed(_MOUSE, {"category": "B000000001"}, True)


def test_custom_report_caption_and_browser_export(monkeypatch):
    page = _page(monkeypatch)
    page.sidebar.radio[1].set_value("完整调研").run()
    page.text_input(key="rs_keyword").input(_CUSTOM)

    def stream(query, *args, on_event, **kwargs):
        on_event({"event": "complete", "data": {"report_markdown": "# " + query}})

    with patch.object(WorkbenchApiClient, "research_pipeline_stream", side_effect=stream) as run:
        page.form_submit_button[0].click().run()
        session = page.session_state["research_session"]
        task = session.task
        assert task.done.wait(5) and task.has_report and not task.storage_error
        with patch.object(view_research.st, "download_button") as download:
            page.run()
            assert any(c.args[:2] == ("导出报告", "# " + _CUSTOM) for c in download.call_args_list)
        assert any("自定义关键词结果仅在本次会话展示" in c.value for c in page.caption)
        assert not any("未能写入" in w.value for w in page.warning)
        assert not page.exception and not session.archive.records("", "")
        run.assert_called_once()
    app.st.cache_resource.clear()
