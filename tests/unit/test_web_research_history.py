"""Replay is read-only and belongs to the same authenticated deployment and account."""

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from jun_commerce.interfaces.web import app, view_research
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.research_history import Record, ResearchHistory, Snapshot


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
        query=f"Desk lamp {index}",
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
    archive.save(_snapshot(97), "选品问答", "问答已完成")
    current = [
        Record(
            record_id=f"record-{i:03d}",
            query=f"Desk lamp {i}",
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
        for index in range(10):
            task = session.start(
                client,
                f"ergonomic wireless mouse {index}",
                False,
                "US",
                "",
                {"tool": "market_overview"},
            )
            assert task.done.wait(3) and not task.storage_error
    assert len(session.history) == 8
    rows = archive.records("mouse", "单项查询")
    assert len(rows) == 10 and rows[-1].query.endswith("mouse 0")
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
    session.archive.save(session.task.snapshot(), session.task.kind, session.task.status)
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
        page.segmented_control[0].set_value("报告原文").run()
        assert page.markdown[-1].value == task.report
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


def test_question_save_is_explicit_once_and_reopens_snapshot(monkeypatch):
    page = _page(monkeypatch)
    page.chat_input[0].set_value("维生素AD 产品调研").run()
    session = page.session_state["research_session"]
    task = session.task
    assert task.done.wait(5) and task.has_report
    assert not session.archive.records("", "")
    with (
        patch.object(view_research, "_research_chat") as chat,
        patch.object(WorkbenchApiClient, "research_pipeline_stream") as stream,
        patch.object(view_research.presentation, "notify") as notify,
    ):
        page.run()
        _click(page, "保存到调研记录")
        assert task.saved_record_id == task.record_id
        notify.assert_called_once_with("已保存到调研记录")
        page.run()
        assert not any(b.label == "保存到调研记录" for b in page.button)
        assert len(session.archive.records("", "")) == 1
        assert session.archive.read(task.record_id).chat == task.chat
        _click(page, "查看已保存报告")
        assert page.session_state["rs_detail"] == task.record_id
        assert any("jc-pipe-track" in h.proto.body for h in page.get("html"))
        chat.assert_not_called()
        stream.assert_not_called()


def test_single_question_storage_error_can_retry_without_collection(monkeypatch):
    page = _page(monkeypatch)
    page.chat_input[0].set_value("ergonomic wireless mouse 市场概览").run()
    session = page.session_state["research_session"]
    task = session.task
    assert task.done.wait(5) and task.chat.tool_result
    with patch.object(view_research, "_research_chat") as chat:
        page.run()
        with patch.object(ResearchHistory, "save", side_effect=OSError("private")):
            _click(page, "保存到调研记录")
        assert any("保存失败" in w.value and "private" not in w.value for w in page.warning)
        assert task.saved_record_id is None and not session.archive.records("", "")
        _click(page, "保存到调研记录")
        assert session.archive.read(task.record_id).chat == task.chat
        chat.assert_not_called()
