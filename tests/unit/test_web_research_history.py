"""Replay is read-only and belongs to the same authenticated deployment and account."""

import json
from datetime import datetime
from unittest.mock import patch
from uuid import RFC_4122, UUID, uuid4

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.application import research_history as history_rules
from jun_commerce.interfaces.web import app, research_history, view_research
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.research_history import (
    ApiResearchHistory,
    Record,
    ResearchHistory,
    SessionOnlyError,
    Snapshot,
    _stage,
)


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


def _record_id(index: int) -> str:
    return f"{index:012x}40008000{index:012x}"


def _snapshot(index, market="US"):
    return Snapshot(
        record_id=_record_id(index),
        query="smart desk lamp",
        created=datetime(2026, 1, 15, 12, 30),
        stream=True,
        market=market,
        timeframe="",
        inputs={},
        elapsed=3,
        events=(
            {
                "event": "stage",
                "data": {
                    "stage": "market_overview",
                    "status": "completed",
                    "data": {"total_product_count": index},
                },
            },
            {"event": "complete", "data": {"report_markdown": f"已保存的报告 {index}"}},
        ),
    )


@pytest.mark.parametrize(
    "record_id",
    [
        "4155550123",
        "00000000000010008000000000000000",
        _record_id(10).upper(),
        "record-001",
        "0000000000004000c000000000000000",
        str(UUID(hex=_record_id(1))),
        "g" * 32,
    ],
)
def test_invalid_record_id_never_reaches_sqlite(tmp_path, record_id):
    archive = ResearchHistory(tmp_path, "me")
    item = _snapshot(1).model_copy(update={"record_id": record_id})
    with pytest.raises(ValueError):
        archive.save(item, "完整调研", "调研完成")
    with archive._connect() as db:
        assert db.execute("SELECT count(*) FROM research_v1").fetchone() == (0,)


def test_uuid4_history_reopens_and_merges_before_pagination(tmp_path):
    archive = ResearchHistory(tmp_path, "me")
    ids = [uuid4().hex for _ in range(2)]
    for i, record_id in enumerate(ids):
        item = _snapshot(i).model_copy(update={"record_id": record_id})
        archive.save(item, "完整调研", "调研完成")

    reopened = ResearchHistory(tmp_path, "me")
    live = reopened.records("", "")[0].model_copy(update={"status": "进行中"})
    pages = [reopened.search("", "", number=n, page_size=1, current=[live]) for n in (1, 2)]
    assert all(p.total == p.pages == 2 for p in pages)
    assert [p.rows[0].record_id for p in pages] == sorted(ids, reverse=True)
    assert pages[0].rows[0].status == "进行中"
    for record_id in ids:
        assert reopened.read(record_id).record_id == record_id


def test_legacy_stream_id_is_readable_but_cannot_be_resaved(tmp_path):
    archive = ResearchHistory(tmp_path, "me")
    item = _snapshot(1).model_copy(update={"record_id": "record-001"})
    with archive._connect() as db:
        db.execute(
            "INSERT INTO research_v1 VALUES (?,?,?,?,?,?,?,?)",
            (
                archive.owner,
                item.record_id,
                item.created.isoformat(),
                item.query,
                "完整调研",
                "调研完成",
                item.market,
                item.model_dump_json(),
            ),
        )
    assert archive.search("", "").rows[0].record_id == item.record_id
    restored = archive.read(item.record_id)
    assert restored.record_id == item.record_id
    with pytest.raises(ValueError):
        archive.save(restored, "完整调研", "调研完成")


def test_page_orders_ties_filters_and_merges_unsaved_records_before_slicing(tmp_path):
    archive = ResearchHistory(tmp_path, "me")
    peer = ResearchHistory(tmp_path, "other")
    for i in range(23):
        parsed = UUID(hex=_record_id(i))
        assert parsed.version == 4 and parsed.variant == RFC_4122
        archive.save(_snapshot(i), "完整调研", "调研完成")
    peer.save(_snapshot(99), "完整调研", "调研完成")
    archive.save(_snapshot(98, "UK"), "完整调研", "调研完成")
    with pytest.raises(ValueError):
        archive.save(_snapshot(97), "选品问答", "调研完成")
    current = [
        Record(
            record_id=_record_id(i),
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
        _record_id(i) for i in reversed(range(24))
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
        assert len(_open_rows(page)) == 10 and _open_rows(page)[0] == _record_id(25)
        page.text_input(key="rs_find_keyword").input("desk")
        page.selectbox(key="rs_find_kind").select("完整调研")
        page.selectbox(key="rs_find_market").select("US")
        _click(page, "查询")
        assert _open_rows(page)[0] == _record_id(24)
        _click(page, "下一页")
        assert _open_rows(page)[0] == _record_id(14)
        page.button(key=f"rs_open_{_record_id(12)}").click().run()
        assert not page.exception and not _open_rows(page)
        page.segmented_control[0].set_value("报告原文").run()
        assert any(
            "total_product_count" in item.value and "12" in item.value for item in page.markdown
        )
        _click(page, "返回列表")
        assert page.text_input(key="rs_find_keyword").value == "desk"
        assert page.selectbox(key="rs_find_market").value == "US"
        assert _open_rows(page)[0] == _record_id(14)
        page.number_input(key="rs_jump").set_value(3).run()
        assert len(_open_rows(page)) == 5 and _open_rows(page)[-1] == _record_id(0)
        _click(page, "上一页")
        assert _open_rows(page)[0] == _record_id(14)
        _click(page, "重置")
        assert _open_rows(page)[0] == _record_id(25)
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


def test_new_login_recalls_each_result_without_recollection(monkeypatch, web_account_service):
    store = web_account_service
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
    owner = session.archive.client.me()["account_id"]
    store._rows[owner, legacy.record_id] = (
        Record(
            record_id=legacy.record_id,
            created=legacy.created,
            query=legacy.query,
            kind=task.kind,
            status=task.status,
            market=legacy.market,
        ),
        legacy,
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
        with (
            patch.object(ApiResearchHistory, "read", side_effect=AssertionError) as api_read,
            patch.object(ResearchHistory, "read", side_effect=AssertionError) as local_read,
        ):
            page.sidebar.radio[1].set_value("调研记录与报告").run()
            assert not page.exception and not page.error and not page.get("download_button")
            api_read.assert_not_called()
            local_read.assert_not_called()
            assert len(_open_rows(page)) == 3
            assert not any("选择记录" in item.label for item in page.selectbox)
        page.button(key=f"rs_open_{task.record_id}").click().run()
        assert page.get("download_button") and not _open_rows(page)
        page.segmented_control[0].set_value("九步依据").run()
        page.button(key="rs_step_market_overview").click().run()
        assert any("<h3>市场概览</h3>" in h.proto.body for h in page.get("html"))
        reopened = page.session_state["research_session"].archive.read(task.record_id)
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
        assert page.selectbox(key="rs_find_kind").options == [
            "全部",
            "完整调研",
            "单项查询",
            "单品利润测算",
        ]
        page.session_state["rs_filters"] = ("", "选品问答", "全部")
        page.session_state["rs_page"] = 3
        page.run()
        assert not page.exception
        assert page.selectbox(key="rs_find_kind").value == "全部"
        assert page.session_state["rs_filters"] == ("", "全部", "全部")
        assert page.session_state["rs_page"] == 1
        page.text_input(key="rs_find_keyword").input("没有匹配的内容")
        _click(page, "查询")
        assert "没有符合条件" in page.info[0].value
        _click(page, "重置")
        assert len(_open_rows(page)) == 3
        chat.assert_not_called()
        stream.assert_not_called()
        profit.assert_not_called()
    app.st.cache_resource.clear()


def test_storage_failure_keeps_visible_result_and_does_not_retry(monkeypatch):
    page = _page(monkeypatch)
    with patch.object(
        WorkbenchApiClient,
        "save_research_history",
        autospec=True,
        side_effect=httpx.ConnectError("offline"),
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
    with patch.object(ApiResearchHistory, "save") as save:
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
    assert session.archive.search("", "").total == 0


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
    assert saved.query == chat.keyword and "top_brands" not in saved.chat.tool_result["data"]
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


def test_estimation_flags_and_review_text_projection():
    for stage, key in (("profit", "referral_rate_estimated"), ("keyword", "metrics_estimated")):
        data = {key: True, "referral_rate_basis": _CUSTOM, "estimation_note": _CUSTOM}
        assert _stage({"stage": stage, "data": data})["data"] == {key: True}
        data[key] = _CUSTOM
        assert key not in _stage({"stage": stage, "data": data})["data"]
    review = {"total_reviews": 2, "praise_points": [_CUSTOM], "pain_points": [_CUSTOM]}
    assert _stage({"stage": "review", "data": review})["data"] == {"total_reviews": 2}


def test_category_projection_preserves_only_structured_numbers():
    node_id = "165793011"
    nodes = [
        {"node_id": node_id, "name": node_id, "bsr_baseline": 9000},
        {"node_id": "synthetic@example.test"},
        {"node_id": "+1 (415) 555-0123"},
    ]
    stage = _stage({"stage": "category", "source": "memory.categories", "data": {"nodes": nodes}})
    saved = stage["data"]["nodes"]
    assert saved == []


@pytest.mark.parametrize("value", ["token-165793011", "secret.165793011", "api_key:165793011"])
def test_category_projection_rejects_credentials_in_structured_ids(value):
    row = _stage(
        {
            "stage": "category",
            "source": "memory.categories",
            "data": {"nodes": [{"node_id": value, "name": "Toys & Games", "bsr_baseline": 9000}]},
        }
    )
    assert row["data"]["nodes"] == []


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
    assert task.report.startswith("# smart desk lamp · US") and ratio in task.report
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
                {"node_id": "165793011", "name": "Toys & Games", "bsr_baseline": bsr},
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
    assert [node["node_id"] for node in nodes] == (["165793011"] if trusted else [])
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
    task = view_research._Task.restore(archive.read(_record_id(1)))
    assert task.report.startswith("# " + task.query) and "trend_down" in task.report
    assert task.stages[0]["data"] == {"direction": "down"} and "down" in task.report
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
    assert (
        restored.query == canonical
        and restored.has_report
        and restored.report.startswith("# " + canonical)
    )
    assert task.report == "已保存的报告 1" and task.report not in restored.report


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


@pytest.mark.parametrize("path", ["markdown", "fallback", "direct", "report_dict", "markdown_dict"])
def test_archive_only_closed_metrics_even_for_trusted_target(tmp_path, path):
    archive = ResearchHistory(tmp_path, "owner")
    poison = "无线鼠标 密码 synthetic-title-marker"
    other = "口令 synthetic-external-marker"
    stamp = "2026-01-15T12:30:00+08:00"
    asin = "B000000001"
    price = {"currency": "USD", "cents": 2599}
    products = {
        "competitors": [
            {
                "asin": asin,
                "price": price,
                "title": poison,
                "brand": other,
                "url": other,
                "seller": other,
                "rating": other,
                "bsr": [other],
            }
        ],
        "note": other,
    }
    node = {"node_id": "11036491", "name": "Mice", "bsr_baseline": 500}
    data = {
        "competitor": products,
        "category": {"nodes": [node, {**node, "name": other}]},
        "review": {
            "reviews": [{"text": other}],
            "analysis": {"pain_points": [other], "positive_ratio": 0.8},
        },
        "supplier": {
            "offers": [
                {
                    "name": other,
                    "supplier_name": other,
                    "contact": other,
                    "url": other,
                    "platform": "1688",
                    "moq": 20,
                    "unit_price": price,
                }
            ]
        },
        "score": {"total_score": 87, "dimension_scores": {"demand": 90, "unknown": other}},
        "keyword": {"keywords": [{"keyword": other}, {"keyword": _MOUSE, "search_volume": 42}]},
        "market_overview": {"top_brands": [other], "brand_count": 3, "brand_concentration": 0.3},
        "trend": {"direction": "up", "trend_data": [{"label": other, "value": 5}]},
    }
    stages = {
        name: {
            "stage": name,
            "data": metrics,
            "status": "completed",
            "evidence": other,
            "confidence": "high",
            "source": "memory.categories" if name == "category" else other,
            "updated_at": stamp if name == "competitor" else other,
        }
        for name, metrics in data.items()
    }
    payload = {"stage_results": stages, "question": other}
    terminal = {
        "report_markdown": "# " + poison,
        "report_reason": other,
        "narrative_summary": other,
        "paid_requests": [{"source": other}],
        "answer": other,
        "raw_query": other,
    }
    events = [{"event": "stage", "data": stage} for stage in stages.values()]
    if path in {"fallback", "report_dict", "markdown_dict"}:
        events = []
        if path == "fallback":
            products["competitors"][0]["price"] = "25.99 USD"
        terminal.pop("report_markdown")
        terminal["report_fallback_used"] = True
        terminal["report" if path == "report_dict" else "report_markdown"] = (
            json.dumps(payload, ensure_ascii=False) if path == "fallback" else payload
        )
    events.append({"event": "complete", "data": terminal})
    task = view_research._Task(_MOUSE, True)
    if path == "direct":
        for event in events:
            task.record(event)
        archive.save(task.snapshot(), "完整调研", "调研完成")
    else:

        def stream(*args, on_event, **kwargs):
            for event in events:
                on_event(event)

        with (
            patch.object(WorkbenchApiClient, "research_pipeline_stream", side_effect=stream) as run,
            WorkbenchApiClient() as client,
        ):
            task.run(client, archive, 0, False)
        run.assert_called_once()
        assert poison in task.report and not task.storage_error and not task.session_note
    with archive._connect() as db:
        [(query, body)] = db.execute("SELECT query,snapshot FROM research_v1").fetchall()
    saved = archive.read(task.record_id)
    restored = view_research._Task.restore(saved)
    assert query == restored.query == _MOUSE
    metrics = {row["stage"]: row["data"] for row in restored.stages}
    assert metrics["competitor"]["competitors"] == [{"asin": asin, "price": price}]
    assert metrics["category"]["nodes"] == [{**node, "children": []}]
    assert metrics["score"] == {"total_score": 87, "dimension_scores": {"demand": 90}}
    assert metrics["review"] == {"analysis": {"positive_ratio": 0.8}}
    assert metrics["supplier"]["offers"] == [{"platform": "1688", "moq": 20, "unit_price": price}]
    assert metrics["keyword"]["keywords"] == [{"keyword": _MOUSE, "search_volume": 42}]
    assert metrics["market_overview"] == {"brand_count": 3, "brand_concentration": 0.3}
    assert restored.report.startswith("# " + _MOUSE)
    assert not restored.complete.get("report_fallback_used")
    assert poison in task.report
    for text in (query, body, saved.model_dump_json(), restored.report):
        assert "synthetic-title-marker" not in text and "synthetic-external-marker" not in text
    for value in (asin, "2599", "87", "11036491", stamp):
        assert value in restored.report and value in body


def test_same_session_history_exports_only_archived_metrics(monkeypatch):
    page = _page(monkeypatch)
    session = page.session_state["research_session"]
    marker = "无线鼠标 密码 synthetic-title-marker"
    task = view_research._Task(_MOUSE, True)
    for stage, data in (
        ("competitor", {"competitors": [{"asin": "B000000001", "title": marker}]}),
        ("supplier", {"offers": [{"platform": "1688", "supplier_name": marker, "moq": 12}]}),
    ):
        task.record(
            {"event": "stage", "data": {"stage": stage, "status": "completed", "data": data}}
        )
    task.record({"event": "complete", "data": {"report_markdown": marker}})
    task.finish(session.archive)
    assert task.report == marker and not task.session_note and not task.storage_error
    session.history.append(task)
    page.sidebar.radio[1].set_value("调研记录与报告").run()
    with patch.object(view_research.st, "download_button") as download:
        _click(page, "查看详情")
        assert any("归档保留结构化指标" in c.value for c in page.caption)
        exports = [c for c in download.call_args_list if c.args and c.args[0] == "导出报告"]
        assert exports and all(
            c.kwargs["mime"] == "text/markdown"
            and "B000000001" in c.args[1]
            and marker not in c.args[1]
            for c in exports
        )
    page.segmented_control[0].set_value("九步依据").run()
    for stage in ("competitor", "supplier"):
        page.button(key="rs_step_" + stage).click().run()
        assert not page.exception and not page.error
    assert task.report == marker
    app.st.cache_resource.clear()


def _replay(archive, item):
    def stream(*args, on_event, **kwargs):
        for event in item.events:
            on_event(event)

    task = view_research._Task(item.query, True)
    with (
        patch.object(WorkbenchApiClient, "research_pipeline_stream", side_effect=stream) as run,
        WorkbenchApiClient() as client,
    ):
        task.run(client, archive, 0, False)
    run.assert_called_once()
    assert not task.error and not task.storage_error
    return task


@pytest.mark.parametrize("path", ["direct", "stream", "fallback"])
@pytest.mark.parametrize(
    "rating",
    [
        "4155550123",
        4155550123,
        "4.4155550123",
        "4.41555501230",
        "4.4155550123000",
        4.4155550123,
        "4.4155550123e0",
        "4.155550123e+9",
        "5.5",
        "-1",
        4.5,
        "4.500000",
    ],
)
def test_numeric_privacy_across_archive_paths(tmp_path, path, rating):
    archive = ResearchHistory(tmp_path, "owner")
    ratio = "0.3333333333333333333333333333"
    stages = {
        "competitor": {
            "stage": "competitor",
            "status": "completed",
            "data": {
                "avg_rating": rating,
                "profit_margin": "0.41555501230",
                "competitors": [{"asin": "B000000001"}],
            },
        },
        "profit": {"stage": "profit", "status": "completed", "data": {"profit_margin": ratio}},
        "category": {
            "stage": "category",
            "status": "completed",
            "source": "memory.categories",
            "data": {
                "nodes": [{"node_id": "165793011", "name": "Toys & Games", "bsr_baseline": 9000}]
            },
        },
    }
    events = [{"event": "stage", "data": row} for row in stages.values()]
    terminal = {"report_markdown": f"raw {rating}"}
    if path == "fallback":
        events = []
        terminal = {
            "report_fallback_used": True,
            "report_markdown": json.dumps({"stage_results": stages}),
        }
    events.append({"event": "complete", "data": terminal})
    item = _snapshot(1).model_copy(update={"events": tuple(events)})
    if path == "direct":
        archive.save(item, "完整调研", "调研完成")
    else:
        assert _replay(archive, item).status == "调研完成"
    with archive._connect() as db:
        [(body,)] = db.execute("SELECT snapshot FROM research_v1").fetchall()
    saved = Snapshot.model_validate_json(body)
    restored = view_research._Task.restore(saved)
    metrics = {row["stage"]: row["data"] for row in restored.stages}
    for text in (json.dumps(saved.events, ensure_ascii=False), restored.report):
        for control in (ratio, "B000000001", "165793011"):
            assert control in text
        assert "profit_margin" not in metrics["competitor"]
        assert "4155550123" not in text
        if rating == "4.500000":
            assert metrics["competitor"]["avg_rating"] == "4.5"
            assert rating not in text
        elif rating == 4.5:
            assert metrics["competitor"]["avg_rating"] == rating and "4.5" in text
        else:
            assert "avg_rating" not in metrics["competitor"]
            assert str(rating) not in text and "4155550123" not in text


def test_archive_numeric_context_and_money_bounds(tmp_path):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    item.elapsed = 1.23456
    item.events[0]["data"]["data"] = {
        "competitors": [{"asin": "B000000001", "bsr": 4155550123, "listing_quality_score": 101}],
        "selling_price": {"cents": 4155550123, "currency": "USD"},
        "cost_price": "41555501.23 USD",
        "shipping_fee": "-1.00 USD",
        "net_profit": "-1.00 USD",
        "price_stats": {
            "mean": 4155550123,
            "minimum": 12,
            "maximum": "12.34 USD",
            "median": "41555501.23 USD",
        },
        "rating_stats": {"mean": "0.13800138000", "minimum": -1, "maximum": 5},
        "review_stats": {"mean": "6.5", "median": "0.4155550123"},
        "weights": {"demand": "1.1", "profit": "1e-1"},
        "dimension_scores": {"profit": 101, "demand": 100},
        "review_count": 1.5,
        "avg_rating": True,
        "profit_margin": "NaN",
        "total_score": "Inf",
    }
    archive.save(item, "完整调研", "调研完成")
    with archive._connect() as db:
        [(body,)] = db.execute("SELECT snapshot FROM research_v1").fetchall()
    for marker in ("4155550123", "41555501.23", "13800138000"):
        assert marker not in body
    saved = Snapshot.model_validate_json(body)
    assert saved.elapsed == 1.235
    assert saved.events[0]["data"]["data"] == {
        "competitors": [{"asin": "B000000001"}],
        "net_profit": {"currency": "USD", "cents": -100},
        "price_stats": {"maximum": {"currency": "USD", "cents": 1234}},
        "rating_stats": {"maximum": 5},
        "review_stats": {"mean": "6.5"},
        "weights": {"profit": "0.1"},
        "dimension_scores": {"demand": 100},
    }


@pytest.mark.parametrize("elapsed", [4155550123, -0.0001, 86400.0001, float("inf"), float("nan")])
def test_elapsed_rejected_before_storage(tmp_path, elapsed):
    archive = ResearchHistory(tmp_path, "owner")
    with pytest.raises(SessionOnlyError):
        archive.save(_snapshot(1).model_copy(update={"elapsed": elapsed}), "完整调研", "调研完成")
    assert not (tmp_path / "history.sqlite3").exists()


@pytest.mark.parametrize("path", ["direct", "stream"])
@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("state", ["running", None, "completed"])
def test_archive_requires_terminal_stream_stages(tmp_path, path, early, state):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    stage, terminal = (event["data"] for event in item.events)
    if state is None:
        stage.pop("status")
    else:
        stage["status"] = state
    if early:
        terminal["early_stop_reason"] = "trend_down"
    status = "提前停止" if early else "调研完成"
    valid = state == "completed"
    if path == "stream":
        task = _replay(archive, item)
        assert task.status == (status if valid else "未完成")
    elif valid:
        archive.save(item, "完整调研", status)
    else:
        with pytest.raises(SessionOnlyError, match="存在未完成"):
            archive.save(item, "完整调研", status)
    with archive._connect() as db:
        assert db.execute("SELECT count(*) FROM research_v1").fetchone() == (int(valid),)


@pytest.mark.parametrize(
    ("status", "reason", "extra"),
    [
        ("提前停止", "", {"status": "stopped"}),
        ("调研完成", "trend_down", {"status": "completed"}),
        ("调研完成", "", {"status": "stopped"}),
        ("调研完成", "", {"status": "running"}),
        ("调研完成", "", {}),
        ("调研完成", "", {"status": "failed"}),
        ("提前停止", "trend_down", {"status": "failed"}),
        ("提前停止", "trend_down", {"status": "completed", "partial_failure": True}),
        ("调研完成", "", {"status": "completed", "partial_failure": True}),
    ],
)
def test_fallback_stages_cannot_override_archive_status(tmp_path, status, reason, extra):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    item.events[-1]["data"].update(
        early_stop_reason=reason,
        report_markdown=json.dumps({"stage_results": {"trend": extra}}),
    )
    with pytest.raises(SessionOnlyError):
        archive.save(item, "完整调研", status)
    assert not (tmp_path / "history.sqlite3").exists()


@pytest.mark.parametrize("state", ["skipped", "stopped", "completed"])
def test_archive_requires_progress_and_allows_skipped_steps(tmp_path, state):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    first, terminal = item.events
    first["data"]["status"] = state
    item.events = (
        first,
        {"event": "stage", "data": {"stage": "trend", "status": "skipped"}},
        terminal,
    )
    if state == "skipped":
        with pytest.raises(SessionOnlyError, match="缺少已完成"):
            archive.save(item, "完整调研", "调研完成")
    elif state == "stopped":
        terminal["data"]["early_stop_reason"] = "trend_down"
        archive.save(item, "完整调研", "提前停止")
    else:
        archive.save(item, "完整调研", "调研完成")
    with archive._connect() as db:
        assert db.execute("SELECT count(*) FROM research_v1").fetchone() == (
            int(state != "skipped"),
        )


@pytest.mark.parametrize(
    ("live", "reported"),
    [
        ("running", {"status": "completed"}),
        ("completed", {"status": "running"}),
        ("completed", {"partial_failure": True}),
    ],
)
def test_fallback_cannot_replace_streamed_state(tmp_path, live, reported):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    item.events[0]["data"].update(status=live, data={})
    item.events[-1]["data"]["report_markdown"] = json.dumps(
        {"stage_results": {"market_overview": {**reported, "data": {"brand_count": 2}}}}
    )
    with pytest.raises(SessionOnlyError):
        archive.save(item, "完整调研", "调研完成")
    assert not (tmp_path / "history.sqlite3").exists()


@pytest.mark.parametrize("path", ["direct", "stream", "fallback", "merged"])
@pytest.mark.parametrize("failure", [{"error": "synthetic-error"}, {"data": {"failed": True}}])
@pytest.mark.parametrize("early", [False, True])
def test_archive_rejects_failure_despite_completed_status(tmp_path, path, failure, early):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    first, last = item.events
    terminal = last["data"]
    if early:
        terminal["early_stop_reason"] = "trend_down"
    if path in {"fallback", "merged"}:
        details = {"market_overview": {"status": "completed", **failure}}
        terminal["report_markdown"] = json.dumps({"stage_results": details})
        if path == "fallback":
            item.events = (last,)
    else:
        first["data"].update(failure)
    if path == "direct":
        with pytest.raises(SessionOnlyError, match="调研存在失败阶段"):
            archive.save(item, "完整调研", "提前停止" if early else "调研完成")
    else:
        assert _replay(archive, item).status == "部分数据缺失"
    with archive._connect() as db:
        assert db.execute("SELECT count(*) FROM research_v1").fetchone() == (0,)


@pytest.mark.parametrize("as_json", [True, False])
@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ({"status": "running"}, "未完成"),
        ({"status": "failed"}, "部分数据缺失"),
        ({"error": "synthetic-error"}, "部分数据缺失"),
        ({"data": None, "error": None, "partial_failure": False}, "未完成"),
        ({"data": None}, "未完成"),
        ({"data": {}}, "未完成"),
        ({"error": None}, "未完成"),
        ({"partial_failure": False}, "未完成"),
        ({"data": {"unknown_key": "x"}}, "未完成"),
        ({"data": {"rating_stats": {"mean": 99}}}, "未完成"),
        ({"data": {"competitors": None}}, "未完成"),
        ({"data": {"price_min": None}}, "未完成"),
        ({"data": {"avg_rating": "4.5"}}, "未完成"),
        ({"status": "completed", "data": {"avg_rating": "4.5"}}, "调研完成"),
    ],
)
@pytest.mark.parametrize("path", ["task", "direct"])
def test_fallback_only_stage_status(tmp_path, as_json, stage, expected, path):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    report = {"stage_results": {"competitor": stage}}
    terminal = {"report_markdown": json.dumps(report)} if as_json else {"report": report}
    item.events = ({"event": "complete", "data": terminal},)
    if path == "task":
        assert _replay(archive, item).status == expected
    elif expected == "调研完成":
        archive.save(item, "完整调研", "调研完成")
    else:
        reason = "未完成" if expected == "未完成" else "失败阶段"
        with pytest.raises(SessionOnlyError, match=reason):
            archive.save(item, "完整调研", "调研完成")
    with archive._connect() as db:
        assert db.execute("SELECT status FROM research_v1").fetchall() == (
            [("调研完成",)] if expected == "调研完成" else []
        )


def test_archive_preserves_only_exact_high_precision_margins():
    from decimal import Decimal

    for key in ("profit_margin", "profit_margin_pct"):
        for number in (Decimal(750) / 2999, Decimal(100) / 3):
            stage = _stage({"stage": "profit", "data": {key: str(number)}})
            assert stage["data"][key] == format(number.normalize(), "f")
        for value in ("0.41555501239", "0.138001380001", "0.50000000000000000000000000001"):
            assert key not in _stage({"stage": "profit", "data": {key: value}})["data"]


@pytest.mark.parametrize("path", ["direct", "stream", "fallback"])
@pytest.mark.parametrize("period", ["4155550123 months", "4155550123m", "12 months", "3651d"])
def test_trend_timeframe_projection(tmp_path, path, period):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    stage, terminal = item.events
    stage["data"] = {"stage": "trend", "status": "completed", "data": {"timeframe": period}}
    if path == "fallback":
        terminal["data"]["report_markdown"] = json.dumps(
            {"stage_results": {"trend": stage["data"]}}
        )
        item.events = (terminal,)
    if path == "direct":
        archive.save(item, "完整调研", "调研完成")
        record_id = item.record_id
    else:
        task = _replay(archive, item)
        assert task.status == "调研完成"
        record_id = task.record_id
    with archive._connect() as db:
        [(body,)] = db.execute("SELECT snapshot FROM research_v1").fetchall()
    restored = view_research._Task.restore(archive.read(record_id))
    assert restored.stages[0]["data"] == ({"timeframe": "12m"} if period == "12 months" else {})
    for text in (body, restored.report):
        assert "4155550123" not in text and period not in text
        assert ("12m" in text) == (period == "12 months")


@pytest.mark.parametrize("field", ["inputs", "timeframe"])
def test_timeframe_parameter_bounds(tmp_path, field):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    for period in ("4155550123m", "3651d", "3650 days"):
        setattr(item, field, {"timeframe": period} if field == "inputs" else period)
        if period == "3650 days":
            archive.save(item, "完整调研", "调研完成")
            assert "3650d" in archive.read(item.record_id).model_dump_json()
        else:
            with pytest.raises(SessionOnlyError):
                archive.save(item, "完整调研", "调研完成")


@pytest.mark.parametrize("value", ["4155550123", 4155550123, "B000000001", "165793011"])
def test_archive_authorizes_even_new_nested_metrics_before_insert(tmp_path, value):
    archive = ResearchHistory(tmp_path, "owner")
    with (
        patch.object(history_rules, "_metrics", return_value={"new_metric": [{"value": value}]}),
        pytest.raises(SessionOnlyError, match="隐私授权"),
    ):
        archive.save(_snapshot(1), "完整调研", "调研完成")
    assert not (tmp_path / "history.sqlite3").exists()


@pytest.mark.parametrize("path", ["direct", "task"])
@pytest.mark.parametrize("partial", [True, False])
def test_single_tool_partial_failure_without_error(tmp_path, path, partial):
    archive = ResearchHistory(tmp_path, "owner")
    task = view_research._Task(_MOUSE, False, inputs={"tool": "market_overview"})
    chat = view_research.ProductResearchChatResponse(
        intent="market_overview",
        keyword=_MOUSE,
        mode="single_tool",
        answer="",
        pipeline_stages=[],
        report_markdown="",
        early_stop_reason=None,
        tool_result={"partial_failure": partial, "error": None, "data": {"total_product_count": 2}},
    )
    if path == "task":
        with (
            WorkbenchApiClient() as client,
            patch.object(WorkbenchApiClient, "_request", return_value=chat) as request,
        ):
            task.run(client, archive, 0, False)
        request.assert_called_once()
        assert not task.storage_error and not task.error
        assert task.status == ("部分数据缺失" if partial else "查询已完成")
    else:
        task.chat = chat
        if partial:
            with pytest.raises(SessionOnlyError):
                archive.save(task.snapshot(), "单项查询", "查询已完成")
        else:
            archive.save(task.snapshot(), "单项查询", "查询已完成")
    with archive._connect() as db:
        assert db.execute("SELECT status FROM research_v1").fetchall() == (
            [] if partial else [("查询已完成",)]
        )


@pytest.mark.parametrize("state", ["skipped", "stopped"])
@pytest.mark.parametrize("fallback", [False, True])
def test_pipeline_without_completed_stage_or_stop_reason(tmp_path, state, fallback):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    stage, terminal = item.events
    stage["data"]["status"] = state
    if fallback:
        terminal["data"]["report_markdown"] = json.dumps(
            {"stage_results": {"market_overview": stage["data"]}}
        )
        item.events = (terminal,)
    assert _replay(archive, item).status == "未完成"
    with pytest.raises(SessionOnlyError):
        archive.save(item, "完整调研", "调研完成")
    with archive._connect() as db:
        assert db.execute("SELECT count(*) FROM research_v1").fetchone() == (0,)


@pytest.mark.parametrize("path", ["finish", "direct"])
@pytest.mark.parametrize("status", ["running", "skipped", None, "completed"])
def test_estimate_explicit_status_controls_archive(tmp_path, path, status):
    archive = ResearchHistory(tmp_path, "owner")
    task = view_research._Task(
        "售价 10 · 采购成本 5",
        False,
        inputs={"selling_price": "10", "cost_price": "5"},
        estimate={"status": status, "data": {"profit_margin_pct": "20.50"}},
    )
    completed = status == "completed"
    if path == "finish":
        task.finish(archive)
        assert not task.storage_error and not task.error
        assert task.status == ("已测算" if completed else "未完成")
    elif completed:
        archive.save(task.snapshot(), task.kind, "已测算")
    else:
        with pytest.raises(SessionOnlyError):
            archive.save(task.snapshot(), task.kind, "已测算")
    with archive._connect() as db:
        assert db.execute("SELECT status FROM research_v1").fetchall() == (
            [("已测算",)] if completed else []
        )


def test_running_tool_takes_precedence_over_partial_failure():
    chat = view_research.ProductResearchChatResponse(
        intent="market_overview",
        keyword=_MOUSE,
        mode="single_tool",
        answer="",
        pipeline_stages=[],
        report_markdown="",
        early_stop_reason=None,
        tool_result={"status": "running", "partial_failure": True},
    )
    assert research_history.evaluate_terminal_status("", None, chat, False, [], {}, None) == (
        "未完成",
        False,
    )


@pytest.mark.parametrize(
    ("estimate", "expected"),
    [
        ({"data": {}}, ("需补充信息", False)),
        ({"status": "failed", "data": {"profit_margin_pct": "20.50"}}, ("需补充信息", False)),
        ({"data": {"failed": True}}, ("需补充信息", False)),
        ({"data": {"profit_margin": "0.3"}, "partial_failure": True}, ("需补充信息", False)),
        ({"data": {"profit_margin": "0.3"}}, ("已测算", True)),
    ],
)
def test_estimate_terminal_authorization(estimate, expected):
    assert (
        research_history.evaluate_terminal_status("", estimate, None, False, [], {}, None)
        == expected
    )


def test_report_alone_never_authorizes_archiving(tmp_path):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1)
    item.events = item.events[-1:]
    assert _replay(archive, item).status == "未完成"
    assert not archive.records("", "")
    chat = view_research.ProductResearchChatResponse(
        intent="full_pipeline",
        mode="full_pipeline",
        answer="",
        pipeline_stages=[],
        report_markdown="调研摘要",
        early_stop_reason=None,
    )
    assert research_history.evaluate_terminal_status("", None, chat, True, [], {}, None) == (
        "调研完成",
        False,
    )


def test_archive_allows_canonical_iso_timestamp_with_microseconds(tmp_path):
    archive = ResearchHistory(tmp_path, "owner")
    item = _snapshot(1).model_copy(update={"created": datetime(2026, 12, 29, 17, 25, 2, 123456)})
    archive.save(item, "完整调研", "调研完成")
    saved = archive.read(item.record_id)
    assert saved is not None and saved.created == datetime(2026, 12, 29, 17, 25, 2, 123456)
    assert not research_history._authorized_scalar(
        ("created",), "2026-12-29T17:25:02.123456 4155550123"
    )
    assert not research_history._authorized_scalar(("other",), "2026-12-29T17:25:02.123456")


@pytest.mark.parametrize("pipeline", [False, True])
def test_profit_stage_timestamp_with_microseconds_survives_archive(pipeline):
    stamp = "2026-12-29T17:25:02.123456+00:00"
    assert not history_rules.analyze_privacy(stamp).original_export_allowed
    row = {
        "stage": "profit",
        "status": "completed",
        "updated_at": stamp,
        "data": {"profit_margin": "0.43", "referral_rate_estimated": False},
    }
    item = _snapshot(1)
    item.inputs = {"selling_price": "30", "cost_price": "8", "category": "electronics"}
    if pipeline:
        item.events[0]["data"] = row
        kind, status = "完整调研", "调研完成"
    else:
        item.stream = False
        item.events = ()
        item.estimate = row
        kind, status = "单品利润测算", "已测算"
    projected = history_rules.validate_archivable(item, kind, status)
    saved = history_rules.validate_archivable(projected, kind, status)
    stage = saved.events[0]["data"] if pipeline else saved.estimate
    assert stage["updated_at"] == stamp
    assert stage["data"]["referral_rate_estimated"] is False


def test_timestamp_authorization_requires_exact_path_and_valid_datetime():
    stamp = "2026-12-29T17:25:02.123456+00:00"
    authorized = history_rules._authorized_scalar
    assert authorized(("chat", "tool_result", "updated_at"), stamp)
    assert not authorized(("inputs", "updated_at"), stamp)
    assert not authorized(("estimate", "data", "updated_at"), stamp)
    for invalid in (stamp + " 4155550123", stamp.replace("12-29", "02-30"), stamp + "0"):
        assert not authorized(("estimate", "updated_at"), invalid)
