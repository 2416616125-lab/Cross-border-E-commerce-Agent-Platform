from dataclasses import replace
from unittest.mock import Mock

import pytest

from jun_commerce.infrastructure.knowledge import (
    DeterministicReranker,
    LLMQueryRewriter,
    LocalHybridKnowledgeStore,
    build_service_compliance_from_golden,
    load_golden_service_cases,
)


@pytest.mark.parametrize("offline", [True, False])
def test_fr088_initial_intent_and_rewrite_match_retrieval(offline: bool) -> None:
    phone = "030/12/34/56/78"
    question = f"退货 数量: 02/{phone} CAD 100.00"
    safe = "退货 数量: 02/[phone] CAD 100.00"
    llm = Mock()
    llm.complete.side_effect = [
        RuntimeError("offline") if offline else Mock(content='{"intent":"policy_search"}'),
        Mock(content='{"semantic_query":"退货"}'),
    ]
    rank = Mock(wraps=DeterministicReranker())
    store = Mock(wraps=LocalHybridKnowledgeStore(reranker=rank))
    service = replace(
        build_service_compliance_from_golden(),
        llm=llm,
        knowledge_store=store,
        query_rewriter=LLMQueryRewriter(llm),
    )
    state = service.handle_customer_inquiry(
        question,
        session_id="padded",
        api_key="key-cs-agent",
        as_of=load_golden_service_cases().as_of,
    )
    assert llm.complete.call_count == 2
    assert store.search.call_count == rank.rerank.call_count == 1
    for call in llm.complete.call_args_list:
        assert safe in call.args[0][-1].content and phone not in repr(call)
    for call in (store.search.call_args, rank.rerank.call_args):
        assert call.args[0].raw_query == safe and phone not in repr(call)
    assert safe in state.isolated_message and phone not in state.isolated_message
    assert phone not in repr((state.rewritten_query, state.retrieval_trace))
    assert not service.audit_privacy(question).shared_export_allowed


@pytest.mark.parametrize("failed", [False, True])
def test_fr088_date_shaped_subscriber_never_reaches_model_or_checkpoint(failed: bool) -> None:
    from langgraph.checkpoint.memory import MemorySaver

    from jun_commerce.application.service_compliance_graph import ServiceComplianceGraphRunner

    llm = Mock()
    llm.complete.side_effect = [
        RuntimeError("offline") if failed else Mock(content='{"intent":"policy_search"}'),
        Mock(content='{"semantic_query":"退货政策"}'),
    ]
    saver = MemorySaver()
    graph = ServiceComplianceGraphRunner(
        build_service_compliance_from_golden(llm), checkpointer=saver
    )
    state = graph.invoke(
        "退货 Tel.030/2026/06/01",
        session_id="date-shape",
        api_key="key-cs-agent",
        as_of=load_golden_service_cases().as_of,
    )
    assert state.conversation_history == ("退货 Tel.[REDACTED]",)
    assert "030/2026" not in repr(list(saver.list(None)))
    assert llm.complete.call_count == 2
    for call in llm.complete.call_args_list:
        assert "退货 Tel.[phone]" in call.args[0][-1].content and "030/2026" not in repr(call)


@pytest.mark.parametrize("failed", [True, False])
def test_order_and_phone_share_no_digits_at_any_sink(failed):
    from jun_commerce.application.service_compliance_graph import ServiceComplianceGraphRunner

    reader = Mock()
    reader.complete.side_effect = [
        RuntimeError("offline") if failed else Mock(content='{"intent":"policy_search"}'),
        Mock(content='{"semantic_query":"退货政策"}'),
    ]
    store = Mock(wraps=LocalHybridKnowledgeStore())
    service = replace(build_service_compliance_from_golden(reader), knowledge_store=store)
    result = ServiceComplianceGraphRunner(service, max_hops=1).invoke(
        "退货 订单号 2345678 030/2026/06/01",
        session_id="overlap",
        api_key="key-cs-agent",
        as_of=load_golden_service_cases().as_of,
    )
    assert reader.complete.call_count == 2 and store.search.call_count == 1
    assert result.conversation_history == ("退货 订单号 2345678 [REDACTED]",)
    assert "2026/06/01" not in repr((result, reader.mock_calls, store.mock_calls))
    for call in reader.complete.call_args_list:
        assert "2345678 [phone]" in call.args[0][-1].content


@pytest.mark.parametrize(
    "number",
    [
        "2345678 / 030-12-3456-789",
        "01 / 030 1234 5678 2025-01-01",
        "订单号 202-555 / 0201 2026-06-01 ext. 9876",
        "2345678 / 030-12-3456-789 ext. 9876",
        "202 555 0201 2026-06-01",
        "订单号 0201-(202) 555 0198 ext. 9876",
        "订单号 (0201)(202) 555 0198",
        "订单号 2345678-(030) 2026-06-01",
        "0755-0000-0001 0755-00000002",
        "030 6789 x345 / 030 1234,,9876",
        "030 6789 x345 / 030 1234,,98-76",
        "030 6789 x345 / 030 1234,,9876 / 030 5678,,3456",
        "ORD-1001-07550000-0001 1000积分",
        "SKU-1001-07550000-0001 2026款",
        "ORD-1001-07550000-0001 1200mAh",
    ],
)
@pytest.mark.parametrize("safety", [True, False])
def test_fr088_overlapping_pii_stops_before_intent_and_retrieval(number, safety):
    from langgraph.checkpoint.memory import MemorySaver

    from jun_commerce.application.service_compliance_graph import ServiceComplianceGraphRunner

    raw = ("设备冒烟 " if safety else "退货 ") + number
    reason = "safety_escalation" if safety else "ambiguous_private_number"
    llm, store, rewriter = Mock(), Mock(), Mock()
    llm.complete.side_effect = RuntimeError("offline")
    service = replace(
        build_service_compliance_from_golden(llm), knowledge_store=store, query_rewriter=rewriter
    )
    saver = MemorySaver()
    graph = ServiceComplianceGraphRunner(service, checkpointer=saver)
    for run in (service.handle_customer_inquiry, graph.invoke):
        state = run(
            raw, session_id="pii", api_key="key-cs-agent", as_of=load_golden_service_cases().as_of
        )
        assert state.handoff_required and state.handoff_reason == reason
        assert state.retrieval_trace is None and state.parsed_intent is None
        assert not llm.mock_calls and not store.mock_calls and not rewriter.mock_calls
        if number.startswith(("ORD-1001-", "SKU-1001-")):
            label, _, suffix = raw.partition("07550000-0001 ")
            assert state.raw_customer_message == label + "[phone]" + suffix[4:]
        else:
            assert not any(c.isdecimal() for c in state.raw_customer_message)
    assert state.conversation_history == ("[REDACTED]",)
    snapshots = list(saver.list(None))
    assert snapshots and number not in repr(snapshots)
    for entry in snapshots:
        for item in entry.checkpoint["channel_values"].get("redacted_history", ()):
            assert item == "[REDACTED]"


@pytest.mark.parametrize(
    ("raw", "safe"),
    [
        ("0755-0000-0001 ext 123 0201 2026-06-01", "退货 [phone] [phone]"),
        ("0755-0000-0001 x0000 0755/00000002", "退货 [phone] [phone]"),
        ("030 6789 x123 / 030 1234,,9876", "退货 [phone] / [phone]"),
        ("SKU-A1—0755-0000-0001（分机123）", "退货 SKU-A1—[phone]"),
        ("ORD-B2-0755-0000-0001 ext. 9876", "退货 ORD-B2-[phone]"),
        ("ORD-1001-07550000-0001", "退货 ORD-1001-[phone]"),
        ("ORD-1001-07550000-0001（分机123）", "退货 ORD-1001-[phone]"),
        ("ORD-1001-202−555−0198", "退货 ORD-1001-[phone]"),
        ("ORD-1001-202­555­0198", "退货 ORD-1001-[phone]"),
        ("ORD-1001-03ー1234ー5678 内線番号：9876", "退货 ORD-1001-[phone]"),
        ("ORD-1001-010-12345678转分机1234", "退货 ORD-1001-[phone]"),
        ("SKU-A1 / 030 1234", "退货 SKU-A1 / [phone]"),
        ("SKU-A1 / +49 30 1234", "退货 SKU-A1 / [phone]"),
        ("SKU-A1 / +49301234", "退货 SKU-A1 / [phone]"),
        ("ORD-1001-0301234", "退货 ORD-1001-[phone]"),
    ],
)
@pytest.mark.parametrize("failed", [True, False])
def test_adjacent_contacts_and_identifiers_at_every_call(raw, safe, failed):
    from langgraph.checkpoint.memory import MemorySaver

    from jun_commerce.application.service_compliance_graph import ServiceComplianceGraphRunner

    for use_graph in (True, False):
        reader = Mock()
        reader.complete.side_effect = [
            RuntimeError("offline") if failed else Mock(content='{"intent":"policy_search"}'),
            Mock(content='{"semantic_query":"退货政策"}'),
        ]
        rank = Mock(wraps=DeterministicReranker())
        store = Mock(wraps=LocalHybridKnowledgeStore(reranker=rank))
        service = replace(build_service_compliance_from_golden(reader), knowledge_store=store)
        saver = MemorySaver()
        graph = ServiceComplianceGraphRunner(service, checkpointer=saver, max_hops=1)
        run = graph.invoke if use_graph else service.handle_customer_inquiry
        state = run(
            "退货 " + raw,
            session_id="extension",
            api_key="key-cs-agent",
            as_of=load_golden_service_cases().as_of,
        )
        assert state.raw_customer_message == safe
        assert (
            reader.complete.call_count == 2
            and store.search.call_count == rank.rerank.call_count == 1
        )
        for call in reader.complete.call_args_list:
            assert safe in call.args[0][-1].content
            assert "2026-06-01" not in repr(call) and "00000002" not in repr(call)
            assert "0755-0000-0001" not in repr(call) and "分机123" not in repr(call)
            assert "07550000" not in repr(call)
            assert raw not in repr(call) and "转分机1234" not in repr(call)
        for call in (store.search.call_args, rank.rerank.call_args):
            assert call.args[0].raw_query == safe
        if use_graph:
            assert state.conversation_history == (safe.replace("[phone]", "[REDACTED]"),)
            snapshots = list(saver.list(None))
            assert snapshots and raw not in repr(snapshots)
