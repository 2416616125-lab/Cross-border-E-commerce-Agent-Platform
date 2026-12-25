from dataclasses import replace
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from jun_commerce.application import ServiceComplianceGraphRunner
from jun_commerce.domain.service_compliance import RetrievalTrace, SearchQuery
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.knowledge import (
    LocalHybridKnowledgeStore,
    StaticSafetyKeywordCatalog,
    build_service_compliance_from_golden,
    load_golden_knowledge_rules,
    load_golden_service_cases,
)
from jun_commerce.logging import redact_pii


class CompoundStore(LocalHybridKnowledgeStore):
    """Simulate an index which cannot recall the unsplit query."""

    def search(self, query: SearchQuery, *, actor_role: Role) -> RetrievalTrace:
        assert actor_role == Role.CS_AGENT
        assert query.exact_identifiers == ("paid_cents",)
        if "；" in query.semantic_query:
            empty = super().search(
                replace(query, semantic_query="", exact_identifiers=()), actor_role=actor_role
            )
            return replace(empty, filtered_out_rule_ids=("first-only",))
        assert query.semantic_query == "退货政策"
        return super().search(query, actor_role=actor_role)


@pytest.mark.parametrize("signal", ["异常发热", "冒烟"])
def test_safety_ends_before_classification(signal: str) -> None:
    store = Mock()
    service = replace(build_service_compliance_from_golden(), knowledge_store=store)
    state = ServiceComplianceGraphRunner(service).invoke(
        signal, session_id="safe", api_key="key-cs-agent", as_of=load_golden_service_cases().as_of
    )
    assert state.handoff_required and state.parsed_intent is None
    assert state.rewritten_query is state.retrieval_trace is state.commitment_result is None
    store.search.assert_not_called()


@pytest.mark.parametrize("signal", ["过热", "发热", "FIRE", "漏液", "爆炸", "冒烟"])
def test_graph_safety_skips_downstream(signal: str) -> None:
    store, rewriter, llm = Mock(), Mock(), Mock()
    service = replace(
        build_service_compliance_from_golden(),
        knowledge_store=store,
        query_rewriter=rewriter,
        llm=llm,
        safety_catalog=StaticSafetyKeywordCatalog(("漏液",), (), ()),
    )
    day = load_golden_service_cases().as_of
    runner = ServiceComplianceGraphRunner(service)
    for _ in range(2):
        state = runner.invoke(signal, session_id="repeat", api_key="key-cs-agent", as_of=day)
        assert state.handoff_reason == "safety_escalation" and state.handoff_required
        assert state.retrieval_trace is state.rewritten_query is state.parsed_intent is None
    assert not store.method_calls and not rewriter.method_calls and not llm.method_calls


@pytest.mark.parametrize("conflict", [False, True])
def test_second_hop_keeps_scope_and_checks_before_top_k(conflict: bool) -> None:
    cases = load_golden_service_cases()
    rules = load_golden_knowledge_rules()
    if conflict:
        first = next(rule for rule in rules if rule.rule_id == "returns")
        rules = (*rules, replace(first, rule_id="other", version="v99", text="退货无需审核。"))
    store = Mock(wraps=CompoundStore(rules))
    service = replace(build_service_compliance_from_golden(), knowledge_store=store)
    state = ServiceComplianceGraphRunner(service).invoke(
        "paid_cents；退货政策",
        session_id="compound",
        api_key="key-cs-agent",
        claimed_role="admin",
        as_of=cases.as_of,
        region=cases.region,
        category=cases.category,
        limit=1 if conflict else 10,
    )
    trace = state.retrieval_trace
    assert store.search.call_count == 2
    assert trace and trace.hop_count == 2
    assert trace.sub_queries == ("paid_cents；退货政策", "退货政策")
    assert {"first-only", "draft", "withdrawn", "missing", "internal"} <= set(
        trace.filtered_out_rule_ids
    )
    assert trace.hits and all(
        hit.rule.rule_id not in trace.filtered_out_rule_ids for hit in trace.hits
    )
    if conflict:
        assert len(trace.hits) == 1 and trace.rule_conflicts
        assert state.handoff_required and state.handoff_reason == "rule_conflict"
    else:
        assert "returns" in {hit.rule.rule_id for hit in trace.hits}
        assert state.handoff_reason == "empty_draft"


def test_only_redacted_history_reaches_checkpoints() -> None:
    saver = MemorySaver()
    runner = ServiceComplianceGraphRunner(
        build_service_compliance_from_golden(), checkpointer=saver
    )
    messages = (
        "咨询 138－1234－5678，微信号是：buyer_987",
        "１３８\u3000１２３４\u3000５６７８，微信号为：hidden_123",
        "test@example.org 收货地址：杭州市西湖区文一路9号",
    )
    for message in messages:
        state = runner.invoke(
            message,
            session_id="session@example.org",
            api_key="key-cs-agent",
            as_of=load_golden_service_cases().as_of,
            draft_text="private-draft",
        )
    assert state.conversation_history == tuple(map(redact_pii, messages))
    assert len(saver.storage) == 1
    assert "session@example.org" not in repr(saver.storage.keys())
    snapshots = list(saver.list(None))
    assert snapshots
    for private in (
        "138－1234",
        "buyer_987",
        "１２３４",
        "hidden_123",
        "example.org",
        "文一路",
        "private-draft",
        "key-cs-agent",
    ):
        assert private not in repr(snapshots)
        assert private not in repr(state.conversation_history)


@pytest.mark.parametrize(
    "contact",
    [
        "１３８－１２３４－５６７８",
        "１３８\u3000１２３４\u3000５６７８",
        "微信号为：buyer_987",
        "微信号是：buyer_987",
        "QQ 号 是 ： 12345",
        "138-1234-5678",
        "+86 138 1234 5678",
        "010－88886666",
        "010 88886666",
        "vx:abc123",
        "WhatsApp +1 212 555 0199",
        "Telegram @alice",
        "QQ：12345",
        "上海市徐汇区中山路12号301室",
        "123 Main Street, Seattle",
        "Shipping address: 42 North Way",
    ],
)
def test_contact_redaction(contact: str) -> None:
    assert redact_pii(contact) == "[REDACTED]"


def test_single_hop_and_separate_threads() -> None:
    store = Mock(wraps=LocalHybridKnowledgeStore(()))
    runner = ServiceComplianceGraphRunner(
        replace(build_service_compliance_from_golden(), knowledge_store=store), max_hops=1
    )
    for session in ("first", "second"):
        state = runner.invoke(
            session,
            session_id=session,
            api_key="key-cs-agent",
            as_of=load_golden_service_cases().as_of,
        )
        assert state.conversation_history == (session,)
        assert state.retrieval_trace and state.retrieval_trace.hop_count == 1
        assert state.handoff_reason == "no_applicable_rules"
    assert store.search.call_count == 2


def test_demo_history_scoped_to_server_role_and_key() -> None:
    resolver = Mock()
    resolver.resolve_role.side_effect = {
        "first": Role.CS_AGENT,
        "second": Role.CS_AGENT,
        "third": Role.ADMIN,
    }.__getitem__
    service = replace(build_service_compliance_from_golden(), api_key_resolver=resolver)
    saver = MemorySaver()
    runner = ServiceComplianceGraphRunner(service, checkpointer=saver)
    for key in ("first", "second", "third"):
        message = f"冒烟 {key}"
        state = runner.invoke(
            message,
            session_id="demo",
            api_key=key,
            claimed_role="admin",
            as_of=load_golden_service_cases().as_of,
        )
        assert state.conversation_history == (message,)
    assert len(saver.storage) == 3
    assert {key.split(":")[0] for key in saver.storage} == {Role.CS_AGENT.value, Role.ADMIN.value}
