from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from typing import Annotated

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

from jun_commerce.domain.service_compliance import (
    CitationClaim,
    ServiceWorkflowState,
    SupportedLanguage,
)
from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.logging import redact_pii

from .service_compliance_service import ServiceComplianceService


def _history_text(value: str) -> str:
    if analyze_privacy(value).requires_human_review:
        return "[REDACTED]"
    return redact_pii(value)


def _append(previous: tuple[str, ...], current: tuple[str, ...]) -> tuple[str, ...]:
    return (*previous, *current)


class _Checkpoint(TypedDict):
    redacted_history: Annotated[tuple[str, ...], _append]
    stop: bool
    retry: bool


@dataclass(repr=False)
class _Turn:
    """Request-local data. Only _Checkpoint channels are persisted by the graph."""

    state: ServiceWorkflowState
    api_key: str
    model: str
    batch: str
    usage_context: str
    draft_text: str
    claims: tuple[CitationClaim, ...]
    order_status: str
    has_refund_receipt: bool
    limit: int
    language: SupportedLanguage


def _after_safety(state: _Checkpoint) -> str:
    return END if state["stop"] else "classify_intent"


def _after_route(state: _Checkpoint) -> str:
    return END if state["stop"] else "rewrite_query"


def _after_search(state: _Checkpoint) -> str:
    return "second_hop_retrieve" if state["retry"] else "verify_draft"


def _subquery(query: str) -> str:
    parts = re.split(r"[，,。；;？！?!\n]+", query)
    part = next((item.strip() for item in reversed(parts) if item.strip()), query)
    for prefix in ("您好", "你好", "请问", "麻烦"):
        part = part.removeprefix(prefix).lstrip()
    return part or query


class ServiceComplianceGraphRunner:
    def __init__(
        self,
        service: ServiceComplianceService,
        *,
        max_hops: int = 2,
        checkpointer: BaseCheckpointSaver[str] | None = None,
    ) -> None:
        if max_hops not in (1, 2):
            raise ValueError("max_hops must be 1 or 2")
        self._service = service
        self._max_hops = max_hops
        graph = StateGraph(_Checkpoint, context_schema=_Turn)
        graph.add_node("isolate_and_safety", self.node_isolate_and_safety)
        graph.add_node("classify_intent", self.node_classify_intent)
        graph.add_node("route_intent", self.node_route_intent)
        graph.add_node("rewrite_query", self.node_rewrite_query)
        graph.add_node("retrieve_and_rerank", self.node_retrieve_and_rerank)
        graph.add_node("second_hop_retrieve", self.node_second_hop_retrieve)
        graph.add_node("verify_draft", self.node_verify_draft)
        graph.add_node("finalize_handoff", self.node_finalize_handoff)
        graph.add_edge(START, "isolate_and_safety")
        graph.add_conditional_edges("isolate_and_safety", _after_safety, [END, "classify_intent"])
        graph.add_edge("classify_intent", "route_intent")
        graph.add_conditional_edges("route_intent", _after_route, [END, "rewrite_query"])
        graph.add_edge("rewrite_query", "retrieve_and_rerank")
        graph.add_conditional_edges(
            "retrieve_and_rerank", _after_search, ["second_hop_retrieve", "verify_draft"]
        )
        graph.add_edge("second_hop_retrieve", "verify_draft")
        graph.add_edge("verify_draft", "finalize_handoff")
        graph.add_edge("finalize_handoff", END)
        self._graph = graph.compile(
            checkpointer=checkpointer if checkpointer is not None else MemorySaver()
        )

    def node_isolate_and_safety(
        self, state: _Checkpoint, *, runtime: Runtime[_Turn]
    ) -> dict[str, bool]:
        turn = runtime.context
        turn.state = self._service.node_isolate_and_safety(
            replace(turn.state, conversation_history=tuple(state["redacted_history"])),
            model=turn.model,
            batch=turn.batch,
            usage_context=turn.usage_context,
        )
        return {"stop": turn.state.handoff_required}

    def node_classify_intent(self, state: _Checkpoint, *, runtime: Runtime[_Turn]) -> None:
        turn = runtime.context
        turn.state = self._service.node_classify_intent(turn.state)

    def node_route_intent(self, state: _Checkpoint, *, runtime: Runtime[_Turn]) -> dict[str, bool]:
        turn = runtime.context
        turn.state = self._service._route_intent(
            turn.state, api_key=turn.api_key, language=turn.language, order_status=turn.order_status
        )
        return {"stop": turn.state.handoff_required}

    def node_rewrite_query(self, state: _Checkpoint, *, runtime: Runtime[_Turn]) -> None:
        turn = runtime.context
        turn.state = self._service.node_rewrite_query(turn.state)

    def node_retrieve_and_rerank(
        self, state: _Checkpoint, *, runtime: Runtime[_Turn]
    ) -> dict[str, bool]:
        turn = runtime.context
        turn.state = self._service.node_retrieve_and_rerank(
            turn.state, api_key=turn.api_key, limit=turn.limit
        )
        trace = turn.state.retrieval_trace
        return {
            "retry": self._max_hops == 2
            and trace is not None
            and trace.hop_count == 1
            and not trace.hits
            and not trace.rule_conflicts
            and turn.state.handoff_reason == "no_applicable_rules"
        }

    def node_second_hop_retrieve(self, state: _Checkpoint, *, runtime: Runtime[_Turn]) -> None:
        turn = runtime.context
        first = turn.state.retrieval_trace
        assert first is not None
        query = first.rewritten_query
        # Narrow only the cleaned semantic query, preserving exact identifiers and scope.
        part = _subquery(query.semantic_query)
        retry = replace(
            turn.state,
            rewritten_query=replace(query, semantic_query=part, raw_query=part),
            handoff_required=False,
            handoff_reason=None,
        )
        result = self._service.node_retrieve_and_rerank(
            retry, api_key=turn.api_key, limit=turn.limit
        )
        second = result.retrieval_trace
        assert second is not None
        merged = replace(
            second,
            hop_count=2,
            sub_queries=(query.semantic_query, part),
            filtered_out_rule_ids=tuple(
                dict.fromkeys(first.filtered_out_rule_ids + second.filtered_out_rule_ids)
            ),
            rule_conflicts=tuple(dict.fromkeys(first.rule_conflicts + second.rule_conflicts)),
        )
        turn.state = replace(result, retrieval_trace=merged)

    def node_verify_draft(self, state: _Checkpoint, *, runtime: Runtime[_Turn]) -> None:
        turn = runtime.context
        turn.state = self._service.node_verify_draft(
            turn.state,
            draft_text=turn.draft_text,
            claims=turn.claims,
            order_status=turn.order_status,
            has_refund_receipt=turn.has_refund_receipt,
        )

    def node_finalize_handoff(self, state: _Checkpoint, *, runtime: Runtime[_Turn]) -> None:
        turn = runtime.context
        turn.state = self._service.node_finalize_handoff(turn.state)

    def invoke(
        self,
        raw_message: str,
        *,
        session_id: str,
        api_key: str,
        as_of: date,
        region: str | None = None,
        category: str | None = None,
        order_no: str | None = None,
        return_no: str | None = None,
        language: SupportedLanguage = SupportedLanguage.ZH,
        model: str = "",
        batch: str = "",
        usage_context: str = "",
        draft_text: str = "",
        claims: tuple[CitationClaim, ...] = (),
        order_status: str = "",
        has_refund_receipt: bool = False,
        claimed_role: str | None = None,
        conversation_history: tuple[str, ...] = (),
        limit: int = 5,
    ) -> ServiceWorkflowState:
        actor_role = self._service.api_key_resolver.resolve_role(api_key)
        fingerprint = sha256(api_key.encode()).hexdigest()
        digest = sha256(f"{fingerprint}:{session_id}".encode()).hexdigest()
        thread_id = f"{actor_role.value}:{digest}"
        turn = _Turn(
            ServiceWorkflowState(
                session_id, (), raw_message, as_of, region, category, order_no, return_no=return_no
            ),
            api_key,
            model,
            batch,
            usage_context,
            draft_text,
            claims,
            order_status,
            has_refund_receipt,
            limit,
            language,
        )
        history = tuple(_history_text(item) for item in conversation_history)
        self._graph.invoke(
            _Checkpoint(
                redacted_history=(*history, _history_text(raw_message)), stop=False, retry=False
            ),
            config={"configurable": {"thread_id": thread_id}},
            context=turn,
        )
        return turn.state
