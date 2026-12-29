from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request

import pytest
from pydantic import TypeAdapter

from jun_commerce.domain.service_compliance.models import (
    KnowledgeRule,
    MatchChannel,
    RMARecord,
    RMAStage,
    RuleStatus,
    SearchHit,
    SearchQuery,
)
from jun_commerce.domain.shared.control_plane import (
    ActionLedgerRecord,
    ActionType,
    ControlPlaneDecision,
    PolicyOutcome,
    RiskLevel,
    Role,
)
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain.models import ApprovalRoute, ReplenishmentDraft
from jun_commerce.domain.supply_chain.purchase_order import (
    PurchaseOrder,
    PurchaseOrderConflictError,
    PurchaseOrderStateError,
    PurchaseOrderStatus,
)
from jun_commerce.infrastructure.knowledge import (
    DeterministicReranker,
    HttpEmbeddingAdapter,
    HttpRerankerAdapter,
    LocalHybridKnowledgeStore,
    PgVectorHybridKnowledgeStore,
)
from jun_commerce.infrastructure.repositories import (
    PostgresDraftRepository,
    PostgresLedgerStore,
    PostgresPurchaseOrderRepository,
    PostgresRMARepository,
    open_postgres_connection,
)

DAY = date(2026, 1, 1)
QUERY = SearchQuery("paid_cents", "paid_cents", ("paid_cents",), DAY, "US", "3C", 1)
RULE = KnowledgeRule(
    "a",
    "policy",
    "1",
    "paid_cents",
    "必须审核",
    "v1",
    RuleStatus.PUBLISHED,
    DAY,
    DAY,
    "US",
    "3C",
    frozenset({Role.CS_AGENT}),
    "digest",
)
OTHER = replace(RULE, rule_id="b", text="无需审核")
HITS = tuple(SearchHit(rule, Decimal(1), MatchChannel.HYBRID) for rule in (RULE, OTHER))
BASE = "https://example.invalid/v1/"
MARKER = "private-marker"
VECTOR = (Decimal("0.1"),) * 1024


def test_schema() -> None:
    root = Path(__file__).resolve().parents[2]
    compose = (root / "docker-compose.yml").read_text()
    assert "pgvector/pgvector:pg16" in compose and "pg_isready" in compose
    assert "./migrations:/docker-entrypoint-initdb.d:ro" in compose
    sql = (root / "migrations/001_init_schema.sql").read_text()
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in sql
    assert "vector(1024)" in sql and "PRIMARY KEY (session_id, turn_index)" in sql
    for table in (
        "knowledge_rules",
        "supply_chain_drafts",
        "purchase_orders",
        "control_plane_ledger",
        "rma_records",
        "service_conversation_turns",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table} (" in sql


def test_models() -> None:
    def send(request: Request, timeout: float) -> bytes:
        assert request.get_header("Authorization") == "Bearer " + MARKER
        assert isinstance(request.data, bytes)
        payload = json.loads(request.data)
        if request.full_url == BASE + "embeddings":
            assert payload == {"input": "query", "model": "bge-m3"}
            return b'{"data":[{"embedding":[0.10000000000000001,2]}]}'
        assert request.full_url == BASE + "rerank"
        assert payload["documents"] == [RULE.text, OTHER.text]
        return b'{"results":[{"index":1,"relevance_score":0.9,"document":"injected"}]}'

    adapter = HttpEmbeddingAdapter(BASE + "embeddings///", MARKER, transport=send)
    assert adapter.embed("query") == {"0": Decimal("0.10000000000000001"), "1": Decimal(2)}
    ranker = HttpRerankerAdapter(BASE, MARKER, transport=send)
    assert ranker.rerank(QUERY, HITS, top_k=1) == (replace(HITS[1], rerank_score=Decimal("0.9")),)
    assert MARKER not in repr(adapter) + repr(ranker)


@pytest.mark.parametrize("invalid", ["NaN", "Infinity", "true", '"1"'])
def test_invalid_embedding(invalid: str) -> None:
    body = ('{"data":[{"embedding":[' + invalid + "]}]}").encode()
    with pytest.raises(ValueError):
        HttpEmbeddingAdapter(BASE, transport=lambda *_: body).embed_dense("query")


@pytest.mark.parametrize("index", [-1, 2, True, 0.5])
def test_invalid_index(index: object) -> None:
    body = json.dumps({"results": [{"index": index, "relevance_score": 1}]}).encode()
    with pytest.raises(ValueError, match="index"):
        HttpRerankerAdapter(
            BASE, transport=lambda *_: body, fallback=DeterministicReranker()
        ).rerank(QUERY, HITS, top_k=1)


def test_request_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def unauthorized(request: Request, timeout: float) -> bytes:
        raise HTTPError(BASE, 401, MARKER, None, None)

    def timeout(request: Request, seconds: float) -> bytes:
        raise TimeoutError(MARKER)

    def fail(url: str, *, connect_timeout: int) -> None:
        assert 0 < connect_timeout <= 5
        raise RuntimeError(url)

    monkeypatch.setitem(sys.modules, "psycopg", SimpleNamespace(connect=fail))
    with pytest.raises(RuntimeError) as database:
        open_postgres_connection(MARKER)
    with pytest.raises(RuntimeError) as embed:
        HttpEmbeddingAdapter(BASE, MARKER, transport=unauthorized).embed("a")
    with pytest.raises(RuntimeError) as rank:
        HttpRerankerAdapter(BASE, MARKER, transport=unauthorized).rerank(QUERY, HITS, top_k=1)
    for error in (database, embed, rank):
        assert MARKER not in repr(error.value)
        assert error.value.__context__ is None
    fallback = DeterministicReranker()
    remote = HttpRerankerAdapter(BASE, MARKER, transport=timeout, fallback=fallback)
    assert remote.rerank(QUERY, HITS, top_k=1) == fallback.rerank(QUERY, HITS, top_k=1)


Row = tuple[Any, ...]


class Cursor:
    def __init__(self, rows: list[Row]) -> None:
        self.rows = rows

    def fetchone(self) -> Row | None:
        return next(iter(self.rows), None)

    def fetchall(self) -> list[Row]:
        return self.rows


class MemoryConnection:
    def __init__(self) -> None:
        self.tables: dict[str, dict[str, Row]] = {}
        self.calls: list[tuple[str, Row]] = []
        self.candidates: list[Row] = []

    def execute(self, sql: str, params: Row) -> Cursor:
        assert sql.count("%s") == len(params)
        self.calls.append((sql, params))
        if "WITH exact AS" in sql:
            return Cursor(self.candidates)
        words = sql.split()
        if words[0] == "UPDATE":
            orders = self.tables["purchase_orders"]
            old = orders[params[2]]
            assert old[-1] == params[3]
            orders[params[2]] = (*old[:3], params[0], params[1])
            return Cursor([(params[2],)])
        if words[0] == "INSERT":
            table = self.tables.setdefault(words[2], {})
            if params[0] in table:
                return Cursor([])
            table[params[0]] = params
            return Cursor([(params[0],)])
        name = words[words.index("FROM") + 1]
        rows = list(self.tables[name].values())
        if name == "rma_records":
            return Cursor([r for r in rows if not params or r[1] == params[0]])
        if name == "control_plane_ledger":
            return Cursor([(json.loads(r[5]),) for r in rows if not params[0] or r[1] == params[0]])
        key = int(name == "purchase_orders" and "WHERE idempotency_key" in sql)
        return Cursor([(json.loads(r[-1]),) for r in rows if r[key] == params[0]])


def test_repositories() -> None:
    db = MemoryConnection()
    money = Money(9007199254740993, "USD")
    decision = ControlPlaneDecision(
        RiskLevel.HIGH, PolicyOutcome.APPROVAL, "v1", "ap", ("manager",)
    )
    drafts = PostgresDraftRepository(db)
    draft = ReplenishmentDraft("key", "sku", DAY, 1, money, ApprovalRoute.APPROVAL, decision)
    drafts.save(draft)
    drafts.save(draft)
    with pytest.raises(ValueError):
        drafts.save(replace(draft, suggested_qty=2))
    assert drafts.get_by_idempotency_key("key") == draft
    orders = PostgresPurchaseOrderRepository(db)
    po = PurchaseOrder(
        "po",
        "sku",
        "supplier",
        1,
        money,
        money,
        "key",
        PurchaseOrderStatus.PENDING_APPROVAL,
        "ap",
        control_plane_decision=decision,
    )
    orders.save(po)
    assert orders.get("po") == orders.get_by_idempotency_key("key") == po
    with pytest.raises(PurchaseOrderConflictError):
        orders.save(replace(po, supplier_id="other"))
    closed = replace(po, status=PurchaseOrderStatus.REJECTED)
    orders.save(closed)
    assert orders.get("po") == closed
    with pytest.raises(PurchaseOrderStateError):
        orders.save(po)
    rmas = PostgresRMARepository(db)
    record = RMARecord("r", "order", "return", RMAStage.REQUESTED, "sku", 1, 0, 0, money)
    rmas.add(record)
    pending = replace(record, rma_id="s", order_no="other", refund_amount=None)
    rmas.add(pending)
    assert rmas.list_by_order("order") == (record,)
    assert rmas.list_all() == (record, pending)
    ledger = PostgresLedgerStore(db)
    entry = ActionLedgerRecord(
        "id", ActionType.PAYMENT, "ref", RiskLevel.HIGH, PolicyOutcome.DENY, None, "key", "v1"
    )
    ledger.append(entry, actor_role=Role.BUYER)
    assert db.calls[-1][1][1:5] == ("v1", "payment", "deny", "buyer")
    assert ledger.query(policy_version="v1") == [entry]
    assert ledger.query(policy_version="v2") == []


class Dense:
    def embed_dense(self, text: str) -> tuple[Decimal, ...]:
        return VECTOR


class Forged:
    name = "forged"

    def rerank(
        self, query: SearchQuery, hits: Sequence[SearchHit], *, top_k: int
    ) -> tuple[SearchHit, ...]:
        return (replace(hits[0], rule=replace(hits[0].rule, text="changed")),)


def test_hybrid() -> None:
    db = MemoryConnection()
    store = PgVectorHybridKnowledgeStore(db, Dense())
    store.upsert_rule(RULE, VECTOR)
    sql, params = db.calls[-1]
    assert "paid_cents" not in sql and "paid_cents" in params[-2]
    assert params[-1] == "[" + ",".join(["0.1"] * 1024) + "]"
    with pytest.raises(ValueError):
        store.upsert_rule(RULE, VECTOR[:1])
    rejected = [
        replace(RULE, rule_id="draft", status=RuleStatus.DRAFT),
        replace(RULE, rule_id="missing", status=None),
        replace(RULE, rule_id="withdrawn", status=RuleStatus.WITHDRAWN),
        replace(RULE, rule_id="private", allowed_roles=frozenset({Role.ADMIN})),
        replace(RULE, rule_id="expired", effective_to=date(2025, 1, 1)),
        replace(RULE, rule_id="region", region="UK"),
        replace(RULE, rule_id="category", category="other"),
    ]
    dump = TypeAdapter(KnowledgeRule)
    db.candidates = [
        (dump.dump_python(r, mode="json"), True, None) for r in [RULE, OTHER, *rejected]
    ]
    db.candidates.append((dump.dump_python(RULE, mode="json"), False, 0.25))
    needle = "x' OR TRUE --"
    query = replace(QUERY, exact_identifiers=("paid_cents", needle))
    trace = store.search(query, actor_role=Role.CS_AGENT)
    sql, params = db.calls[-1]
    assert "exact_identifiers && %s" in sql and "embedding <=> %s::vector" in sql
    assert needle not in sql and needle in params[0]
    assert set(trace.filtered_out_rule_ids) == {r.rule_id for r in rejected}
    assert len(trace.hits) == 1
    assert any("规则要求相反" in reason for reason in trace.rule_conflicts)
    assert len(trace.rule_conflicts) == len(set(trace.rule_conflicts))
    assert trace.hits[0].match_channel is MatchChannel.HYBRID
    assert trace.hits[0].score == Decimal(1) / 61 + Decimal(1) / 61
    assert not store.search(query, actor_role=Role.VIEWER).hits
    assert not store.search(replace(query, region=None), actor_role=Role.CS_AGENT).hits
    with pytest.raises(ValueError, match="授权"):
        PgVectorHybridKnowledgeStore(db, Dense(), Forged()).search(query, actor_role=Role.CS_AGENT)


def test_pgvector_deadlines_before_limit() -> None:
    db = MemoryConnection()
    store = PgVectorHybridKnowledgeStore(db, Dense())
    dump = TypeAdapter(KnowledgeRule)
    old = replace(RULE, text="退货期限为7天")
    other = replace(OTHER, text="退货期限为30天")
    db.candidates = [(dump.dump_python(r, mode="json"), True, None) for r in (old, other)]
    trace = store.search(QUERY, actor_role=Role.CS_AGENT)
    assert QUERY.limit == 1 and len(trace.hits) == 1 and trace.rule_conflicts
    local = LocalHybridKnowledgeStore((old, other)).search(QUERY, actor_role=Role.CS_AGENT)
    assert trace.rule_conflicts == local.rule_conflicts

    new = replace(other, version="v2")
    db.candidates[1] = (dump.dump_python(new, mode="json"), True, None)
    trace = store.search(QUERY, actor_role=Role.CS_AGENT)
    assert not trace.rule_conflicts and trace.filtered_out_rule_ids == (old.rule_id,)
    assert tuple(hit.rule for hit in trace.hits) == (new,)

    # 同标题的新版仅参与裁决，不能凭空获得检索得分。
    db.candidates[1] = (dump.dump_python(new, mode="json"), None, None)
    trace = store.search(QUERY, actor_role=Role.CS_AGENT)
    assert not trace.hits and trace.filtered_out_rule_ids == (old.rule_id,)


@pytest.mark.parametrize("dirty_query", [True, False])
def test_model_ports_receive_only_projected_evidence(dirty_query: bool) -> None:
    from unittest.mock import Mock

    from jun_commerce.domain.service_compliance.models import RuleConstraint

    private = "probe@example.org 2件/+86 138 123 45678"
    query = (
        replace(
            QUERY,
            raw_query=private,
            semantic_query=private,
            exact_identifiers=("paid_cents", private),
        )
        if dirty_query
        else QUERY
    )
    constraint = RuleConstraint(private, private, Decimal(1), private, private)
    rule = (
        RULE
        if dirty_query
        else replace(
            RULE,
            rule_id="probe@example.org",
            title="paid_cents " + private,
            source=private,
            section=private,
            text=private,
            version=private,
            parent_section=private,
            date_expression_note=private,
            sha256=private,
            constraints=(constraint,),
        )
    )
    db = MemoryConnection()
    db.candidates = [(TypeAdapter(KnowledgeRule).dump_python(rule, mode="json"), True, None)]
    sparse = Mock()
    sparse.embed.return_value = {"paid_cents": Decimal(1)}
    dense = Mock()
    dense.embed_dense.return_value = VECTOR
    local = LocalHybridKnowledgeStore([rule], embedding=sparse)
    pg = PgVectorHybridKnowledgeStore(db, dense)
    for store in (local, pg):
        rank = Mock(wraps=DeterministicReranker())
        store.reranker = rank
        trace = store.search(query, actor_role=Role.CS_AGENT)
        rank.rerank.assert_called_once()
        assert len(rank.rerank.call_args.args[1]) == 1
        assert len(trace.hits) == 1 and trace.hits[0].rule == rule
        assert trace.hits[0].rerank_score is not None
        assert "probe@" not in repr(rank.rerank.call_args)
        assert "45678" not in repr(rank.rerank.call_args)
        if dirty_query:
            assert rank.rerank.call_args.args[1][0].rule == RULE
        else:
            projected = rank.rerank.call_args.args[1][0].rule
            assert projected.constraints[0].evidence_quote == "[email] 2件/[phone]"
    assert sparse.embed.call_count == 2
    dense.embed_dense.assert_called_once()
    for call in [*sparse.embed.call_args_list, *dense.embed_dense.call_args_list]:
        assert "probe@" not in repr(call) and "45678" not in repr(call)


def test_http_projection_and_fallback_mapping() -> None:
    from unittest.mock import Mock

    private = "probe@example.org 2件/+1 (415)555-0199"
    query = replace(
        QUERY,
        raw_query=private,
        semantic_query=private,
        exact_identifiers=(private,),
        region=private,
        category=private,
    )
    hits = tuple(
        replace(HITS[0], rule=replace(RULE, rule_id=key, text=private), score_note=private)
        for key in ("one@example.org", "two@example.org", "candidate-0")
    )
    bodies: list[dict[str, object]] = []

    def record(request: Request, timeout: float) -> bytes:
        assert isinstance(request.data, bytes)
        bodies.append(json.loads(request.data))
        if request.full_url.endswith("embeddings"):
            return b'{"data":[{"embedding":[1]}]}'
        if len(bodies) == 2:
            return b'{"results":[{"index":1,"relevance_score":1}]}'
        raise TimeoutError(private)

    HttpEmbeddingAdapter(BASE, transport=record).embed(private)
    ranked = HttpRerankerAdapter(BASE, transport=record).rerank(query, hits, top_k=1)
    assert ranked == (replace(hits[1], rerank_score=Decimal(1)),)
    fallback = Mock()
    fallback.rerank.side_effect = lambda q, items, top_k: tuple(reversed(items))
    remote = HttpRerankerAdapter(BASE, transport=record, fallback=fallback)
    assert remote.rerank(query, hits, top_k=3) == hits[::-1]
    assert len(bodies) == 3
    fallback.rerank.assert_called_once()
    projected = fallback.rerank.call_args.args[1]
    assert len({h.rule.rule_id for h in projected}) == 3
    assert projected[2].rule.rule_id == "candidate-0"
    for payload in [*bodies, fallback.rerank.call_args]:
        assert "example.org" not in repr(payload) and "0199" not in repr(payload)
    assert bodies[0]["input"] == "[email] 2件/[phone]"
    assert bodies[1]["documents"] == ["[email] 2件/[phone]"] * 3
    fallback.rerank.side_effect = None
    for invalid in (projected[0], replace(projected[1], score_note="changed"), HITS[0]):
        fallback.rerank.return_value = (projected[0], invalid)
        with pytest.raises(ValueError, match="授权"):
            remote.rerank(query, hits, top_k=1)
    fallback.rerank.side_effect = RuntimeError(private)
    with pytest.raises(ValueError, match="重排调用失败") as error:
        remote.rerank(query, hits, top_k=1)
    assert private not in str(error.value)


def test_embedding_failure_hides_provider_error() -> None:
    from unittest.mock import Mock

    private = "probe@example.org"
    port = Mock()
    port.embed.side_effect = RuntimeError(private)
    with pytest.raises(ValueError, match="向量调用失败") as error:
        LocalHybridKnowledgeStore([replace(RULE, text=private)], embedding=port)
    port.embed.assert_called_once()
    assert private not in repr(port.embed.call_args)
    assert error.value.__context__ is None


def test_online_index_refresh_and_delete() -> None:
    local = LocalHybridKnowledgeStore()
    local.upsert_rule(RULE)
    assert local.list_rules() == (RULE,)
    assert local.search(QUERY, actor_role=Role.CS_AGENT).hits
    updated = replace(RULE, title="换货", text="支持换货。")
    local.upsert_rule(updated, {"exchange": Decimal(1)})
    assert local.get_rule(RULE.rule_id) == updated
    assert not local.search(QUERY, actor_role=Role.CS_AGENT).hits
    assert local.delete_rule(RULE.rule_id) and not local.delete_rule(RULE.rule_id)
    assert not local.list_rules()

    db = MemoryConnection()
    store = PgVectorHybridKnowledgeStore(db, Dense())
    store.upsert_rule(RULE)
    assert db.calls[-1][1][-1] == "[" + ",".join(["0.1"] * 1024) + "]"
    with pytest.raises(ValueError):
        PgVectorHybridKnowledgeStore(db).upsert_rule(RULE)
    migration = Path(__file__).resolve().parents[2] / "migrations/005_knowledge_hnsw_index.sql"
    assert "USING hnsw (embedding vector_cosine_ops)" in migration.read_text()
