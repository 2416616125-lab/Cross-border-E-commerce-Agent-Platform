"""Account support journal. Every lookup is scoped to the authenticated account."""

from __future__ import annotations

import os
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Generic, Protocol, TypeVar

import psycopg

from jun_commerce.application.service_cases import (
    AdvanceReturn,
    Case,
    CaseAction,
    CaseConflictError,
    CaseLink,
    CasePage,
    CaseQuery,
    CaseRow,
    CaseSummary,
    CaseTotals,
    ChatTurn,
    DisposalCallback,
    Event,
    MissingCaseError,
    OpenComplaint,
    OpenReturn,
    log_action,
    reply,
)
from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.config import AccountSettings
from jun_commerce.domain.service_compliance.models import RMAStage
from jun_commerce.infrastructure.repositories.postgres_store import (
    Row,
    open_postgres_connection,
    rma_values,
)

_SCOPE = "owner=? AND json_extract(summary,'$.kind')=?"
_PENDING = "json_extract(summary,'$.status') IN ('待处理','待升级')"


class ServiceStore(Protocol):
    def summaries(self) -> list[CaseSummary]: ...
    def search(self, query: CaseQuery) -> CasePage: ...
    def links(self, case_id: str) -> list[CaseLink]: ...
    def read(self, case_id: str) -> Case: ...
    def record(
        self, command: CaseAction, *, on_rma_disposed: DisposalCallback | None = None
    ) -> Case: ...
    def respond(
        self,
        command: ChatTurn,
        service: ServiceComplianceService,
        *,
        credential: str,
        as_of: date,
        region: str,
        category: str,
    ) -> Case: ...


_DB = TypeVar("_DB")


class _Workflow(ABC, Generic[_DB]):
    @abstractmethod
    def _transaction(self, write: bool = False) -> AbstractContextManager[_DB]: ...

    @abstractmethod
    def _read(self, db: _DB, case_id: str) -> Case: ...

    @abstractmethod
    def _bound(self, db: _DB, root: str) -> str | None: ...

    @abstractmethod
    def _replay(self, db: _DB, command: CaseAction | ChatTurn) -> Case | None: ...

    @abstractmethod
    def _append(self, db: _DB, case: Case, command: CaseAction | ChatTurn) -> Case: ...

    def read(self, case_id: str) -> Case:
        with self._transaction() as db:
            return self._read(db, case_id)

    @staticmethod
    def _fingerprint(command: CaseAction | ChatTurn) -> str:
        return sha256(command.model_dump_json(exclude_unset=True).encode()).hexdigest()

    def record(
        self, command: CaseAction, *, on_rma_disposed: DisposalCallback | None = None
    ) -> Case:
        with self._transaction(write=True) as db:
            if saved := self._replay(db, command):
                return saved
            current = None
            if isinstance(command, (OpenReturn, OpenComplaint)):
                source = command.conversation_id
                if isinstance(command, OpenReturn) and command.complaint_id:
                    source = command.complaint_id
                if source:
                    current = self._read(db, source)
            else:
                current = self._read(db, command.case_id)
                if current.summary.revision != command.revision:
                    raise CaseConflictError
            saved = self._append(db, log_action(command, current), command)
        if (
            on_rma_disposed
            and isinstance(command, AdvanceReturn)
            and command.stage is RMAStage.DISPOSED
            and saved.summary.rma
        ):
            on_rma_disposed(saved.summary.rma)
        return saved

    def respond(
        self,
        command: ChatTurn,
        service: ServiceComplianceService,
        *,
        credential: str,
        as_of: date,
        region: str,
        category: str,
    ) -> Case:
        with self._transaction() as db:
            if saved := self._replay(db, command):
                return saved
            case = self._read(db, command.case_id) if command.case_id else None
            if command.revision != (case.summary.revision if case else 0):
                raise CaseConflictError
            if case and command.context.order_no:
                bound = self._bound(db, case.summary.case_id)
                if bound and bound != command.context.order_no:
                    raise CaseConflictError
        # Never hold a DB lock during inference. Compare the revision again on commit.
        result = reply(
            command,
            case,
            service,
            credential=credential,
            as_of=as_of,
            region=region,
            category=category,
        )
        with self._transaction(write=True) as db:
            return self._replay(db, command) or self._append(db, result, command)


@dataclass(frozen=True)
class ServiceJournal(_Workflow[sqlite3.Connection]):
    owner: str
    directory: Path

    @classmethod
    def for_account(cls, account_id: str) -> ServiceJournal:
        return cls(account_id, Path(os.getenv("JUN_COMMERCE_SERVICE_DIR", "output/service")))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.directory / "cases.sqlite3"
        if not path.exists():
            path.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=5.0)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS support_cases (
                owner TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
                updated TEXT NOT NULL, return_no TEXT, summary TEXT NOT NULL,
                PRIMARY KEY(owner,id), UNIQUE(owner,return_no))""")
            db.execute("""CREATE TABLE IF NOT EXISTS support_events (
                owner TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
                request_id TEXT NOT NULL, fingerprint TEXT NOT NULL, event TEXT NOT NULL,
                PRIMARY KEY(owner,id,revision), UNIQUE(owner,request_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS support_orders (
                owner TEXT NOT NULL, root TEXT NOT NULL, order_no TEXT NOT NULL,
                PRIMARY KEY(owner,root))""")
            db.execute("""CREATE INDEX IF NOT EXISTS support_recent ON support_cases(
                owner,json_extract(summary,'$.kind'),updated DESC,id DESC)""")
            db.execute(f"""CREATE INDEX IF NOT EXISTS support_priority ON support_cases(
                owner,json_extract(summary,'$.kind'),({_PENDING}) DESC,updated DESC,id DESC)
                WHERE json_extract(summary,'$.kind')='complaint'""")
            # List totals only need these fields. Avoid decoding every case's
            # review and inspection notes when a user moves to another page.
            db.execute("""CREATE INDEX IF NOT EXISTS support_complaint_counts ON support_cases(
                owner,json_extract(summary,'$.kind'),json_extract(summary,'$.status'))
                WHERE json_extract(summary,'$.kind')='complaint'""")
            db.execute("""CREATE INDEX IF NOT EXISTS support_return_counts ON support_cases(
                owner,json_extract(summary,'$.kind'),json_extract(summary,'$.rma.refund_amount.currency'),
                json_extract(summary,'$.rma.received_qty'),json_extract(summary,'$.rma.ticket_closed'),
                json_extract(summary,'$.rma.refund_amount.cents'))
                WHERE json_extract(summary,'$.kind')='return'""")
            db.execute("""CREATE INDEX IF NOT EXISTS support_chat_links ON support_cases(
                owner,json_extract(summary,'$.conversation_id'))
                WHERE json_extract(summary,'$.conversation_id')<>''""")
            db.execute("""CREATE INDEX IF NOT EXISTS support_complaint_links ON support_cases(
                owner,json_extract(summary,'$.complaint_id'))
                WHERE json_extract(summary,'$.complaint_id')<>''""")
            yield db

    def _totals(self, db: sqlite3.Connection, query: CaseQuery) -> CaseTotals:
        scope = self.owner, query.kind
        if query.kind == "return":
            totals = CaseTotals()
            for code, count, qty, closed, cents in db.execute(
                f"""SELECT json_extract(summary,'$.rma.refund_amount.currency'), count(*),
                           sum(json_extract(summary,'$.rma.received_qty')),
                           sum(json_extract(summary,'$.rma.ticket_closed')),
                           sum(json_extract(summary,'$.rma.refund_amount.cents'))
                    FROM support_cases WHERE {_SCOPE} GROUP BY 1""",
                scope,
            ):
                totals.count += count
                totals.received_qty += qty
                totals.closed += closed
                if code:
                    totals.refunds[code] = cents
            return totals
        if query.kind == "complaint":
            counts = dict(
                db.execute(
                    f"""SELECT json_extract(summary,'$.status'), count(*)
                    FROM support_cases WHERE {_SCOPE} GROUP BY 1""",
                    scope,
                )
            )
            return CaseTotals(
                count=sum(counts.values()),
                pending=counts.get("待处理", 0),
                escalations=counts.get("待升级", 0),
                closed=counts.get("已关闭", 0),
            )
        count = db.execute(f"SELECT count(*) FROM support_cases WHERE {_SCOPE}", scope)
        return CaseTotals(count=count.fetchone()[0])

    def search(self, query: CaseQuery) -> CasePage:
        """Count, clamp and fetch in one snapshot. KPI totals cover the entire queue."""
        with self._connect() as db:
            db.execute("BEGIN")
            totals = self._totals(db, query)
            where = _SCOPE
            params = [self.owner, query.kind]
            if query.status:
                where += " AND json_extract(summary,'$.status')=?"
                params.append(query.status)
            if term := query.keyword.strip().casefold():
                db.create_function("fold", 1, str.casefold)
                where += """ AND instr(fold(id || ' ' || coalesce(return_no,'') || ' ' ||
                    json_extract(summary,'$.order_no') || ' ' ||
                    coalesce(json_extract(summary,'$.rma.sku'),'') || ' ' ||
                    json_extract(summary,'$.title')), ?) > 0"""
                params.append(term)
            total = totals.count
            if where != _SCOPE:
                total = db.execute(
                    f"SELECT count(*) FROM support_cases WHERE {where}", params
                ).fetchone()[0]
            size = query.page_size
            page = min(query.page, max(1, (total + size - 1) // size))
            priority = f"({_PENDING}) DESC, " if query.kind == "complaint" else ""
            db.row_factory = sqlite3.Row
            rows = db.execute(
                f"""SELECT id AS case_id, updated, json_extract(summary,'$.title') AS title,
                           json_extract(summary,'$.order_no') AS order_no,
                           json_extract(summary,'$.status') AS status,
                           coalesce(return_no,'') AS return_no,
                           coalesce(json_extract(summary,'$.rma.sku'),'') AS sku,
                           coalesce(json_extract(summary,'$.rma.requested_qty'),0) AS requested_qty
                    FROM support_cases WHERE {where}
                    ORDER BY {priority}updated DESC, id DESC LIMIT ? OFFSET ?""",
                (*params, size, (page - 1) * size),
            )
            return CasePage(
                items=[CaseRow.model_validate(dict(r)) for r in rows],
                page=page,
                page_size=size,
                total=total,
                totals=totals,
            )

    def links(self, case_id: str) -> list[CaseLink]:
        """Include direct parents and children even when the list is filtered."""
        with self._connect() as db:
            db.execute("BEGIN")
            parents = db.execute(
                """SELECT json_extract(summary,'$.conversation_id'),
                          json_extract(summary,'$.complaint_id')
                   FROM support_cases WHERE owner=? AND id=?""",
                (self.owner, case_id),
            ).fetchone()
            if not parents:
                raise MissingCaseError
            # Keep owner in each branch so SQLite can use the account-scoped
            # primary key and both partial indexes for the three lookups.
            rows = db.execute(
                """SELECT id, json_extract(summary,'$.kind'), return_no
                   FROM support_cases
                   WHERE (owner=:owner AND id IN (:chat,:complaint))
                      OR (owner=:owner AND json_extract(summary,'$.conversation_id')=:id
                          AND json_extract(summary,'$.conversation_id')<>'')
                      OR (owner=:owner AND json_extract(summary,'$.complaint_id')=:id
                          AND json_extract(summary,'$.complaint_id')<>'')
                   ORDER BY updated DESC, id DESC""",
                {"owner": self.owner, "chat": parents[0], "complaint": parents[1], "id": case_id},
            )
            return [CaseLink(case_id=k, kind=kind, return_no=n or "") for k, kind, n in rows]

    def summaries(self) -> list[CaseSummary]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT summary FROM support_cases WHERE owner=? ORDER BY updated DESC",
                (self.owner,),
            )
            return [CaseSummary.model_validate_json(row[0]) for row in rows]

    def _read(self, db: sqlite3.Connection, case_id: str) -> Case:
        key = self.owner, case_id
        row = db.execute("SELECT summary FROM support_cases WHERE owner=? AND id=?", key).fetchone()
        if not row:
            raise MissingCaseError
        events = db.execute(
            "SELECT event FROM support_events WHERE owner=? AND id=? ORDER BY revision", key
        )
        return Case(
            summary=CaseSummary.model_validate_json(row[0]),
            events=[Event.model_validate_json(item[0]) for item in events],
        )

    @contextmanager
    def _transaction(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def _bound(self, db: sqlite3.Connection, root: str) -> str | None:
        row = db.execute(
            "SELECT order_no FROM support_orders WHERE owner=? AND root=?", (self.owner, root)
        ).fetchone()
        return str(row[0]) if row else None

    def _replay(self, db: sqlite3.Connection, command: CaseAction | ChatTurn) -> Case | None:
        row = db.execute(
            "SELECT id,fingerprint FROM support_events WHERE owner=? AND request_id=?",
            (self.owner, command.request_id),
        ).fetchone()
        if not row:
            return None
        if row[1] != self._fingerprint(command):
            raise CaseConflictError
        return self._read(db, row[0])

    def _append(self, db: sqlite3.Connection, case: Case, command: CaseAction | ChatTurn) -> Case:
        info = case.summary
        key = self.owner, info.case_id
        # A conversation can begin before the buyer supplies an order number. Bind
        # the whole chain on its first explicit order, even when entered on an RMA.
        root = info.conversation_id or info.complaint_id or info.case_id
        if info.order_no:
            db.execute(
                "INSERT OR IGNORE INTO support_orders VALUES (?,?,?)",
                (self.owner, root, info.order_no),
            )
            bound = db.execute(
                "SELECT order_no FROM support_orders WHERE owner=? AND root=?",
                (self.owner, root),
            ).fetchone()
            if bound[0] != info.order_no:
                raise CaseConflictError
        fields = info.revision, info.updated.isoformat(), info.model_dump_json()
        if info.revision == 1:
            try:
                db.execute(
                    """INSERT INTO support_cases(owner,id,revision,updated,summary,return_no)
                       VALUES(?,?,?,?,?,?)""",
                    (*key, *fields, info.rma.return_no if info.rma else None),
                )
            except sqlite3.IntegrityError as exc:
                raise CaseConflictError from exc
        else:
            update = db.execute(
                """UPDATE support_cases SET revision=?,updated=?,summary=?
                   WHERE owner=? AND id=? AND revision=?""",
                (*fields, *key, info.revision - 1),
            )
            if update.rowcount != 1:
                raise CaseConflictError
        db.execute(
            "INSERT INTO support_events VALUES (?,?,?,?,?,?)",
            (
                *key,
                info.revision,
                command.request_id,
                self._fingerprint(command),
                case.events[-1].model_dump_json(),
            ),
        )
        return case


_Pg = psycopg.Connection[Row]


@dataclass(frozen=True)
class PostgresServiceJournal(_Workflow[_Pg]):
    owner: str
    database_url: str = field(repr=False)

    @contextmanager
    def _transaction(self, write: bool = False) -> Iterator[_Pg]:
        with open_postgres_connection(self.database_url) as db:
            if write:
                db.set_isolation_level(psycopg.IsolationLevel.READ_COMMITTED)
                db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 30))", (self.owner,))
            else:
                db.set_read_only(True)
                db.set_isolation_level(psycopg.IsolationLevel.REPEATABLE_READ)
            yield db

    def summaries(self) -> list[CaseSummary]:
        with self._transaction() as db:
            rows = db.execute(
                """SELECT summary::text FROM support_cases
                WHERE owner=%s ORDER BY updated DESC,id DESC""",
                (self.owner,),
            )
            return [CaseSummary.model_validate_json(row[0]) for row in rows]

    def links(self, case_id: str) -> list[CaseLink]:
        with self._transaction() as db:
            parents = db.execute(
                """SELECT conversation_id,complaint_id FROM support_cases
                WHERE owner=%s AND id=%s""",
                (self.owner, case_id),
            ).fetchone()
            if not parents:
                raise MissingCaseError
            rows = db.execute(
                """SELECT id,kind,return_no FROM support_cases
                WHERE owner=%s AND (id IN (%s,%s) OR conversation_id=%s OR complaint_id=%s)
                ORDER BY updated DESC,id DESC""",
                (self.owner, *parents, case_id, case_id),
            )
            return [CaseLink(case_id=k, kind=kind, return_no=n or "") for k, kind, n in rows]

    def _read(self, db: _Pg, case_id: str) -> Case:
        key = self.owner, case_id
        row = db.execute(
            "SELECT summary::text FROM support_cases WHERE owner=%s AND id=%s", key
        ).fetchone()
        if not row:
            raise MissingCaseError
        events = db.execute(
            """SELECT event::text FROM support_events
            WHERE owner=%s AND id=%s ORDER BY revision""",
            key,
        )
        return Case(
            summary=CaseSummary.model_validate_json(row[0]),
            events=[Event.model_validate_json(e[0]) for e in events],
        )

    def _bound(self, db: _Pg, root: str) -> str | None:
        row = db.execute(
            "SELECT order_no FROM support_orders WHERE owner=%s AND root=%s", (self.owner, root)
        ).fetchone()
        return str(row[0]) if row else None

    def _replay(self, db: _Pg, command: CaseAction | ChatTurn) -> Case | None:
        row = db.execute(
            """SELECT id,fingerprint FROM support_events
            WHERE owner=%s AND request_id=%s""",
            (self.owner, command.request_id),
        ).fetchone()
        if not row:
            return None
        if row[1] != self._fingerprint(command):
            raise CaseConflictError
        return self._read(db, row[0])

    def _append(self, db: _Pg, case: Case, command: CaseAction | ChatTurn) -> Case:
        info = case.summary
        key = self.owner, info.case_id
        root = info.conversation_id or info.complaint_id or info.case_id
        if info.order_no:
            db.execute(
                """INSERT INTO support_orders(owner,root,order_no)
                VALUES (%s,%s,%s) ON CONFLICT (owner,root) DO NOTHING""",
                (self.owner, root, info.order_no),
            )
            if self._bound(db, root) != info.order_no:
                raise CaseConflictError
        fields = info.revision, info.updated, info.status, info.order_no, info.model_dump_json()
        if info.revision == 1:
            result = db.execute(
                """INSERT INTO support_cases
                (owner,id,revision,updated,status,order_no,summary,kind,return_no,
                 conversation_id,complaint_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                (
                    *key,
                    *fields,
                    info.kind,
                    info.rma.return_no if info.rma else None,
                    info.conversation_id,
                    info.complaint_id,
                ),
            )
        else:
            result = db.execute(
                """UPDATE support_cases
                SET revision=%s,updated=%s,status=%s,order_no=%s,summary=%s::jsonb
                WHERE owner=%s AND id=%s AND revision=%s""",
                (*fields, *key, info.revision - 1),
            )
        if result.rowcount != 1:
            raise CaseConflictError
        event = case.events[-1]
        inserted = db.execute(
            """INSERT INTO support_events
            (owner,id,revision,request_id,fingerprint,event)
            VALUES (%s,%s,%s,%s,%s,%s::jsonb) ON CONFLICT DO NOTHING""",
            (
                *key,
                info.revision,
                command.request_id,
                self._fingerprint(command),
                event.model_dump_json(),
            ),
        )
        if inserted.rowcount != 1:
            raise CaseConflictError
        if info.rma is not None:
            saved = db.execute(
                """INSERT INTO rma_records
                (rma_id,order_no,return_no,stage,sku,requested_qty,received_qty,restock_qty,
                 refund_amount_cents,refund_currency,refund_executed,ticket_closed,
                 inspection_record,owner)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (rma_id) DO UPDATE SET
                    stage=EXCLUDED.stage,received_qty=EXCLUDED.received_qty,
                    restock_qty=EXCLUDED.restock_qty,refund_amount_cents=EXCLUDED.refund_amount_cents,
                    refund_currency=EXCLUDED.refund_currency,refund_executed=EXCLUDED.refund_executed,
                    ticket_closed=EXCLUDED.ticket_closed,inspection_record=EXCLUDED.inspection_record
                WHERE rma_records.owner = EXCLUDED.owner
                  AND rma_records.return_no = EXCLUDED.return_no
                  AND rma_records.order_no = EXCLUDED.order_no""",
                (*rma_values(info.rma), self.owner),
            )
            if saved.rowcount != 1:
                raise CaseConflictError
        if isinstance(command, ChatTurn):
            turn = db.execute(
                """INSERT INTO service_conversation_turns
                (session_id,turn_index,redacted_user_text,handoff_reason,owner)
                VALUES (%s,%s,%s,%s,%s) ON CONFLICT (session_id,turn_index) DO NOTHING""",
                (
                    info.case_id,
                    info.revision,
                    event.note,
                    event.answer.draft.handoff_reason if event.answer else None,
                    self.owner,
                ),
            )
            if turn.rowcount != 1:
                raise CaseConflictError
        return case

    def _totals(self, db: _Pg, query: CaseQuery) -> CaseTotals:
        totals = CaseTotals()
        if query.kind == "return":
            rows = db.execute(
                """SELECT summary#>>'{rma,refund_amount,currency}',count(*),
                sum((summary#>>'{rma,received_qty}')::bigint),
                count(*) FILTER (WHERE (summary#>>'{rma,ticket_closed}')::boolean),
                sum((summary#>>'{rma,refund_amount,cents}')::bigint)
                FROM support_cases WHERE owner=%s AND kind='return' GROUP BY 1""",
                (self.owner,),
            )
            for code, count, qty, closed, cents in rows:
                totals.count += count
                totals.received_qty += int(qty)
                totals.closed += closed
                if code:
                    totals.refunds[code] = int(cents)
        else:
            counts = {
                status: n
                for status, n in db.execute(
                    """SELECT status,count(*)
                FROM support_cases WHERE owner=%s AND kind=%s GROUP BY status""",
                    (self.owner, query.kind),
                )
            }
            totals.count = sum(counts.values())
            if query.kind == "complaint":
                totals.pending = counts.get("待处理", 0)
                totals.escalations = counts.get("待升级", 0)
                totals.closed = counts.get("已关闭", 0)
        return totals

    def search(self, query: CaseQuery) -> CasePage:
        with self._transaction() as db:
            totals = self._totals(db, query)
            # PostgreSQL 16 lower() does not implement Unicode casefold.
            term = query.keyword.strip().casefold()
            ids: list[str] | None = None
            scope = self.owner, query.kind, query.status, query.status
            total = totals.count
            if term:
                candidates = db.execute(
                    """SELECT id,concat_ws(' ',id,coalesce(return_no,''),
                    order_no,coalesce(summary#>>'{rma,sku}',''),summary->>'title')
                    FROM support_cases WHERE owner=%s AND kind=%s AND (%s::text='' OR status=%s)
                    """,
                    scope,
                )
                ids = [k for k, title in candidates if term in title.casefold()]
                total = len(ids)
            elif query.status:
                row = db.execute(
                    """SELECT count(*) FROM support_cases
                    WHERE owner=%s AND kind=%s AND status=%s""",
                    (self.owner, query.kind, query.status),
                ).fetchone()
                total = row[0] if row else 0
            size = query.page_size
            page = min(query.page, max(1, (total + size - 1) // size))
            rows = db.execute(
                """SELECT id,updated,summary->>'title',order_no,status,
                coalesce(return_no,''),coalesce(summary#>>'{rma,sku}',''),
                coalesce((summary#>>'{rma,requested_qty}')::int,0)
                FROM support_cases WHERE owner=%s AND kind=%s AND (%s::text='' OR status=%s)
                AND (%s::boolean OR id=ANY(%s::text[]))
                ORDER BY (kind='complaint' AND status IN ('待处理','待升级')) DESC,
                    updated DESC,id DESC LIMIT %s OFFSET %s""",
                (*scope, ids is None, ids, size, (page - 1) * size),
            )
            return CasePage(
                items=[
                    CaseRow(
                        case_id=k,
                        updated=updated,
                        title=title,
                        order_no=order,
                        status=status,
                        return_no=no,
                        sku=sku,
                        requested_qty=qty,
                    )
                    for k, updated, title, order, status, no, sku, qty in rows
                ],
                page=page,
                page_size=size,
                total=total,
                totals=totals,
            )


def service_journal(account_id: str) -> ServiceStore:
    if "JUN_COMMERCE_SERVICE_DIR" in os.environ:
        return ServiceJournal.for_account(account_id)
    if url := AccountSettings().database_url:
        return PostgresServiceJournal(account_id, url.get_secret_value())
    return ServiceJournal(account_id, Path("output/service"))
