"""SQLite support journal. Every lookup is scoped to the authenticated account."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path

from jun_commerce.application.service_cases import (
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
    Event,
    MissingCaseError,
    OpenComplaint,
    OpenReturn,
    log_action,
    reply,
)
from jun_commerce.application.service_compliance_service import ServiceComplianceService

_SCOPE = "owner=? AND json_extract(summary,'$.kind')=?"
_PENDING = "json_extract(summary,'$.status') IN ('待处理','待升级')"


@dataclass(frozen=True)
class ServiceJournal:
    owner: str
    directory: Path

    @classmethod
    def for_account(cls, account_id: str) -> "ServiceJournal":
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

    def read(self, case_id: str) -> Case:
        with self._connect() as db:
            db.execute("BEGIN")
            return self._read(db, case_id)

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

    @staticmethod
    def _fingerprint(command: CaseAction | ChatTurn) -> str:
        return sha256(command.model_dump_json(exclude_unset=True).encode()).hexdigest()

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

    def record(self, command: CaseAction) -> Case:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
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
            return self._append(db, log_action(command, current), command)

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
        with self._connect() as db:
            db.execute("BEGIN")
            if saved := self._replay(db, command):
                return saved
            case = self._read(db, command.case_id) if command.case_id else None
            if command.revision != (case.summary.revision if case else 0):
                raise CaseConflictError
            if case and command.context.order_no:
                bound = db.execute(
                    "SELECT order_no FROM support_orders WHERE owner=? AND root=?",
                    (self.owner, case.summary.case_id),
                ).fetchone()
                if bound and bound[0] != command.context.order_no:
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
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._replay(db, command) or self._append(db, result, command)
