"""Append-only research archives partitioned by authenticated account."""

from threading import Lock
from typing import LiteralString, Protocol

from psycopg.types.json import Jsonb

from jun_commerce.application.research_history import (
    Record,
    RecordPage,
    Snapshot,
    page_bounds,
    record_page,
    validate_archivable,
)
from jun_commerce.config import AccountSettings

from .postgres_store import open_postgres_connection


class ResearchHistoryConflictError(Exception):
    """An existing ID cannot be reused for different content."""


class ResearchHistoryStore(Protocol):
    def save(self, owner: str, item: Snapshot, kind: str, status: str) -> None: ...
    def search(
        self,
        owner: str,
        keyword: str = "",
        kind: str = "",
        market: str = "",
        number: int = 1,
        page_size: int | None = 10,
    ) -> RecordPage: ...
    def read(self, owner: str, record_id: str) -> Snapshot | None: ...


class InMemoryResearchHistoryStore:
    def __init__(self) -> None:
        self._lock = Lock()
        self._rows: dict[tuple[str, str], tuple[Record, Snapshot]] = {}

    def save(self, owner: str, item: Snapshot, kind: str, status: str) -> None:
        item = validate_archivable(item, kind, status)
        record = Record(
            record_id=item.record_id,
            created=item.created,
            query=item.query,
            market=item.market,
            kind=kind,
            status=status,
        )
        with self._lock:
            old, snapshot = self._rows.setdefault((owner, item.record_id), (record, item))
            if old != record or snapshot.model_dump(mode="json") != item.model_dump(mode="json"):
                raise ResearchHistoryConflictError

    def search(
        self,
        owner: str,
        keyword: str = "",
        kind: str = "",
        market: str = "",
        number: int = 1,
        page_size: int | None = 10,
    ) -> RecordPage:
        with self._lock:
            rows = [
                r.model_copy() for (account, _), (r, _) in self._rows.items() if account == owner
            ]
        return record_page(rows, keyword, kind, market, number, page_size)

    def read(self, owner: str, record_id: str) -> Snapshot | None:
        with self._lock:
            row = self._rows.get((owner, record_id))
        return row[1].model_copy(deep=True) if row else None


class PostgresResearchHistoryStore:
    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def save(self, owner: str, item: Snapshot, kind: str, status: str) -> None:
        item = validate_archivable(item, kind, status)
        payload = Jsonb(item.model_dump(mode="json"))
        with open_postgres_connection(self._url) as db:
            inserted = db.execute(
                """INSERT INTO research_history
                (owner,record_id,created,query,kind,status,market,snapshot)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (owner,record_id) DO NOTHING RETURNING record_id""",
                (
                    owner,
                    item.record_id,
                    item.created,
                    item.query,
                    kind,
                    status,
                    item.market,
                    payload,
                ),
            ).fetchone()
            # A new statement sees a concurrent winner after ON CONFLICT waited for it.
            if (
                not inserted
                and not db.execute(
                    """SELECT 1 FROM research_history
                WHERE owner=%s AND record_id=%s AND kind=%s AND status=%s AND snapshot=%s""",
                    (owner, item.record_id, kind, status, payload),
                ).fetchone()
            ):
                raise ResearchHistoryConflictError

    def search(
        self,
        owner: str,
        keyword: str = "",
        kind: str = "",
        market: str = "",
        number: int = 1,
        page_size: int | None = 10,
    ) -> RecordPage:
        filters: LiteralString = """ FROM research_history WHERE owner=%s
            AND position(lower(%s) in lower(query)) > 0
            AND (%s::text='' OR kind=%s) AND (%s::text='' OR market=%s)"""
        params = (owner, keyword, kind, kind, market, market)
        with open_postgres_connection(self._url) as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            count = db.execute("SELECT count(*)" + filters, params).fetchone()
            assert count is not None
            total = int(count[0])
            number, pages, size = page_bounds(total, number, page_size)
            rows = db.execute(
                "SELECT record_id,created,query,kind,status,market"
                + filters
                + " ORDER BY created DESC,record_id DESC LIMIT %s OFFSET %s",
                (*params, min(size, total), (number - 1) * size),
            )
            records = [
                Record(
                    record_id=r[0], created=r[1], query=r[2], kind=r[3], status=r[4], market=r[5]
                )
                for r in rows
            ]
        return RecordPage(records, total, number, pages)

    def read(self, owner: str, record_id: str) -> Snapshot | None:
        with open_postgres_connection(self._url) as db:
            row = db.execute(
                "SELECT snapshot,kind,status FROM research_history WHERE owner=%s AND record_id=%s",
                (owner, record_id),
            ).fetchone()
        if not row:
            return None
        item = validate_archivable(Snapshot.model_validate(row[0]), row[1], row[2])
        return item if item.record_id == record_id else None


def build_research_history_store() -> ResearchHistoryStore:
    url = AccountSettings().database_url
    if url and url.get_secret_value().strip():
        return PostgresResearchHistoryStore(url.get_secret_value())
    return InMemoryResearchHistoryStore()
