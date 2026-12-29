"""Private, per-account snapshots on the Streamlit host. No HTTP clients or credentials."""

import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel

from jun_commerce.interfaces.api.schemas import ProductResearchChatResponse


class Snapshot(BaseModel):
    record_id: str
    query: str
    created: datetime
    stream: bool
    market: str
    timeframe: str
    inputs: dict[str, str]
    elapsed: float
    chat: ProductResearchChatResponse | None = None
    estimate: dict[str, object] | None = None
    events: tuple[dict[str, object], ...] = ()
    error: str = ""


class Record(BaseModel):
    record_id: str
    created: datetime
    query: str
    kind: str
    status: str
    market: str


@dataclass(frozen=True)
class RecordPage:
    rows: list[Record]
    total: int
    number: int
    pages: int


@dataclass(frozen=True)
class ResearchHistory:
    directory: Path
    owner: str

    @classmethod
    def for_account(cls, endpoint: str | None, account_id: str, username: str) -> "ResearchHistory":
        scope = json.dumps([endpoint, account_id, username]).encode()
        directory = Path(os.environ.get("JUN_COMMERCE_HISTORY_DIR", "output/research"))
        return cls(directory, sha256(scope).hexdigest())

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.directory / "history.sqlite3"
        if not path.exists():
            path.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=3.0)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS research_v1(
                owner TEXT NOT NULL, record_id TEXT NOT NULL, created TEXT NOT NULL,
                query TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
                market TEXT NOT NULL, snapshot TEXT NOT NULL,
                PRIMARY KEY(owner, record_id))""")
            db.execute("CREATE INDEX IF NOT EXISTS recent ON research_v1(owner, created DESC)")
            yield db

    def save(self, item: Snapshot, kind: str, status: str) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO research_v1 VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.owner,
                    item.record_id,
                    item.created.isoformat(),
                    item.query,
                    kind,
                    status,
                    item.market,
                    item.model_dump_json(),
                ),
            )

    def records(self, keyword: str, kind: str) -> list[Record]:
        return self.search(keyword, kind, page_size=None).rows

    def search(
        self,
        keyword: str,
        kind: str,
        market: str = "",
        *,
        number: int = 1,
        page_size: int | None = 10,
        current: Sequence[Record] = (),
    ) -> RecordPage:
        """Page summaries only. A running or unsaved task can also be in the current session."""
        if page_size is not None and page_size < 1:
            raise ValueError("Invalid page size")
        columns = "record_id,created,query,kind,status,market"
        source = f"SELECT {columns} FROM research_v1 WHERE owner=?"
        params = [self.owner]
        if current:
            # Resolve duplicates before counting and paging, even if a worker just saved a row.
            values = ",".join("(?,?,?,?,?,?)" for _ in current)
            source = (
                f"WITH live({columns}) AS (VALUES {values}) "
                f"{source} AND record_id NOT IN (SELECT record_id FROM live) "
                f"UNION ALL SELECT {columns} FROM live"
            )
            params = [
                field
                for r in current
                for field in (
                    r.record_id,
                    r.created.isoformat(),
                    r.query,
                    r.kind,
                    r.status,
                    r.market,
                )
            ] + params
        results = f"FROM ({source}) WHERE 1=1"
        for condition, value in (
            ("instr(lower(query),lower(?))>0", keyword),
            ("kind=?", kind),
            ("market=?", market),
        ):
            if value:
                results += f" AND {condition}"
                params.append(value)
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            total = db.execute(f"SELECT count(*) {results}", params).fetchone()[0]
            size = page_size or max(1, total)
            pages = max(1, (total + size - 1) // size)
            number = min(max(1, number), pages)
            rows = db.execute(
                f"SELECT {columns} {results} ORDER BY created DESC,record_id DESC LIMIT ? OFFSET ?",
                (*params, size, (number - 1) * size),
            )
            return RecordPage([Record.model_validate(dict(r)) for r in rows], total, number, pages)

    def read(self, record_id: str) -> Snapshot | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT snapshot FROM research_v1 WHERE owner=? AND record_id=?",
                (self.owner, record_id),
            ).fetchone()
        return Snapshot.model_validate_json(row[0]) if row else None
