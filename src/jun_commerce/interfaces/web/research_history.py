"""Research archive clients and local SQLite compatibility."""

import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from jun_commerce.application.research_history import _ATTEMPTS as _ATTEMPTS
from jun_commerce.application.research_history import _BOUNDS as _BOUNDS
from jun_commerce.application.research_history import _CATEGORY_TREE as _CATEGORY_TREE
from jun_commerce.application.research_history import _COMPETITOR as _COMPETITOR
from jun_commerce.application.research_history import _COUNTS as _COUNTS
from jun_commerce.application.research_history import _DECIMALS as _DECIMALS
from jun_commerce.application.research_history import _ENUMS as _ENUMS
from jun_commerce.application.research_history import _FEES as _FEES
from jun_commerce.application.research_history import _FLAGS as _FLAGS
from jun_commerce.application.research_history import _GROWTH as _GROWTH
from jun_commerce.application.research_history import _KEYWORD as _KEYWORD
from jun_commerce.application.research_history import _MESSAGES as _MESSAGES
from jun_commerce.application.research_history import _METRICS as _METRICS
from jun_commerce.application.research_history import _OFFER as _OFFER
from jun_commerce.application.research_history import _PARAMS as _PARAMS
from jun_commerce.application.research_history import _POINT as _POINT
from jun_commerce.application.research_history import _RATINGS as _RATINGS
from jun_commerce.application.research_history import _RATIOS as _RATIOS
from jun_commerce.application.research_history import _RESULT as _RESULT
from jun_commerce.application.research_history import _REVIEW as _REVIEW
from jun_commerce.application.research_history import _SCORES as _SCORES
from jun_commerce.application.research_history import _SOURCES as _SOURCES
from jun_commerce.application.research_history import _STAGES as _STAGES
from jun_commerce.application.research_history import _STATS as _STATS
from jun_commerce.application.research_history import _STOPS as _STOPS
from jun_commerce.application.research_history import _USAGE as _USAGE
from jun_commerce.application.research_history import _VALUES as _VALUES
from jun_commerce.application.research_history import ARCHIVABLE_KINDS as ARCHIVABLE_KINDS
from jun_commerce.application.research_history import (
    TERMINAL_STAGE_STATUSES as TERMINAL_STAGE_STATUSES,
)
from jun_commerce.application.research_history import ArchivedChat as ArchivedChat
from jun_commerce.application.research_history import CustomTargetError as CustomTargetError
from jun_commerce.application.research_history import Record as Record
from jun_commerce.application.research_history import RecordPage as RecordPage
from jun_commerce.application.research_history import SessionOnlyError as SessionOnlyError
from jun_commerce.application.research_history import Snapshot as Snapshot
from jun_commerce.application.research_history import _amounts as _amounts
from jun_commerce.application.research_history import (
    _authorize_snapshot_leaves as _authorize_snapshot_leaves,
)
from jun_commerce.application.research_history import _authorized_scalar as _authorized_scalar
from jun_commerce.application.research_history import (
    _build_archived_markdown as _build_archived_markdown,
)
from jun_commerce.application.research_history import _catalog as _catalog
from jun_commerce.application.research_history import _categories as _categories
from jun_commerce.application.research_history import _category_names as _category_names
from jun_commerce.application.research_history import _chat_result as _chat_result
from jun_commerce.application.research_history import _completed_result as _completed_result
from jun_commerce.application.research_history import _completion as _completion
from jun_commerce.application.research_history import _exact_margin as _exact_margin
from jun_commerce.application.research_history import _fee_options as _fee_options
from jun_commerce.application.research_history import _fields as _fields
from jun_commerce.application.research_history import _metric_lines as _metric_lines
from jun_commerce.application.research_history import _metrics as _metrics
from jun_commerce.application.research_history import _nodes as _nodes
from jun_commerce.application.research_history import _number as _number
from jun_commerce.application.research_history import _parameter as _parameter
from jun_commerce.application.research_history import _parameters as _parameters
from jun_commerce.application.research_history import _project_record as _project_record
from jun_commerce.application.research_history import _report_object as _report_object
from jun_commerce.application.research_history import _review as _review
from jun_commerce.application.research_history import _rows as _rows
from jun_commerce.application.research_history import _safe_timeframe as _safe_timeframe
from jun_commerce.application.research_history import _stage as _stage
from jun_commerce.application.research_history import _stop_code as _stop_code
from jun_commerce.application.research_history import _target as _target
from jun_commerce.application.research_history import _valid_date as _valid_date
from jun_commerce.application.research_history import _valid_record_id as _valid_record_id
from jun_commerce.application.research_history import (
    evaluate_terminal_status as evaluate_terminal_status,
)
from jun_commerce.application.research_history import is_safe_asin as is_safe_asin
from jun_commerce.application.research_history import page_bounds as page_bounds
from jun_commerce.application.research_history import project_safe_record as project_safe_record
from jun_commerce.application.research_history import record_page as record_page
from jun_commerce.application.research_history import (
    resolve_pipeline_stages as resolve_pipeline_stages,
)
from jun_commerce.application.research_history import stage_has_failure as stage_has_failure
from jun_commerce.application.research_history import stage_is_terminal as stage_is_terminal
from jun_commerce.application.research_history import validate_archivable as validate_archivable
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient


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
        item = validate_archivable(item, kind, status)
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
            number, pages, size = page_bounds(total, number, page_size)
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
        if not row:
            return None
        item = Snapshot.model_validate_json(row[0])
        # Older research rows may still contain original copy. Never export it on replay.
        if item.stream or item.estimate is not None or "tool" in item.inputs:
            return _project_record(item, item.record_id)
        return item


class ApiResearchHistory:
    def __init__(self, client: WorkbenchApiClient) -> None:
        # Bind the login now so a background save cannot follow an account switch.
        self.client = copy(client)

    def save(self, item: Snapshot, kind: str, status: str) -> None:
        self.client.save_research_history(validate_archivable(item, kind, status), kind, status)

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
        if not current:
            return self.client.search_research_history(keyword, kind, market, number, page_size)
        # Never send session-only titles or pending work to the server.
        saved = self.client.search_research_history(keyword, kind, market, 1, None)
        merged = {r.record_id: r for r in saved.rows}
        merged.update((r.record_id, r) for r in current)
        return record_page(list(merged.values()), keyword, kind, market, number, page_size)

    def read(self, record_id: str) -> Snapshot | None:
        return self.client.read_research_history(record_id)
