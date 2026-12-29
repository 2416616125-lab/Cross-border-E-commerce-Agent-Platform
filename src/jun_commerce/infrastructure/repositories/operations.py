"""Append-only operations journals. The primary key serializes edits across workers."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

from jun_commerce.infrastructure.repositories.postgres_store import open_postgres_connection


class OperationsStore(Protocol):
    namespace: str

    def close(self) -> None: ...
    def stores_with_tasks(self) -> set[str]: ...
    def history(self, store: str, kind: str) -> dict[str, list[dict[str, Any]]]: ...
    def append(
        self, store: str, kind: str, item: str, version: int, actor: str, fields: dict[str, Any]
    ) -> dict[str, Any]: ...


class ChangedError(RuntimeError):
    """The caller has an obsolete revision of the workflow."""


class OperationsJournal:
    def __init__(self, path: str, namespace: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self._lock = RLock()
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS operations_events (
                dataset TEXT NOT NULL, store TEXT NOT NULL, kind TEXT NOT NULL,
                item TEXT NOT NULL, version INTEGER NOT NULL, event TEXT NOT NULL,
                PRIMARY KEY(dataset, store, kind, item, version)
            )
        """)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def stores_with_tasks(self) -> set[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT DISTINCT store FROM operations_events WHERE dataset=? AND kind='task'",
                (self.namespace,),
            )
            return {row[0] for row in rows}

    def history(self, store: str, kind: str) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT item, event FROM operations_events
                WHERE dataset=? AND store=? AND kind=?
                ORDER BY item,version
            """,
                (self.namespace, store, kind),
            ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for key, raw in rows:
            grouped.setdefault(key, []).append(json.loads(raw))
        return grouped

    def append(
        self, store: str, kind: str, item: str, version: int, actor: str, fields: dict[str, Any]
    ) -> dict[str, Any]:
        event = fields | dict(
            version=version + 1, actor=actor, at=datetime.now(UTC).isoformat(timespec="seconds")
        )
        payload = json.dumps(event, ensure_ascii=False, allow_nan=False)
        key = (self.namespace, store, kind, item)
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            current = self._db.execute(
                """
                SELECT COALESCE(MAX(version),0) FROM operations_events
                WHERE dataset=? AND store=? AND kind=? AND item=?
            """,
                key,
            ).fetchone()[0]
            if version != current:
                raise ChangedError
            self._db.execute(
                "INSERT INTO operations_events VALUES (?,?,?,?,?,?)", (*key, version + 1, payload)
            )
        return event


class PostgresOperationsJournal:
    def __init__(self, database_url: str, namespace: str):
        self._url = database_url
        self.namespace = namespace

    def close(self) -> None:
        """Connections are scoped to individual calls."""

    def stores_with_tasks(self) -> set[str]:
        with open_postgres_connection(self._url) as db:
            db.set_read_only(True)
            rows = db.execute(
                """SELECT DISTINCT store FROM operations_events
                WHERE dataset=%s AND kind='task'""",
                (self.namespace,),
            )
            return {row[0] for row in rows}

    def history(self, store: str, kind: str) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        with open_postgres_connection(self._url) as db:
            db.set_read_only(True)
            rows = db.execute(
                """SELECT item,event FROM operations_events
                WHERE dataset=%s AND store=%s AND kind=%s ORDER BY item,version""",
                (self.namespace, store, kind),
            )
            for item, event in rows:
                grouped.setdefault(item, []).append(event)
        return grouped

    def append(
        self, store: str, kind: str, item: str, version: int, actor: str, fields: dict[str, Any]
    ) -> dict[str, Any]:
        key = (self.namespace, store, kind, item)
        with open_postgres_connection(self._url) as db:
            db.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 20))",
                (f"{self.namespace}:{store}",),
            )
            current = db.execute(
                """SELECT COALESCE(MAX(version),0) FROM operations_events
                WHERE dataset=%s AND store=%s AND kind=%s AND item=%s""",
                key,
            ).fetchone()
            if not current or current[0] != version:
                raise ChangedError
            event = fields | dict(
                version=version + 1, actor=actor, at=datetime.now(UTC).isoformat(timespec="seconds")
            )
            result = db.execute(
                """INSERT INTO operations_events
                (dataset,store,kind,item,version,event) VALUES (%s,%s,%s,%s,%s,%s::jsonb)
                ON CONFLICT DO NOTHING""",
                (*key, version + 1, json.dumps(event, allow_nan=False)),
            )
            if result.rowcount != 1:
                raise ChangedError
        return event
