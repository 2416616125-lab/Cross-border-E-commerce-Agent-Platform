"""Append-only local journal. The primary key serializes edits across workers."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any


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
