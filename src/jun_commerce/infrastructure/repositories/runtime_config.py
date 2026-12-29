"""Versioned public workbench settings."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import RLock
from typing import Any, Protocol

from psycopg.types.json import Jsonb

from .postgres_store import open_postgres_connection

ALLOWED_RUNTIME_CONFIG_FIELDS = frozenset(
    {
        "default_marketplace",
        "default_currency",
        "default_target_profit_margin",
        "cache_ttl_hours",
        "research_max_paid_requests",
        "scraper_delay_seconds",
        "scraper_max_retries",
        "scraper_timeout_seconds",
        "llm_provider",
        "deepseek_model",
        "openai_model",
        "log_level",
    }
)


def _public(values: Mapping[str, Any]) -> dict[str, Any]:
    return deepcopy({k: v for k, v in values.items() if k in ALLOWED_RUNTIME_CONFIG_FIELDS})


class RuntimeConfigConflictError(RuntimeError):
    """Concurrent settings update."""


@dataclass(frozen=True)
class RuntimeConfigRecord:
    version: int
    values: dict[str, Any]
    updated_by: str | None
    updated_at: str | None


class RuntimeConfigStore(Protocol):
    def load(self) -> RuntimeConfigRecord: ...
    def save(
        self, values: Mapping[str, Any], *, updated_by: str, expected_version: int | None = None
    ) -> RuntimeConfigRecord: ...


class InMemoryRuntimeConfigStore:
    def __init__(self) -> None:
        self._lock = RLock()
        self._record = RuntimeConfigRecord(0, {}, None, None)

    def load(self) -> RuntimeConfigRecord:
        with self._lock:
            return deepcopy(self._record)

    def save(
        self, values: Mapping[str, Any], *, updated_by: str, expected_version: int | None = None
    ) -> RuntimeConfigRecord:
        with self._lock:
            if expected_version is not None and self._record.version != expected_version:
                raise RuntimeConfigConflictError
            self._record = RuntimeConfigRecord(
                self._record.version + 1, _public(values), updated_by, datetime.now(UTC).isoformat()
            )
            return self.load()


class PostgresRuntimeConfigStore:
    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def load(self) -> RuntimeConfigRecord:
        with open_postgres_connection(self._url) as db:
            db.set_read_only(True)
            row = db.execute("""SELECT version,payload,updated_by,updated_at
                FROM runtime_config WHERE config_key='default'""").fetchone()
            if not row:
                return RuntimeConfigRecord(0, {}, None, None)
            return RuntimeConfigRecord(row[0], _public(row[1]), row[2], row[3].isoformat())

    def save(
        self, values: Mapping[str, Any], *, updated_by: str, expected_version: int | None = None
    ) -> RuntimeConfigRecord:
        public = _public(values)
        with open_postgres_connection(self._url) as db:
            db.execute("SELECT pg_advisory_xact_lock(hashtext('jun_commerce.runtime_config'))")
            row = db.execute(
                "SELECT version FROM runtime_config WHERE config_key='default'"
            ).fetchone()
            version = row[0] if row else 0
            if expected_version is not None and version != expected_version:
                raise RuntimeConfigConflictError
            saved = db.execute(
                """INSERT INTO runtime_config(config_key,version,payload,updated_by)
                VALUES ('default',%s,%s,%s)
                ON CONFLICT(config_key) DO UPDATE SET version=excluded.version,
                payload=excluded.payload,updated_by=excluded.updated_by,updated_at=now()
                RETURNING updated_at""",
                (version + 1, Jsonb(public), updated_by),
            ).fetchone()
            if not saved:
                raise RuntimeError("Missing configuration revision")
            return RuntimeConfigRecord(version + 1, public, updated_by, saved[0].isoformat())
