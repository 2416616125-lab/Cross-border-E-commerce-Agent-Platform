"""Transactional storage for plan documents and their resumable PO checkpoints."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from jun_commerce.application.purchase_plans import (
    Execution,
    PlanConflictError,
    PlanLine,
    PlanNotFoundError,
    SavedPlan,
    SupplierRecord,
)
from jun_commerce.application.research_handoff import (
    ResearchHandoffConflictError,
    ResearchHandoffRequest,
    ResearchHandoffResponse,
)
from jun_commerce.domain.procurement_v2.models import ProcurementV2Result
from jun_commerce.infrastructure.erp.procurement_snapshot import Offer, Product, Snapshot

from .postgres_store import Row, open_postgres_connection

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    import psycopg

_PREVIEW: TypeAdapter[ProcurementV2Result] = TypeAdapter(ProcurementV2Result)


def _stock_key(item: Product, multiple: bool) -> str:
    # A single-store export retains the legacy SQL key. Payloads always carry both fields.
    if not multiple:
        return item.sku
    return "@" + json.dumps([item.store_name, item.sku], ensure_ascii=False)


def _sample_stock() -> Snapshot:
    path = Path(__file__).resolve().parents[4] / "data/golden/supply_chain/erp_stock.json"
    return Snapshot.model_validate_json(path.read_bytes())


def _snapshot(rows: list[tuple[str, str]]) -> Snapshot:
    if len({source for source, _ in rows}) != 1:
        raise ValueError("Mixed stock sources")
    products = [Product.model_validate_json(payload) for _, payload in rows]
    # Only restore omitted evidence on exact matches to the bundled demo.
    # An operator's data and explicit non-approval must survive a reload.
    if all(source == "模拟 ERP" for source, _ in rows):
        legacy = [
            (p.sku, q)
            for p in products
            if p.store_name == "default"
            for q in p.offers
            if "compliance" not in q.model_fields_set
        ]
        if legacy:
            reference = {
                (p.sku, q.supplier_code): q for p in _sample_stock().products for q in p.offers
            }
            for sku, offer in legacy:
                saved = reference.get((sku, offer.supplier_code))
                if saved and offer == saved.model_copy(update={"compliance": None}):
                    offer.compliance = saved.compliance
    match rows[0][0]:
        case ("模拟 ERP" | "ERP 接口" | "ERP 导出") as source:
            return Snapshot(source=source, products=products)
        case _:
            raise ValueError("Invalid stock source")


_HANDOFF_TABLE = """
CREATE TABLE IF NOT EXISTS research_handoff_events (
 owner TEXT NOT NULL, idempotency_key TEXT NOT NULL, request_hash TEXT NOT NULL,
 product_payload TEXT NOT NULL, response_payload TEXT NOT NULL, created_at TEXT NOT NULL,
 PRIMARY KEY(owner,idempotency_key)
)
"""


def _handoff_product(body: ResearchHandoffRequest) -> Product:
    return Product(
        **body.model_dump(
            exclude={
                "idempotency_key",
                "product_name",
                "marketplace",
                "source_kind",
                "source_record_id",
                "notes",
                "suppliers",
            }
        ),
        name=body.product_name,
        as_of=date.today(),
        local_available=0,
        fba_available=0,
        offers=[
            Offer(
                supplier_code=q.supplier_code,
                supplier_name=q.supplier_name,
                currency=q.currency,
                price_cents=q.unit_price_cents,
                minimum_quantity=q.moq,
                lead_days=q.lead_days,
                compliance="pending",
                quality_note=q.review_note,
            )
            for q in body.suppliers
        ],
    )


_SUPPLIER_TABLE = """
CREATE TABLE IF NOT EXISTS supplier_compliance_overrides (
 supplier_id TEXT PRIMARY KEY, version BIGINT NOT NULL, payload TEXT NOT NULL
)
"""


class _SupplierStore:
    """The outer BEGIN IMMEDIATE or PostgreSQL advisory lock serializes compare and write."""

    if TYPE_CHECKING:

        @property
        def _db(self) -> sqlite3.Connection | psycopg.Connection[Row]: ...

        def transaction(self) -> AbstractContextManager[None]: ...

        def stock(self, *, require_existing: bool = False) -> Snapshot: ...
        def _write_stock(self, snapshot: Snapshot) -> None: ...

    def _ensure_handoff_table(self) -> None:
        """SQLite prepares its tables when opening the connection."""

    def handoff_signature(self) -> str:
        # The event log is append-only. Replays never advance the watermark.
        with self.transaction():
            self._ensure_handoff_table()
            row = self._db.execute("SELECT COUNT(*) FROM research_handoff_events").fetchone()
            assert row is not None
            return str(row[0])

    def handoff_event_keys(self) -> frozenset[tuple[str, str]]:
        with self.transaction():
            self._ensure_handoff_table()
            rows = self._db.execute("SELECT owner,idempotency_key FROM research_handoff_events")
            return frozenset((row[0], row[1]) for row in rows)

    def handoff_products_for(self, keys: Collection[tuple[str, str]]) -> list[Product]:
        with self.transaction():
            self._ensure_handoff_table()
            rows = []
            for key in sorted(set(keys)):
                row = self._db.execute(
                    "SELECT created_at,product_payload FROM research_handoff_events "
                    "WHERE owner=? AND idempotency_key=?"
                    if isinstance(self, SQLitePlanStore)
                    else "SELECT created_at,product_payload FROM research_handoff_events "
                    "WHERE owner=%s AND idempotency_key=%s",
                    key,
                ).fetchone()
                if row and row[1]:
                    rows.append((row[0], key, row[1]))
            products = [Product.model_validate_json(payload) for _, _, payload in sorted(rows)]
            return products

    def handoff_products(self) -> list[Product]:
        with self.transaction():
            self._ensure_handoff_table()
            rows = self._db.execute(
                "SELECT product_payload FROM research_handoff_events WHERE product_payload <> '' "
                "ORDER BY created_at, owner, idempotency_key"
            )
            return [Product.model_validate_json(row[0]) for row in rows]

    def apply_research_handoff(
        self,
        owner: str,
        body: ResearchHandoffRequest,
        *,
        protected_skus: set[tuple[str, str]],
        protected_supplier_codes: set[str],
    ) -> ResearchHandoffResponse:
        key = body.idempotency_key
        fingerprint = body.fingerprint(owner)
        with self.transaction():
            self._ensure_handoff_table()
            sqlite = isinstance(self, SQLitePlanStore)
            saved = self._db.execute(
                "SELECT request_hash,response_payload FROM research_handoff_events "
                "WHERE owner=? AND idempotency_key=?"
                if sqlite
                else "SELECT request_hash,response_payload FROM research_handoff_events "
                "WHERE owner=%s AND idempotency_key=%s",
                (owner, key),
            ).fetchone()
            if saved:
                if saved[0] != fingerprint:
                    raise ResearchHandoffConflictError("idempotency_conflict")
                return ResearchHandoffResponse.model_validate_json(saved[1]).model_copy(
                    update={"idempotent_replay": True}
                )

            stock = self.stock()
            identity = (body.store_name, body.sku)
            if identity in protected_skus or any(
                (p.store_name, p.sku) == identity for p in stock.products
            ):
                raise ResearchHandoffConflictError("sku_already_exists")
            reserved = protected_supplier_codes.union(self.supplier_overrides())
            # Snapshot replacement never releases an identity reserved by a committed event.
            for row in self._db.execute(
                "SELECT product_payload,response_payload FROM research_handoff_events"
            ):
                reserved.update(json.loads(row[1])["imported_supplier_codes"])
                if row[0]:
                    payload = json.loads(row[0])
                    for field in ("offers", "raw_offers"):
                        reserved.update(q["supplier_code"] for q in payload.get(field, []))
                    reserved.update(e["supplier_id"] for e in payload.get("excluded_suppliers", []))
            for p in stock.products:
                reserved.update(q.supplier_code for q in p.offers + p.raw_offers)
                reserved.update(e.supplier_id for e in p.excluded_suppliers)
            codes = tuple(q.supplier_code for q in body.suppliers)
            if not reserved.isdisjoint(codes):
                raise ResearchHandoffConflictError("supplier_code_conflict")
            candidate = Snapshot(
                source=stock.source, products=[*stock.products, _handoff_product(body)]
            )
            receipt = ResearchHandoffResponse(
                idempotency_key=key,
                store_name=body.store_name,
                sku=body.sku,
                product_name=body.product_name,
                stock_source=stock.source,
                imported_supplier_codes=codes,
                pending_compliance_count=len(codes),
            )
            self._db.execute("DELETE FROM procurement_stock")
            self._write_stock(candidate)
            self._db.execute(
                "INSERT INTO research_handoff_events "
                "(owner,idempotency_key,request_hash,product_payload,response_payload,created_at) "
                "VALUES (?,?,?,?,?,?)"
                if sqlite
                else "INSERT INTO research_handoff_events "
                "(owner,idempotency_key,request_hash,product_payload,response_payload,created_at) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                (
                    owner,
                    key,
                    fingerprint,
                    candidate.products[-1].model_dump_json(),
                    receipt.model_dump_json(),
                    receipt.created_at.isoformat(),
                ),
            )
            return receipt

    def apply_rma_restock(
        self,
        rma_id: str,
        sku: str,
        restock_qty: int,
        *,
        store_name: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, object]:
        if not rma_id.strip() or type(restock_qty) is not int or restock_qty <= 0:
            return {"applied": False, "reason": "zero_or_invalid_qty"}
        with self.transaction():
            db = self._db
            db.execute("""CREATE TABLE IF NOT EXISTS rma_restock_events (
                rma_id TEXT PRIMARY KEY, sku TEXT NOT NULL, store_name TEXT NOT NULL,
                restock_qty BIGINT NOT NULL, created_at TEXT NOT NULL, business_key TEXT)""")
            # Both transaction implementations serialize writers, including schema upgrades.
            if isinstance(db, sqlite3.Connection):
                columns = db.execute("PRAGMA table_info(rma_restock_events)").fetchall()
                if not any(col[1] == "business_key" for col in columns):
                    db.execute("ALTER TABLE rma_restock_events ADD COLUMN business_key TEXT")
            else:
                db.execute(
                    "ALTER TABLE rma_restock_events ADD COLUMN IF NOT EXISTS business_key TEXT"
                )
            db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS rma_restock_business_key
                          ON rma_restock_events(business_key)""")
            identity = (rma_id, idempotency_key or rma_id)
            if isinstance(db, sqlite3.Connection):
                seen = db.execute(
                    "SELECT 1 FROM rma_restock_events WHERE rma_id=? OR business_key=?", identity
                ).fetchone()
            else:
                seen = db.execute(
                    "SELECT 1 FROM rma_restock_events WHERE rma_id=%s OR business_key=%s", identity
                ).fetchone()
            if seen:
                return {"applied": False, "reason": "already_applied"}
            if isinstance(db, sqlite3.Connection):
                rows = db.execute(
                    "SELECT sku,payload FROM procurement_stock "
                    "WHERE json_extract(payload,'$.sku')=?",
                    (sku,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT sku,payload::text FROM procurement_stock WHERE payload->>'sku'=%s",
                    (sku,),
                ).fetchall()
            matches = []
            for key, payload in rows:
                item = Product.model_validate_json(payload)
                if store_name is None or item.store_name == store_name:
                    matches.append((key, item))
            if not matches:
                return {"applied": False, "reason": "sku_not_found"}
            if len(matches) != 1:
                return {"applied": False, "reason": "ambiguous_store"}
            key, item = matches[0]
            # A local return does not establish a receipt at FBA.
            item = Product.model_validate(
                item.model_dump() | {"local_available": item.local_available + restock_qty}
            )
            event = (
                rma_id,
                sku,
                item.store_name,
                restock_qty,
                datetime.now(UTC).isoformat(),
                identity[1],
            )
            if isinstance(db, sqlite3.Connection):
                db.execute(
                    "UPDATE procurement_stock "
                    "SET payload=json_set(payload,'$.local_available',?) WHERE sku=?",
                    (item.local_available, key),
                )
                db.execute("INSERT INTO rma_restock_events VALUES (?,?,?,?,?,?)", event)
            else:
                db.execute(
                    "UPDATE procurement_stock SET payload="
                    "jsonb_set(payload,'{local_available}',to_jsonb(%s::bigint)) WHERE sku=%s",
                    (item.local_available, key),
                )
                db.execute("INSERT INTO rma_restock_events VALUES (%s,%s,%s,%s,%s,%s)", event)
            return dict(
                applied=True,
                sku=sku,
                store_name=item.store_name,
                restock_qty=restock_qty,
                available_stock=item.local_available + item.fba_available,
            )

    def supplier_overrides(self) -> dict[str, SupplierRecord]:
        with self.transaction():
            rows = self._db.execute(
                "SELECT supplier_id,payload FROM supplier_compliance_overrides"
            ).fetchall()
            return {key: SupplierRecord.model_validate_json(payload) for key, payload in rows}

    def update_supplier(self, record: SupplierRecord, expected_version: int) -> None:
        with self.transaction():
            current = self.supplier_overrides().get(record.supplier_id)
            version = current.version if current else 0
            if version != expected_version or record.version != version + 1:
                raise PlanConflictError
            values = (record.supplier_id, record.version, record.model_dump_json())
            if isinstance(self, SQLitePlanStore):
                self._db.execute(
                    """INSERT INTO supplier_compliance_overrides VALUES (?,?,?)
                    ON CONFLICT(supplier_id) DO UPDATE SET
                    version=excluded.version,payload=excluded.payload""",
                    values,
                )
            else:
                self._db.execute(
                    """INSERT INTO supplier_compliance_overrides VALUES (%s,%s,%s)
                    ON CONFLICT(supplier_id) DO UPDATE SET
                    version=excluded.version,payload=excluded.payload""",
                    values,
                )


class SQLitePlanStore(_SupplierStore):
    def __init__(self, path: str) -> None:
        if path != ":memory:":
            target = Path(path)
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(target, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        self._lock = RLock()
        self._connection = sqlite3.connect(path, check_same_thread=False, timeout=10)
        try:
            self._initialize()
        except BaseException:
            self._db.close()
            raise

    @property
    def _db(self) -> sqlite3.Connection:
        return self._connection

    def _initialize(self) -> None:
        self._db.execute(_HANDOFF_TABLE)
        self._db.execute(_SUPPLIER_TABLE)
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS procurement_stock (
              sku TEXT PRIMARY KEY,
              source TEXT NOT NULL,
              payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS procurement_previews (
              preview_id TEXT PRIMARY KEY, owner TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS procurement_previews_owner ON procurement_previews(owner);
            CREATE TABLE IF NOT EXISTS purchase_plans (
              id TEXT PRIMARY KEY,
              owner TEXT NOT NULL,
              request_key TEXT NOT NULL,
              preview TEXT UNIQUE,
              payload TEXT NOT NULL,
              UNIQUE(owner, request_key)
            );
            CREATE TABLE IF NOT EXISTS standalone_purchase_executions (
              run_id TEXT PRIMARY KEY, approval_id TEXT UNIQUE NOT NULL,
              po_id TEXT UNIQUE, payload TEXT NOT NULL,
              updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS purchase_runs (
              run_id TEXT PRIMARY KEY,
              approval_id TEXT UNIQUE NOT NULL,
              plan_id TEXT NOT NULL REFERENCES purchase_plans(id)
            );
        """)

        with self.transaction():
            # Early receipts have no immutable product. Leave them replayable without
            # copying mutable ERP rows into the event stream.
            fields = self._db.execute("PRAGMA table_info(research_handoff_events)")
            if not any(row[1] == "product_payload" for row in fields):
                self._db.execute(
                    "ALTER TABLE research_handoff_events "
                    "ADD COLUMN product_payload TEXT NOT NULL DEFAULT ''"
                )
            columns = self._db.execute("PRAGMA table_info(standalone_purchase_executions)")
            if any(row[1] == "po_id" and row[3] for row in columns):
                # SQLite cannot relax NOT NULL in place. Keep the original rows for rollback.
                self._db.execute(
                    "ALTER TABLE standalone_purchase_executions RENAME TO standalone_po_legacy"
                )
                self._db.execute("""CREATE TABLE standalone_purchase_executions (
                    run_id TEXT PRIMARY KEY, approval_id TEXT UNIQUE NOT NULL,
                    po_id TEXT UNIQUE, payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
                self._db.execute(
                    "INSERT INTO standalone_purchase_executions SELECT * FROM standalone_po_legacy"
                )

    def import_stock(self, snapshot: Snapshot) -> None:
        """A refresh replaces only the inventory snapshot, never plans, approvals or receipts."""
        with self.transaction():
            self._db.execute("DELETE FROM procurement_stock")
            self._write_stock(snapshot)

    def _write_stock(self, snapshot: Snapshot) -> None:
        multiple = len({p.store_name for p in snapshot.products}) > 1
        self._db.executemany(
            "INSERT INTO procurement_stock (sku,source,payload) VALUES (?,?,?)",
            (
                (_stock_key(item, multiple), snapshot.source, item.model_dump_json())
                for item in snapshot.products
            ),
        )

    def stock(self, *, require_existing: bool = False) -> Snapshot:
        with self.transaction():
            rows = self._db.execute(
                "SELECT source,payload FROM procurement_stock ORDER BY rowid"
            ).fetchall()
            if not rows:
                if require_existing:
                    raise ValueError("Empty inventory")
                sample = _sample_stock()
                self._write_stock(sample)
                return sample
            return _snapshot(rows)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            if self._db.in_transaction:
                yield
                return
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                yield

    def all(self) -> list[SavedPlan]:
        rows = self._db.execute("SELECT payload FROM purchase_plans ORDER BY rowid DESC")
        return [SavedPlan.model_validate_json(row[0]) for row in rows]

    def open_lines(self) -> Iterator[PlanLine]:
        """Read only open batches, including those in partially rejected plans."""
        rows = self._db.execute("""
            SELECT line.value
            FROM purchase_plans AS p, json_each(p.payload, '$.document.lines') AS line
            WHERE json_extract(p.payload, '$.document.status')
                IN ('pending_approval', 'approved', 'scheduled', 'partial')
              AND json_extract(line.value, '$.status')
                IN ('pending_approval', 'approved', 'scheduled')
        """)
        for row in rows:
            yield PlanLine.model_validate_json(row[0])

    def linked_runs(self) -> set[str]:
        return {row[0] for row in self._db.execute("SELECT run_id FROM purchase_runs")}

    def save_standalone_execution(self, execution: Execution) -> None:
        with self.transaction():
            if execution.order is None and not execution.draft_only:
                # Attach an existing replenishment ticket to its first actual workflow.
                self._db.execute(
                    """UPDATE standalone_purchase_executions SET run_id=?
                       WHERE run_id=? AND approval_id=? AND po_id IS NULL""",
                    (
                        execution.run.run_id,
                        f"draft:{execution.approval.approval_id}",
                        execution.approval.approval_id,
                    ),
                )
            cursor = self._db.execute(
                """INSERT INTO standalone_purchase_executions(run_id, approval_id, po_id, payload)
                   VALUES (?,?,?,?)
                   ON CONFLICT(run_id) DO UPDATE SET payload=excluded.payload,
                       approval_id=excluded.approval_id, po_id=excluded.po_id,
                       updated_at=CURRENT_TIMESTAMP
                   WHERE (standalone_purchase_executions.approval_id=excluded.approval_id
                     AND (standalone_purchase_executions.po_id=excluded.po_id OR
                          (standalone_purchase_executions.po_id IS NULL
                           AND excluded.po_id IS NULL)))
                     OR (standalone_purchase_executions.po_id IS NULL AND excluded.po_id IS NOT NULL
                         AND standalone_purchase_executions.approval_id=?
                         AND standalone_purchase_executions.approval_id<>excluded.approval_id)""",
                (
                    execution.run.run_id,
                    execution.approval.approval_id,
                    execution.order.po_id if execution.order else None,
                    execution.model_dump_json(),
                    execution.draft_approval.approval_id if execution.draft_approval else None,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("Standalone purchase identity changed")

    def standalone_executions(self) -> list[Execution]:
        with self.transaction():
            rows = self._db.execute("SELECT payload FROM standalone_purchase_executions")
            return [Execution.model_validate_json(row[0]) for row in rows]

    def last_approval_sequence(self) -> int:
        # The local control plane issues approval-N and record-N together. Another
        # instance may have issued more approvals since the startup replay.
        row = self._db.execute(
            "SELECT MAX(CAST(substr(approval_id, length('approval-') + 1) AS INTEGER))"
            " FROM (SELECT approval_id FROM purchase_runs UNION ALL"
            " SELECT approval_id FROM standalone_purchase_executions) AS tickets"
        ).fetchone()
        assert row is not None
        return int(row[0] or 0)

    def read(self, plan_id: str) -> SavedPlan:
        row = self._db.execute(
            "SELECT payload FROM purchase_plans WHERE id=?", (plan_id,)
        ).fetchone()
        if not row:
            raise PlanNotFoundError
        return SavedPlan.model_validate_json(row[0])

    def existing(self, owner: str, key: str, preview: str | None) -> SavedPlan | None:
        row = self._db.execute(
            """SELECT payload FROM purchase_plans WHERE owner=? AND (request_key=? OR preview=?)
               ORDER BY (request_key=?) DESC LIMIT 1""",
            (owner, key, preview, key),
        ).fetchone()
        return SavedPlan.model_validate_json(row[0]) if row else None

    def linked(self, run_id: str | None, approval_id: str | None) -> SavedPlan | None:
        row = self._db.execute(
            "SELECT plan_id FROM purchase_runs WHERE run_id=? OR approval_id=?",
            (run_id, approval_id),
        ).fetchone()
        return self.read(row[0]) if row else None

    def save(self, record: SavedPlan) -> None:
        plan_id = record.document.plan_id
        self._db.execute(
            """INSERT INTO purchase_plans (id, owner, request_key, preview, payload)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET payload=excluded.payload""",
            (
                plan_id,
                record.owner,
                record.request.idempotency_key,
                record.request.preview_id,
                record.model_dump_json(),
            ),
        )
        for state in record.executions.values():
            self._db.execute(
                """INSERT INTO purchase_runs (run_id, approval_id, plan_id)
                   VALUES (?, ?, ?) ON CONFLICT(run_id) DO NOTHING""",
                (state.run.run_id, state.approval.approval_id, plan_id),
            )

    def save_preview(self, preview_id: str, owner: str, preview: ProcurementV2Result) -> None:
        with self.transaction():
            self._db.execute(
                "INSERT INTO procurement_previews VALUES (?,?,?)",
                (preview_id, owner, _PREVIEW.dump_json(preview).decode()),
            )
            self._db.execute(
                """DELETE FROM procurement_previews WHERE rowid IN (
                SELECT rowid FROM procurement_previews WHERE owner=?
                ORDER BY rowid DESC LIMIT -1 OFFSET 128)""",
                (owner,),
            )

    def get_preview(self, preview_id: str, owner: str) -> ProcurementV2Result | None:
        with self.transaction():
            row = self._db.execute(
                "SELECT payload FROM procurement_previews WHERE preview_id=? AND owner=?",
                (preview_id, owner),
            ).fetchone()
            return _PREVIEW.validate_json(row[0]) if row else None


class PostgresPlanStore(_SupplierStore):
    def __init__(self, database_url: str) -> None:
        self._url = database_url
        self._active: ContextVar[psycopg.Connection[Row] | None] = ContextVar(
            "plan_connection", default=None
        )
        self._prepared: ContextVar[set[str]] = ContextVar("prepared_tables")
        self._supplier_table_ready = False
        self._handoff_table_ready = False

    def _ensure_handoff_table(self) -> None:
        if self._handoff_table_ready or "handoff" in self._prepared.get():
            return
        self._db.execute(_HANDOFF_TABLE)
        self._db.execute(
            "ALTER TABLE research_handoff_events ADD COLUMN IF NOT EXISTS "
            "product_payload TEXT NOT NULL DEFAULT ''"
        )
        self._prepared.get().add("handoff")

    def supplier_overrides(self) -> dict[str, SupplierRecord]:
        with self.transaction():
            if not self._supplier_table_ready and "supplier" not in self._prepared.get():
                self._db.execute(_SUPPLIER_TABLE)
                self._prepared.get().add("supplier")
            return super().supplier_overrides()

    @property
    def _db(self) -> psycopg.Connection[Row]:
        db = self._active.get()
        if db is None:
            raise RuntimeError("Missing purchase transaction")
        return db

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self._active.get() is not None:
            yield
            return
        db = open_postgres_connection(self._url)
        token = self._active.set(db)
        prepared: set[str] = set()
        schema_token = self._prepared.set(prepared)
        try:
            db.execute("SELECT pg_advisory_xact_lock(63782301, 10)")
            yield
            db.commit()
            # DDL remains provisional until the outer transaction has committed.
            if "handoff" in prepared:
                self._handoff_table_ready = True
            if "supplier" in prepared:
                self._supplier_table_ready = True
        except BaseException:
            db.rollback()
            raise
        finally:
            self._prepared.reset(schema_token)
            self._active.reset(token)
            db.close()

    def close(self) -> None:
        """Connections are owned by the outer transaction."""

    def import_stock(self, snapshot: Snapshot) -> None:
        with self.transaction():
            self._db.execute("DELETE FROM procurement_stock")
            self._write_stock(snapshot)

    def _write_stock(self, snapshot: Snapshot) -> None:
        multiple = len({p.store_name for p in snapshot.products}) > 1
        for index, item in enumerate(snapshot.products):
            self._db.execute(
                """INSERT INTO procurement_stock(sku,source,payload,sort_order)
                VALUES (%s,%s,%s::jsonb,%s)""",
                (_stock_key(item, multiple), snapshot.source, item.model_dump_json(), index),
            )

    def stock(self, *, require_existing: bool = False) -> Snapshot:
        with self.transaction():
            rows = self._db.execute(
                "SELECT source,payload::text FROM procurement_stock ORDER BY sort_order,sku"
            ).fetchall()
            if rows:
                return _snapshot([(source, payload) for source, payload in rows])
            if require_existing:
                raise ValueError("Empty inventory")
            sample = _sample_stock()
            self._write_stock(sample)
            return sample

    def save_preview(self, preview_id: str, owner: str, preview: ProcurementV2Result) -> None:
        with self.transaction():
            self._db.execute(
                """INSERT INTO procurement_previews(preview_id,owner,payload,created_at)
                VALUES (%s,%s,%s::jsonb,clock_timestamp())""",
                (preview_id, owner, _PREVIEW.dump_json(preview).decode()),
            )
            self._db.execute(
                """DELETE FROM procurement_previews WHERE preview_id IN (
                SELECT preview_id FROM procurement_previews WHERE owner=%s
                ORDER BY created_at DESC,preview_id DESC OFFSET 128)""",
                (owner,),
            )

    def get_preview(self, preview_id: str, owner: str) -> ProcurementV2Result | None:
        with self.transaction():
            row = self._db.execute(
                "SELECT payload::text FROM procurement_previews WHERE preview_id=%s AND owner=%s",
                (preview_id, owner),
            ).fetchone()
            return _PREVIEW.validate_json(row[0]) if row else None

    def all(self) -> list[SavedPlan]:
        with self.transaction():
            rows = self._db.execute(
                "SELECT payload::text FROM purchase_plans ORDER BY created_at DESC, id DESC"
            )
            return [SavedPlan.model_validate_json(row[0]) for row in rows]

    def open_lines(self) -> Iterator[PlanLine]:
        with self.transaction():
            rows = self._db.execute("""
                SELECT line.value::text
                FROM purchase_plans AS p,
                     jsonb_array_elements(p.payload->'document'->'lines') AS line
                WHERE p.payload->'document'->>'status'
                    IN ('pending_approval', 'approved', 'scheduled', 'partial')
                  AND line.value->>'status'
                    IN ('pending_approval', 'approved', 'scheduled')
            """)
            for row in rows:
                yield PlanLine.model_validate_json(row[0])

    def linked_runs(self) -> set[str]:
        with self.transaction():
            return {row[0] for row in self._db.execute("SELECT run_id FROM purchase_runs")}

    def save_standalone_execution(self, execution: Execution) -> None:
        with self.transaction():
            if execution.order is None and not execution.draft_only:
                # Attach an existing replenishment ticket to its first actual workflow.
                self._db.execute(
                    """UPDATE standalone_purchase_executions SET run_id=%s
                       WHERE run_id=%s AND approval_id=%s AND po_id IS NULL""",
                    (
                        execution.run.run_id,
                        f"draft:{execution.approval.approval_id}",
                        execution.approval.approval_id,
                    ),
                )
            cursor = self._db.execute(
                """INSERT INTO standalone_purchase_executions(run_id, approval_id, po_id, payload)
                   VALUES (%s,%s,%s,%s::jsonb)
                   ON CONFLICT(run_id) DO UPDATE SET payload=excluded.payload,
                       approval_id=excluded.approval_id, po_id=excluded.po_id,
                       updated_at=CURRENT_TIMESTAMP
                   WHERE (standalone_purchase_executions.approval_id=excluded.approval_id
                     AND (standalone_purchase_executions.po_id=excluded.po_id OR
                          (standalone_purchase_executions.po_id IS NULL
                           AND excluded.po_id IS NULL)))
                     OR (standalone_purchase_executions.po_id IS NULL AND excluded.po_id IS NOT NULL
                         AND standalone_purchase_executions.approval_id=%s
                         AND standalone_purchase_executions.approval_id<>excluded.approval_id)""",
                (
                    execution.run.run_id,
                    execution.approval.approval_id,
                    execution.order.po_id if execution.order else None,
                    execution.model_dump_json(),
                    execution.draft_approval.approval_id if execution.draft_approval else None,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("Standalone purchase identity changed")

    def standalone_executions(self) -> list[Execution]:
        with self.transaction():
            rows = self._db.execute("SELECT payload::text FROM standalone_purchase_executions")
            return [Execution.model_validate_json(row[0]) for row in rows]

    def last_approval_sequence(self) -> int:
        with self.transaction():
            # The local control plane issues approval-N and record-N together. Another
            # instance may have issued more approvals since the startup replay.
            row = self._db.execute(
                "SELECT MAX(CAST(substr(approval_id, length('approval-') + 1) AS INTEGER))"
                " FROM (SELECT approval_id FROM purchase_runs UNION ALL"
                " SELECT approval_id FROM standalone_purchase_executions) AS tickets"
            ).fetchone()
            assert row is not None
            return int(row[0] or 0)

    def read(self, plan_id: str) -> SavedPlan:
        with self.transaction():
            row = self._db.execute(
                "SELECT payload::text FROM purchase_plans WHERE id=%s", (plan_id,)
            ).fetchone()
            if not row:
                raise PlanNotFoundError
            return SavedPlan.model_validate_json(row[0])

    def existing(self, owner: str, key: str, preview: str | None) -> SavedPlan | None:
        with self.transaction():
            row = self._db.execute(
                """SELECT payload::text FROM purchase_plans
                   WHERE owner=%s AND (request_key=%s OR preview=%s)
                   ORDER BY (request_key=%s) DESC LIMIT 1""",
                (owner, key, preview, key),
            ).fetchone()
            return SavedPlan.model_validate_json(row[0]) if row else None

    def linked(self, run_id: str | None, approval_id: str | None) -> SavedPlan | None:
        with self.transaction():
            row = self._db.execute(
                "SELECT plan_id FROM purchase_runs WHERE run_id=%s OR approval_id=%s",
                (run_id, approval_id),
            ).fetchone()
            return self.read(row[0]) if row else None

    def save(self, record: SavedPlan) -> None:
        with self.transaction():
            plan_id = record.document.plan_id
            self._db.execute(
                """INSERT INTO purchase_plans (id, owner, request_key, preview, payload)
                   VALUES (%s, %s, %s, %s, %s::jsonb)
                   ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, updated_at=now()""",
                (
                    plan_id,
                    record.owner,
                    record.request.idempotency_key,
                    record.request.preview_id,
                    record.model_dump_json(),
                ),
            )
            for state in record.executions.values():
                linked = self._db.execute(
                    """INSERT INTO purchase_runs (run_id, approval_id, plan_id)
                       VALUES (%s, %s, %s)
                       ON CONFLICT(run_id) DO UPDATE SET plan_id=excluded.plan_id
                       WHERE purchase_runs.plan_id=excluded.plan_id
                         AND purchase_runs.approval_id=excluded.approval_id
                       RETURNING run_id""",
                    (state.run.run_id, state.approval.approval_id, plan_id),
                ).fetchone()
                if not linked:
                    raise ValueError("Purchase run conflict")
