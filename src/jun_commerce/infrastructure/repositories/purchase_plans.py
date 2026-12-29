"""Transactional local storage for plan documents and their resumable PO checkpoints."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from jun_commerce.application.purchase_plans import PlanLine, PlanNotFoundError, SavedPlan
from jun_commerce.infrastructure.erp.procurement_snapshot import Product, Snapshot


def _sample_stock() -> Snapshot:
    path = Path(__file__).resolve().parents[4] / "data/golden/supply_chain/erp_stock.json"
    return Snapshot.model_validate_json(path.read_bytes())


class SQLitePlanStore:
    def __init__(self, path: str) -> None:
        if path != ":memory:":
            target = Path(path)
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(target, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        self._lock = Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS procurement_stock (
              sku TEXT PRIMARY KEY,
              source TEXT NOT NULL,
              payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS purchase_plans (
              id TEXT PRIMARY KEY,
              owner TEXT NOT NULL,
              request_key TEXT NOT NULL,
              preview TEXT UNIQUE,
              payload TEXT NOT NULL,
              UNIQUE(owner, request_key)
            );
            CREATE TABLE IF NOT EXISTS purchase_runs (
              run_id TEXT PRIMARY KEY,
              approval_id TEXT UNIQUE NOT NULL,
              plan_id TEXT NOT NULL REFERENCES purchase_plans(id)
            );
        """)

    def import_stock(self, snapshot: Snapshot) -> None:
        """A refresh replaces only the inventory snapshot, never plans, approvals or receipts."""
        with self.transaction():
            self._db.execute("DELETE FROM procurement_stock")
            self._write_stock(snapshot)

    def _write_stock(self, snapshot: Snapshot) -> None:
        self._db.executemany(
            "INSERT INTO procurement_stock (sku,source,payload) VALUES (?,?,?)",
            ((item.sku, snapshot.source, item.model_dump_json()) for item in snapshot.products),
        )

    def stock(self) -> Snapshot:
        with self.transaction():
            rows = self._db.execute(
                "SELECT source,payload FROM procurement_stock ORDER BY rowid"
            ).fetchall()
            if not rows:
                sample = _sample_stock()
                self._write_stock(sample)
                return sample
            products = [Product.model_validate_json(payload) for _, payload in rows]
            # Only restore omitted evidence on exact matches to the bundled demo.
            # An operator's data and explicit non-approval must survive a reload.
            if all(source == "模拟 ERP" for source, _ in rows):
                legacy = [
                    (p.sku, q)
                    for p in products
                    for q in p.offers
                    if "compliance" not in q.model_fields_set
                ]
                if legacy:
                    reference = {
                        (p.sku, q.supplier_code): q
                        for p in _sample_stock().products
                        for q in p.offers
                    }
                    for sku, offer in legacy:
                        saved = reference.get((sku, offer.supplier_code))
                        if saved and offer == saved.model_copy(update={"compliance": None}):
                            offer.compliance = saved.compliance
            return Snapshot(source=rows[0][0], products=products)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock, self._db:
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

    def last_approval_sequence(self) -> int:
        # The local control plane issues approval-N and record-N together. Another
        # instance may have issued more approvals since the startup replay.
        row = self._db.execute(
            "SELECT MAX(CAST(substr(approval_id, length('approval-') + 1) AS INTEGER))"
            " FROM purchase_runs"
        ).fetchone()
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
