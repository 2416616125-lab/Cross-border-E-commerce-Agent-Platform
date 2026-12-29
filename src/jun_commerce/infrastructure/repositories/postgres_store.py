"""Tuple-row psycopg repositories. Caller owns transaction boundaries and connection lifetime."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, LiteralString, Protocol

from pydantic import TypeAdapter

from jun_commerce.domain.service_compliance.models import RMARecord, RMAStage
from jun_commerce.domain.shared.control_plane import ActionLedgerRecord, Role
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain.models import ReplenishmentDraft
from jun_commerce.domain.supply_chain.purchase_order import (
    PurchaseOrder,
    PurchaseOrderConflictError,
    PurchaseOrderStateError,
    PurchaseOrderStatus,
)

if TYPE_CHECKING:
    import psycopg

Row = tuple[Any, ...]


class SqlCursor(Protocol):
    def fetchone(self) -> Row | None: ...
    def fetchall(self) -> list[Row]: ...


class SqlConnection(Protocol):
    def execute(self, query: LiteralString, params: tuple[object, ...], /) -> SqlCursor: ...


def open_postgres_connection(database_url: str) -> psycopg.Connection[Row]:
    try:
        import psycopg

        if database_url.strip():
            return psycopg.connect(database_url, connect_timeout=5)
    except Exception:
        pass
    raise RuntimeError("PostgreSQL connection unavailable")


_DRAFT: TypeAdapter[ReplenishmentDraft] = TypeAdapter(ReplenishmentDraft)
_ORDER: TypeAdapter[PurchaseOrder] = TypeAdapter(PurchaseOrder)
_RECORD: TypeAdapter[ActionLedgerRecord] = TypeAdapter(ActionLedgerRecord)


class _Repository:
    def __init__(self, connection: SqlConnection) -> None:
        self.connection = connection


class PostgresDraftRepository(_Repository):
    def get_by_idempotency_key(self, idempotency_key: str) -> ReplenishmentDraft | None:
        row = self.connection.execute(
            "SELECT payload_json FROM supply_chain_drafts WHERE idempotency_key = %s",
            (idempotency_key,),
        ).fetchone()
        return _DRAFT.validate_python(row[0]) if row else None

    def save(self, draft: ReplenishmentDraft) -> None:
        inserted = self.connection.execute(
            """INSERT INTO supply_chain_drafts
            (idempotency_key, sku_key, as_of, recommended_qty, payload_json)
            VALUES (%s,%s,%s,%s,%s::jsonb)
            ON CONFLICT (idempotency_key) DO NOTHING RETURNING idempotency_key""",
            (
                draft.idempotency_key,
                draft.sku_key,
                draft.as_of,
                draft.suggested_qty,
                _DRAFT.dump_json(draft).decode(),
            ),
        ).fetchone()
        if not inserted:
            previous = self.get_by_idempotency_key(draft.idempotency_key)
            if not previous or not previous.matches(
                draft.sku_key, draft.suggested_qty, draft.cargo_value
            ):
                raise ValueError("Draft key already in use")


class PostgresPurchaseOrderRepository(_Repository):
    def get(self, po_id: str) -> PurchaseOrder | None:
        row = self.connection.execute(
            "SELECT payload_json FROM purchase_orders WHERE po_id = %s", (po_id,)
        ).fetchone()
        return _ORDER.validate_python(row[0]) if row else None

    def get_by_idempotency_key(self, idempotency_key: str) -> PurchaseOrder | None:
        row = self.connection.execute(
            "SELECT payload_json FROM purchase_orders WHERE idempotency_key = %s",
            (idempotency_key,),
        ).fetchone()
        return _ORDER.validate_python(row[0]) if row else None

    def save(self, po: PurchaseOrder) -> None:
        payload = _ORDER.dump_json(po).decode()
        if self.connection.execute(
            """INSERT INTO purchase_orders
            (po_id,idempotency_key,supplier_id,status,payload_json)
            VALUES (%s,%s,%s,%s,%s::jsonb) ON CONFLICT DO NOTHING RETURNING po_id""",
            (po.po_id, po.idempotency_key, po.supplier_id, po.status.value, payload),
        ).fetchone():
            return
        previous = self.get(po.po_id)
        if (
            not previous
            or previous.idempotency_key != po.idempotency_key
            or previous.approval_id != po.approval_id
            or previous.control_plane_decision != po.control_plane_decision
            or not previous.matches(po.sku_key, po.supplier_id, po.qty, po.unit_price)
        ):
            raise PurchaseOrderConflictError("Order details changed")
        if previous == po:
            return
        if previous.status is not PurchaseOrderStatus.PENDING_APPROVAL or (
            previous.erp_submission_attempted and not po.erp_submission_attempted
        ):
            raise PurchaseOrderStateError("Cannot revert order state")
        # Compare the snapshot too, so a concurrent ERP submission cannot be overwritten.
        if not self.connection.execute(
            """UPDATE purchase_orders SET status=%s, payload_json=%s::jsonb
            WHERE po_id=%s AND payload_json=%s::jsonb RETURNING po_id""",
            (po.status.value, payload, po.po_id, _ORDER.dump_json(previous).decode()),
        ).fetchone():
            raise PurchaseOrderConflictError("Concurrent purchase order update")


_RMA_COLUMNS: LiteralString = """rma_id,order_no,return_no,stage,sku,requested_qty,received_qty,
restock_qty,refund_amount_cents,refund_currency,refund_executed,ticket_closed,inspection_record"""


def _rma(row: Row) -> RMARecord:
    amount = Money(row[8], row[9]) if row[8] is not None else None
    return RMARecord(
        row[0],
        row[1],
        row[2],
        RMAStage(row[3]),
        row[4],
        row[5],
        row[6],
        row[7],
        amount,
        row[10],
        row[11],
        row[12],
    )


def rma_values(record: RMARecord) -> tuple[object, ...]:
    amount = record.refund_amount
    return (
        record.rma_id,
        record.order_no,
        record.return_no,
        record.stage.value,
        record.sku,
        record.requested_qty,
        record.received_qty,
        record.restock_qty,
        amount.cents if amount is not None else None,
        amount.currency if amount is not None else None,
        record.refund_executed,
        record.ticket_closed,
        record.inspection_record,
    )


class PostgresRMARepository(_Repository):
    def __init__(self, connection: SqlConnection, owner: str | None = None):
        super().__init__(connection)
        self.owner = owner

    def add(self, record: RMARecord) -> None:
        if self.owner is None:
            self.connection.execute(
                "INSERT INTO rma_records ("
                + _RMA_COLUMNS
                + ") VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                rma_values(record),
            )
        else:
            self.connection.execute(
                "INSERT INTO rma_records ("
                + _RMA_COLUMNS
                + ",owner) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (*rma_values(record), self.owner),
            )

    def list_by_order(self, order_no: str) -> tuple[RMARecord, ...]:
        query: LiteralString = "SELECT " + _RMA_COLUMNS + " FROM rma_records WHERE order_no = %s"
        if self.owner is not None:
            query += " AND owner = %s"
        rows = self.connection.execute(
            query + " ORDER BY rma_id",
            (order_no,) if self.owner is None else (order_no, self.owner),
        ).fetchall()
        return tuple(map(_rma, rows))

    def list_all(self) -> tuple[RMARecord, ...]:
        query: LiteralString = "SELECT " + _RMA_COLUMNS + " FROM rma_records"
        if self.owner is not None:
            query += " WHERE owner = %s"
        rows = self.connection.execute(
            query + " ORDER BY rma_id", () if self.owner is None else (self.owner,)
        ).fetchall()
        return tuple(map(_rma, rows))


class PostgresLedgerStore(_Repository):
    def append(self, record: ActionLedgerRecord, *, actor_role: Role | None = None) -> None:
        self.connection.execute(
            """INSERT INTO control_plane_ledger
            (entry_id,policy_version,action_type,decision,actor_role,payload_json,created_at)
            VALUES (%s,%s,%s,%s,%s,%s::jsonb,COALESCE(%s,now()))""",
            (
                record.record_id,
                record.policy_version,
                record.action_type.value,
                record.outcome.value,
                actor_role.value if actor_role else None,
                _RECORD.dump_json(record).decode(),
                record.created_at,
            ),
        )

    def query(self, *, policy_version: str | None = None) -> list[ActionLedgerRecord]:
        rows = self.connection.execute(
            """SELECT payload_json FROM control_plane_ledger
            WHERE %s::text IS NULL OR policy_version = %s ORDER BY created_at, entry_id""",
            (policy_version, policy_version),
        ).fetchall()
        return [_RECORD.validate_python(row[0]) for row in rows]
