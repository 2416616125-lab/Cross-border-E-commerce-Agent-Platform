"""Read-only mapping of sales returns to store-scoped refund facts."""

import re
from typing import Protocol

from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.domain.service_compliance.refund_evidence import RefundEvidence
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.currencies import CURRENCY_CODES
from jun_commerce.domain.shared.money import Money

from .jun_commerce_erp import ERPAdapterError, parse_money


class _SalesReturnsReader(Protocol):
    def list_sales_returns(self, **params: object) -> dict[str, object]: ...


def _money(field: object, currency: str) -> Money | None:
    if not isinstance(field, dict) or field.get("currency") != currency:
        raise ValueError("Invalid refund currency")
    raw = field.get("amount")
    if raw is None:
        return None
    if not isinstance(raw, str) or not re.fullmatch(r"[0-9]+\.[0-9]{2}", raw):
        raise ValueError("Invalid refund amount")
    return parse_money(raw, currency)


def _unique_return(page: object, number: str) -> dict[str, object] | None:
    # ERP keyword searches can be fuzzy. An incomplete page cannot establish uniqueness.
    if not isinstance(page, dict):
        return None
    rows = page.get("items")
    total, limit, offset = page.get("total"), page.get("limit"), page.get("offset")
    if (
        not isinstance(rows, list)
        or type(total) is not int
        or type(limit) is not int
        or type(offset) is not int
        or offset != 0
        or total != len(rows)
        or total > limit
    ):
        return None
    match: dict[str, object] | None = None
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("return_no"), str):
            return None
        if row["return_no"] == number:
            if match is not None:
                return None
            match = row
    return match


class ERPRefundEvidenceAdapter:
    def __init__(self, client: _SalesReturnsReader, *, store_name: str) -> None:
        if not store_name.strip() or not store_name.isprintable():
            raise ValueError("A store scope is required")
        self._client = client
        self._store = store_name

    def lookup(self, *, order_no: str, return_no: str, actor_role: Role) -> RefundEvidence | None:
        if (
            (actor_role is not Role.CS_AGENT and actor_role is not Role.ADMIN)
            or not order_no.strip()
            or not order_no.isprintable()
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,99}", return_no)
            or not analyze_privacy(return_no).original_export_allowed
        ):
            return None
        try:
            page = self._client.list_sales_returns(q=return_no, offset=0, limit=100)
            row = _unique_return(page, return_no)
            if row is None or row.get("local_only") is not False:
                return None
            view, currency, state = row.get("refund_view"), row.get("currency"), row.get("state")
            if (
                not isinstance(view, dict)
                or view.get("order_sn") != order_no
                or view.get("store_name") != self._store
                or not isinstance(currency, str)
                or currency not in CURRENCY_CODES
                or not isinstance(state, str)
                or state not in ("draft", "authorized", "received", "refunded", "cancelled")
            ):
                return None
            status, reference = view.get("evidence_status"), row.get("refund_reference")
            if status not in ("not_refunded", "matched", "missing", "mismatch"):
                return None
            return RefundEvidence(
                order_no=order_no,
                return_no=return_no,
                store_name=self._store,
                state=state,
                evidence_status=status,
                refund_reference=reference if isinstance(reference, str) else None,
                requested=_money(view.get("requested"), currency),
                authorized=_money(view.get("authorized"), currency),
                actual=_money(view.get("actual"), currency),
            )
        except (ERPAdapterError, ValueError, OSError):
            return None
