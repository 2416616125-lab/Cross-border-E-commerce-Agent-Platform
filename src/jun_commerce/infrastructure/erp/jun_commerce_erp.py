"""Read-only Jun Commerce API v5.1.0 with local simulated PO receipts."""

import json
import re
from collections.abc import Callable, Mapping
from datetime import date
from decimal import Decimal, InvalidOperation
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from jun_commerce.config import Settings
from jun_commerce.domain.shared.control_plane import (
    ActionType,
    ApprovalState,
    ControlPlane,
    PermissionDenied,
    PolicyOutcome,
)
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain.ports import ERPPort, PurchaseOrderRepository
from jun_commerce.domain.supply_chain.purchase_order import (
    ERPReceipt,
    ERPReceiptStatus,
    PurchaseOrder,
    PurchaseOrderStatus,
)

from .stub import ERPStubAdapter, _confirmation

_CODE_FIELDS = ("supplier_code", "supplier_id", "code")

Transport = Callable[[str, str, dict[str, str], dict[str, object] | None, float], tuple[int, str]]
ERP_ENDPOINTS: dict[str, tuple[str, str]] = {
    "health": ("GET", "/api/health"),
    "authenticate": ("POST", "/api/auth-server/oauth/access-token"),
    "get_me": ("GET", "/api/v1/me"),
    "list_inventory": ("GET", "/api/v1/inventory"),
    "list_stock_balances": ("GET", "/api/v1/stock/balances"),
    "list_stock_transfers": ("GET", "/api/v1/stock/transfers"),
    "list_products": ("GET", "/api/v1/products"),
    "list_suppliers": ("GET", "/api/v1/suppliers"),
    "list_supplier_quotes": ("GET", "/api/v1/supplier-quotes"),
    "list_replenishment": ("GET", "/api/v1/replenishment"),
    "list_sales_orders": ("GET", "/api/v1/sales-orders"),
    "get_sales_report": ("GET", "/api/v1/sales-report"),
    "get_dashboard": ("GET", "/api/v1/dashboard"),
    "list_shipments": ("GET", "/api/v1/shipments"),
    "list_purchase_orders": ("GET", "/api/v1/purchase-orders"),
    "list_approvals": ("GET", "/api/v1/approvals"),
    "list_audit_logs": ("GET", "/api/v1/audit-logs"),
    "list_exchange_rates": ("GET", "/api/v1/exchange-rates"),
    "list_exchange_rate_history": ("GET", "/api/v1/exchange-rates/history"),
    "list_commercial_invoices": ("GET", "/api/v1/commercial-invoices"),
    "list_accounts_receivable": ("GET", "/api/v1/accounts-receivable"),
    "list_accounts_payable": ("GET", "/api/v1/accounts-payable"),
    "list_ad_traffic": ("GET", "/api/v1/ad-traffic"),
    "get_ad_report": ("GET", "/api/v1/ad-report"),
    "list_sales_returns": ("GET", "/api/v1/sales-returns"),
    "list_inventory_aging": ("GET", "/api/v1/inventory-aging"),
}


_RESPONSE_FIELDS: dict[str, dict[str, type]] = {
    "get_me": {"code": int, "data": dict},
    "get_dashboard": {"cards": dict, "trend": list, "alerts": list, "generated_at": str},
    "list_suppliers": {"items": list},
    "get_sales_report": {"metrics": list, "summary": dict},
    "get_ad_report": {"metrics": list, "summary": dict},
    "list_exchange_rate_history": {"items": list},
}
_HISTORY_FIELDS = {"date", "source", "rate", "base_currency", "quote_currency", "evidence_status"}


class ERPAdapterError(Exception):
    """Public errors never include request or response data."""


def validate_erp_base_url(raw: str) -> str:
    if not isinstance(raw, str) or not raw or re.search(r"[\s\x00-\x1f\x7f]", raw):
        raise ValueError("Invalid ERP base URL")
    if "?" in raw or "#" in raw:
        raise ValueError("Invalid ERP base URL")
    try:
        parts = urlsplit(raw)
        if (
            parts.scheme == "https"
            and parts.hostname
            and parts.username is None
            and parts.password is None
            and not parts.query
            and not parts.fragment
            and parts.port != 0
        ):
            return raw.rstrip("/")
    except ValueError:
        pass
    raise ValueError("Invalid ERP base URL")


def _decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, str | int | Decimal):
        raise ValueError("Expected exact decimal value")
    try:
        return Decimal(value)
    except InvalidOperation:
        raise ValueError("Invalid decimal") from None


def parse_money(amount: object, currency: str) -> Money:
    return Money.from_decimal(_decimal(amount), currency)


def parse_exchange_rate(payload: Mapping[str, object]) -> ExchangeRate:
    base = payload.get("base_currency", "USD")
    quote = payload.get("quote_currency", "CNY")
    if not isinstance(base, str) or not isinstance(quote, str):
        raise ValueError("Invalid exchange rate currencies")
    if payload.keys() - {"base_currency", "quote_currency"} == {"fx_source", "fx_date", "rate"}:
        source, day = payload["fx_source"], payload["fx_date"]
    else:
        if not _HISTORY_FIELDS.issubset(payload):
            raise ValueError("Incomplete exchange rate history")
        if payload["evidence_status"] != "matched":
            raise ValueError("Unmatched exchange rate evidence")
        source, day = payload["source"], payload["date"]
    if not isinstance(source, str) or not source.strip() or not isinstance(day, str):
        raise ValueError("Missing fx_source or fx_date")
    return ExchangeRate(
        _decimal(payload["rate"]), date.fromisoformat(day), source.strip(), base, quote
    )


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def _transport(
    method: str, url: str, headers: dict[str, str], body: dict[str, object] | None, timeout: float
) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except HTTPError as exc:
        exc.close()
        return exc.code, ""


def _order_terms(po: PurchaseOrder) -> tuple[object, ...]:
    return (
        po.po_id,
        po.approval_id,
        po.idempotency_key,
        po.sku_key,
        po.supplier_id,
        po.qty,
        po.unit_price.cents,
        po.unit_price.currency,
        po.total.cents,
        po.total.currency,
        po.control_plane_decision,
    )


class JunCommerceERPAdapter:
    def __init__(
        self,
        base_url: str,
        app_id: str,
        app_secret: str,
        *,
        control_plane: ControlPlane | None = None,
        po_repositories: tuple[PurchaseOrderRepository, ...] = (),
        transport: Transport | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._control_plane = control_plane
        self._po_repositories = po_repositories
        self._base_url = validate_erp_base_url(base_url)
        self._app_id = app_id
        self._app_secret = app_secret
        self._transport = transport or _transport
        self._timeout = timeout
        self._token = ""
        self._expires = 0.0
        self._auth_lock = Lock()
        self._po_lock = Lock()
        self._sequence: int = 0
        self._orders: dict[str, tuple[PurchaseOrder, ERPReceipt]] = {}

    def __repr__(self) -> str:
        return "JunCommerceERPAdapter()"

    def authenticate(self) -> str:
        if (
            not self._app_id
            or not self._app_id.strip()
            or not self._app_secret
            or not self._app_secret.strip()
        ):
            raise ValueError("Missing ERP HTTP configuration")
        with self._auth_lock:
            now = monotonic()
            if self._token and now < self._expires:
                return self._token
            result = self._request(
                "authenticate", body={"appId": self._app_id, "appSecret": self._app_secret}
            )
            data = result.get("data")
            if not isinstance(data, dict):
                raise ERPAdapterError("Invalid authentication response")
            token = data.get("access_token")
            ttl = data.get("expires_in")
            if not isinstance(token, str) or not token.strip() or type(ttl) is not int or ttl <= 0:
                raise ERPAdapterError("Invalid token or expiry")
            self._token = token
            self._expires = now + ttl
            return token

    def _request(
        self,
        name: str,
        query: Mapping[str, object] | None = None,
        *,
        body: dict[str, object] | None = None,
    ) -> dict[str, object]:
        method, path = ERP_ENDPOINTS[name]
        url = self._base_url + path
        if query:
            url += "?" + urlencode(query, doseq=True)
        protected = name not in {"health", "authenticate"}
        refreshed = False
        retries = 0
        while True:
            headers = {"Accept": "application/json"}
            if body is not None:
                headers["Content-Type"] = "application/json"
            if protected:
                token = self.authenticate()
                headers["Authorization"] = "Bearer " + token
            try:
                status, raw = self._transport(method, url, headers, body, self._timeout)
            except Exception:
                raise ERPAdapterError("ERP transport failed") from None
            if status == 401 and protected:
                with self._auth_lock:
                    if self._token == token:
                        self._token = ""
                if not refreshed:
                    refreshed = True
                    continue
            if (status == 429 or 500 <= status < 600) and retries < 2:
                retries += 1
                sleep(0.1 * retries)
                continue
            if status != 200:
                raise ERPAdapterError(f"ERP HTTP {status}")
            try:
                result = json.loads(raw, parse_float=Decimal)
            except (ValueError, InvalidOperation, RecursionError):
                raise ERPAdapterError("Invalid ERP JSON") from None
            if not isinstance(result, dict) or result.get("code", 0) != 0:
                raise ERPAdapterError("Invalid ERP response or business failure")
            for field, expected in _RESPONSE_FIELDS.get(name, {}).items():
                if type(result.get(field)) is not expected:
                    raise ERPAdapterError("Invalid ERP response field")
            if name == "get_dashboard" and not result["generated_at"].strip():
                raise ERPAdapterError("Empty dashboard timestamp")
            if name in {"get_sales_report", "get_ad_report"} and any(
                type(metric) is not list for metric in result["metrics"]
            ):
                raise ERPAdapterError("Invalid report metric")
            if name == "list_exchange_rate_history" and any(
                not isinstance(item, dict) or not _HISTORY_FIELDS.issubset(item)
                for item in result["items"]
            ):
                raise ERPAdapterError("Invalid exchange rate history item")
            return result

    def health(self) -> dict[str, object]:
        return self._request("health")

    def get_me(self) -> dict[str, object]:
        return self._request("get_me")

    def list_inventory(self, **params: object) -> dict[str, object]:
        return self._request("list_inventory", params)

    def list_stock_balances(self, **params: object) -> dict[str, object]:
        return self._request("list_stock_balances", params)

    def list_stock_transfers(self, **params: object) -> dict[str, object]:
        return self._request("list_stock_transfers", params)

    def list_products(self, **params: object) -> dict[str, object]:
        return self._request("list_products", params)

    def list_suppliers(self, **params: object) -> dict[str, object]:
        return self._request("list_suppliers", params)

    def list_supplier_quotes(self, **params: object) -> dict[str, object]:
        return self._request("list_supplier_quotes", params)

    def list_replenishment(self, **params: object) -> dict[str, object]:
        return self._request("list_replenishment", params)

    def list_sales_orders(self, **params: object) -> dict[str, object]:
        return self._request("list_sales_orders", params)

    def get_sales_report(self, **params: object) -> dict[str, object]:
        return self._request("get_sales_report", params)

    def get_dashboard(self) -> dict[str, object]:
        return self._request("get_dashboard")

    def list_shipments(self, **params: object) -> dict[str, object]:
        return self._request("list_shipments", params)

    def list_purchase_orders(self, **params: object) -> dict[str, object]:
        return self._request("list_purchase_orders", params)

    def list_approvals(self, **params: object) -> dict[str, object]:
        return self._request("list_approvals", params)

    def list_audit_logs(self, **params: object) -> dict[str, object]:
        return self._request("list_audit_logs", params)

    def list_exchange_rates(self, **params: object) -> dict[str, object]:
        return self._request("list_exchange_rates", params)

    def list_exchange_rate_history(self, **params: object) -> dict[str, object]:
        return self._request("list_exchange_rate_history", params)

    def list_commercial_invoices(self, **params: object) -> dict[str, object]:
        return self._request("list_commercial_invoices", params)

    def list_accounts_receivable(self, **params: object) -> dict[str, object]:
        return self._request("list_accounts_receivable", params)

    def list_accounts_payable(self, **params: object) -> dict[str, object]:
        return self._request("list_accounts_payable", params)

    def list_ad_traffic(self, **params: object) -> dict[str, object]:
        return self._request("list_ad_traffic", params)

    def get_ad_report(self, **params: object) -> dict[str, object]:
        return self._request("get_ad_report", params)

    def list_sales_returns(self, **params: object) -> dict[str, object]:
        return self._request("list_sales_returns", params)

    def list_inventory_aging(self, **params: object) -> dict[str, object]:
        return self._request("list_inventory_aging", params)

    def _supplier_exists(self, supplier_id: str) -> bool:
        offset = 0
        while True:
            page = self.list_suppliers(limit=200, offset=offset)
            items = page["items"]
            if not isinstance(items, list):
                raise ERPAdapterError("Invalid supplier list")
            for item in items:
                if not isinstance(item, dict):
                    continue
                fields = _CODE_FIELDS if any(key in item for key in _CODE_FIELDS) else ("id",)
                for field in fields:
                    value = item.get(field)
                    if isinstance(value, str) and value.strip() and value == supplier_id:
                        return True
            offset += len(items)
            total = page.get("total")
            if not items or type(total) is not int or offset >= total:
                return False

    def owns_receipt_number(self, po_number: str) -> bool:
        return (
            isinstance(po_number, str)
            and re.fullmatch(r"LOCAL-PO-0*[1-9][0-9]*", po_number) is not None
        )

    def restore_confirmation(self, order: PurchaseOrder) -> None:
        if self._control_plane is None or not self._po_repositories:
            raise ValueError("Read-only ERP adapter cannot restore PO confirmations")
        receipt, seq = _confirmation(order, self.owns_receipt_number)
        key = order.idempotency_key
        with self._po_lock:
            existing = self._orders.get(key)
            if existing is not None:
                if _order_terms(existing[0]) == _order_terms(order) and existing[1] == receipt:
                    return
                raise ValueError("Conflicting ERP confirmation")
            if any(saved.po_number == receipt.po_number for _, saved in self._orders.values()):
                raise ValueError("Duplicate ERP confirmation number")
            self._orders[key] = (order, receipt)
            self._sequence = max(self._sequence, seq)

    def snapshot_state(self) -> tuple[int, dict[str, tuple[PurchaseOrder, ERPReceipt]]]:
        with self._po_lock:
            return self._sequence, self._orders.copy()

    def restore_state(
        self, snapshot: tuple[int, dict[str, tuple[PurchaseOrder, ERPReceipt]]]
    ) -> None:
        with self._po_lock:
            self._sequence, self._orders = snapshot[0], snapshot[1].copy()

    def create_purchase_order(self, po: PurchaseOrder) -> ERPReceipt:
        """Simulate only the submission marked by the control plane. No remote write."""
        with self._po_lock:
            return self._submit_locked(po)

    def _submit_locked(self, po: PurchaseOrder) -> ERPReceipt:
        key = po.idempotency_key
        if not key.strip():
            raise ValueError("Missing idempotency key")
        plane = self._control_plane
        decision = po.control_plane_decision
        approval_id = po.approval_id
        # The PO stays pending until ERP confirms. Approval lives on the control plane.
        if (
            plane is None
            or po.status is not PurchaseOrderStatus.PENDING_APPROVAL
            or po.erp_submission_attempted is not True
            or not approval_id
            or not approval_id.strip()
            or decision is None
            or decision.approval_id != approval_id
            or decision.outcome not in (PolicyOutcome.APPROVAL, PolicyOutcome.MULTI_APPROVAL)
        ):
            raise PermissionDenied("Expected authorized PO submission")
        try:
            approval = plane.get_approval(approval_id)
        except KeyError:
            raise PermissionDenied("Unknown PO approval") from None
        # The approval retains only the intent ID. The service persists the original
        # terms under that ID and the repository rejects changes to those terms.
        stored = next(
            (order for repo in self._po_repositories if (order := repo.get(po.po_id)) is not None),
            None,
        )
        if (
            approval.state not in (ApprovalState.APPROVED, ApprovalState.EXECUTED)
            or approval.approval_id != approval_id
            or approval.intent_id != po.po_id
            or stored is None
            or stored.erp_submission_attempted is not True
            or _order_terms(stored) != _order_terms(po)
            or approval.required_approvers != decision.required_approvers
            or not any(
                record.approval_id == approval_id
                and record.idempotency_key == key
                and record.policy_version == decision.policy_version
                and record.outcome is decision.outcome
                and record.risk_level is decision.risk_level
                for record in plane.ledger.query(
                    action_type=ActionType.PURCHASE_ORDER, object_ref=po.po_id
                )
            )
        ):
            raise PermissionDenied("PO approval missing or mismatched")
        existing = self._orders.get(key)
        if existing is not None:
            original, receipt = existing
            if (
                _order_terms(original) != _order_terms(po)
                or not isinstance(receipt, ERPReceipt)
                or receipt.status is not ERPReceiptStatus.CONFIRMED
                or receipt.idempotency_key != key
                or not isinstance(receipt.po_number, str)
                or not receipt.po_number.strip()
            ):
                raise PermissionDenied("Mismatched PO or invalid ERP confirmation")
            return receipt
        if (
            approval.state is not ApprovalState.APPROVED
            or not approval.execution_locked
            or stored.status is not PurchaseOrderStatus.PENDING_APPROVAL
        ):
            raise PermissionDenied("Active PO execution required for new ERP confirmation")
        if not self._supplier_exists(po.supplier_id):
            return ERPReceipt(None, ERPReceiptStatus.REJECTED, "Unknown supplier", key)
        self._sequence += 1
        receipt = ERPReceipt(
            f"LOCAL-PO-{self._sequence:06d}",
            ERPReceiptStatus.CONFIRMED,
            "Local simulation only",
            key,
        )
        self._orders[key] = (po, receipt)
        return receipt


def build_erp_adapter(
    settings: Settings,
    *,
    control_plane: ControlPlane | None = None,
    po_repositories: tuple[PurchaseOrderRepository, ...] = (),
) -> ERPPort | JunCommerceERPAdapter:
    if settings.erp_mode == "stub":
        return ERPStubAdapter(valid_suppliers=())
    url = validate_erp_base_url(settings.erp_base_url or "")
    app_id = settings.erp_app_id
    secret = settings.erp_app_secret
    if not app_id or not app_id.strip() or not secret or not secret.get_secret_value().strip():
        raise ValueError("Missing ERP HTTP configuration")
    return JunCommerceERPAdapter(
        url,
        app_id,
        secret.get_secret_value(),
        control_plane=control_plane,
        po_repositories=po_repositories,
    )
