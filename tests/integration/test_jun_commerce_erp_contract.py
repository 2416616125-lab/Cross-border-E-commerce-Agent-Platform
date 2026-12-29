import json
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
from pydantic import SecretStr

from jun_commerce.application.profit_reconciliation_service import ProfitReconciliationService
from jun_commerce.application.supply_chain_service import SupplyChainService
from jun_commerce.config import Settings
from jun_commerce.domain.shared.control_plane import (
    ApprovalState,
    PermissionDenied,
    PolicyOutcome,
    Role,
)
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain.purchase_order import (
    ERPReceipt,
    ERPReceiptStatus,
    PurchaseOrder,
    PurchaseOrderStatus,
)
from jun_commerce.infrastructure.erp import (
    ERP_ENDPOINTS,
    ERPAdapterError,
    ERPFinanceSnapshotAdapter,
    ERPStubAdapter,
    JunCommerceERPAdapter,
    build_erp_adapter,
    parse_exchange_rate,
    parse_money,
    validate_erp_base_url,
)
from jun_commerce.infrastructure.repositories.supply_chain_memory import (
    InMemoryPurchaseOrderRepository,
)
from jun_commerce.interfaces.api.deps import build_default_container

BASE = "https://erp.invalid/demo"
SECRET = "test-only-placeholder"


HISTORY = {
    "date": "2026-01-02",
    "source": "order_economics",
    "rate": "7",
    "base_currency": "USD",
    "quote_currency": "CNY",
    "evidence_status": "matched",
}
RESPONSES: dict[str, dict[str, object]] = {
    "/api/v1/me": {"code": 0, "data": {}},
    "/api/v1/dashboard": {
        "cards": {},
        "trend": [],
        "alerts": [],
        "generated_at": "2026-01-02T00:00:00Z",
    },
    "/api/v1/sales-report": {"metrics": [], "summary": {}},
    "/api/v1/ad-report": {"metrics": [], "summary": {}},
    "/api/v1/exchange-rates/history": {"items": [HISTORY]},
}


@dataclass
class Offline:
    status: int = 200
    reject_first_token: bool = False
    calls: list[tuple[str, str, dict[str, str], dict[str, object] | None]] = field(
        default_factory=list
    )
    tokens: int = 0
    response: dict[str, object] | None = None

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, object] | None,
        timeout: float,
    ) -> tuple[int, str]:
        self.calls.append((method, url, headers, body))
        if method == "POST":
            self.tokens += 1
            return 200, json.dumps(
                {
                    "code": 0,
                    "data": {
                        "access_token": f"test-token-{self.tokens}",
                        "expires_in": 30,
                        "refresh_token": "unused",
                    },
                }
            )
        if url.endswith("/health"):
            return 200, '{"status":"ok"}'
        if self.reject_first_token and self.tokens == 1:
            return 401, ""
        if self.status != 200:
            return self.status, f"Authorization {SECRET} test-token-{self.tokens}"
        if self.response is not None:
            return 200, json.dumps(self.response)
        path = url.removeprefix(BASE).partition("?")[0]
        if path in RESPONSES:
            return 200, json.dumps(RESPONSES[path])
        return 200, '{"items":[{"rate":7.1234567890123456789}]}'


def client(offline: Offline) -> JunCommerceERPAdapter:
    return JunCommerceERPAdapter(BASE + "/", "sample", SECRET, transport=offline)


def test_openapi_contract() -> None:
    path = Path(__file__).resolve().parents[2] / "docs" / "俊电商.json"
    if not path.exists():
        pytest.skip("Local ERP specification unavailable")
    spec = json.loads(path.read_text(encoding="utf-8"))
    declared = {
        (method.upper(), route)
        for route, operations in spec["paths"].items()
        for method in operations
    }
    assert len(ERP_ENDPOINTS) == len(declared) == 26
    assert set(ERP_ENDPOINTS.values()) == declared
    for route, sample in RESPONSES.items():
        content = spec["paths"][route]["get"]["responses"]["200"]["content"]
        fields = content["application/json"]["schema"]["properties"]
        assert sample.keys() <= fields.keys()
        if route.endswith("/history"):
            assert HISTORY.keys() <= fields["items"]["items"]["properties"].keys()


@pytest.mark.parametrize(
    ("name", "sample"),
    [(name, RESPONSES[path]) for name, (_, path) in ERP_ENDPOINTS.items() if path in RESPONSES],
)
def test_required_fields(name: str, sample: dict[str, object]) -> None:
    for missing in sample:
        response = {key: value for key, value in sample.items() if key != missing}
        with pytest.raises(ERPAdapterError):
            getattr(client(Offline(response=response)), name)()


@pytest.mark.parametrize("method", ["get_sales_report", "get_ad_report"])
def test_report_metric_items(method: str) -> None:
    for invalid in ({}, [{}], [1], [[], {}], [[], 1]):
        offline = Offline(response={"metrics": invalid, "summary": {}})
        with pytest.raises(ERPAdapterError):
            getattr(client(offline), method)()
    offline = Offline(response={"metrics": [[], [1, {}, None]], "summary": {}})
    assert getattr(client(offline), method)() == offline.response


@pytest.mark.parametrize("timestamp", ["", "   ", 1])
def test_invalid_dashboard_timestamp(timestamp: object) -> None:
    response = {**RESPONSES["/api/v1/dashboard"], "generated_at": timestamp}
    with pytest.raises(ERPAdapterError):
        client(Offline(response=response)).get_dashboard()


def test_history_fields() -> None:
    for missing in HISTORY:
        item = {key: value for key, value in HISTORY.items() if key != missing}
        with pytest.raises(ERPAdapterError):
            client(Offline(response={"items": [item]})).list_exchange_rate_history()
        with pytest.raises(ValueError):
            parse_exchange_rate(item)
        with pytest.raises(ValueError):
            parse_exchange_rate({**item, "fx_source": "ledger", "fx_date": HISTORY["date"]})
    fx = parse_exchange_rate(HISTORY)
    assert fx.fx_source == "order_economics"
    assert fx.fx_date.isoformat() == HISTORY["date"]
    assert fx.rate == Decimal("7")
    for key, value in (
        ("evidence_status", "missing"),
        ("evidence_status", "unmatched"),
        ("date", " "),
        ("source", " "),
        ("base_currency", "CNY"),
        ("quote_currency", "USD"),
    ):
        with pytest.raises(ValueError):
            parse_exchange_rate({**HISTORY, key: value})


def test_all_routes_and_token_cache() -> None:
    offline = Offline()
    adapter = client(offline)
    assert adapter.health() == {"status": "ok"}
    assert "Authorization" not in offline.calls[0][2]
    assert offline.tokens == 0
    assert adapter.authenticate() == "test-token-1"
    method, url, headers, body = offline.calls[-1]
    assert (method, url) == ("POST", BASE + "/api/auth-server/oauth/access-token")
    assert "Authorization" not in headers
    assert body == {"appId": "sample", "appSecret": SECRET}
    for name, (method, path) in ERP_ENDPOINTS.items():
        if name in {"health", "authenticate"}:
            continue
        result = getattr(adapter, name)()
        if path in RESPONSES:
            assert result == RESPONSES[path]
        else:
            assert result["items"] == [{"rate": Decimal("7.1234567890123456789")}]
            assert isinstance(result["items"][0]["rate"], Decimal)
        verb, url, headers, body = offline.calls[-1]
        assert (verb, url, body) == (method, BASE + path, None)
        assert headers["Authorization"] == "Bearer test-token-1"
    adapter.list_inventory(sku="A&B", limit=10)
    assert offline.calls[-1][1] == BASE + "/api/v1/inventory?sku=A%26B&limit=10"
    assert offline.tokens == 1


def test_refresh_and_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    offline = Offline(reject_first_token=True)
    adapter = client(offline)
    now = 1
    monkeypatch.setattr("jun_commerce.infrastructure.erp.jun_commerce_erp.monotonic", lambda: now)
    adapter.get_me()
    assert [call[2].get("Authorization") for call in offline.calls] == [
        None,
        "Bearer test-token-1",
        None,
        "Bearer test-token-2",
    ]
    now = 31
    assert adapter.authenticate() == "test-token-3"


@pytest.mark.parametrize(("status", "count"), [(400, 1), (403, 1), (401, 2), (429, 3), (500, 3)])
def test_bounded_errors(status: int, count: int) -> None:
    offline = Offline(status)
    adapter = client(offline)
    with pytest.raises(ERPAdapterError, match=str(status)) as error:
        adapter.list_sales_orders()
    assert sum(call[0] == "GET" for call in offline.calls) == count
    assert offline.tokens == (2 if status == 401 else 1)
    for sensitive in (SECRET, "test-token", "Authorization"):
        assert sensitive not in repr(adapter) + repr(error.value)


def test_exact_values() -> None:
    assert parse_money("1.005", "usd") == Money(101, "USD")
    with pytest.raises(ValueError):
        parse_money(1.005, "USD")
    payload = {"rate": "7", "fx_source": "ledger", "fx_date": "2026-01-02"}
    fx = parse_exchange_rate(payload)
    assert fx.rate == Decimal("7")
    assert (fx.base_currency, fx.quote_currency) == ("USD", "CNY")
    for key in payload:
        with pytest.raises(ValueError):
            parse_exchange_rate({k: v for k, v in payload.items() if k != key})
    reverse = parse_exchange_rate({**payload, "base_currency": "CNY", "quote_currency": "USD"})
    assert (reverse.base_currency, reverse.quote_currency) == ("CNY", "USD")
    with pytest.raises(ValueError):
        parse_exchange_rate({**payload, "base_currency": "CNY", "quote_currency": "CNY"})


def test_read_only_finance_snapshot() -> None:
    reader = Mock(spec_set=JunCommerceERPAdapter)
    common = {"order_no": "O", "store_id": "S", "currency": "EUR"}
    order = {
        **common,
        "business_date": HISTORY["date"],
        "as_of": HISTORY["date"],
        "sku_key": "K",
        "gross_sales": "10",
        "discount": "0",
        "refund": "0",
        "cogs_cny": {"amount": "7", "currency": "CNY"},
    }
    line = {**common, "period": "2026-01", "transaction_type": "sale", "record_id": "R"}
    reader.list_sales_orders.return_value = {"items": [order, common]}
    reader.list_accounts_receivable.return_value = {
        "items": [{**line, "expected_amount": "10", "actual_amount": "9"}]
    }
    reader.list_accounts_payable.return_value = {
        "items": [{**line, "record_id": "P", "transaction_type": "fee", "amount": "2"}]
    }
    reader.list_exchange_rate_history.return_value = {
        "items": [{**HISTORY, "base_currency": "EUR"}]
    }
    snapshot = ERPFinanceSnapshotAdapter(reader).load()
    (record,) = snapshot.by_order_no("O")
    assert snapshot.skipped_rows == 1
    assert snapshot.by_period("2026-01", "S") == (record,)
    assert record.ad_fee is record.cogs_local is None
    assert record.discount == Money(0, "EUR")
    assert record.cogs_cny == Money(700, "CNY")
    assert snapshot.by_pair(record.business_date, "EUR", "CNY").rate == 7
    assert snapshot.by_date(record.business_date) is None
    service = ProfitReconciliationService(snapshot, snapshot, snapshot)
    (bridge,) = service.compute_order_profit_bridge("O")
    assert bridge.cogs_converted == Money(100, "EUR")
    assert bridge.contribution_profit is None
    assert snapshot.expected_lines("2026-01", "S")[0].amount == Money(1000, "EUR")
    assert snapshot.actual_lines("2026-01", "other") == ()
    received, paid = snapshot.actual_lines("2026-01", "S")
    assert received.amount == Money(900, "EUR")
    assert paid.sign_semantics.value == "deduction"
    assert reader.mock_calls == [
        call.list_sales_orders(),
        call.list_accounts_receivable(),
        call.list_accounts_payable(),
        call.list_exchange_rate_history(),
    ]


def pending_order(
    service: SupplyChainService, key: str = "key", supplier: str = "supplier"
) -> PurchaseOrder:
    result = service.create_purchase_order(
        sku_key="sku",
        supplier_id=supplier,
        qty=1,
        unit_price=Money(100, "CNY"),
        idempotency_key=key,
        actor_role=Role.PLANNER,
    )
    assert result.po is not None
    return result.po


def test_local_receipt() -> None:
    offline = Offline(response={"items": [{"supplier_id": "supplier"}]})
    service = build_default_container().supply_chain_service
    plane = service.control_plane
    adapter = JunCommerceERPAdapter(
        BASE,
        "sample",
        SECRET,
        transport=offline,
        control_plane=plane,
        po_repositories=(service.po_repo,),
    )
    po = pending_order(service)
    decision = po.control_plane_decision
    assert decision is not None and decision.approval_id is not None
    attempted = replace(po, erp_submission_attempted=True)
    with pytest.raises(PermissionDenied):
        adapter.create_purchase_order(attempted)
    plane.approve_request(decision.approval_id, Role.APPROVER_MANAGER)
    with pytest.raises(PermissionDenied):
        client(offline).create_purchase_order(attempted)
    with pytest.raises(PermissionDenied):
        adapter.create_purchase_order(attempted)
    service.po_repo.save(attempted)
    with pytest.raises(PermissionDenied):
        adapter.create_purchase_order(attempted)
    assert not offline.calls and not adapter._orders
    service.erp_port = adapter
    done = service.execute_purchase_order(po.po_id, Role.PLANNER)
    receipt = done.erp_receipt
    assert receipt is not None and receipt.po_number
    assert receipt.status is ERPReceiptStatus.CONFIRMED
    calls = offline.calls.copy()
    for invalid in (
        po,
        replace(attempted, control_plane_decision=None),
        replace(attempted, control_plane_decision=replace(decision, outcome=PolicyOutcome.DENY)),
        replace(attempted, qty=600000, total=Money(60000000, "CNY")),
        replace(attempted, qty=2, unit_price=Money(50, "CNY")),
        replace(attempted, unit_price=Money(101, "CNY"), total=Money(101, "CNY")),
        replace(attempted, unit_price=Money(100, "USD"), total=Money(100, "USD")),
        replace(attempted, sku_key="other"),
        replace(attempted, supplier_id="other"),
        replace(attempted, po_id="other"),
        replace(attempted, idempotency_key="other"),
        replace(
            attempted,
            approval_id="fake",
            control_plane_decision=replace(decision, approval_id="fake"),
        ),
    ):
        with pytest.raises(PermissionDenied):
            adapter.create_purchase_order(invalid)
    with patch.object(service.po_repo, "get", return_value=None), pytest.raises(PermissionDenied):
        adapter.create_purchase_order(attempted)
    tampered = replace(attempted, supplier_id="other")
    with (
        patch.object(service.po_repo, "get", return_value=tampered),
        pytest.raises(PermissionDenied),
    ):
        adapter.create_purchase_order(tampered)
    assert adapter.create_purchase_order(attempted) is receipt
    assert offline.calls == calls
    assert [call[0] for call in offline.calls] == ["POST", "GET"]
    assert offline.calls[-1][1].partition("?")[0] == BASE + "/api/v1/suppliers"
    with pytest.raises(PermissionDenied):
        adapter.create_purchase_order(replace(attempted, qty=2, total=Money(200, "CNY")))


@pytest.mark.parametrize(
    ("item", "accepted"),
    [
        ({"id": 123}, False),
        ({"id": 123, "supplier_code": None}, False),
        ({"id": "123", "supplier_code": None}, False),
        ({"id": "123", "supplier_id": ""}, False),
        ({"id": "123", "code": " "}, False),
        ({"id": 123, "supplier_code": "OTHER"}, False),
        ({"id": "123", "code": "OTHER", "supplier_id": " "}, False),
        ({"id": 123, "supplier_id": 0}, False),
        ({"id": 999, "supplier_code": "123"}, True),
        ({"id": 999, "supplier_code": "OTHER", "code": 123}, False),
        ({"id": "123"}, True),
        ({"id": 999, "supplier_code": None, "code": "123"}, True),
        ({"id": 123, "code": None, "supplier_id": "  "}, False),
    ],
)
def test_supplier_identity_namespace(item: dict[str, object], accepted: bool) -> None:
    service = build_default_container().supply_chain_service
    po = pending_order(service, supplier="123")
    service.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    offline = Offline(response={"items": [item]})
    adapter = JunCommerceERPAdapter(
        BASE,
        "sample",
        SECRET,
        transport=offline,
        control_plane=service.control_plane,
        po_repositories=(service.po_repo,),
    )
    service.erp_port = adapter
    receipt = service.execute_purchase_order(po.po_id, Role.PLANNER).erp_receipt
    assert [call[0] for call in offline.calls] == ["POST", "GET"]
    assert receipt is not None
    if accepted:
        assert receipt.status is ERPReceiptStatus.CONFIRMED
        assert receipt.po_number == "LOCAL-PO-000001"
    else:
        assert receipt.status is ERPReceiptStatus.REJECTED
        assert receipt.message == "Unknown supplier"
        assert receipt.po_number is None
        assert adapter.snapshot_state() == (0, {})


@pytest.mark.parametrize("items", [[], [{"supplier_id": "other"}]])
@pytest.mark.parametrize("field", ["supplier_id", "code", "id", "supplier_code"])
def test_unknown_supplier_allows_retry(items: list[dict[str, str]], field: str) -> None:
    service = build_default_container().supply_chain_service
    po = pending_order(service)
    service.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    retry = replace(service, po_repo=InMemoryPurchaseOrderRepository())
    offline = Offline(response={"items": items})
    adapter = JunCommerceERPAdapter(
        BASE,
        "sample",
        SECRET,
        transport=offline,
        control_plane=service.control_plane,
        po_repositories=(service.po_repo, retry.po_repo),
    )
    service.erp_port = retry.erp_port = adapter
    failed = service.execute_purchase_order(po.po_id, Role.PLANNER)
    assert failed.status is PurchaseOrderStatus.FAILED
    rejected = failed.erp_receipt
    assert rejected is not None
    assert rejected.status is ERPReceiptStatus.REJECTED
    assert rejected.message == "Unknown supplier"
    assert rejected.po_number is None
    assert rejected.idempotency_key == po.idempotency_key
    assert not adapter._orders
    offline.response = {"items": [{field: po.supplier_id}]}
    new_po = pending_order(retry)
    retry.approve_purchase_order(new_po.po_id, Role.APPROVER_MANAGER)
    receipt = retry.execute_purchase_order(new_po.po_id, Role.PLANNER).erp_receipt
    assert receipt is not None
    assert receipt.status is ERPReceiptStatus.CONFIRMED
    assert receipt.po_number == "LOCAL-PO-000001"


def test_factory_and_container() -> None:
    settings = Settings.model_construct(llm_provider="stub")
    assert isinstance(build_erp_adapter(settings), ERPStubAdapter)
    assert build_default_container(settings).erp_client is None
    http = settings.model_copy(
        update={
            "erp_mode": "http",
            "erp_base_url": BASE,
            "erp_app_id": "sample",
            "erp_app_secret": SecretStr(SECRET),
        }
    )
    assert isinstance(build_erp_adapter(http), JunCommerceERPAdapter)
    container = build_default_container(http)
    adapter = container.erp_client
    assert isinstance(adapter, JunCommerceERPAdapter)
    assert adapter._control_plane is container.control_plane
    adapter._transport = Offline(response={"items": [{"supplier_code": "supplier"}]})
    service = container.supply_chain_service
    po = pending_order(service)
    service.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    attempted = replace(po, erp_submission_attempted=True)
    with pytest.raises(PermissionDenied):
        JunCommerceERPAdapter(
            BASE, "sample", SECRET, control_plane=container.control_plane, transport=Offline()
        ).create_purchase_order(attempted)
    assert service.erp_port is adapter
    assert container.supply_cases
    for name, scenario in container.supply_cases.items():
        peer = scenario.service
        assert peer.erp_port is adapter
        assert peer.po_repo is service.po_repo
        assert peer.control_plane is service.control_plane
        order = pending_order(peer, f"case-{name}")
        peer.approve_purchase_order(order.po_id, Role.APPROVER_MANAGER)
        result = peer.execute_purchase_order(order.po_id, Role.PLANNER)
        assert result.status is PurchaseOrderStatus.CONFIRMED
    done = service.execute_purchase_order(po.po_id, Role.PLANNER)
    assert done.status is PurchaseOrderStatus.CONFIRMED
    assert adapter.create_purchase_order(attempted) is done.erp_receipt
    for key in ("erp_base_url", "erp_app_id", "erp_app_secret"):
        with pytest.raises(ValueError):
            build_erp_adapter(http.model_copy(update={key: None}))


def test_recover_executed_after_confirmation_save_failure() -> None:
    service = build_default_container().supply_chain_service
    offline = Offline(response={"items": [{"id": "supplier"}]})
    repo = service.po_repo
    adapter = JunCommerceERPAdapter(
        BASE,
        "sample",
        SECRET,
        transport=offline,
        control_plane=service.control_plane,
        po_repositories=(repo,),
    )
    service.erp_port = adapter
    po = pending_order(service)
    assert po.approval_id
    service.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    save = repo.save

    def fail_confirmation(order: PurchaseOrder) -> None:
        if order.status is PurchaseOrderStatus.CONFIRMED:
            raise OSError("confirmation save failed")
        save(order)

    with patch.object(repo, "save", side_effect=fail_confirmation), pytest.raises(OSError):
        service.execute_purchase_order(po.po_id, Role.PLANNER)
    assert service.control_plane.get_approval(po.approval_id).state is ApprovalState.EXECUTED
    attempted = repo.get(po.po_id)
    assert attempted is not None
    assert attempted == replace(po, erp_submission_attempted=True)
    original, receipt = adapter._orders[po.idempotency_key]
    calls = offline.calls.copy()
    with patch.object(repo, "get", return_value=po), pytest.raises(PermissionDenied):
        adapter.create_purchase_order(attempted)
    with patch.dict(adapter._orders, clear=True), pytest.raises(PermissionDenied):
        service.execute_purchase_order(po.po_id, Role.PLANNER)
    bad = replace(receipt, status=ERPReceiptStatus.REJECTED, po_number=None)
    with (
        patch.dict(adapter._orders, {po.idempotency_key: (original, bad)}),
        pytest.raises(PermissionDenied),
    ):
        adapter.create_purchase_order(attempted)
    with patch.object(adapter, "list_suppliers") as lookup:
        recovered = service.execute_purchase_order(po.po_id, Role.PLANNER)
        lookup.assert_not_called()
    assert recovered.erp_receipt is receipt
    assert recovered.status is PurchaseOrderStatus.CONFIRMED
    assert repo.get(po.po_id) == recovered
    assert offline.calls == calls


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "http://erp.invalid",
        " https://erp.invalid",
        BASE + " ",
        BASE + "\n",
        BASE + "\x00",
        BASE + "\x7f",
        "https://user:pass@erp.invalid",
        "https://@erp.invalid",
        BASE + "?",
        BASE + "#",
        BASE + "?query",
        BASE + "#frag",
        "https:///demo",
        "https://erp.invalid:0",
        "https://erp.invalid:65536",
        "https://erp.invalid:bad",
        "https://[broken",
    ],
)
def test_invalid_base_never_echoes_input(raw: str) -> None:
    settings = Settings.model_construct(
        erp_mode="http", erp_base_url=raw, erp_app_id="sample", erp_app_secret=SecretStr(SECRET)
    )
    for build in (
        lambda: validate_erp_base_url(raw),
        lambda: JunCommerceERPAdapter(raw, "", ""),
        lambda: build_erp_adapter(settings),
    ):
        with pytest.raises(ValueError, match="^Invalid ERP base URL$"):
            build()


def test_url_prefix_and_credentials() -> None:
    assert validate_erp_base_url(BASE) == BASE
    assert validate_erp_base_url(BASE + "///") == BASE
    assert validate_erp_base_url("https://erp.invalid:443/") == "https://erp.invalid:443"
    offline = Offline()
    for app, secret in [("", ""), (" ", SECRET), ("sample", " ")]:
        with pytest.raises(ValueError, match="Missing ERP HTTP configuration"):
            JunCommerceERPAdapter(BASE, app, secret, transport=offline).authenticate()
    assert not offline.calls


@pytest.mark.parametrize("http", [True, False])
def test_restore_confirmation_and_sequence(http: bool) -> None:
    service = build_default_container().supply_chain_service
    offline = Offline(response={"items": [{"supplier_id": "supplier"}]})
    adapter = (
        JunCommerceERPAdapter(
            BASE,
            "sample",
            SECRET,
            control_plane=service.control_plane,
            po_repositories=(service.po_repo,),
            transport=offline,
        )
        if http
        else ERPStubAdapter(["supplier"])
    )
    service.erp_port = adapter
    prefix = "LOCAL-PO-" if http else "PO-2026-"
    receipt = ERPReceipt(prefix + "000009", ERPReceiptStatus.CONFIRMED, "saved", "old")
    order = replace(
        pending_order(service, "old"),
        status=PurchaseOrderStatus.CONFIRMED,
        erp_submission_attempted=True,
        erp_receipt=receipt,
    )
    with pytest.raises(ValueError, match="Read-only ERP adapter"):
        client(offline).restore_confirmation(order)
    empty = adapter.snapshot_state()
    for invalid in (
        replace(order, erp_submission_attempted=False),
        replace(order, status=PurchaseOrderStatus.PENDING_APPROVAL, erp_receipt=None),
        replace(order, erp_receipt=replace(receipt, po_number=prefix + "0000")),
    ):
        with pytest.raises(ValueError):
            adapter.restore_confirmation(invalid)
    assert adapter.snapshot_state() == empty
    adapter.restore_confirmation(order)
    saved = adapter.snapshot_state()
    adapter.restore_confirmation(order)
    for conflict in (
        replace(order, supplier_id="different"),
        replace(order, erp_receipt=replace(receipt, message="changed")),
    ):
        with pytest.raises(ValueError, match="Conflicting ERP confirmation"):
            adapter.restore_confirmation(conflict)
    with pytest.raises(ValueError, match="Duplicate ERP confirmation number"):
        adapter.restore_confirmation(
            replace(
                order,
                idempotency_key="other",
                erp_receipt=replace(receipt, idempotency_key="other"),
            )
        )
    assert adapter.snapshot_state() == saved
    assert not offline.calls
    adapter.restore_state(empty)
    assert adapter.snapshot_state() == (0, {})
    adapter.restore_state(saved)
    po = pending_order(service, "new")
    service.approve_purchase_order(po.po_id, Role.APPROVER_MANAGER)
    result = service.execute_purchase_order(po.po_id, Role.PLANNER)
    assert result.erp_receipt and result.erp_receipt.po_number == (
        "LOCAL-PO-000010" if http else "PO-2026-0010"
    )
    assert saved[0] == 9 and len(saved[1]) == 1
