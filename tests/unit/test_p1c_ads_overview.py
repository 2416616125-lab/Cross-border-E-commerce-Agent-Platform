from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from fastapi import FastAPI

from jun_commerce.application.operations.advertising import AdScope, ad_report
from jun_commerce.application.operations.followup import EvidenceChangedError, advance, make_task
from jun_commerce.application.operations.overview import portfolio_summary
from jun_commerce.domain.shared.accounts import Account, AccountType, FeatureCode
from jun_commerce.domain.shared.control_plane import (
    ActionType,
    ApprovalState,
    ControlPlane,
    PermissionDenied,
    PolicyRegistry,
    PolicyVersion,
    Role,
    approver_name,
)
from jun_commerce.domain.supply_chain import PurchaseOrderStatus
from jun_commerce.domain.supply_chain.models import (
    InTransitShipment,
    InventorySnapshot,
    SalesWindow,
)
from jun_commerce.infrastructure.erp import ERPAdTrafficRepository, JunCommerceERPAdapter
from jun_commerce.interfaces.api import deps
from jun_commerce.interfaces.api import operations as api

SKU = "TEE-WH-M"
OWNERS = ["owner"]
PLAN = dict(
    note="下调竞价",
    variable="bid_change",
    metric="获客成本",
    cap="500.00",
    stop="成本超标",
    rollback="恢复原价",
)


@pytest.fixture
def shop(monkeypatch):
    monkeypatch.delenv("JUN_COMMERCE_OPERATIONS_FILE", raising=False)
    return next(s for s in api.read_stores()[1] if s.store_id == "US-DEMO")


def account(role=None):
    now = datetime.now(UTC)
    name = role.value if role else "owner"
    return Account(
        name,
        name,
        name,
        AccountType.BUSINESS,
        "",
        True,
        frozenset(
            {FeatureCode.ADS_OPERATE, FeatureCode.MANAGEMENT_VIEW, FeatureCode.APPROVAL_DECIDE}
        ),
        now,
        now,
        frozenset({role}) if role else frozenset(),
    )


def control(multi=False):
    registry = PolicyRegistry()
    registry.register(
        PolicyVersion(
            "ads", Decimal("1"), Decimal("10") if multi else Decimal("500000"), currency="USD"
        )
    )
    return ControlPlane(registry)


def create(shop, live=None):
    fields = dict(
        store_id=shop.store_id,
        sku=SKU,
        campaign="campaign-A",
        currency="USD",
        window=7,
        start=shop.default.start.isoformat(),
        end=shop.default.end.isoformat(),
        owner="owner",
        due="2027-01-04",
        goal="降低成本",
        term="white t shirt",
        request_id="test",
        group="campaign",
    )
    return make_task(shop, "owner", fields, OWNERS, live) | {"version": 1}


def act(shop, task, plane, action, role=None, live=None, **fields):
    body = PLAN | dict(action=action) | fields
    return advance(shop, task, body, account(role), OWNERS, plane, shop.as_of, live)


def test_live_priority_fallback_and_change(shop):
    static = shop.ads.plans[SKU]
    live = replace(static, inventory=1000)
    assert create(shop, lambda _: None)["baseline"]["stock"]["source"] == "static_plan"
    task = create(shop, {SKU: live})
    stock = task["baseline"]["stock"]
    assert (stock["source"], stock["available"], stock["risk"]) == (
        "supply_chain_live",
        1000,
        "low",
    )
    plane = control()
    pending = act(shop, task, plane, "submit", live=lambda _: live)
    assert pending["plan"]["stock_degraded"] is False
    with pytest.raises(EvidenceChangedError):
        act(shop, pending, plane, "approve", Role.APPROVER_MANAGER)
    assert plane.get_approval(pending["plan"]["approval_id"]).state == ApprovalState.PENDING
    bare = replace(shop, ads=replace(shop.ads, plans={}))
    assert create(bare, {SKU: live})["baseline"]["stock"] == stock
    with pytest.raises(EvidenceChangedError):
        act(bare, task, plane, "submit")
    with pytest.raises(EvidenceChangedError):
        act(bare, create(bare), plane, "submit", live={SKU: live})


@pytest.mark.parametrize("variable", ["pause_target", "negative_keyword", "budget_change"])
def test_no_inventory_safe_preview_submission_and_manual_execution(shop, variable):
    shop = replace(shop, ads=replace(shop.ads, plans={}))
    task = create(shop)
    assert (
        task["baseline"]["stock_note"]
        == "暂无采购计划与实时库存数据，仅支持止损/降预算安全降级建议。"
    )
    plane = control()
    cap = str(Decimal(min(task["baseline"]["spend"] - 1, 50000)) / 100)
    preview = act(shop, task, plane, "preview", variable=variable, cap=cap)
    assert preview["plan"]["approval_id"] is None and len(plane.ledger) == 0
    with pytest.raises(ValueError):
        act(shop, task, plane, "submit", cap="5000")
    pending = act(shop, task, plane, "submit", variable=variable, cap=cap)
    plan = pending["plan"]
    assert plan["stock_degraded"] is True
    assert plan["stock_basis_note"] == "缺少采购计划与实时库存数据，按止损安全降级放行"
    assert plan["approvers"] == ["运营经理"]
    key = plan["approval_id"]
    (record,) = plane.ledger.query()
    assert record.action_type == ActionType.AD_ADJUSTMENT and record.approval_id == key
    with pytest.raises(PermissionDenied):
        plane.approve_request(key, Role.APPROVER_MANAGER)
    with pytest.raises(PermissionDenied):
        act(shop, pending, plane, "approve", Role.APPROVER_FINANCE)
    with pytest.raises(ValueError):
        act(shop, pending, plane, "execute", reference="early")
    approved = act(shop, pending, plane, "approve", Role.APPROVER_MANAGER)
    assert (
        approved["approver"] == "运营经理"
        and plane.get_approval(key).state == ApprovalState.APPROVED
    )
    with pytest.raises(ValueError):
        act(shop, approved, plane, "execute")
    result = act(shop, approved, plane, "execute", reference="manual")
    assert result["external_write"] is False and result["status"] == "observing"
    assert plane.get_approval(key).state == ApprovalState.EXECUTED
    with pytest.raises(PermissionDenied):
        act(shop, approved, plane, "execute", reference="duplicate")


def test_multi_approval_restart_and_rejection(shop):
    assert approver_name(Role.APPROVER_MANAGER) == "采购经理"
    pending = act(shop, create(shop), control(True), "submit")
    assert pending["plan"]["approvers"] == ["运营经理", "财务", "负责人"]
    plane = control(True)
    first = act(shop, pending, plane, "approve", Role.APPROVER_MANAGER)
    assert first["status"] == "pending" and first["plan"]["approved_by"] == ["运营经理"]
    with pytest.raises(PermissionDenied):
        act(shop, first, plane, "approve", Role.APPROVER_MANAGER)
    final_plane = control(True)
    second = act(shop, first, final_plane, "approve", Role.APPROVER_FINANCE)
    final = act(shop, second, final_plane, "approve", Role.APPROVER_DIRECTOR)
    assert final["status"] == "approved"
    assert final["plan"]["approved_by"] == ["运营经理", "财务", "负责人"]
    restarted = control(True)
    act(shop, final, restarted, "execute", reference="manual")
    assert restarted.get_approval(final["plan"]["approval_id"]).state == ApprovalState.EXECUTED
    restored = control(True)
    rejected = act(shop, first, restored, "reject", Role.APPROVER_FINANCE)
    assert rejected["status"] == "rejected"
    assert restored.get_approval(first["plan"]["approval_id"]).rejected_by == "财务"


def test_read_only_erp_exact_amounts_and_scope(shop):
    erp = Mock(spec=JunCommerceERPAdapter)
    row = dict(
        fact_id="a",
        business_date=shop.default.start.isoformat(),
        store_id=shop.store_id,
        campaign_id="c",
        sku=SKU,
        currency="USD",
        attribution_window_days=7,
        impressions=100,
        clicks=8,
        attributed_orders=2,
        spend="1.23",
        attributed_sales=Decimal("45.67"),
    )
    erp.list_ad_traffic.return_value = {"items": [row]}
    repo = ERPAdTrafficRepository(erp, allowed_store_ids=frozenset({shop.store_id}))
    for source, store in ((ERPAdTrafficRepository(erp), shop.store_id), (repo, "private")):
        with pytest.raises(PermissionDenied, match="Unauthorized store for ERP ad traffic"):
            source.list_facts(store)
    assert erp.mock_calls == []
    (fact,) = repo.list_facts(shop.store_id, start_date=shop.default.start, sku=SKU)
    assert (fact.spend_cents, fact.attributed_sales_cents) == (123, 4567)
    assert erp.mock_calls == [
        call.list_ad_traffic(store_id=shop.store_id, start_date=row["business_date"], sku=SKU)
    ]
    for invalid in (
        dict(currency=""),
        dict(clicks=True),
        dict(spend="1.001"),
        dict(spend=1.0),
        dict(store_id="private"),
        dict(attribution_window_days=0),
        dict(business_date="bad"),
        dict(spend_cents=100),
        dict(attributed_orders=-1),
    ):
        erp.list_ad_traffic.return_value = {"items": [row | invalid]}
        with pytest.raises(ValueError):
            repo.list_facts(shop.store_id)
    assert all(item[0] == "list_ad_traffic" for item in erp.mock_calls)


def test_portfolio_weights_windows_and_missing_sources(shop):
    template = replace(shop.ads.facts[0], business_date=shop.default.start)
    facts = tuple(
        replace(
            template,
            fact_id=str(i),
            currency=c,
            attribution_window_days=w,
            spend_cents=cost,
            attributed_sales_cents=sales,
        )
        for i, (c, w, cost, sales) in enumerate(
            [("USD", 7, 100, 100), ("USD", 7, 200, 900), ("USD", 14, 0, 100), ("EUR", 7, 100, 0)]
        )
    )
    shop = replace(shop, ads=replace(shop.ads, facts=facts))
    args = dict(
        histories={},
        tasks={shop.store_id: [{"status": "pending"}, {"status": "observing"}]},
        supply={shop.store_id: {"active_drafts": 1}},
    )
    summary = portfolio_summary([shop], shop.default, **args)
    assert (
        summary["research"]
        == summary["service"]
        == {"status": "not_connected", "note": "数据源未接入"}
    )
    (entry,) = summary["stores"]
    assert entry["profit"] == 190000 and entry["net"] == 1100000
    assert entry["pending_approvals"] == entry["pending_reviews"] == 1
    groups = {(g["currency"], g["window"]): g for g in entry["ads"]}
    assert len(groups) == 3
    assert groups["USD", 7]["acos"] == "30.00%" and groups["USD", 7]["roas"] == "3.33"
    assert groups["USD", 14]["roas"] is None and groups["EUR", 7]["acos"] is None
    connected = portfolio_summary([shop], shop.default, **args, research_summary={"count": 0})
    assert connected["research"] == {"count": 0}


def test_management_authorized_stores_and_read_only_supply(shop, monkeypatch):
    visible = replace(shop, access=("owner",))
    hidden = replace(shop, store_id="private", access=("other",))
    monkeypatch.setattr(api, "read_stores", lambda: (False, [visible, hidden]))
    service = Mock()
    service.checkpoint_repo = None
    service.inventory_repo.get_inventory.side_effect = lambda sku, day: (
        InventorySnapshot(2, 3) if sku == SKU else None
    )
    service.sales_repo.get_sales_windows.return_value = [SalesWindow(7, 70)]
    eta = shop.as_of + timedelta(days=3)
    service.in_transit_repo.list_in_transit.return_value = [
        InTransitShipment("confirmed", 20, eta, True),
        InTransitShipment("excluded", 90, eta, False),
    ]
    service.po_repo.get_by_idempotency_key.side_effect = lambda key: (
        SimpleNamespace(sku_key=SKU, status=PurchaseOrderStatus.PENDING_APPROVAL)
        if key == "po"
        else None
    )
    service.draft_repo.get_by_idempotency_key.return_value = SimpleNamespace(sku_key=SKU)
    cases = {
        key: SimpleNamespace(
            sku=SKU, key=key, as_of=shop.as_of, service=service, store_name=visible.store_id
        )
        for key in ("po", "draft")
    }
    container = SimpleNamespace(supply_cases=cases, supply_chain_service=service)
    live = api._live_inventory(container, visible, [visible, hidden])
    row = ad_report(
        visible, AdScope(shop.default, "USD", 7, SKU), finance=True, live_inventory=live
    )["rows"][0]
    assert row["stock"]["available"] == 5 and row["stock"]["incoming"] == 20
    db = Mock()
    db.history.return_value = {}
    app = FastAPI()
    api.bind_operations(app, lambda: container, lambda: db)
    endpoint = next(r.endpoint for r in app.routes if r.path == api.BASE + "management")
    request = SimpleNamespace(state=SimpleNamespace(account=account()))
    query = api.OverviewQuery(
        store_id=shop.store_id, start=shop.default.start, end=shop.default.end
    )
    result = endpoint(request, query)
    (entry,) = result["business_summary"]["stores"]
    assert entry["store_id"] == shop.store_id
    assert entry["supply_chain"] == dict(active_drafts=1, pending_pos=1, high_risk_skus=1)
    with pytest.raises(PermissionDenied):
        endpoint(request, query.model_copy(update={"store_id": "private"}))
    assert all(args.args[0] == shop.store_id for args in db.history.call_args_list)
    db.append.assert_not_called()
    service.erp_port.create_purchase_order.assert_not_called()
    service.draft_repo.save.assert_not_called()
    service.po_repo.save.assert_not_called()


@pytest.mark.parametrize("action", ["preview", "submit"])
@pytest.mark.parametrize(
    "variable,delta", [("bid_change", -1), ("budget_change", 0), ("budget_change", 1)]
)
def test_missing_inventory_requires_verifiable_loss_reduction(shop, action, variable, delta):
    shop = replace(shop, ads=replace(shop.ads, plans={}))
    task = create(shop)
    plane = control()
    cap = str(Decimal(task["baseline"]["spend"] + delta) / 100)
    with pytest.raises(
        ValueError, match="missing inventory only allows verifiable stop-loss actions"
    ):
        act(shop, task, plane, action, variable=variable, cap=cap)
    assert not plane._approvals and not plane._task_approvals and not plane.ledger.query()


def task_endpoint(shop, monkeypatch, plane, db):
    monkeypatch.setattr(api, "_scoped_shop", lambda *args: (shop, [shop]))
    monkeypatch.setattr(api, "_live_inventory", lambda *args: None)
    monkeypatch.setattr(api, "_owners", lambda *args: OWNERS)
    monkeypatch.setattr(api, "_today", lambda: shop.as_of)
    app = FastAPI()
    container = SimpleNamespace(control_plane=plane)
    api.bind_operations(app, lambda: container, lambda: db)
    return next(r.endpoint for r in app.routes if r.path == api.BASE + "task-action")


@pytest.mark.parametrize("failure", [api.ChangedError, RuntimeError])
def test_append_failure_rolls_back_new_and_existing_approval(shop, monkeypatch, failure):
    plane, db = control(), Mock()
    endpoint = task_endpoint(shop, monkeypatch, plane, db)
    task = create(shop)
    db.history.return_value = {task["key"]: [task]}
    db.append.side_effect = failure
    request = SimpleNamespace(state=SimpleNamespace(account=account()))
    body = api.TaskAction(
        store_id=shop.store_id, key=task["key"], version=1, action="submit", **PLAN
    )
    with pytest.raises(failure):
        endpoint(request, body)
    db.append.assert_called_once()
    assert not plane._approvals and not plane._task_approvals
    assert not plane.ledger.query() and plane.ledger.next_sequence == 1

    pending = act(shop, task, plane, "submit") | {"version": 2}
    db.history.return_value = {task["key"]: [task, pending]}
    request.state.account = account(Role.APPROVER_MANAGER)
    body = body.model_copy(update={"action": "approve", "version": 2})
    key = pending["plan"]["approval_id"]
    before = plane.get_approval(key)
    records = plane.ledger.query()
    with pytest.raises(failure):
        endpoint(request, body)
    assert db.append.call_count == 2
    assert plane.get_approval(key) == before and plane._task_approvals == {key}
    assert plane.ledger.query() == records and plane.ledger.next_sequence == 2
    db.append.side_effect = lambda *args: args[-1] | {"version": 3}
    assert endpoint(request, body)["status"] == "approved"


def test_same_revision_only_submits_once(shop, monkeypatch):
    plane, db = control(), Mock()
    endpoint = task_endpoint(shop, monkeypatch, plane, db)
    task = create(shop)
    history = [task]
    db.history.side_effect = lambda *args: {task["key"]: history.copy()}

    def append(*args):
        history.append(args[-1] | {"version": 2})
        return history[-1]

    db.append.side_effect = append
    request = SimpleNamespace(state=SimpleNamespace(account=account()))
    body = api.TaskAction(
        store_id=shop.store_id, key=task["key"], version=1, action="submit", **PLAN
    )

    start = Barrier(2)

    def submit():
        start.wait(timeout=5)
        try:
            return endpoint(request, body)["status"]
        except api.ChangedError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [workers.submit(submit) for _ in range(2)]
        assert sorted(f.result() for f in results) == ["conflict", "pending"]
    db.append.assert_called_once()
    assert len(plane.ledger) == len(plane._approvals) == len(plane._task_approvals) == 1


def test_restart_replays_one_matching_ad_record(shop):
    original = control()
    pending = act(shop, create(shop), original, "submit")
    (record,) = original.ledger.query()
    plane = control()
    approved = act(shop, pending, plane, "approve", Role.APPROVER_MANAGER)
    act(shop, approved, plane, "execute", reference="manual")
    (restored,) = plane.ledger.query(action_type=ActionType.AD_ADJUSTMENT)
    assert restored == record
    invalid = pending | {"plan": pending["plan"] | {"outcome": "deny"}}
    fresh = control()
    with pytest.raises(PermissionDenied):
        act(shop, invalid, fresh, "approve", Role.APPROVER_MANAGER)
    assert not fresh.ledger.query()


def test_legacy_manager_can_decide_and_owner_can_register_execution(shop):
    pending = act(shop, create(shop), control(), "submit")
    plan = pending["plan"]
    for key in ("approval_id", "outcome", "idempotency_key", "decided_at"):
        plan.pop(key)
    plan["approvers"] = ["采购经理"]
    with pytest.raises(PermissionDenied):
        act(shop, pending, control(), "approve", Role.APPROVER_FINANCE)
    rejected = act(shop, pending, control(), "reject", Role.APPROVER_MANAGER)
    assert rejected["status"] == "rejected" and rejected["approver"] == "采购经理"
    approved = act(shop, pending, control(), "approve", Role.APPROVER_MANAGER)
    assert approved["plan"]["approved_by"] == ["采购经理"]
    plane = control()
    result = act(shop, approved, plane, "execute", reference="manual")
    assert result["status"] == "observing"
    assert plane.get_approval(plan["id"]).state == ApprovalState.EXECUTED
    (record,) = plane.ledger.query()
    assert record.approval_id == record.idempotency_key == plan["id"]


@pytest.mark.parametrize("configured", [None, "", "   ", " US-DEMO "])
def test_http_store_scope_is_explicit(configured):
    erp = Mock(spec=JunCommerceERPAdapter)
    erp.list_ad_traffic.return_value = {"items": []}
    settings = SimpleNamespace(erp_mode="http", service_store_name=configured)
    repo = deps._ad_traffic_repository(erp, settings)
    with pytest.raises(PermissionDenied):
        repo.list_facts("private")
    if (configured or "").strip():
        assert repo.list_facts("US-DEMO") == ()
        erp.list_ad_traffic.assert_called_once_with(store_id="US-DEMO")
    else:
        with pytest.raises(PermissionDenied):
            repo.list_facts("US-DEMO")
        erp.list_ad_traffic.assert_not_called()


@pytest.mark.parametrize("match", ["store_id", "name", "unmatched", "ambiguous", "default"])
def test_live_stock_and_summary_are_store_scoped(shop, match):
    def scenario(name, qty, key):
        service = Mock()
        service.inventory_repo.get_inventory.return_value = InventorySnapshot(qty, 0)
        service.sales_repo.get_sales_windows.return_value = [SalesWindow(7, 70)]
        service.in_transit_repo.list_in_transit.return_value = []
        return SimpleNamespace(store_name=name, sku=SKU, key=key, service=service, as_of=shop.as_of)

    local = scenario(getattr(shop, match, match), 0, "local")
    other = scenario("B", 1000, "other")
    cases = {"local": local, "other": other}
    if match == "ambiguous":
        local.store_name = shop.name
        cases["alias"] = scenario(shop.store_id, 50, "alias")
    service = Mock()
    service.checkpoint_repo.list_all.return_value = [
        SimpleNamespace(sku_key=SKU, idempotency_key="other")
    ]
    service.po_repo.get_by_idempotency_key.return_value = SimpleNamespace(
        sku_key=SKU, status=PurchaseOrderStatus.PENDING_APPROVAL
    )
    container = SimpleNamespace(supply_cases=cases, supply_chain_service=service)
    read = api._live_inventory(container, shop, [shop])
    plan = read(SKU)
    matched = match in ("store_id", "name")
    if matched:
        assert plan is not None and plan.inventory == 0
    else:
        assert plan is None
    summary = api._supply_summary(container, shop, read, [shop])
    assert summary["pending_pos"] == int(matched)
    other.service.inventory_repo.get_inventory.assert_not_called()
    service.inventory_repo.get_inventory.assert_not_called()


@pytest.mark.parametrize(
    ("a_name", "b_name", "label", "expected"),
    [
        ("B", "ShopB", "B", (None, 1000)),
        ("Shared", "Shared", "Shared", (None, None)),
        ("ShopA", "ShopB", "default", (None, None)),
        ("ShopA", "ShopB", "ShopA", (1000, None)),
    ],
)
def test_global_inventory_ownership(shop, a_name, b_name, label, expected):
    shops = [replace(shop, store_id="A", name=a_name), replace(shop, store_id="B", name=b_name)]
    service = Mock()
    service.inventory_repo.get_inventory.return_value = InventorySnapshot(1000, 0)
    service.sales_repo.get_sales_windows.return_value = [SalesWindow(7, 70)]
    service.in_transit_repo.list_in_transit.return_value = []
    case = SimpleNamespace(store_name=label, sku=SKU, service=service, as_of=shop.as_of)
    container = SimpleNamespace(supply_cases={"only": case})
    for target, qty in zip(shops, expected, strict=True):
        plan = api._live_inventory(container, target, shops)(SKU)
        assert (plan.inventory if plan else None) == qty
    if label == "default":
        service.inventory_repo.get_inventory.assert_not_called()
        assert api._live_inventory(container, shops[0], shops[:1])(SKU).inventory == 1000
