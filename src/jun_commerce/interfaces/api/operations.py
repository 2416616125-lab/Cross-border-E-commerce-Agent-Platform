"""Authenticated workbench projections and workflow commands."""

import os
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date
from decimal import Decimal
from functools import cache
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, Field

from jun_commerce.application.operations.advertising import AdScope, ad_report, inventory_horizon
from jun_commerce.application.operations.followup import (
    EvidenceChangedError,
    advance,
    make_task,
    visible,
)
from jun_commerce.application.operations.overview import inbox, management_report, portfolio_summary
from jun_commerce.application.operations.reporting import (
    ComputedLine,
    Period,
    ProductPlan,
    Row,
    Shop,
    profit_report,
)
from jun_commerce.application.operations.statements import (
    month_snapshot,
    monthly_basis,
    parse_evidence_import,
    statement_report,
    update_issue,
)
from jun_commerce.application.profit_reconciliation_service import select_hypotheses
from jun_commerce.application.service_cases import canonical_rma_effect_key
from jun_commerce.config import AccountSettings
from jun_commerce.domain.ads_operations import BusinessModel
from jun_commerce.domain.ads_operations.p2_operations import SearchTermReviewPolicy
from jun_commerce.domain.profit_reconciliation import (
    DiscrepancyItem,
    EvidenceBackedHypothesisPack,
    FeeDisputeInput,
    GroundedFinancialExplanation,
    RefundCostReversalInput,
    RefundCostReversalResult,
    RefundDisposalType,
    build_discrepancy_table,
    build_evidence_backed_hypotheses,
    compute_multi_sku_contribution,
    compute_profit_bridge,
    evaluate_refund_cost_reversal,
    match_reconciliation_lines,
    rank_discrepancies,
    render_deterministic_financial_explanation,
    sanitize_unverified_causal_claims,
    summarize_four_calibers,
    verify_financial_explanation_grounding,
)
from jun_commerce.domain.profit_reconciliation.p1_analysis import (
    CostReversalDecision,
    SensitivityFactor,
    run_single_factor_sensitivity,
)
from jun_commerce.domain.service_compliance import filter_applicable_rules
from jun_commerce.domain.service_compliance.models import RMARecord, RMAStage
from jun_commerce.domain.shared import LLMMessage, LLMPort, Money
from jun_commerce.domain.shared.accounts import Account, FeatureCode, has_feature, require_feature
from jun_commerce.domain.shared.control_plane import PermissionDenied, Role
from jun_commerce.domain.supply_chain import PurchaseOrderStatus
from jun_commerce.domain.supply_chain.replenishment import select_daily_avg
from jun_commerce.infrastructure.repositories.operations import (
    ChangedError,
    OperationsJournal,
    OperationsStore,
    PostgresOperationsJournal,
)

from . import schemas as s
from .deps import AppContainer, SupplyScenario
from .operations_source import dataset_namespace, read_stores
from .service_runtime import knowledge_rules

BASE = "/api/v1/operations/"
POLICIES = {
    ("POST", BASE + action): "operations"
    for action in (
        "catalog",
        "profit",
        "explain",
        "hypotheses",
        "trial",
        "refund",
        "statements",
        "resolve",
        "evidence/import",
        "evidence/list",
        "search-policy/get",
        "search-policy/upsert",
        "month",
        "fee",
        "ads",
        "tasks",
        "task-action",
        "create-task",
        "management",
        "inbox",
    )
}


class StoreQuery(s.RequestModel):
    store_id: s.Text


class DateQuery(StoreQuery):
    start: date
    end: date

    def period(self, shop: Shop) -> Period:
        if (self.end - self.start).days >= 366 or not shop.covered(Period(self.start, self.end)):
            raise ValueError("period outside available range")
        return Period(self.start, self.end)


class OverviewQuery(DateQuery):
    window: int = Field(default=7, gt=0, le=365, strict=True)


class AdQuery(DateQuery):
    window: int = Field(gt=0, le=365, strict=True)
    currency: s.Text
    sku: s.Text | None = None
    campaign: s.Text | None = None
    group: Literal["sku", "campaign"] = "campaign"

    def scope(self, shop: Shop) -> AdScope:
        return AdScope(self.period(shop), self.currency, self.window, self.sku, self.campaign)


class NewTask(AdQuery):
    sku: s.Text
    campaign: s.Text
    owner: s.Text
    goal: s.Text
    term: s.Text | None = None
    due: date
    request_id: s.Text


class TaskAction(StoreQuery):
    key: s.Text
    action: Literal[
        "assign", "conclude", "preview", "submit", "approve", "reject", "execute", "review"
    ]
    version: int = Field(gt=0, strict=True)
    note: s.Text
    owner: s.Text | None = None
    due: date | None = None
    variable: Literal["bid_change", "budget_change", "negative_keyword", "pause_target"] | None = (
        None
    )
    cap: str | None = Field(default=None, pattern=r"^\d{1,15}(\.\d{1,2})?$")
    metric: s.Text = "获客成本"
    stop: s.Text | None = None
    rollback: s.Text | None = None
    reference: s.Text | None = None
    verdict: Literal["retain", "adjust", "rollback"] | None = None
    changes: list[s.Text] = []
    promotions: list[s.Text] = []
    stockouts: list[s.Text] = []
    competitors: list[s.Text] = []


class ProfitQuery(DateQuery):
    skus: list[s.Text] = []
    orders: list[s.Text] = []
    picked: list[s.Text] | None = None
    selection: Literal["all", "loss", "missing"] = "all"


class Trial(ProfitQuery):
    factor: SensitivityFactor
    delta: str = Field(pattern=r"^-?\d{1,15}(\.\d{1,2})?$")


class CheckRefund(StoreQuery):
    line: s.Text
    refund_type: RefundDisposalType
    inspection_record_id: s.Text | None = None
    inventory_disposal_record_id: s.Text | None = None
    cost_reversal_evidence: s.Text | None = None


class BillQuery(StoreQuery):
    month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")


class ExplainQuery(ProfitQuery):
    month: str | None = Field(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    evidence_refs: list[s.Text] = []


class HypothesesQuery(BillQuery):
    finance_owner: s.Text = "财务负责人"


class EvidenceImport(BillQuery):
    evidence_type: Literal["bank_receipt", "platform_dispute"]
    format: Literal["csv", "json"]
    items: list[Row] | None = Field(None, min_length=1, max_length=200)
    csv_content: str | None = Field(None, max_length=200000)
    idempotency_key: s.Text | None = None


class SearchPolicy(StoreQuery):
    version: int = Field(ge=0, strict=True)
    brand_terms: list[s.Text]
    trademarks: list[s.Text] = Field(
        validation_alias=AliasChoices("trademarks", "competitor_trademarks")
    )
    prohibited_phrases: list[s.Text]
    incompatible_attributes_by_sku: dict[s.Text, list[s.Text]] = {}
    source: s.Text
    policy_version: s.Text
    linked_rule_ids: list[s.Text] = []
    note: s.Text


def _shop_region(shop: Shop) -> str | None:
    prefix = re.split(r"[-_]", shop.store_id.strip().upper(), maxsplit=1)[0]
    if prefix in {"US", "UK", "DE", "JP", "CA", "EU", "CN"}:
        return prefix
    regions = {"USD": "US", "GBP": "UK", "JPY": "JP", "CAD": "CA", "EUR": "EU", "CNY": "CN"}
    return regions.get(shop.currency.strip().upper())


def _available_rules(c: AppContainer, shop: Shop) -> dict[str, Row]:
    svc = getattr(c, "service_compliance_service", None)
    settings = getattr(c, "settings", None)
    if svc is None or settings is None:
        return {}
    day = date.today() if settings.service_api_key else c.knowledge_date
    with knowledge_rules(svc.knowledge_store, role=Role.CS_AGENT) as session:
        return {
            r.rule_id: dict(
                rule_id=r.rule_id,
                title=r.title,
                version=r.version,
                source=r.source,
                section=r.section,
            )
            for r in filter_applicable_rules(
                session.list_rules(),
                as_of=day,
                actor_role=Role.CS_AGENT,
                region=_shop_region(shop),
                category=c.category or None,
            )[0]
        }


def _effective(c: AppContainer, db: OperationsStore, shop: Shop) -> tuple[Shop, Row]:
    events = db.history(shop.store_id, "search_policy").get("default", [])
    latest: Row = events[-1] if events else {}
    data = shop.ads
    policy = (data.policy if data else None) or SearchTermReviewPolicy()
    attributes = dict(data.incompatible_attributes_by_sku) if data else {}
    if latest and data:
        attributes.update(
            {k: tuple(v) for k, v in latest["incompatible_attributes_by_sku"].items()}
        )
        policy = replace(
            policy,
            competitor_trademarks=tuple(latest["trademarks"]),
            prohibited_phrases=tuple(latest["prohibited_phrases"]),
            source=latest["source"],
            policy_version=latest["policy_version"],
        )
        data = replace(
            data,
            brand_terms=tuple(latest["brand_terms"]),
            policy=policy,
            incompatible_attributes_by_sku=attributes,
        )
        shop = replace(shop, ads=data)
    available = _available_rules(c, shop)
    linked = latest.get("linked_rule_ids", [])
    active = [key for key in linked if key in available]
    return shop, dict(
        store_id=shop.store_id,
        has_override=bool(events),
        version=len(events),
        brand_terms=data.brand_terms if data else (),
        trademarks=policy.competitor_trademarks,
        prohibited_phrases=policy.prohibited_phrases,
        incompatible_attributes_by_sku=attributes,
        source=policy.source,
        policy_version=policy.policy_version,
        linked_rule_ids=active,
        active_linked_rules=[available[key] for key in active],
        filtered_linked_rule_ids=[key for key in linked if key not in available],
        available_knowledge_rules=list(available.values()),
        updated_by=latest.get("actor"),
        updated_at=latest.get("at"),
        external_write=False,
        auto_negative_keywords=False,
    )


class Resolution(BillQuery):
    source: s.Text
    version: int = Field(ge=0, strict=True)
    key: s.Text
    action: Literal["assign", "normal", "claim", "reply", "receipt", "verify"]
    owner: s.Text | None = None
    due: date | None = None
    note: s.Text
    reference: s.Text | None = None
    recovered: str | None = Field(default=None, pattern=r"^\d{1,15}(\.\d{1,2})?$")


class FeeCheck(BillQuery):
    key: s.Text
    region: s.Text
    spec: s.Text
    fee_type: s.Text
    transaction_date: date
    fee_version: s.Text | None = None
    owner: s.Text | None = None
    attachments: list[s.Text] = []
    cross_period: bool = False
    spec_changed: bool = False


class CloseMonth(BillQuery):
    basis: s.Text | None = None
    action: Literal["preview", "save", "lock"]
    version: int = Field(ge=0, strict=True)
    note: s.Text
    reference: s.Text | None = None
    kind: Literal["fee_adjustment", "refund", "other_adjustment", "review"] = "fee_adjustment"
    amount: str | None = Field(default=None, pattern=r"^-?\d{1,15}(\.\d{1,2})?$")
    effective: date | None = None


def _today() -> date:
    return date.today()


def journal(*, workbench: bool = False, configured: bool = True) -> OperationsStore:
    path = os.environ.get("JUN_COMMERCE_OPERATIONS_DB") if configured else None
    source = os.environ.get("JUN_COMMERCE_OPERATIONS_FILE") if configured else None
    namespace = dataset_namespace(source)
    if path:
        return OperationsJournal(path, namespace)
    if configured and (url := AccountSettings().database_url):
        return PostgresOperationsJournal(url.get_secret_value(), namespace)
    return OperationsJournal(":memory:", namespace)


def record_rma_refund_linkage(
    store: OperationsStore,
    shops: Sequence[Shop],
    rma: RMARecord,
    *,
    actor: str,
    idempotency_key: str | None = None,
) -> dict[str, object]:
    matches = [
        (shop, line)
        for shop in shops
        for line in shop.lines
        if line.record.order_no == rma.order_no and line.sku == rma.sku
    ]
    if not matches:
        return {"recorded": False, "reason": "order_line_not_found"}
    if len(matches) != 1:
        return {"recorded": False, "reason": "ambiguous_order_line"}
    shop, line = matches[0]
    receipt = rma.refund_amount
    if rma.stage is not RMAStage.DISPOSED or not rma.refund_executed or not receipt:
        return {"recorded": False, "reason": "no_refund_receipt"}

    key = idempotency_key or canonical_rma_effect_key(rma.order_no, rma.return_no, rma.rma_id)
    history = store.history(shop.store_id, "refund_check")
    duplicate: dict[str, object] = {"recorded": False, "reason": "already_recorded"}
    # Older linkage events were grouped by order line alongside manual checks.
    if key in history or any(
        row.get("rma_id") == rma.rma_id
        or (
            item == line.key
            and canonical_rma_effect_key(rma.order_no, row.get("return_no", ""), row["rma_id"])
            == key
        )
        for item, events in history.items()
        for row in events
        if row.get("source") == "rma_linkage"
    ):
        return duplicate
    _, rows = profit_report(shop, shop.coverage, [rma.sku], [rma.order_no])
    bridge = rows[0].bridge if rows else None
    cost = (bridge.cogs_converted or bridge.cogs_usd) if bridge else None
    # Never borrow evidence from another return on the same order line.
    proof = line.refund_evidence or {}
    if not (
        proof.get("return_id") in (rma.rma_id, rma.return_no)
        and proof.get("inspection_record_id") == rma.inspection_record
        and line.record.refund == receipt
    ):
        proof = {}
    disposition: RefundDisposalType | None
    if rma.restock_qty:
        disposition = RefundDisposalType.RETURN_TO_SELLABLE
    elif not rma.received_qty:
        disposition = RefundDisposalType.REFUND_ONLY
    elif proof.get("refund_type") == RefundDisposalType.DAMAGED.value:
        disposition = RefundDisposalType.DAMAGED
    else:
        # Zero restock alone does not prove a write-off.
        disposition = None
    decision = CostReversalDecision.EVIDENCE_REQUIRED
    if cost is None:
        note = "原始成本缺失，待核验"
    elif disposition is None:
        note = "库存处置凭证缺失，待核验"
    else:
        if proof.get("refund_type") != disposition.value:
            proof = {}
        result = evaluate_refund_cost_reversal(
            RefundCostReversalInput(
                rma.order_no,
                rma.sku,
                disposition,
                cost,
                rma.inspection_record,
                proof.get("inventory_disposal_record_id"),
                proof.get("cost_reversal_evidence"),
            )
        )
        decision = result.decision
        # The positive basis may interpolate private inspection or disposal text.
        note = (
            "凭证支持回转，须经财务人工核定"
            if decision is CostReversalDecision.REVERSAL_SUPPORTED
            else result.basis
        )
    event = dict(
        rma_id=rma.rma_id,
        return_no=rma.return_no,
        disposition=disposition.value if disposition else "unknown",
        restock_qty=rma.restock_qty,
        refund_cents=receipt.cents,
        currency=receipt.currency,
        status=decision.value,
        reversal_allowed=decision is CostReversalDecision.REVERSAL_SUPPORTED,
        note=note,
        source="rma_linkage",
    )
    # Revision zero makes the journal's atomic append the cross-worker decision.
    try:
        store.append(shop.store_id, "refund_check", key, 0, actor, dict(event, order_line=line.key))
    except ChangedError:
        if key not in store.history(shop.store_id, "refund_check"):
            raise
        return duplicate
    return {"recorded": True, **event}


def _refund_checks(store: OperationsStore, shop: Shop) -> dict[str, list[Row]]:
    checks: dict[str, list[Row]] = {}
    for item, events in store.history(shop.store_id, "refund_check").items():
        for event in events:
            line = event.get("order_line", item)
            checks.setdefault(line, []).append(
                {k: v for k, v in event.items() if k != "order_line"}
            )
    return checks


def _scope(account: Account) -> tuple[bool, list[Shop], list[Shop]]:
    try:
        sample, shops = read_stores()
    except (ValueError, OSError, TypeError, ArithmeticError) as exc:
        raise HTTPException(503, "Operations source unavailable") from exc
    visible = [shop for shop in shops if sample or account.username in shop.access]
    return sample, visible, shops


def _shop(account: Account, store_id: str, feature: FeatureCode) -> Shop:
    return _scoped_shop(account, store_id, feature)[0]


def _scoped_shop(account: Account, store_id: str, feature: FeatureCode) -> tuple[Shop, list[Shop]]:
    require_feature(account, feature)
    _, visible, shops = _scope(account)
    for shop in visible:
        if shop.store_id == store_id:
            return shop, shops
    raise PermissionDenied("store")


def _store_keys(shop: Shop, shops: Sequence[Shop]) -> tuple[str | None, str | None]:
    """Reserve IDs across the entire source, including stores hidden from this account."""
    if shop.store_id == "default" and len(shops) != 1:
        return None, None
    alias = shop.name
    if (
        alias == "default"
        or any(other.store_id == alias for other in shops)
        or sum(other.name == alias for other in shops) != 1
    ):
        return shop.store_id, None
    return shop.store_id, alias


def resolve_rma_order_store(shops: Sequence[Shop], rma: RMARecord) -> tuple[str | None, str | None]:
    owners = [
        shop
        for shop in shops
        if any(line.record.order_no == rma.order_no and line.sku == rma.sku for line in shop.lines)
    ]
    return _store_keys(owners[0], shops) if len(owners) == 1 else (None, None)


def _shop_cases(c: AppContainer, shop: Shop, shops: Sequence[Shop]) -> list[SupplyScenario]:
    cases = list(c.supply_cases.values())
    if all(case.store_name == "default" for case in cases):
        return cases if len(shops) == 1 and shops[0].store_id == shop.store_id else []
    keys = _store_keys(shop, shops)
    matches: dict[str, set[str]] = {}
    for case in cases:
        if case.store_name != "default" and case.store_name in keys:
            matches.setdefault(case.sku, set()).add(case.store_name)
    # Two distinct procurement records for one owner and SKU are still ambiguous.
    return [case for case in cases if matches.get(case.sku) == {case.store_name}]


def _live_inventory(
    c: AppContainer, shop: Shop, shops: Sequence[Shop]
) -> Callable[[str], ProductPlan | None]:
    cases = {
        case.sku: case for case in sorted(_shop_cases(c, shop, shops), key=lambda case: case.as_of)
    }

    @cache
    def read(sku: str) -> ProductPlan | None:
        case = cases.get(sku)
        if case is None:
            return None
        service = case.service
        day = case.as_of
        stock = service.inventory_repo.get_inventory(sku, day)
        if stock is None:
            return None
        if stock.has_negative_inventory:
            raise ValueError("Invalid supply inventory")
        daily = select_daily_avg(service.sales_repo.get_sales_windows(sku, day))
        inbound = [
            item
            for item in service.in_transit_repo.list_in_transit(sku, day)
            if item.confirmed and item.qty > 0 and item.eta_available >= day
        ]
        eta = min((i.eta_available for i in inbound), default=None)
        static = shop.ads.plans.get(sku) if shop.ads else None
        return ProductPlan(
            static.mode if static else BusinessModel.BOUTIQUE,
            static.goal if static else "库存控险",
            stock.on_hand + stock.fba,
            daily or (static.daily_units if static else Decimal(0)),
            sum(i.qty for i in inbound if i.eta_available == eta),
            eta,
        )

    return read


def _supply_summary(
    c: AppContainer, shop: Shop, read: Callable[[str], ProductPlan | None], shops: Sequence[Shop]
) -> Row:
    skus = set(shop.products)
    if shop.ads:
        skus.update(shop.ads.plans)
        skus.update(f.sku for f in shop.ads.facts if f.store_id == shop.store_id)
    svc = c.supply_chain_service
    scoped = _shop_cases(c, shop, shops)
    keys = {case.key for case in scoped if case.sku in skus}
    # Standalone checkpoints carry a SKU but no store identity.
    if scoped and scoped[0].store_name == "default" and svc.checkpoint_repo:
        keys.update(
            cp.idempotency_key for cp in svc.checkpoint_repo.list_all() if cp.sku_key in skus
        )
    active = pending = high = 0
    for key in keys:
        po = svc.po_repo.get_by_idempotency_key(key)
        if po:
            pending += int(po.sku_key in skus and po.status == PurchaseOrderStatus.PENDING_APPROVAL)
        else:
            draft = svc.draft_repo.get_by_idempotency_key(key)
            if draft and draft.sku_key in skus:
                active += 1
    for sku in skus:
        live = read(sku)
        plan = live or (shop.ads.plans.get(sku) if shop.ads else None)
        if not plan:
            continue
        cover, eta, risk_eta = inventory_horizon(plan, shop.as_of)
        if not plan.inventory or (
            (live is not None or (cover is not None and eta is not None and eta >= 0))
            and (cover or Decimal(0)) < risk_eta
        ):
            high += 1
    return dict(active_drafts=active, pending_pos=pending, high_risk_skus=high)


def _owners(c: AppContainer, account: Account, shop: Shop, grant: FeatureCode) -> list[str]:
    return [
        u
        for u in c.account_service.colleagues(account, grant)
        if u in shop.access or "JUN_COMMERCE_OPERATIONS_FILE" not in os.environ
    ]


def _bill(db: OperationsStore, shop: Shop, month: str) -> Row:
    if not any(b.month == month for b in shop.batches):
        raise ValueError("no such statement")
    report = statement_report(
        shop,
        month,
        db.history(shop.store_id, "issue"),
        db.history(shop.store_id, "month").get(month, []),
    )
    report["basis"] = monthly_basis(shop, report)
    snapshots = report["snapshots"]
    report["changed"] = bool(snapshots and snapshots[-1]["basis"] != report["basis"])
    return report


def _catalog(shop: Shop, ads: bool, finance: bool) -> Row:
    traffic = shop.ads if ads else None
    facts = traffic.facts if traffic else ()
    return dict(
        ad_groups=sorted(
            {
                (f.currency, f.attribution_window_days)
                for f in facts
                if f.currency and f.attribution_window_days and f.attribution_window_days > 0
            }
        ),
        campaigns=sorted({f.campaign_id for f in facts}),
        has_ads=bool(facts or (traffic and traffic.expected)),
        store_id=shop.store_id,
        name=shop.name,
        currency=shop.currency,
        version=shop.version,
        as_of=shop.as_of,
        products=shop.products,
        months=sorted({b.month for b in shop.batches}, reverse=True) if finance else [],
        has_orders=finance and bool(shop.lines),
        start=shop.default.start,
        end=shop.default.end,
        coverage_from=shop.coverage.start,
        coverage_to=shop.coverage.end,
    )


def _line(row: ComputedLine) -> Row:
    line, bridge = row.line, row.bridge
    response = s.ProfitBridgeResponse.model_validate(bridge)
    response.calibers = [
        s.Caliber.model_validate(item)
        for item in summarize_four_calibers(line.record, bridge=bridge)
    ]
    return dict(
        id=line.key,
        sku=line.sku,
        order_no=line.record.order_no,
        quantity=line.quantity,
        source=line.record.source_system,
        refund_evidence=line.refund_evidence,
        allocations=line.allocations,
        bridge=response.model_dump(mode="json"),
    )


def _selected(
    shop: Shop, body: ProfitQuery, snapshots: dict[str, list[Row]]
) -> tuple[Row, list[ComputedLine]]:
    period = body.period(shop)
    report, rows = profit_report(shop, period, body.skus, body.orders, body.selection, snapshots)
    if body.picked is None:
        return report, rows
    available = report["products"]
    keep = set(body.picked)
    filtered = [p["sku"] for p in available if p["sku"] in keep]
    if filtered:
        orders = (
            sorted({r.line.record.order_no for r in rows if r.line.sku in keep})
            if body.orders
            else []
        )
        report, rows = profit_report(shop, period, filtered, orders, month_snapshots=snapshots)
    else:
        report.update(total={}, products=[], previous=None, prior_only=[])
        report["month_end_adjustments"].update(adjusted_profit=None, adjusted_rate=None)
        rows = []
    report["available"] = available
    return report, rows


def _discrepancies(shop: Shop, month: str) -> tuple[DiscrepancyItem, ...]:
    batches = [b for b in shop.batches if b.month == month]
    if not batches:
        raise ValueError("no such statement")
    items: list[DiscrepancyItem] = []
    for batch in batches:
        matches = match_reconciliation_lines(batch.expected, batch.actual)
        deadlines: dict[str, date] = {}
        if batch.due is not None:
            deadlines = dict.fromkeys((m.key.order_no for m in matches), batch.due)
        deadlines.update(batch.deadlines)
        items.extend(
            build_discrepancy_table(
                matches, as_of=shop.as_of, fee_rate_port=shop.rates, resolution_deadlines=deadlines
            )
        )
    return rank_discrepancies(items)


def _model(request: Request, container: AppContainer) -> LLMPort | None:
    # Preserve the local-session restriction for paid workbench inference.
    if container.profit_service.llm is None:
        return None
    if container.settings.llm_provider != "stub" and (
        not request.client or request.client.host not in {"127.0.0.1", "::1"}
    ):
        raise PermissionDenied("Local workbench only")
    return container.profit_service.llm


def _polish(
    result: GroundedFinancialExplanation, llm: LLMPort | None
) -> GroundedFinancialExplanation:
    if llm is None:
        return result
    try:
        text = llm.complete(
            (
                LLMMessage("system", "仅润色财务解释，保留全部字段、顺序和原值，禁止新增结论。"),
                LLMMessage("user", result.summary),
            ),
            temperature=0.0,
        ).content
        _, flags = sanitize_unverified_causal_claims(text)
        valid, reason = verify_financial_explanation_grounding(text, result)
    except Exception:
        return replace(result, used_fallback=True, fallback_reason="llm_error")
    if flags or not valid:
        return replace(
            result, used_fallback=True, fallback_reason=reason, flagged_causal_phrases=flags
        )
    return replace(result, summary=text.strip(), used_llm=True)


def bind_operations(
    api: FastAPI, current: Callable[[], AppContainer], database: Callable[[], OperationsStore]
) -> None:
    @api.exception_handler(ChangedError)
    @api.exception_handler(EvidenceChangedError)
    async def stale(request: Request, exc: ChangedError | EvidenceChangedError) -> JSONResponse:
        return JSONResponse({"detail": type(exc).__name__}, 409)

    @api.post(BASE + "catalog")
    def catalog(request: Request) -> dict[str, Any]:
        account: Account = request.state.account
        sample, stores, _ = _scope(account)
        management = has_feature(account, FeatureCode.MANAGEMENT_VIEW)
        can_ads = has_feature(account, FeatureCode.ADS_OPERATE) or management
        finance = has_feature(account, FeatureCode.PROFIT_RECONCILE) or management
        task_stores = database().stores_with_tasks() if can_ads else set()
        return dict(
            sample=sample,
            stores=[
                _catalog(shop, can_ads, finance) | {"has_tasks": shop.store_id in task_stores}
                for shop in stores
                if shop.store_id in task_stores
                or (can_ads and shop.ads and (shop.ads.facts or shop.ads.expected))
                or (finance and (shop.lines or shop.batches))
            ],
            actor=account.username,
            finance=has_feature(account, FeatureCode.PROFIT_RECONCILE),
            advertising=has_feature(account, FeatureCode.ADS_OPERATE),
        )

    @api.post(BASE + "profit")
    def profit(request: Request, body: ProfitQuery) -> Row:
        shop = _shop(request.state.account, body.store_id, FeatureCode.PROFIT_RECONCILE)
        db = database()
        report, rows = _selected(shop, body, db.history(shop.store_id, "month"))
        checks = _refund_checks(db, shop)
        orders = {r.line.record.order_no for r in rows}
        matches: dict[str, list[Row]] = {}
        for batch in shop.batches:
            for order in {p.order_no for p in (*batch.expected, *batch.actual)} & orders:
                matches.setdefault(order, []).append(dict(month=batch.month, batch=batch.key))
        lines = [
            _line(row) | dict(refund_verifications=checks.get(row.line.key, [])) for row in rows
        ]
        return dict(**report, lines=lines, statement_links=matches)

    @api.post(BASE + "explain")
    def explain(request: Request, body: ExplainQuery) -> s.FinancialExplanationResponse:
        shop = _shop(request.state.account, body.store_id, FeatureCode.PROFIT_RECONCILE)
        _, rows = _selected(shop, body, {})
        if not rows:
            raise ValueError("select at least one order line")
        bridges = [r.bridge for r in rows]
        orders = {b.order_no for b in bridges}
        items = _discrepancies(shop, body.month) if body.month else ()
        result = render_deterministic_financial_explanation(
            bridge=bridges[0] if len(rows) == 1 else compute_multi_sku_contribution(bridges),
            discrepancies=tuple(i for i in items if i.source_order_no in orders),
            evidence_refs=body.evidence_refs,
        )
        return s.FinancialExplanationResponse.model_validate(
            _polish(result, _model(request, current()))
        )

    @api.post(BASE + "hypotheses")
    def hypotheses(request: Request, body: HypothesesQuery) -> EvidenceBackedHypothesisPack:
        shop = _shop(request.state.account, body.store_id, FeatureCode.PROFIT_RECONCILE)
        items = _discrepancies(shop, body.month)
        pack = build_evidence_backed_hypotheses(
            subject_id=f"{shop.store_id}:{body.month}",
            as_of=shop.as_of,
            discrepancies=items,
            finance_owner=body.finance_owner,
        )
        return select_hypotheses(pack, items, _model(request, current()))

    @api.post(BASE + "trial")
    def trial(request: Request, body: Trial) -> s.SensitivityResponse:
        shop = _shop(request.state.account, body.store_id, FeatureCode.PROFIT_RECONCILE)
        report, rows = profit_report(
            shop, body.period(shop), body.skus, body.orders, body.selection
        )
        field = {"ad_fee": "ad", "cogs": "cost", "refund": "refund"}[body.factor.value]
        delta = Money.from_str(body.delta, shop.currency)
        if (
            not rows
            or report["total"]["profit"] is None
            or report["total"][field] + delta.cents < 0
        ):
            raise ValueError("invalid simulated cost")
        total = compute_multi_sku_contribution([r.bridge for r in rows])
        result = run_single_factor_sensitivity(total, body.factor, delta)
        return s.SensitivityResponse.model_validate(result)

    @api.post(BASE + "refund")
    def refund(request: Request, body: CheckRefund) -> RefundCostReversalResult:
        shop = _shop(request.state.account, body.store_id, FeatureCode.PROFIT_RECONCILE)
        line = next((r for r in shop.lines if r.key == body.line), None)
        if not line or not line.record.refund.cents:
            raise ValueError("expected a refunded order line")
        bridge = compute_profit_bridge(line.record)
        cost = bridge.cogs_converted or bridge.cogs_usd
        if cost is None:
            raise ValueError("cost required")
        result = evaluate_refund_cost_reversal(
            RefundCostReversalInput(
                bridge.order_no,
                line.sku,
                body.refund_type,
                cost,
                body.inspection_record_id,
                body.inventory_disposal_record_id,
                body.cost_reversal_evidence,
            )
        )

        db = database()
        version = len(db.history(shop.store_id, "refund_check").get(body.line, []))
        event = body.model_dump(mode="json", exclude={"store_id", "line"}) | jsonable_encoder(
            result
        )
        db.append(
            shop.store_id, "refund_check", body.line, version, request.state.account.username, event
        )
        return result

    @api.post(BASE + "statements")
    def statements(request: Request, body: BillQuery) -> Row:
        actor = request.state.account
        shop = _shop(actor, body.store_id, FeatureCode.PROFIT_RECONCILE)
        bill = _bill(database(), shop, body.month)
        dates: dict[str, list[date]] = {}
        for line in shop.lines:
            dates.setdefault(line.record.order_no, []).append(line.record.business_date)
        for issue in bill["issues"]:
            days = dates.get(issue["order"])
            if days:
                issue["order_scope"] = dict(
                    start=min(days), end=max(days), store_id=shop.store_id, order=issue["order"]
                )
        bill["owners"] = _owners(current(), actor, shop, FeatureCode.PROFIT_RECONCILE)
        return bill

    evidence_lock = threading.RLock()

    @api.post(BASE + "evidence/import")
    def import_evidence(request: Request, body: EvidenceImport) -> Row:
        actor = request.state.account
        shop = _shop(actor, body.store_id, FeatureCode.PROFIT_RECONCILE)
        db = database()
        with evidence_lock:
            bill = _bill(db, shop, body.month)
            imports = db.history(shop.store_id, "evidence_import").get(body.month, [])
            refs = {item["reference"] for batch in imports for item in batch["items"]}
            refs.update(r["id"] for b in bill["batches"] for r in b["receipts"])
            event = parse_evidence_import(
                shop, bill, body.model_dump(), existing_references=refs, imports=imports
            )
            if event["replayed"]:
                return event
            event["recorded_by"] = actor.username
            try:
                return db.append(
                    shop.store_id,
                    "evidence_import",
                    body.month,
                    len(imports),
                    actor.username,
                    event,
                )
            except ChangedError:
                # A different worker may already have committed this same request.
                if body.idempotency_key:
                    latest = db.history(shop.store_id, "evidence_import").get(body.month, [])
                    for prior in latest:
                        if prior["idempotency_key"] == body.idempotency_key:
                            return parse_evidence_import(
                                shop,
                                bill,
                                body.model_dump(),
                                existing_references=refs,
                                imports=[prior],
                            )
                raise

    @api.post(BASE + "evidence/list")
    def list_evidence(request: Request, body: BillQuery) -> Row:
        shop = _shop(request.state.account, body.store_id, FeatureCode.PROFIT_RECONCILE)
        db = database()
        _bill(db, shop, body.month)
        batches = db.history(shop.store_id, "evidence_import").get(body.month, [])
        return dict(
            store_id=shop.store_id,
            month=body.month,
            batches=batches,
            items=[i for b in batches for i in b["items"]],
            external_bank_call=False,
            auto_cost_reversal=False,
        )

    @api.post(BASE + "search-policy/get")
    def get_policy(request: Request, body: StoreQuery) -> Row:
        shop = _shop(request.state.account, body.store_id, FeatureCode.ADS_OPERATE)
        return _effective(current(), database(), shop)[1]

    @api.post(BASE + "search-policy/upsert")
    def save_policy(request: Request, body: SearchPolicy) -> Row:
        actor = request.state.account
        shop = _shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        if not shop.ads or not body.incompatible_attributes_by_sku.keys() <= set(shop.products):
            raise ValueError("invalid advertising scope")
        for terms in (
            body.brand_terms,
            body.trademarks,
            body.prohibited_phrases,
            body.linked_rule_ids,
            *body.incompatible_attributes_by_sku.values(),
        ):
            if len(terms) != len(set(terms)):
                raise ValueError("duplicate policy entry")
        if not set(body.linked_rule_ids) <= _available_rules(current(), shop).keys():
            raise ValueError("ineligible knowledge rule")
        db = database()
        db.append(
            shop.store_id,
            "search_policy",
            "default",
            body.version,
            actor.username,
            body.model_dump(exclude={"version", "store_id"}),
        )
        return _effective(current(), db, shop)[1]

    @api.post(BASE + "resolve")
    def resolve(request: Request, body: Resolution) -> Row:
        actor = request.state.account
        shop = _shop(actor, body.store_id, FeatureCode.PROFIT_RECONCILE)
        bill = _bill(database(), shop, body.month)
        issue = next((i for i in bill["issues"] if i["key"] == body.key), None)
        if (
            issue is None
            or bill["locked"]
            or issue["version"] != body.version
            or issue["source"] != body.source
        ):
            raise ChangedError
        event = update_issue(
            issue,
            body.model_dump(mode="json"),
            _owners(current(), actor, shop, FeatureCode.PROFIT_RECONCILE),
            actor=actor.username,
        )
        return database().append(
            shop.store_id, "issue", body.key, body.version, actor.username, event
        )

    @api.post(BASE + "month")
    def month(request: Request, body: CloseMonth) -> Row:
        actor = request.state.account
        shop = _shop(actor, body.store_id, FeatureCode.PROFIT_RECONCILE)
        bill = _bill(database(), shop, body.month)
        if len(bill["snapshots"]) != body.version or (
            body.action != "preview" and body.basis != bill["basis"]
        ):
            raise ChangedError
        result = month_snapshot(shop, bill, body.model_dump(mode="json"), _today())
        if body.action == "preview":
            return result
        return database().append(
            shop.store_id, "month", body.month, body.version, actor.username, result
        )

    @api.post(BASE + "fee")
    def fee(request: Request, body: FeeCheck) -> Row:
        shop = _shop(request.state.account, body.store_id, FeatureCode.PROFIT_RECONCILE)
        bill = _bill(database(), shop, body.month)
        i = next((row for row in bill["issues"] if row["key"] == body.key), None)
        if (
            not i
            or i["direction"] != "deduction"
            or i["expanded"]
            or not i["expected_ids"]
            or not i["actual_ids"]
            or body.transaction_date > shop.as_of
        ):
            raise ValueError("single known deduction required")
        svc = replace(current().profit_service, fee_rate_port=shop.rates)
        result = svc.evaluate_dispute(
            FeeDisputeInput(
                i["actual_ids"][0],
                body.fee_type,
                body.region,
                body.transaction_date,
                body.spec,
                Money(i["expected"], shop.currency),
                Money(i["actual"], shop.currency),
                body.fee_version,
                tuple(body.attachments),
                body.owner or "",
                body.cross_period,
                body.spec_changed,
            )
        )
        return dict(
            status=result.status.value,
            reason=result.reason,
            notes=result.checklist_notes,
            transaction=result.transaction_id,
            difference=result.difference.cents,
        )

    @api.post(BASE + "ads")
    def advertising(request: Request, body: AdQuery) -> Row:
        actor = request.state.account
        shop, shops = _scoped_shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        shop, meta = _effective(current(), database(), shop)
        report = ad_report(
            shop,
            body.scope(shop),
            finance=has_feature(actor, FeatureCode.PROFIT_RECONCILE),
            group=body.group,
            search_policy_meta=meta,
            live_inventory=_live_inventory(current(), shop, shops),
        )
        report["owners"] = _owners(current(), actor, shop, FeatureCode.ADS_OPERATE)
        return report

    @api.post(BASE + "create-task")
    def create_task(request: Request, body: NewTask) -> Row:
        actor = request.state.account
        shop, shops = _scoped_shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        shop, _ = _effective(current(), database(), shop)
        live = _live_inventory(current(), shop, shops)
        owners = _owners(current(), actor, shop, FeatureCode.ADS_OPERATE)
        task = make_task(
            shop,
            actor.username,
            body.model_dump(mode="json"),
            owners,
            live,
        )
        db = database()
        prior = db.history(shop.store_id, "task").get(task["key"])
        if prior:
            if prior[0]["request"] != task["request"]:
                raise ChangedError
            events = prior
        else:
            events = [db.append(shop.store_id, "task", task["key"], 0, actor.username, task)]
        return visible(
            shop,
            events,
            actor,
            finance=has_feature(actor, FeatureCode.PROFIT_RECONCILE),
            live_inventory=live,
        )

    @api.post(BASE + "tasks")
    def tasks(request: Request, body: StoreQuery) -> Row:
        actor = request.state.account
        shop, shops = _scoped_shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        shop, _ = _effective(current(), database(), shop)
        live = _live_inventory(current(), shop, shops)
        history = database().history(shop.store_id, "task")
        items = [
            visible(
                shop,
                events,
                actor,
                finance=has_feature(actor, FeatureCode.PROFIT_RECONCILE),
                live_inventory=live,
            )
            for events in history.values()
        ]
        return dict(
            items=sorted(items, key=lambda i: (i["due"], -i["baseline"]["spend"])),
            owners=_owners(current(), actor, shop, FeatureCode.ADS_OPERATE),
        )

    task_action_lock = threading.RLock()

    @api.post(BASE + "task-action")
    def task_action(request: Request, body: TaskAction) -> Row:
        actor = request.state.account
        shop, shops = _scoped_shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        shop, _ = _effective(current(), database(), shop)
        live = _live_inventory(current(), shop, shops)
        db = database()
        plane = current().control_plane
        with task_action_lock, plane._ad_task_transition():
            history = db.history(shop.store_id, "task").get(body.key)
            if not history or history[-1]["version"] != body.version:
                raise ChangedError
            fields = advance(
                shop,
                history[-1],
                body.model_dump(mode="json"),
                actor,
                _owners(current(), actor, shop, FeatureCode.ADS_OPERATE),
                plane,
                _today(),
                live,
            )
            if body.action == "preview":
                return dict(status="preview", plan=fields["plan"], external_write=False)
            event = db.append(shop.store_id, "task", body.key, body.version, actor.username, fields)
        return visible(
            shop,
            [*history, event],
            actor,
            finance=has_feature(actor, FeatureCode.PROFIT_RECONCILE),
            live_inventory=live,
        )

    @api.post(BASE + "management")
    def overview(request: Request, body: OverviewQuery) -> Row:
        account: Account = request.state.account
        require_feature(account, FeatureCode.MANAGEMENT_VIEW)
        _, stores, shops = _scope(account)
        stores = [_effective(current(), database(), store)[0] for store in stores]
        shop = next((store for store in stores if store.store_id == body.store_id), None)
        if shop is None:
            raise PermissionDenied("store")
        period = body.period(shop)
        c = current()
        readers = {store.store_id: _live_inventory(c, store, shops) for store in stores}
        live = readers[shop.store_id]
        db = database()
        histories = {store.store_id: db.history(store.store_id, "issue") for store in stores}
        work = {store.store_id: db.history(store.store_id, "task") for store in stores}
        tasks = [
            visible(shop, events, account, finance=True, live_inventory=live)
            for events in work[shop.store_id].values()
        ]
        for item in tasks:
            item["can_approve"] = False
        report, lines = management_report(
            shop,
            period,
            body.window,
            histories[shop.store_id],
            tasks,
            _today(),
            month_snapshots=db.history(shop.store_id, "month"),
            live_inventory=live,
        )
        report["business_summary"] = portfolio_summary(
            stores,
            period,
            histories=histories,
            tasks={key: [events[-1] for events in rows.values()] for key, rows in work.items()},
            supply={
                store.store_id: _supply_summary(c, store, readers[store.store_id], shops)
                for store in stores
            },
        )
        return dict(**report, lines=[_line(r) for r in lines])

    @api.post(BASE + "inbox")
    def work_items(request: Request) -> Row:
        account: Account = request.state.account
        finance = has_feature(account, FeatureCode.PROFIT_RECONCILE)
        advertising = has_feature(account, FeatureCode.ADS_OPERATE)
        sample, stores, shops = _scope(account)
        db = database()
        items = []
        for shop in stores:
            if sample and shop.store_id != "US-DEMO":
                continue
            shop, _ = _effective(current(), db, shop)
            live = _live_inventory(current(), shop, shops)
            tasks = (
                [
                    visible(shop, events, account, finance=finance, live_inventory=live)
                    for events in db.history(shop.store_id, "task").values()
                ]
                if advertising
                else []
            )
            items.extend(
                inbox(
                    shop,
                    finance=finance,
                    advertising=advertising,
                    live_inventory=live,
                    actor=account.username,
                    tasks=tasks,
                    today=_today(),
                    history=db.history(shop.store_id, "issue") if finance else {},
                )
            )
        return dict(sample=sample, items=sorted(items, key=lambda item: item.get("due") or "9999"))
