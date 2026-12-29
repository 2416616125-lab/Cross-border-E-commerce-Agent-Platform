"""Authenticated workbench projections and workflow commands."""

import os
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import Field

from jun_commerce.application.operations.advertising import AdScope, ad_report
from jun_commerce.application.operations.followup import (
    EvidenceChangedError,
    advance,
    make_task,
    visible,
)
from jun_commerce.application.operations.overview import inbox, management_report
from jun_commerce.application.operations.reporting import (
    ComputedLine,
    Period,
    Row,
    Shop,
    profit_report,
)
from jun_commerce.application.operations.statements import (
    month_snapshot,
    monthly_basis,
    statement_report,
    update_issue,
)
from jun_commerce.application.profit_reconciliation_service import select_hypotheses
from jun_commerce.config import AccountSettings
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
    SensitivityFactor,
    run_single_factor_sensitivity,
)
from jun_commerce.domain.shared import LLMMessage, LLMPort, Money
from jun_commerce.domain.shared.accounts import Account, FeatureCode, has_feature, require_feature
from jun_commerce.domain.shared.control_plane import PermissionDenied
from jun_commerce.infrastructure.repositories.operations import (
    ChangedError,
    OperationsJournal,
    OperationsStore,
    PostgresOperationsJournal,
)

from . import schemas as s
from .deps import AppContainer
from .operations_source import dataset_namespace, read_stores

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


def _scope(account: Account) -> tuple[bool, list[Shop]]:
    try:
        sample, shops = read_stores()
    except (ValueError, OSError, TypeError, ArithmeticError) as exc:
        raise HTTPException(503, "Operations source unavailable") from exc
    return sample, [shop for shop in shops if sample or account.username in shop.access]


def _shop(account: Account, store_id: str, feature: FeatureCode) -> Shop:
    require_feature(account, feature)
    _, shops = _scope(account)
    for shop in shops:
        if shop.store_id == store_id:
            return shop
    raise PermissionDenied("store")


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
        sample, stores = _scope(account)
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
        checks = db.history(shop.store_id, "refund_check")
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
        shop = _shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        report = ad_report(
            shop,
            body.scope(shop),
            finance=has_feature(actor, FeatureCode.PROFIT_RECONCILE),
            group=body.group,
        )
        report["owners"] = _owners(current(), actor, shop, FeatureCode.ADS_OPERATE)
        return report

    @api.post(BASE + "create-task")
    def create_task(request: Request, body: NewTask) -> Row:
        actor = request.state.account
        shop = _shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        owners = _owners(current(), actor, shop, FeatureCode.ADS_OPERATE)
        task = make_task(shop, actor.username, body.model_dump(mode="json"), owners)
        db = database()
        prior = db.history(shop.store_id, "task").get(task["key"])
        if prior:
            if prior[0]["request"] != task["request"]:
                raise ChangedError
            events = prior
        else:
            events = [db.append(shop.store_id, "task", task["key"], 0, actor.username, task)]
        return visible(
            shop, events, actor, finance=has_feature(actor, FeatureCode.PROFIT_RECONCILE)
        )

    @api.post(BASE + "tasks")
    def tasks(request: Request, body: StoreQuery) -> Row:
        actor = request.state.account
        shop = _shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        history = database().history(shop.store_id, "task")
        items = [
            visible(shop, events, actor, finance=has_feature(actor, FeatureCode.PROFIT_RECONCILE))
            for events in history.values()
        ]
        return dict(
            items=sorted(items, key=lambda i: (i["due"], -i["baseline"]["spend"])),
            owners=_owners(current(), actor, shop, FeatureCode.ADS_OPERATE),
        )

    @api.post(BASE + "task-action")
    def task_action(request: Request, body: TaskAction) -> Row:
        actor = request.state.account
        shop = _shop(actor, body.store_id, FeatureCode.ADS_OPERATE)
        db = database()
        history = db.history(shop.store_id, "task").get(body.key)
        if not history or history[-1]["version"] != body.version:
            raise ChangedError
        fields = advance(
            shop,
            history[-1],
            body.model_dump(mode="json"),
            actor,
            _owners(current(), actor, shop, FeatureCode.ADS_OPERATE),
            current().control_plane,
            _today(),
        )
        if body.action == "preview":
            return dict(status="preview", plan=fields["plan"], external_write=False)
        event = db.append(shop.store_id, "task", body.key, body.version, actor.username, fields)
        return visible(
            shop, [*history, event], actor, finance=has_feature(actor, FeatureCode.PROFIT_RECONCILE)
        )

    @api.post(BASE + "management")
    def overview(request: Request, body: OverviewQuery) -> Row:
        account: Account = request.state.account
        shop = _shop(account, body.store_id, FeatureCode.MANAGEMENT_VIEW)
        db = database()
        tasks = [
            visible(shop, events, account, finance=True)
            for events in db.history(shop.store_id, "task").values()
        ]
        for item in tasks:
            item["can_approve"] = False
        report, lines = management_report(
            shop,
            body.period(shop),
            body.window,
            db.history(shop.store_id, "issue"),
            tasks,
            _today(),
            month_snapshots=db.history(shop.store_id, "month"),
        )
        return dict(**report, lines=[_line(r) for r in lines])

    @api.post(BASE + "inbox")
    def work_items(request: Request) -> Row:
        account: Account = request.state.account
        finance = has_feature(account, FeatureCode.PROFIT_RECONCILE)
        advertising = has_feature(account, FeatureCode.ADS_OPERATE)
        sample, stores = _scope(account)
        db = database()
        items = []
        for shop in stores:
            if sample and shop.store_id != "US-DEMO":
                continue
            tasks = (
                [
                    visible(shop, events, account, finance=finance)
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
                    actor=account.username,
                    tasks=tasks,
                    today=_today(),
                    history=db.history(shop.store_id, "issue") if finance else {},
                )
            )
        return dict(sample=sample, items=sorted(items, key=lambda item: item.get("due") or "9999"))
