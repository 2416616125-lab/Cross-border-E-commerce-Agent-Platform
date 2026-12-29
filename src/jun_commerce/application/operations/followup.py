"""Durable work items for human investigations and approved, manual ad experiments."""

from datetime import date, datetime, timedelta

from jun_commerce.domain.ads_operations import (
    AdAdjustmentType,
    ExperimentDesignInput,
    ExperimentInterferenceInput,
    assess_experiment_interference,
    build_experiment_control_plane_intent,
    validate_and_build_experiment,
)
from jun_commerce.domain.shared import Money
from jun_commerce.domain.shared.accounts import Account, derive_supply_chain_role
from jun_commerce.domain.shared.control_plane import (
    ApprovalSnapshot,
    ApprovalState,
    ControlPlane,
    ControlPlaneDecision,
    PermissionDenied,
    PolicyOutcome,
    PolicyReplayResult,
    RiskLevel,
    Role,
)

from .advertising import AdScope, LiveInventory, ad_report
from .reporting import Period, Row, Shop
from .statements import identity

FINISHED = {"closed", "reviewed"}


def _scope(task: Row, period: Period | None = None) -> AdScope:
    period = period or Period(date.fromisoformat(task["start"]), date.fromisoformat(task["end"]))
    return AdScope(period, task["currency"], task["window"], task["sku"], task["campaign"])


def _measure(shop: Shop, scope: AdScope, live_inventory: LiveInventory = None) -> Row:
    if not shop.ads or not shop.covered(scope.period):
        return {}
    report = ad_report(shop, scope, finance=True, live_inventory=live_inventory)
    if len(report["rows"]) != 1:
        return {}
    row: Row = report["rows"][0]
    return row


def make_task(
    shop: Shop, actor: str, fields: Row, owners: list[str], live_inventory: LiveInventory = None
) -> Row:
    if fields["owner"] not in owners or fields["group"] != "campaign":
        raise ValueError("owner and a single campaign required")
    scope = _scope(fields)
    if not shop.covered(scope.period):
        raise ValueError("unavailable period")
    row = _measure(shop, scope, live_inventory)
    term = fields.get("term")
    if not row or (term and not any(t["label"] == term and term != "未标注" for t in row["terms"])):
        raise ValueError("no eligible campaign or term")
    return {
        k: fields[k]
        for k in (
            "store_id",
            "start",
            "end",
            "currency",
            "window",
            "sku",
            "campaign",
            "owner",
            "due",
            "goal",
            "term",
        )
    } | dict(
        key=identity(actor, fields["request_id"]),
        created_by=actor,
        action="create",
        status="new",
        note=fields["goal"],
        name=row["name"],
        baseline=row,
        caliber=shop.version,
        external_write=False,
        plan=None,
        as_of=shop.as_of.isoformat(),
        request=identity(fields),
    )


def _snapshot(task: Row) -> ApprovalSnapshot:
    plan = task["plan"]
    return ApprovalSnapshot(
        plan.get("approval_id", plan["id"]),
        plan["id"],
        tuple(plan["approvers"]),
        ApprovalState(task["status"]),
        tuple(plan["approved_by"]),
        None,
        None,
    )


def _decision(task: Row, actor: Account, action: str) -> Role:
    return derive_supply_chain_role(
        actor, for_approval=True, approval=_snapshot(task), decision=action
    )


def _sync(task: Row, plane: ControlPlane) -> str:
    snapshot = _snapshot(task)
    plan = task["plan"]
    plane._sync_ad_approval(
        snapshot,
        RiskLevel(plan["risk"]),
        policy=plan["policy"],
        outcome=PolicyOutcome(plan["outcome"]) if "outcome" in plan else None,
        idempotency_key=plan.get("idempotency_key", plan["id"]),
        object_ref=f"{task['store_id']}:{task['campaign']}:{task['term'] or task['sku']}",
        created_at=datetime.fromisoformat(plan["decided_at"]) if plan.get("decided_at") else None,
        legacy="approval_id" not in plan,
    )
    return snapshot.approval_id


class EvidenceChangedError(RuntimeError):
    """An updated store export no longer supports this proposal."""


def _proposal_basis(shop: Shop, task: Row, live_inventory: LiveInventory = None) -> Row:
    """Use the same baseline at submission and at every approval, including the final one."""
    baseline = task["baseline"]
    current = _measure(shop, _scope(task), live_inventory)
    if (
        not current
        or not current["ready"]
        or not current["matched"]
        or shop.version != task["caliber"]
    ):
        return {}
    fields = ("impressions", "spend", "sales", "orders", "clicks", "net", "profit", "cap")
    if any(current[k] != baseline[k] for k in fields):
        return {}
    if task["term"]:

        def selected(row: Row) -> Row | None:
            return next((t for t in row["terms"] if t["label"] == task["term"]), None)

        if selected(current) != selected(baseline):
            return {}
    if current["stock"] is None or baseline["stock"] is None:
        if any(row["stock"] is not None or row.get("plan") for row in (current, baseline)):
            return {}
        return current
    if current["stock"]["risk"] != baseline["stock"]["risk"]:
        return {}
    return current


def _design(
    shop: Shop,
    task: Row,
    values: Row,
    plane: ControlPlane,
    today: date,
    live_inventory: LiveInventory = None,
) -> Row:
    baseline = task["baseline"]
    scope = _scope(task)
    current = _proposal_basis(shop, task, live_inventory)
    if not current:
        raise EvidenceChangedError
    if (
        not values.get("cap")
        or not values.get("variable")
        or not values.get("stop")
        or not values.get("rollback")
    ):
        raise ValueError("incomplete plan")
    cap = Money.from_str(values["cap"], task["currency"])
    variable = AdAdjustmentType(values["variable"])
    if (
        baseline["stock"] is None
        and current["stock"] is None
        and not (
            variable in (AdAdjustmentType.PAUSE_TARGET, AdAdjustmentType.NEGATIVE_KEYWORD)
            or (variable == AdAdjustmentType.BUDGET_CHANGE and cap.cents < baseline["spend"])
        )
    ):
        raise ValueError("missing inventory only allows verifiable stop-loss actions")
    if not current["cap"] or cap.cents > current["cap"] or cap.cents <= 0:
        raise ValueError("invalid budget")
    if variable == AdAdjustmentType.NEGATIVE_KEYWORD:
        term = next((t for t in current["terms"] if t["label"] == task["term"]), None)
        if not term or term["low"] or not term["mature"]:
            raise ValueError("ineligible term")
    days = scope.period.end - scope.period.start
    experiment_id = task["key"] + "-" + str(task["version"] + 1)
    experiment = validate_and_build_experiment(
        ExperimentDesignInput(
            experiment_id,
            shop.store_id,
            task["campaign"],
            task["term"] or task["sku"],
            today,
            today + days,
            task["goal"],
            f"ACOS {baseline['acos']} / {baseline['orders']} 单",
            (variable.value,),
            values["note"],
            values["metric"],
            ("贡献利润", "库存覆盖"),
            cap,
            task["currency"],
            task["window"],
            values["stop"],
            task["owner"],
            values["rollback"],
            Role.ADS_OPERATOR,
            variable,
            ("记录同期促销、调价与断货",),
        )
    )
    intent = build_experiment_control_plane_intent(experiment, idempotency_key=experiment_id)
    fx = shop.approval_fx
    assessment: PolicyReplayResult | ControlPlaneDecision
    decided_at = None
    if values["action"] == "preview":
        assessment = plane.replay(intent, fx=fx)
        approval_id = None
    else:
        assessment, timestamp = plane._evaluate_ad_task(intent, fx)
        approval_id = assessment.approval_id
        decided_at = timestamp.isoformat()
    if assessment.outcome == PolicyOutcome.DENY or not assessment.required_approvers:
        raise PermissionDenied("denied")
    return dict(
        id=experiment_id,
        approval_id=approval_id,
        stock_degraded=current["stock"] is None,
        stock_basis_note="缺少采购计划与实时库存数据，按止损安全降级放行"
        if current["stock"] is None
        else None,
        variable=variable.value,
        metric=values["metric"],
        change=values["note"],
        stop=values["stop"],
        rollback=values["rollback"],
        cap=cap.cents,
        observation=experiment.observation_window_days,
        approvers=list(assessment.required_approvers),
        approved_by=[],
        policy=assessment.policy_version,
        decided_at=decided_at,
        outcome=assessment.outcome.value,
        idempotency_key=intent.idempotency_key,
        risk=assessment.risk_level.value,
        rate=f"{fx.rate} / {fx.fx_date} / {fx.fx_source}" if fx else None,
    )


def _approve(task: Row, role: Role, action: str, note: str, plane: ControlPlane) -> Row:
    key = _sync(task, plane)
    if action == "approve":
        plane.approve(key, role)
    else:
        plane.reject(key, role, note)
    request = plane.get_approval(key)
    plan = task["plan"].copy()
    plan["approved_by"] = list(request.approved_by)
    return dict(
        status=request.state.value,
        plan=plan,
        approver=request.approved_by[-1] if action == "approve" else request.rejected_by,
    )


def observed(shop: Shop, task: Row, live_inventory: LiveInventory = None) -> Row:
    period = Period(date.fromisoformat(task["executed"]), date.fromisoformat(task["observe_until"]))
    if not shop.covered(period) or shop.version != task["caliber"]:
        return {}
    return _measure(shop, _scope(task, period), live_inventory)


def _review(
    shop: Shop, task: Row, body: Row, today: date, live_inventory: LiveInventory = None
) -> Row:
    after = observed(shop, task, live_inventory)
    if (
        not body.get("verdict")
        or task["due"] > today.isoformat()
        or not after
        or not after["mature"]
    ):
        raise ValueError("observation not mature")
    if not after["matched"] or after.get("profit") is None:
        raise ValueError("missing follow-up evidence")
    if not after["ready"] and body["verdict"] != "rollback":
        raise ValueError("evidence too weak")
    evidence = assess_experiment_interference(
        ExperimentInterferenceInput(
            task["key"],
            task["plan"]["variable"],
            tuple(body["changes"]),
            tuple(body["promotions"]),
            tuple(body["stockouts"]),
            tuple(body["competitors"]),
            task["plan"]["observation"],
        )
    )
    return dict(
        status="reviewed",
        after=after,
        verdict=body["verdict"],
        interference=list(evidence.interference_factors),
        caution=evidence.recommendation,
    )


def advance(
    shop: Shop,
    task: Row,
    body: Row,
    actor: Account,
    owners: list[str],
    plane: ControlPlane,
    today: date,
    live_inventory: LiveInventory = None,
) -> Row:
    action, status = body["action"], task["status"]
    update: Row = dict(action=action, note=body["note"], external_write=False)
    if action in {"approve", "reject"}:
        if status != "pending":
            raise ValueError("not pending")
        role = _decision(task, actor, action)
        if action == "approve" and not _proposal_basis(shop, task, live_inventory):
            raise EvidenceChangedError
        update.update(_approve(task, role, action, body["note"], plane))
    elif action == "assign" and status in {"new", "rejected"}:
        if actor.username not in {task["owner"], task["created_by"]}:
            raise PermissionDenied("owner")
        if body.get("owner") not in owners or not body.get("due"):
            raise ValueError("owner and due required")
        update.update(owner=body["owner"], due=body["due"])
    elif task["owner"] != actor.username:
        raise PermissionDenied("owner")
    elif action == "conclude" and status in {"new", "rejected"}:
        update.update(status="closed")
    elif action in {"preview", "submit"} and status in {"new", "rejected"}:
        plan = _design(shop, task, body, plane, today, live_inventory)
        update.update(status="preview" if action == "preview" else "pending", plan=plan)
    elif action == "execute" and status == "approved":
        if not body.get("reference"):
            raise ValueError("manual execution receipt required")
        plane._record_ad_execution(_sync(task, plane))
        end = today + timedelta(days=task["plan"]["observation"] - 1)
        update.update(
            status="observing",
            reference=body["reference"],
            executed=today.isoformat(),
            observe_until=end.isoformat(),
            due=(end + timedelta(days=task["window"])).isoformat(),
        )
    elif action == "review" and status == "observing":
        update.update(_review(shop, task, body, today, live_inventory))
    else:
        raise ValueError("invalid action")
    return {
        k: v for k, v in task.items() if k not in ("actor", "at", "approver", "version")
    } | update


def visible(
    shop: Shop,
    history: list[Row],
    actor: Account,
    *,
    finance: bool,
    live_inventory: LiveInventory = None,
) -> Row:
    task = history[-1].copy()
    scope = _scope(task)
    task["can_open"] = bool(
        shop.ads and shop.covered(scope.period) and scope.select(shop.ads, scope.period)
    )
    task["can_approve"] = False
    task["basis_changed"] = task["status"] == "pending" and not _proposal_basis(
        shop, task, live_inventory
    )
    if task["status"] == "pending":
        try:
            _decision(task, actor, "approve")
            task["can_approve"] = True
        except PermissionDenied:
            pass
    if task["status"] == "observing":
        task["after"] = observed(shop, task, live_inventory)
    if not finance:
        for field in ("baseline", "after"):
            if field in task:
                task[field] = {k: v for k, v in task[field].items() if k not in ("profit", "net")}
    task["history"] = [
        {
            k: v
            for k, v in e.items()
            if k
            in (
                "at",
                "actor",
                "action",
                "note",
                "owner",
                "status",
                "reference",
                "approver",
                "version",
                "plan",
            )
        }
        for e in history
    ]
    task.pop("request", None)
    return task
