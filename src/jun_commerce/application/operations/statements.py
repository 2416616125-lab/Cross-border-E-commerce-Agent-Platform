"""Match statements by batch and keep difference handling separate from cash receipts."""

import csv
import re
from calendar import monthrange
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from io import StringIO
from json import dumps

from jun_commerce.domain.profit_reconciliation import (
    MonthEndAdjustment,
    MonthEndAdjustmentType,
    ReportVersionSnapshot,
    SignSemantics,
    build_discrepancy_table,
    compute_multi_sku_contribution,
    match_reconciliation_lines,
    refresh_month_end_profit,
)
from jun_commerce.domain.shared import Money
from jun_commerce.domain.shared.control_plane import PermissionDenied
from jun_commerce.infrastructure.repositories.operations import ChangedError

from .reporting import Period, Row, Settlement, Shop, calculate, cents

History = dict[str, list[Row]]


def identity(*parts: object) -> str:
    return sha256(dumps(parts, ensure_ascii=False).encode()).hexdigest()[:24]


def _net(batch: Settlement, expected: bool) -> int | None:
    lines = batch.expected if expected else batch.actual
    if not lines or any(v.sign_semantics is SignSemantics.UNKNOWN for v in lines):
        return None
    return sum(
        v.amount.cents * (1 if v.sign_semantics is SignSemantics.RECEIVABLE else -1) for v in lines
    )


def _batch(shop: Shop, batch: Settlement, history: History) -> Row:
    matches = match_reconciliation_lines(batch.expected, batch.actual)
    rows, issues = [], []
    for match in matches:
        order = match.key.order_no
        fee = match.key.transaction_type
        key = identity(batch.month, batch.key, order, fee, match.key.currency)
        row = dict(
            key=key,
            batch=batch.key,
            order=order,
            fee=fee,
            start=batch.period.start.isoformat(),
            end=batch.period.end.isoformat(),
            currency=match.key.currency,
            expected_ids=list(match.expected_record_ids),
            actual_ids=list(match.actual_record_ids),
            expected=cents(match.expected_amount),
            actual=cents(match.actual_amount),
            difference=cents(match.difference),
            direction=match.sign_semantics.value,
            expanded=match.row_expansion_flag,
            fee_version=match.fee_rate_version,
            evidence=[s for s in match.evidence_sources if not s.startswith("key:")],
        )
        rows.append(row)
        gap = build_discrepancy_table((match,), as_of=shop.as_of, fee_rate_port=shop.rates)
        if not gap:
            continue
        due = batch.deadlines.get(order, batch.due)
        events = history.get(key, [])
        last = events[-1] if events else {}
        fingerprint = identity(row)
        changed = last.get("source", fingerprint) != fingerprint
        status = "pending" if changed else last.get("status", "pending")
        recorded_by = verified_by = None
        if not changed and status in {"review", "verified"}:
            receipt = next((e for e in reversed(events) if e.get("action") == "receipt"), {})
            recorded_by = receipt.get("recorded_by") or receipt.get("actor") or None
            if status == "verified":
                verification = next(
                    (e for e in reversed(events) if e.get("action") == "verify"), {}
                )
                verified_by = verification.get("verified_by") or verification.get("actor")
        issues.append(
            row
            | dict(
                hypothesis=gap[0].hypothesis,
                reason=gap[0].confidence_basis,
                next=gap[0].next_evidence.replace("missing_fee_rate", "").strip(),
                source=fingerprint,
                changed=changed,
                version=len(events),
                history=events,
                status=status,
                recorded_by=recorded_by,
                verified_by=verified_by,
                legacy_unattributed_receipt=status == "review" and recorded_by is None,
                owner=last.get("owner"),
                due=last.get("due") or (due.isoformat() if due else None),
                recovered=last.get("recovered", 0) if status == "verified" else 0,
                reference=last.get("reference") if not changed else None,
                candidate=last.get("recovered", 0) if status == "review" else 0,
            )
        )
    return dict(
        id=batch.key,
        start=batch.period.start.isoformat(),
        end=batch.period.end.isoformat(),
        expected=_net(batch, True),
        actual=_net(batch, False),
        received=sum(r[2] for r in batch.bank) if batch.bank else None,
        receipts=[dict(id=k, date=day.isoformat(), amount=v) for k, day, v in batch.bank],
        rows=rows,
        issues=issues,
    )


def statement_report(
    shop: Shop, month: str, history: History, snapshots: list[Row], *, period: Period | None = None
) -> Row:
    batches = [
        _batch(shop, b, history)
        for b in shop.batches
        if (period.includes(b.period.end) if period else b.month == month)
    ]
    issues = [item for b in batches for item in b["issues"]]
    issues.sort(
        key=lambda r: (
            r["status"] in ("verified", "normal"),
            r["due"] or "9999",
            -abs(r["difference"] or 0),
        )
    )
    opened = [item for item in issues if item["status"] not in ("verified", "normal")]
    known = sum(abs(i["difference"] or 0) for i in opened)
    unknown = sum(i["difference"] is None for i in opened)

    def total(field: str) -> int | None:
        if not batches or any(b[field] is None for b in batches):
            return None
        return sum(b[field] for b in batches)

    return dict(
        month=month,
        batches=batches,
        issues=issues,
        expected=total("expected"),
        actual=total("actual"),
        received=total("received"),
        count=len(opened),
        known=known,
        unknown=unknown,
        unresolved=None if unknown else known,
        unmatched=sum(i["actual"] is None or i["expected"] is None for i in opened),
        due=min((i["due"] for i in opened if i["due"]), default=None),
        recovered=sum(i["recovered"] for i in issues),
        snapshots=snapshots,
        locked=bool(snapshots and snapshots[-1]["action"] == "lock"),
    )


class SoDViolationError(PermissionDenied):
    """Receipt recording and verification require separate accounts."""


def update_issue(item: Row, body: Row, owners: list[str], *, actor: str | None = None) -> Row:
    action, status = body["action"], item["status"]
    actor_name = (actor or "").strip()
    attribution: Row = {}
    if status == "review" and action != "verify":
        raise ValueError("pending review requires independent verification")
    if action == "receipt":
        if not actor_name:
            raise SoDViolationError("receipt requires authenticated actor")
        attribution["recorded_by"] = actor_name
    if action == "verify":
        if status != "review":
            raise ValueError("unsupported action")
        if not actor_name:
            raise SoDViolationError("verification requires authenticated reviewer")
        recorder = item.get("recorded_by")
        if recorder == actor_name:
            raise SoDViolationError(
                "Segregation of duties violation: reviewer must differ from receipt recorder"
            )
        if not recorder and (not item.get("owner") or actor_name == item["owner"]):
            raise SoDViolationError(
                "Legacy unattributed receipt requires an independent finance reviewer"
            )
        attribution.update(recorded_by=recorder, verified_by=actor_name)
    owner = body.get("owner") or item["owner"]
    due = body.get("due") or item["due"]
    reference = body.get("reference")
    if status in {"verified", "normal"} or owner not in owners or not due:
        raise ValueError("closed or unassigned")
    recovered = 0
    if action == "assign":
        new = "tracking"
    elif action == "normal":
        if not reference or item["difference"] is None:
            raise ValueError("resolution requires evidence and a known sign")
        new = "normal"
    elif action in {"claim", "reply"}:
        if not reference or (action == "reply" and status != "claimed"):
            raise ValueError("external evidence missing")
        new = "claimed" if action == "claim" else "replied"
    elif action == "receipt":
        if not reference or not body.get("recovered") or item["difference"] is None:
            raise ValueError("reference and confirmed amount required")
        recovered = Money.from_str(body["recovered"], item["currency"]).cents
        if recovered < 0 or recovered > abs(item["difference"]):
            raise ValueError("unsubstantiated recovery")
        if recovered and (item["difference"] > 0) != (item["direction"] == "deduction"):
            raise ValueError("cannot claim a favorable difference as recovered")
        new = "review"
    elif action == "verify" and status == "review":
        reference = item["reference"]
        recovered = item["candidate"]
        new = "verified"
    else:
        raise ValueError("unsupported action")
    return dict(
        action=action,
        note=body["note"],
        status=new,
        **attribution,
        owner=owner,
        due=due,
        recovered=recovered,
        reference=reference,
        source=item["source"],
        order=item["order"],
        batch=item["batch"],
        fee=item["fee"],
        expected=item["expected"],
        actual=item["actual"],
        evidence=item["evidence"],
        difference=item["difference"],
    )


def month_period(name: str) -> Period:
    first = date.fromisoformat(name + "-01")
    return Period(first, first.replace(day=monthrange(first.year, first.month)[1]))


def monthly_basis(shop: Shop, statement: Row) -> str:
    """Identify what is being reviewed, independently of export time and line order."""
    period = month_period(statement["month"])
    lines = []
    for line in sorted(shop.select(period), key=lambda v: v.key):
        payload = asdict(line)
        del payload["record"]["as_of"]
        lines.append(payload)
    batches = [
        (
            b["id"],
            sorted(b["rows"], key=lambda row: row["key"]),
            sorted(b["receipts"], key=lambda row: row["id"]),
            sorted((i["key"], i["version"]) for i in b["issues"]),
        )
        for b in sorted(statement["batches"], key=lambda row: row["id"])
    ]
    values = (shop.store_id, shop.version, shop.covered(period), lines, batches)
    return sha256(dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:24]


def month_snapshot(shop: Shop, statement: Row, body: Row, today: date) -> Row:
    month = statement["month"]
    period = month_period(month)
    rows = calculate(shop.select(period))
    if not rows or statement["locked"]:
        raise ValueError("missing basis or locked")
    summary = compute_multi_sku_contribution([r.bridge for r in rows])
    amount = summary.total_contribution_profit
    if amount is None:
        raise ValueError("incomplete costs")
    snapshots = statement["snapshots"]
    last = snapshots[-1] if snapshots else {}
    basis = statement["basis"]
    # Rebuild from the current export, never from an obsolete total.
    carried = sum(v["delta"] for v in snapshots if v.get("currency", "USD") == shop.currency)
    before = amount.cents + carried
    full = shop.covered(period)
    common = dict(
        currency=shop.currency,
        note=body["note"],
        action=body["action"],
        basis=basis,
        complete=full,
        carried=carried,
        base=amount.cents,
        before=before,
        after=before,
        bill_count=len(statement["batches"]),
        expected=statement["expected"],
        actual=statement["actual"],
        received=statement["received"],
        open=statement["count"],
        as_of=shop.as_of.isoformat(),
        caliber=shop.version,
    )
    if body["action"] == "lock":
        if (
            not full
            or period.end > today
            or statement["count"]
            or last.get("basis") != basis
            or not last.get("complete")
        ):
            raise ValueError("cannot lock an open or unreviewed month")
        return common
    if body["kind"] == "review":
        if any(body.get(field) is not None for field in ("reference", "amount", "effective")):
            raise ValueError("unexpected adjustment in review")
        return common | dict(kind="review", delta=0)
    ref, raw, effective = body.get("reference"), body.get("amount"), body.get("effective")
    if not ref or not raw or not effective or any(s.get("reference") == ref for s in snapshots):
        raise ValueError("adjustment requires unique receipt")
    when = date.fromisoformat(effective)
    if not period.start <= when <= today:
        raise ValueError("invalid posting date")
    prior = ReportVersionSnapshot(
        shop.version,
        period.start,
        shop.as_of,
        shop.store_id + "/" + month,
        Money(before, shop.currency),
        summary.deduction_scope,
    )
    change = Money.from_str(raw, shop.currency)
    if not change.cents or (body["kind"] == "refund" and change.cents > 0):
        raise ValueError("invalid adjustment direction")
    adjustment = MonthEndAdjustment(
        ref,
        MonthEndAdjustmentType(body["kind"]),
        change,
        body["note"],
        when,
    )
    result = refresh_month_end_profit(
        prior,
        [adjustment],
        new_caliber_version=shop.version + f".{len(snapshots) + 1}",
        new_as_of=max(shop.as_of, when),
    )
    return common | dict(
        reference=ref,
        kind=body["kind"],
        effective=effective,
        delta=adjustment.amount_delta.cents,
        after=cents(result.refreshed_snapshot.contribution_profit),
    )


def parse_evidence_import(
    shop: Shop, bill: Row, body: Row, *, existing_references: set[str], imports: Sequence[Row] = ()
) -> Row:
    kind = body["evidence_type"]
    if kind not in ("bank_receipt", "platform_dispute"):
        raise ValueError("invalid evidence type")
    required = {"reference", "evidence_date", "amount"}
    optional = {"currency", "order_no", "issue_key", "batch_id", "summary"}
    rows: list[Row] = []
    if body["format"] == "csv" and body.get("items") is None:
        content = body.get("csv_content")
        if not isinstance(content, str) or len(content) > 200000:
            raise ValueError("invalid CSV")
        try:
            reader = csv.DictReader(StringIO(content, newline=""), strict=True)
            names = reader.fieldnames or []
            if not required <= set(names) <= required | optional or len(set(names)) != len(names):
                raise ValueError("invalid CSV columns")
            for row in reader:
                if len(rows) >= 200:
                    raise ValueError("too many rows")
                rows.append(row)
        except csv.Error as exc:
            raise ValueError("invalid CSV") from exc
    elif body["format"] == "json" and body.get("csv_content") is None:
        rows = body.get("items") or []
    if not isinstance(rows, list) or not 1 <= len(rows) <= 200:
        raise ValueError("expected 1..200 rows")
    issues = {i["key"] for i in bill["issues"]}
    batches = {b["id"] for b in bill["batches"]}
    seen: set[str] = set()
    items: list[Row] = []
    for raw in rows:
        if (
            not isinstance(raw, dict)
            or not required <= raw.keys() <= required | optional
            or any(
                not isinstance(v, str) and (k in required or v is not None) for k, v in raw.items()
            )
        ):
            raise ValueError("invalid evidence fields")
        item: Row = {k: (v or "").strip() for k, v in raw.items() if v and v.strip()}
        if not required <= item.keys():
            raise ValueError("missing evidence fields")
        ref = item["reference"]
        if ref in seen:
            raise ChangedError
        seen.add(ref)
        day = date.fromisoformat(item["evidence_date"])
        if day.isoformat() != item["evidence_date"]:
            raise ValueError("invalid date")
        currency = item.setdefault("currency", shop.currency)
        amount = item.pop("amount")
        if currency != shop.currency or not re.fullmatch(r"-?[0-9]{1,15}(?:\.[0-9]{1,2})?", amount):
            raise ValueError("invalid evidence amount")
        item["amount_cents"] = Money.from_str(amount, currency).cents
        if ("issue_key" in item and item["issue_key"] not in issues) or (
            "batch_id" in item and item["batch_id"] not in batches
        ):
            raise ValueError("unknown evidence link")
        items.append(item)
    key = body.get("idempotency_key")
    for prior in imports:
        if key and prior["idempotency_key"] == key:
            if prior["items"] != items or prior["evidence_type"] != kind:
                raise ChangedError
            return dict(prior, replayed=True)
    if seen & existing_references:
        raise ChangedError
    return dict(
        store_id=shop.store_id,
        month=bill["month"],
        evidence_type=kind,
        imported_count=len(items),
        items=items,
        idempotency_key=key,
        replayed=False,
        external_bank_call=False,
        auto_cost_reversal=False,
    )
