from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date

from jun_commerce.domain.profit_reconciliation import (
    CaliberPenetrationReport,
    CaliberSummary,
    DiscrepancyItem,
    DiscrepancyStatus,
    EvidenceBackedHypothesisPack,
    ExchangeRateRepository,
    FeeDisputeInput,
    FeeDisputeResult,
    GroundedFinancialExplanation,
    MatchRecord,
    MonthEndAdjustment,
    MonthEndRefreshResult,
    MultiSkuProfitSummary,
    OrderEconomicRecord,
    OrderEconomicsRepository,
    ProfitBridgeResult,
    ReconciliationFeeRatePort,
    RefundCostReversalInput,
    RefundCostReversalResult,
    ReportVersionSnapshot,
    SensitivityScenario,
    SettlementRepository,
    analyze_caliber_penetration,
    build_discrepancy_table,
    build_evidence_backed_hypotheses,
    compare_single_factor_sensitivities,
    compute_multi_sku_contribution,
    compute_profit_bridge,
    evaluate_fee_dispute,
    evaluate_refund_cost_reversal,
    match_reconciliation_lines,
    rank_discrepancies,
    refresh_month_end_profit,
    render_deterministic_financial_explanation,
    sanitize_unverified_causal_claims,
    summarize_four_calibers,
    verify_financial_explanation_grounding,
)
from jun_commerce.domain.profit_reconciliation.p2_governance import (
    allowed_hypothesis_templates,
    apply_hypothesis_template_selection,
    discrepancy_question,
)
from jun_commerce.domain.profit_reconciliation.ports import DisputeScopePort
from jun_commerce.domain.shared import (
    ExchangeRate,
    LLMMessage,
    LLMPort,
    Money,
    RateConverter,
    StopReason,
)
from jun_commerce.domain.shared.text import unwrap_json_fence


@dataclass(frozen=True)
class ReconciliationReport:
    period: str
    store_id: str
    as_of: date
    matches: tuple[MatchRecord, ...]
    discrepancies: tuple[DiscrepancyItem, ...]
    row_expansion_count: int
    pending_verification_count: int
    missing_fee_rate_count: int
    fx_rate: ExchangeRate | None = None
    fx_rates: tuple[ExchangeRate, ...] = ()


@dataclass(frozen=True)
class ProfitReconciliationService:
    order_repo: OrderEconomicsRepository
    settlement_repo: SettlementRepository
    fx_repo: ExchangeRateRepository
    fee_rate_port: ReconciliationFeeRatePort | None = None
    converter: RateConverter | None = None
    llm: LLMPort | None = None

    def _rate(self, day: date, base: str, quote: str) -> ExchangeRate | None:
        lookup = getattr(self.fx_repo, "by_pair", None)
        rate: ExchangeRate | None
        if callable(lookup):
            rate = lookup(day, base, quote) or lookup(day, quote, base)
        else:
            rate = self.fx_repo.by_date(day)
        if rate is not None and {rate.base_currency, rate.quote_currency} == {base, quote}:
            return rate
        return None

    def _bridge(self, record: OrderEconomicRecord) -> ProfitBridgeResult:
        fallback = None
        currency = record.gross_sales.currency
        if record.cogs_cny is not None and record.fx_rate is None and currency != "CNY":
            fallback = self._rate(record.business_date, currency, "CNY")
        return compute_profit_bridge(record, fallback_fx_rate=fallback, converter=self.converter)

    def compute_order_profit_bridge(self, order_no: str) -> tuple[ProfitBridgeResult, ...]:
        return tuple(self._bridge(r) for r in self.order_repo.by_order_no(order_no))

    def sku_profit_bridges(
        self, *, store_id: str, period: str, sku_key: str
    ) -> tuple[tuple[ProfitBridgeResult, tuple[CaliberSummary, ...]], ...]:
        rows = []
        for record in self.order_repo.by_period(period, store_id):
            if record.sku_key != sku_key:
                continue
            bridge = self._bridge(record)
            rows.append((bridge, summarize_four_calibers(record, bridge=bridge)))
        return tuple(rows)

    def preview_profit_bridge(
        self, record: OrderEconomicRecord
    ) -> tuple[ProfitBridgeResult, tuple[CaliberSummary, ...]]:
        # Do not substitute a repository rate or another order with the same ID.
        bridge = compute_profit_bridge(record, converter=self.converter)
        return bridge, summarize_four_calibers(record, bridge=bridge)

    def summarize_order_calibers(self, order_no: str) -> tuple[tuple[CaliberSummary, ...], ...]:
        return tuple(
            summarize_four_calibers(r, bridge=self._bridge(r))
            for r in self.order_repo.by_order_no(order_no)
        )

    def reconcile_period(
        self,
        period: str,
        store_id: str,
        *,
        as_of: date,
        resolution_deadlines: Mapping[str, date] | None = None,
    ) -> ReconciliationReport:
        matches = match_reconciliation_lines(
            self.settlement_repo.expected_lines(period, store_id),
            self.settlement_repo.actual_lines(period, store_id),
        )
        items = build_discrepancy_table(
            matches,
            as_of=as_of,
            fee_rate_port=self.fee_rate_port,
            resolution_deadlines=resolution_deadlines,
        )
        currencies = {i.impact_amount.currency for i in items if i.impact_amount is not None}
        rates = tuple(
            rate
            for currency in sorted(currencies - {"USD"})
            if len(currencies) > 1
            and (rate := self._rate(as_of, "USD", currency)) is not None
            and rate.fx_date <= as_of
        )
        return ReconciliationReport(
            period=period,
            store_id=store_id,
            as_of=as_of,
            matches=matches,
            discrepancies=rank_discrepancies(items, fx_rates=rates),
            fx_rate=rates[0] if len(rates) == 1 else None,
            fx_rates=rates,
            row_expansion_count=sum(m.row_expansion_flag for m in matches),
            pending_verification_count=sum(
                i.status is DiscrepancyStatus.PENDING_VERIFICATION for i in items
            ),
            missing_fee_rate_count=sum(
                i.next_evidence.startswith(StopReason.MISSING_FEE_RATE.value) for i in items
            ),
        )

    def _order_records(self, order_nos: Sequence[str]) -> tuple[OrderEconomicRecord, ...]:
        records: list[OrderEconomicRecord] = []
        for order_no in dict.fromkeys(order_nos):
            lines = self.order_repo.by_order_no(order_no)
            if not lines:
                raise ValueError("所选订单缺少经济明细")
            records.extend(lines)
        return tuple(records)

    def compute_multi_sku_profit(self, order_nos: Sequence[str]) -> MultiSkuProfitSummary:
        return compute_multi_sku_contribution(
            tuple(self._bridge(r) for r in self._order_records(order_nos))
        )

    def analyze_order_caliber_penetration(
        self, order_nos: Sequence[str] | None = None
    ) -> CaliberPenetrationReport:
        records: list[OrderEconomicRecord] = []
        missing: list[str] = []
        for order_no in dict.fromkeys(order_nos or ()):
            lines = self.order_repo.by_order_no(order_no)
            if not lines:
                missing.append(order_no)
            records.extend(lines)
        return analyze_caliber_penetration(
            records, missing_order_nos=missing, bridges=tuple(self._bridge(r) for r in records)
        )

    def evaluate_dispute(self, item: FeeDisputeInput) -> FeeDisputeResult:
        version = item.fee_schedule_version
        port = self.fee_rate_port
        verified = (
            port is not None
            and version is not None
            and bool(version.strip())
            and callable(getattr(port, "is_valid", None))
            and port.is_valid(version, item.transaction_date) is True
            and isinstance(port, DisputeScopePort)
            and port.matches_dispute_scope(
                version, item.transaction_date, item.region, item.fee_type, item.product_spec
            )
            is True
        )
        return evaluate_fee_dispute(item, fee_schedule_verified=verified)

    def evaluate_refund_reversal(self, item: RefundCostReversalInput) -> RefundCostReversalResult:
        return evaluate_refund_cost_reversal(item)

    def analyze_order_sensitivity(
        self, order_no: str, delta: Money
    ) -> tuple[SensitivityScenario, ...]:
        bridges = self.compute_order_profit_bridge(order_no)
        baseline = bridges[0] if len(bridges) == 1 else compute_multi_sku_contribution(bridges)
        return compare_single_factor_sensitivities(baseline, delta)

    def refresh_month_end_report(
        self,
        *,
        prior: ReportVersionSnapshot,
        adjustments: Sequence[MonthEndAdjustment],
        new_caliber_version: str,
        new_as_of: date,
    ) -> MonthEndRefreshResult:
        return refresh_month_end_profit(
            prior, adjustments, new_caliber_version=new_caliber_version, new_as_of=new_as_of
        )

    def explain_financial_result(
        self,
        *,
        order_nos: Sequence[str],
        period: str | None = None,
        store_id: str | None = None,
        as_of: date | None = None,
        evidence_refs: Sequence[str] = (),
        candidate_text: str | None = None,
    ) -> GroundedFinancialExplanation:
        records = self._order_records(order_nos)
        discrepancies: tuple[DiscrepancyItem, ...] = ()
        fx_rates: tuple[ExchangeRate, ...] = ()
        if period is not None and store_id is not None and as_of is not None:
            if any(record.store_id != store_id for record in records):
                raise ValueError("所选订单与对账店铺不一致")
            report = self.reconcile_period(period, store_id, as_of=as_of)
            selected = {record.order_no for record in records}
            discrepancies = tuple(
                item for item in report.discrepancies if item.source_order_no in selected
            )
            fx_rates = report.fx_rates
        bridges = tuple(self._bridge(r) for r in records)
        bridge = bridges[0] if len(bridges) == 1 else compute_multi_sku_contribution(bridges)
        det = render_deterministic_financial_explanation(
            bridge=bridge,
            discrepancies=discrepancies,
            evidence_refs=evidence_refs,
            fx_rates=fx_rates,
        )
        from_llm = candidate_text is None
        if candidate_text is None:
            if self.llm is None:
                return det
            try:
                candidate_text = self.llm.complete(
                    (
                        LLMMessage(
                            "system", "仅润色财务解释，保留全部字段、顺序和原值，禁止新增结论。"
                        ),
                        LLMMessage("user", det.summary),
                    ),
                    temperature=0.0,
                ).content
            except Exception:
                return replace(det, used_fallback=True, fallback_reason="llm_error")

        _, flags = sanitize_unverified_causal_claims(candidate_text)
        valid, reason = verify_financial_explanation_grounding(candidate_text, det)
        if not valid:
            return replace(
                det, used_fallback=True, fallback_reason=reason, flagged_causal_phrases=flags
            )
        return replace(det, summary=candidate_text.strip(), used_llm=from_llm)

    def propose_discrepancy_hypotheses(
        self,
        period: str,
        store_id: str,
        *,
        as_of: date,
        resolution_deadlines: Mapping[str, date] | None = None,
        finance_owner: str = "财务负责人",
    ) -> EvidenceBackedHypothesisPack:
        report = self.reconcile_period(
            period, store_id, as_of=as_of, resolution_deadlines=resolution_deadlines
        )
        pack = build_evidence_backed_hypotheses(
            subject_id=f"{store_id}:{period}",
            as_of=as_of,
            discrepancies=report.discrepancies,
            fx_rates=report.fx_rates,
            finance_owner=finance_owner,
        )
        return select_hypotheses(pack, report.discrepancies, self.llm)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate selection field")
    return fields


def select_hypotheses(
    pack: EvidenceBackedHypothesisPack, items: Sequence[DiscrepancyItem], llm: LLMPort | None
) -> EvidenceBackedHypothesisPack:
    if llm is None or not pack.hypotheses:
        return pack
    evidence = [
        dict(
            discrepancy_id=h.discrepancy_id,
            impact_amount=asdict(h.impact_amount) if h.impact_amount is not None else None,
            difference=asdict(item.difference) if item.difference is not None else None,
            evidence_sources=item.evidence_sources,
            fee_rate_version=item.fee_rate_version,
            discrepancy_status=h.discrepancy_status.value,
            next_evidence=h.evidence_checklist,
            question=discrepancy_question(item),
            options=[
                template.selection(h.discrepancy_id)
                for template in allowed_hypothesis_templates(item)
            ],
        )
        for h, item in zip(pack.hypotheses, items, strict=True)
    ]
    messages = (
        LLMMessage(
            "system",
            "按原顺序为每条差异从 options 中原样选择一个对象。"
            "standard 为常规核对，source 增加原始凭证对应关系核对。仅返回 JSON 数组。",
        ),
        LLMMessage("user", json.dumps(evidence, ensure_ascii=False)),
    )
    try:
        content = llm.complete(messages, temperature=0.0).content
    except Exception:
        return pack
    if not isinstance(content, str):
        return pack
    try:
        rows = json.loads(unwrap_json_fence(content), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return pack
    return apply_hypothesis_template_selection(pack, items, rows)
