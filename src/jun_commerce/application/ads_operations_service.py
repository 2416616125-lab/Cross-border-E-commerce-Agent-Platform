from dataclasses import dataclass
from datetime import date

from ..domain.ads_operations import (
    AdAdjustmentProposal,
    AdAdjustmentType,
    AdTrafficRepository,
    FunnelAggregationResult,
    FunnelMetrics,
    GuardDecision,
    build_control_plane_intent,
    create_ad_adjustment_proposal,
    evaluate_search_term_verdict,
    group_and_aggregate_funnel,
)
from ..domain.shared.control_plane import ApprovalState, ControlPlane, PolicyOutcome, Role
from ..domain.shared.fx import ExchangeRate
from ..domain.shared.money import Money
from .supply_chain_service import _key_lock


@dataclass(frozen=True)
class AdProposalSubmission:
    proposal: AdAdjustmentProposal
    policy_outcome: PolicyOutcome
    approval_id: str | None
    approval_state: ApprovalState | None
    status_note: str
    executed_externally: bool = False

    def __post_init__(self) -> None:
        if self.executed_externally is not False:
            raise ValueError("禁止执行外部广告修改")


@dataclass
class AdsOperationsService:
    traffic_repo: AdTrafficRepository
    control_plane: ControlPlane | None = None
    policy_version: str | None = None

    def analyze_funnel(
        self,
        store_id: str,
        *,
        observation_cutoff: date,
        start_date: date | None = None,
        end_date: date | None = None,
        campaign_id: str | None = None,
        min_clicks_for_conclusion: int = 30,
    ) -> FunnelAggregationResult:
        facts = self.traffic_repo.list_facts(
            store_id, start_date=start_date, end_date=end_date, campaign_id=campaign_id
        )
        return group_and_aggregate_funnel(
            facts,
            observation_cutoff=observation_cutoff,
            min_clicks_for_conclusion=min_clicks_for_conclusion,
        )

    def evaluate_search_term_guard(
        self, metrics: FunnelMetrics, *, min_clicks: int | None = None
    ) -> GuardDecision:
        return evaluate_search_term_verdict(metrics, min_clicks=min_clicks)

    def propose_adjustment(
        self,
        *,
        proposal_id: str,
        store_id: str,
        campaign_id: str,
        currency: str | None,
        attribution_window_days: int | None,
        adjustment_type: AdAdjustmentType,
        why_change: str,
        what_to_change: str,
        observation_window_days: int,
        stop_or_rollback_evidence: str,
        budget_cap: Money,
        owner: str,
        requested_by_role: Role,
        idempotency_key: str,
        fx_rate: ExchangeRate | None = None,
    ) -> AdProposalSubmission:
        proposal = create_ad_adjustment_proposal(
            proposal_id=proposal_id,
            store_id=store_id,
            campaign_id=campaign_id,
            currency=currency,
            attribution_window_days=attribution_window_days,
            adjustment_type=adjustment_type,
            why_change=why_change,
            what_to_change=what_to_change,
            observation_window_days=observation_window_days,
            stop_or_rollback_evidence=stop_or_rollback_evidence,
            budget_cap=budget_cap,
            owner=owner,
            requested_by_role=requested_by_role,
        )
        intent = build_control_plane_intent(proposal, idempotency_key=idempotency_key)
        plane = self.control_plane
        if plane is None:
            return AdProposalSubmission(
                proposal,
                PolicyOutcome.APPROVAL,
                None,
                ApprovalState.DRAFT,
                "仅生成待审批建议单，未执行外部广告修改",
            )

        # 审批编号取决于账本长度，与供应链共用同一把账本锁。
        with _key_lock(plane, "ledger"):
            if (
                self.policy_version is not None
                and self.policy_version != plane.policy_registry.active.version
            ):
                raise ValueError("指定策略版本与当前生效版本不一致")
            decision = plane.evaluate(intent, fx=fx_rate)

        if decision.outcome == PolicyOutcome.DENY:
            return AdProposalSubmission(proposal, decision.outcome, None, None, "策略拒绝广告调整")

        approval_id = decision.approval_id
        state = plane.get_approval(approval_id).state if approval_id else ApprovalState.DRAFT
        return AdProposalSubmission(
            proposal,
            decision.outcome,
            approval_id,
            state,
            "须经人工审批后由外部手动执行，未执行外部广告修改",
        )
