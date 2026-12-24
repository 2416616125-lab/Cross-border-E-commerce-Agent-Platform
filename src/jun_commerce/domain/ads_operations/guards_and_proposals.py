from ..shared.control_plane import ActionIntent, ActionType, Role
from ..shared.evidence import StopReason
from ..shared.money import Money
from .models import (
    AdAdjustmentProposal,
    AdAdjustmentType,
    FunnelMetrics,
    GuardDecision,
    _count,
    _require_proposer,
    _required,
)


def evaluate_search_term_verdict(
    metrics: FunnelMetrics, *, min_clicks: int | None = None
) -> GuardDecision:
    effective_min_clicks = metrics.min_clicks_threshold
    if min_clicks is not None:
        _count(min_clicks, positive=True)
        effective_min_clicks = max(effective_min_clicks, min_clicks)
    if not metrics.attribution_mature:
        cutoff = metrics.observation_cutoff
        return GuardDecision(
            allowed=False,
            stop_reason=None,
            reason=f"归因窗口尚未成熟（观察截点 {cutoff.isoformat()}），不得急下结论",
            alternative_suggestion=(
                "建议等待归因窗口回补完成后再复核；期间仅可按预算上限控险，不作统计无效断言"
            ),
            observation_cutoff=cutoff,
        )
    if (
        metrics.low_sample_warning is not None
        or metrics.clicks < effective_min_clicks
        or metrics.attributed_orders == 0
    ):
        return GuardDecision(
            False,
            None,
            "样本不足或零订单，拒绝断言该搜索词/投放对象已证实无效",
            "建议设定预算上限继续观察，若暂停须以预算风控为由而非统计无效结论",
            metrics.observation_cutoff,
        )
    return GuardDecision(
        True,
        None,
        "样本达到最低要求",
        "平台归因非因果增量，仍须结合利润与库存约束复核",
        metrics.observation_cutoff,
    )


def create_ad_adjustment_proposal(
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
) -> AdAdjustmentProposal:
    _require_proposer(requested_by_role)
    if (
        not isinstance(currency, str)
        or not currency.strip()
        or type(attribution_window_days) is not int
        or attribution_window_days <= 0
    ):
        raise ValueError(StopReason.MISSING_ATTRIBUTION_OR_CURRENCY.value)
    return AdAdjustmentProposal(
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


def build_control_plane_intent(
    proposal: AdAdjustmentProposal, *, idempotency_key: str
) -> ActionIntent:
    if not isinstance(proposal, AdAdjustmentProposal):
        raise TypeError("expected AdAdjustmentProposal")
    _required(idempotency_key=idempotency_key)
    return ActionIntent(
        intent_id=proposal.proposal_id,
        action_type=ActionType.AD_ADJUSTMENT,
        object_ref=f"{proposal.store_id}:{proposal.campaign_id}",
        amount=proposal.budget_cap,
        reversibility=True,
        idempotency_key=idempotency_key,
        actor_role=proposal.requested_by_role,
    )
