from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from threading import Lock
from weakref import WeakKeyDictionary

from ..domain.ads_operations import (
    AdAdjustmentProposal,
    AdAdjustmentType,
    AdDimension,
    AdTrafficFact,
    AdTrafficRepository,
    BrandSplitReport,
    BusinessModel,
    BusinessModelConstraints,
    BusinessModelDecision,
    DataQualityAuditReport,
    DrilldownFilter,
    DrilldownResult,
    ExperimentDesignInput,
    FunnelAggregationResult,
    FunnelDiagnosis,
    FunnelMetrics,
    GuardDecision,
    SingleVariableExperiment,
    assess_experiment_interference,
    build_control_plane_intent,
    build_experiment_control_plane_intent,
    build_inventory_ads_decision_card,
    create_ad_adjustment_proposal,
    detect_ad_data_quality_issues,
    diagnose_funnel,
    drilldown_anomaly,
    estimate_ad_breakeven_budget,
    evaluate_search_term_verdict,
    filter_dimension_facts,
    group_and_aggregate_funnel,
    recommend_by_business_model,
    review_search_terms,
    separate_brand_and_non_brand,
    validate_and_build_experiment,
)
from ..domain.shared.control_plane import (
    ActionIntent,
    ActionLedger,
    ApprovalState,
    ControlPlane,
    PolicyOutcome,
    Role,
)
from ..domain.shared.fx import ExchangeRate
from ..domain.shared.money import CurrencyMismatchError, Money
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


@dataclass(frozen=True)
class ExperimentSubmission:
    experiment: SingleVariableExperiment
    policy_outcome: PolicyOutcome
    approval_id: str | None
    approval_state: ApprovalState | None
    status_note: str
    idempotent_replay: bool = False
    executed_externally: bool = False

    def __post_init__(self) -> None:
        if self.executed_externally is not False:
            raise ValueError("禁止执行外部广告修改")


_Submission = AdProposalSubmission | ExperimentSubmission
# ControlPlane 不支持弱引用，记录随账本释放，按控制面实例分区。
_records: WeakKeyDictionary[ActionLedger, dict[tuple[int, str], _Submission]] = WeakKeyDictionary()
_records_lock = Lock()


def _same_item(
    left: AdAdjustmentProposal | SingleVariableExperiment,
    right: AdAdjustmentProposal | SingleVariableExperiment,
) -> bool:
    if type(left) is not type(right):
        return False
    try:
        return left == right
    except CurrencyMismatchError:
        return False


@dataclass
class AdsOperationsService:
    traffic_repo: AdTrafficRepository
    control_plane: ControlPlane | None = None
    policy_version: str | None = None

    estimate_breakeven_budget = staticmethod(estimate_ad_breakeven_budget)
    build_inventory_decision_card = staticmethod(build_inventory_ads_decision_card)
    assess_experiment_interference = staticmethod(assess_experiment_interference)
    review_search_terms = staticmethod(review_search_terms)

    def analyze_brand_split(
        self,
        store_id: str,
        *,
        brand_terms: Sequence[str],
        observation_cutoff: date,
        start_date: date | None = None,
        end_date: date | None = None,
        campaign_id: str | None = None,
        sku: str | None = None,
        attribution_window_days: int | None = None,
        min_clicks_for_conclusion: int = 30,
    ) -> BrandSplitReport:
        facts = self.traffic_repo.list_facts(
            store_id,
            start_date=start_date,
            end_date=end_date,
            campaign_id=campaign_id,
            sku=sku,
            attribution_window_days=attribution_window_days,
        )
        return separate_brand_and_non_brand(
            facts,
            brand_terms=brand_terms,
            observation_cutoff=observation_cutoff,
            min_clicks_for_conclusion=min_clicks_for_conclusion,
        )

    def audit_data_quality(
        self,
        store_id: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        campaign_id: str | None = None,
        sku: str | None = None,
        attribution_window_days: int | None = None,
        expected_campaign_ids: Sequence[str] = (),
        expected_currencies: Sequence[str] = (),
        expected_attribution_windows: Sequence[int] = (),
    ) -> DataQualityAuditReport:
        facts = self.traffic_repo.list_facts(
            store_id,
            start_date=start_date,
            end_date=end_date,
            campaign_id=campaign_id,
            sku=sku,
            attribution_window_days=attribution_window_days,
        )
        return detect_ad_data_quality_issues(
            facts,
            expected_campaign_ids=expected_campaign_ids,
            expected_currencies=expected_currencies,
            expected_attribution_windows=expected_attribution_windows,
        )

    def analyze_funnel(
        self,
        store_id: str,
        *,
        observation_cutoff: date,
        start_date: date | None = None,
        end_date: date | None = None,
        campaign_id: str | None = None,
        sku: str | None = None,
        min_clicks_for_conclusion: int = 30,
    ) -> FunnelAggregationResult:
        facts = self.traffic_repo.list_facts(
            store_id, start_date=start_date, end_date=end_date, campaign_id=campaign_id, sku=sku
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
        result = self._submit(proposal, intent, fx_rate)
        assert isinstance(result, AdProposalSubmission)
        return result

    def _facts(self, scope: DrilldownFilter) -> tuple[AdTrafficFact, ...]:
        return tuple(
            self.traffic_repo.list_facts(
                scope.store_id,
                start_date=scope.start_date,
                end_date=scope.end_date,
                campaign_id=scope.campaign_id,
                sku=scope.sku,
                attribution_window_days=scope.attribution_window_days,
            )
        )

    def read_dimension_facts(
        self,
        store_id: str,
        *,
        dimension: AdDimension,
        start_date: date | None = None,
        end_date: date | None = None,
        campaign_id: str | None = None,
        sku: str | None = None,
        attribution_window_days: int | None = None,
        currency: str | None = None,
    ) -> tuple[AdTrafficFact, ...]:
        scope = DrilldownFilter(
            store_id,
            dimension,
            start_date,
            end_date,
            campaign_id,
            sku,
            attribution_window_days,
            currency,
        )
        return filter_dimension_facts(self._facts(scope), scope)

    def drilldown_anomaly(
        self,
        store_id: str,
        *,
        campaign_id: str,
        dimension: AdDimension,
        observation_cutoff: date,
        start_date: date | None = None,
        end_date: date | None = None,
        sku: str | None = None,
        attribution_window_days: int | None = None,
        currency: str | None = None,
        min_clicks_for_conclusion: int = 30,
    ) -> DrilldownResult:
        scope = DrilldownFilter(
            store_id,
            dimension,
            start_date,
            end_date,
            campaign_id,
            sku,
            attribution_window_days,
            currency,
        )
        return drilldown_anomaly(
            self._facts(scope),
            drill_filter=scope,
            observation_cutoff=observation_cutoff,
            min_clicks_for_conclusion=min_clicks_for_conclusion,
        )

    def diagnose_funnel(
        self,
        metrics: FunnelMetrics,
        *,
        min_impressions: int = 1000,
        min_ctr: Decimal = Decimal("0.005"),
        min_cvr: Decimal = Decimal("0.05"),
    ) -> FunnelDiagnosis:
        return diagnose_funnel(
            metrics, min_impressions=min_impressions, min_ctr=min_ctr, min_cvr=min_cvr
        )

    def recommend_by_business_model(
        self,
        business_model: BusinessModel,
        metrics: FunnelMetrics,
        *,
        constraints: BusinessModelConstraints | None = None,
    ) -> BusinessModelDecision:
        return recommend_by_business_model(business_model, metrics, constraints=constraints)

    @staticmethod
    def preview_experiment(design: ExperimentDesignInput) -> ExperimentSubmission:
        return ExperimentSubmission(
            validate_and_build_experiment(design),
            PolicyOutcome.APPROVAL,
            None,
            ApprovalState.DRAFT,
            "仅预览实验建议，未提交审批，未修改广告平台。",
        )

    def design_experiment(
        self,
        design: ExperimentDesignInput,
        *,
        idempotency_key: str,
        fx_rate: ExchangeRate | None = None,
    ) -> ExperimentSubmission:
        experiment = validate_and_build_experiment(design)
        intent = build_experiment_control_plane_intent(experiment, idempotency_key=idempotency_key)
        result = self._submit(experiment, intent, fx_rate)
        assert isinstance(result, ExperimentSubmission)
        return result

    def _submit(
        self,
        item: AdAdjustmentProposal | SingleVariableExperiment,
        intent: ActionIntent,
        fx_rate: ExchangeRate | None,
    ) -> _Submission:
        plane = self.control_plane
        if plane is None:
            return _submission(
                item,
                PolicyOutcome.APPROVAL,
                None,
                ApprovalState.DRAFT,
                "仅生成待审批建议单，未执行外部广告修改",
            )

        with _key_lock(plane, "ledger"):
            key = (id(plane), intent.idempotency_key)
            with _records_lock:
                records = _records.setdefault(plane.ledger, {})
            previous = records.get(key)
            if previous is not None:
                if isinstance(previous, ExperimentSubmission):
                    if not _same_item(previous.experiment, item):
                        raise ValueError("idempotency_conflict")
                    previous = replace(previous, idempotent_replay=True)
                elif not _same_item(previous.proposal, item):
                    raise ValueError("idempotency_conflict")
                if previous.approval_id:
                    latest_state = plane.get_approval(previous.approval_id).state
                    return replace(previous, approval_state=latest_state)
                return previous

            if (
                self.policy_version is not None
                and self.policy_version != plane.policy_registry.active.version
            ):
                raise ValueError("指定策略版本与当前生效版本不一致")
            decision = plane.evaluate(intent, fx=fx_rate)
            approval_id = decision.approval_id
            state = None
            note = "策略拒绝广告调整"
            if decision.outcome != PolicyOutcome.DENY:
                state = ApprovalState.PENDING if approval_id else ApprovalState.DRAFT
                note = "须经人工审批后由外部手动执行，未执行外部广告修改"
            result = _submission(item, decision.outcome, approval_id, state, note)
            # 控制面已记账，先缓存提交结果，避免读取审批失败后重试时重复建单。
            records[key] = result
            if approval_id and decision.outcome != PolicyOutcome.DENY:
                result = replace(result, approval_state=plane.get_approval(approval_id).state)
                records[key] = result
            return result


def _submission(
    item: AdAdjustmentProposal | SingleVariableExperiment,
    outcome: PolicyOutcome,
    approval_id: str | None,
    state: ApprovalState | None,
    note: str,
) -> _Submission:
    if isinstance(item, SingleVariableExperiment):
        return ExperimentSubmission(item, outcome, approval_id, state, note)
    return AdProposalSubmission(item, outcome, approval_id, state, note)
