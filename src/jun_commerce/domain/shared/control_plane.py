from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Protocol, TypeVar
from uuid import uuid4

from .fx import ExchangeRate, USDToCNYConverter
from .money import CurrencyMismatchError, Money


class ControlPlaneError(Exception): ...


class PermissionDenied(ControlPlaneError): ...  # noqa: N818


class InvalidStateTransitionError(ControlPlaneError): ...


class DuplicateApprovalError(InvalidStateTransitionError): ...


class UnauthorizedApproverError(ControlPlaneError): ...


class PolicyNotFoundError(ControlPlaneError): ...


class ActionType(str, Enum):  # noqa: UP042
    READ = "read"
    DRAFT = "draft"
    PURCHASE_ORDER = "purchase_order"
    AD_ADJUSTMENT = "ad_adjustment"
    PAYMENT = "payment"
    LISTING_UPDATE = "listing_update"
    BULK_REFUND = "bulk_refund"


class RiskLevel(str, Enum):  # noqa: UP042
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AutonomyLevel(str, Enum):  # noqa: UP042
    ASSISTED = "assisted"
    SEMI_AUTO = "semi_auto"
    AUTONOMOUS = "autonomous"


class PolicyOutcome(str, Enum):  # noqa: UP042
    AUTO = "auto"
    APPROVAL = "approval"
    MULTI_APPROVAL = "multi_approval"
    DENY = "deny"


T = TypeVar("T")


class StateLock(Protocol):
    def __enter__(self) -> object: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any, /
    ) -> None: ...


class _NoLock:
    def __enter__(self) -> None:
        pass

    def __exit__(self, *args: object) -> None:
        pass


class ExecutionOutcome(str, Enum):  # noqa: UP042
    CONFIRMED = "confirmed"
    EXTERNAL_REJECTED = "external_rejected"
    ABORTED_BEFORE_SUBMIT = "aborted_before_submit"
    UNCERTAIN_KEEP_LOCK = "uncertain_keep_lock"


class ApprovalState(str, Enum):  # noqa: UP042
    DRAFT = "draft"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"


class Role(str, Enum):  # noqa: UP042
    PLANNER = "planner"
    BUYER = "buyer"
    VIEWER = "viewer"
    APPROVER_MANAGER = "approver_manager"
    APPROVER_FINANCE = "approver_finance"
    APPROVER_DIRECTOR = "approver_director"
    FINANCE = "finance"
    ADS_OPERATOR = "ads_operator"
    CS_AGENT = "cs_agent"
    SAFETY_OFFICER = "safety_officer"
    ADMIN = "admin"


@dataclass(frozen=True)
class PolicyVersion:
    version: str
    low_threshold: Decimal = Decimal("10000")
    high_threshold: Decimal = Decimal("500000")
    autonomy_level: AutonomyLevel = AutonomyLevel.SEMI_AUTO
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    currency: str = "CNY"

    def __post_init__(self) -> None:
        if not self.version.strip() or not isinstance(self.autonomy_level, AutonomyLevel):
            raise ValueError("invalid policy")
        object.__setattr__(self, "currency", Money(0, self.currency).currency)
        for threshold in (self.low_threshold, self.high_threshold):
            if not isinstance(threshold, Decimal):
                raise TypeError("expected Decimal thresholds")
            if not threshold.is_finite():
                raise ValueError("non-finite threshold")
        if not 0 < self.low_threshold < self.high_threshold:
            raise ValueError("expected 0 < low < high")

    def assess_risk(self, amount: Money, fx: ExchangeRate | None = None) -> RiskLevel:
        if amount.cents < 0:
            raise ValueError("negative action amount")
        if amount.currency == self.currency:
            value = amount.amount_decimal
        else:
            if not isinstance(fx, ExchangeRate):
                raise CurrencyMismatchError("historical exchange rate required")
            converted, value = USDToCNYConverter().convert(amount, fx)
            if converted.currency != self.currency:
                raise CurrencyMismatchError("unsupported policy currency")
        if value < self.low_threshold:
            return RiskLevel.LOW
        if value <= self.high_threshold:
            return RiskLevel.MEDIUM
        return RiskLevel.HIGH


class PolicyRegistry:
    def __init__(self) -> None:
        self._versions: dict[str, PolicyVersion] = {}
        self._active: PolicyVersion | None = None

    def list_versions(self) -> tuple[str, ...]:
        return tuple(self._versions)

    def register(self, policy: PolicyVersion) -> None:
        if policy.version in self._versions:
            raise ValueError("duplicate policy version")
        self._versions[policy.version] = policy
        if self._active is None:
            self._active = policy

    def get(self, version: str) -> PolicyVersion:
        try:
            return self._versions[version]
        except KeyError as exc:
            raise PolicyNotFoundError(version) from exc

    def activate(self, version: str) -> None:
        self._active = self.get(version)

    def rollback(self, version: str) -> None:
        self.activate(version)

    @property
    def active(self) -> PolicyVersion:
        if self._active is None:
            raise PolicyNotFoundError("no active policy")
        return self._active

    def evaluate_risk_for_version(
        self, amount: Money, version: str, *, fx: ExchangeRate | None = None
    ) -> RiskLevel:
        return self.get(version).assess_risk(amount, fx=fx)


@dataclass(frozen=True)
class ActionIntent:
    intent_id: str
    action_type: ActionType
    object_ref: str
    amount: Money
    reversibility: bool
    idempotency_key: str
    actor_role: Role

    def __post_init__(self) -> None:
        if self.amount.cents < 0:
            raise ValueError("negative action amount")
        if not isinstance(self.action_type, ActionType) or not isinstance(self.reversibility, bool):
            raise TypeError("invalid action type or reversibility")
        if not isinstance(self.actor_role, Role) or not self.idempotency_key.strip():
            raise ValueError("role and idempotency key required")


@dataclass(frozen=True, eq=False)
class ApprovalRequest:
    approval_id: str
    intent_id: str
    required_approvers: tuple[str, ...]
    action_type: ActionType | None = field(default=None, kw_only=True)
    state: ApprovalState = field(default=ApprovalState.DRAFT, init=False)
    approved_by: tuple[str, ...] = field(default=(), init=False)
    rejected_by: str | None = field(default=None, init=False)
    reason: str | None = field(default=None, init=False)
    execution_locked: bool = field(default=False, init=False)
    _claim: dict[str, str] = field(default_factory=dict, init=False, repr=False, compare=False)
    _recovery_key: object | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.required_approvers, str):
            raise ValueError("expected a sequence of approvers")
        chain = tuple(dict.fromkeys(self.required_approvers))
        object.__setattr__(self, "required_approvers", chain)
        if not chain or any(not isinstance(a, str) or not a.strip() for a in chain):
            raise ValueError("approvers required")

    def _snapshot(self) -> ApprovalRequest:
        result = ApprovalRequest(
            self.approval_id, self.intent_id, self.required_approvers, action_type=self.action_type
        )
        for name in ("state", "approved_by", "rejected_by", "reason", "execution_locked"):
            object.__setattr__(result, name, getattr(self, name))
        # Recovery ownership is checked by identity. Only the claim map is mutable.
        object.__setattr__(result, "_recovery_key", self._recovery_key)
        result._claim.update(self._claim)
        return result

    def _require(self, *states: ApprovalState) -> None:
        if self.state not in states:
            raise InvalidStateTransitionError(self.state)

    def _authorize(self, approver: str) -> None:
        if approver not in self.required_approvers:
            raise UnauthorizedApproverError(approver)

    def submit(self) -> None:
        self._require(ApprovalState.DRAFT)
        object.__setattr__(self, "state", ApprovalState.PENDING)

    def approve(self, approver: str) -> None:
        self._require(ApprovalState.PENDING)
        self._authorize(approver)
        if approver in self.approved_by:
            raise DuplicateApprovalError(approver)
        object.__setattr__(self, "approved_by", self.approved_by + (approver,))
        if set(self.approved_by) == set(self.required_approvers):
            object.__setattr__(self, "state", ApprovalState.APPROVED)

    def reject(self, approver: str, reason: str = "") -> None:
        self._require(ApprovalState.DRAFT, ApprovalState.PENDING, ApprovalState.APPROVED)
        self._authorize(approver)
        if self._claim.setdefault("gate", "rejected") != "rejected":
            raise InvalidStateTransitionError("Approval locked for execution")
        object.__setattr__(self, "rejected_by", approver)
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "state", ApprovalState.REJECTED)

    def _lock_for_execution(self, recovery_key: object | None) -> None:
        self._require(ApprovalState.APPROVED)
        if self._claim.setdefault("gate", "executing") != "executing":
            raise InvalidStateTransitionError("Approval cannot be locked for execution")
        if self.execution_locked and (
            self._recovery_key is None or self._recovery_key is not recovery_key
        ):
            raise InvalidStateTransitionError("Execution recovery owner mismatch")
        object.__setattr__(self, "_recovery_key", recovery_key)
        object.__setattr__(self, "execution_locked", True)

    def _release_execution_lock(self) -> None:
        self._require(ApprovalState.APPROVED)
        if self._claim.get("gate") != "executing":
            raise InvalidStateTransitionError("Approval is not executing")
        object.__setattr__(self, "_recovery_key", None)
        object.__setattr__(self, "execution_locked", False)
        self._claim.pop("gate", None)

    def mark_executed(self) -> None:
        self._require(ApprovalState.APPROVED)
        if self._claim.setdefault("gate", "executed") != "executed":
            raise InvalidStateTransitionError("Approval already claimed")
        self._finish_execution()

    def _finish_execution(self) -> None:
        self._require(ApprovalState.APPROVED)
        self._claim["gate"] = "executed"
        object.__setattr__(self, "state", ApprovalState.EXECUTED)
        object.__setattr__(self, "_recovery_key", None)
        object.__setattr__(self, "execution_locked", False)


@dataclass(frozen=True)
class ApprovalSnapshot:
    approval_id: str
    intent_id: str
    required_approvers: tuple[str, ...]
    state: ApprovalState
    approved_by: tuple[str, ...]
    rejected_by: str | None
    reason: str | None
    execution_locked: bool = False


@dataclass(frozen=True)
class ActionLedgerRecord:
    record_id: str
    action_type: ActionType
    object_ref: str
    risk_level: RiskLevel
    outcome: PolicyOutcome
    approval_id: str | None
    idempotency_key: str
    policy_version: str
    created_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.policy_version.strip():
            raise ValueError("missing policy version")


def _aware(timestamp: datetime) -> datetime:
    # Legacy timestamps without an offset are interpreted as UTC.
    return timestamp.replace(tzinfo=UTC) if timestamp.utcoffset() is None else timestamp


@dataclass(frozen=True)
class AuditDashboardReport:
    total_count: int
    records: tuple[ActionLedgerRecord, ...]
    by_outcome: tuple[tuple[str, int], ...]
    by_risk_level: tuple[tuple[str, int], ...]
    by_policy_version: tuple[tuple[str, int], ...]


class ActionLedger:
    def __init__(self) -> None:
        self._records: list[ActionLedgerRecord] = []
        self.next_sequence = 1

    def __len__(self) -> int:
        return len(self._records)

    def append(self, record: ActionLedgerRecord) -> None:
        self._records.append(record)
        # Restored purchase records may omit unrelated session-only actions.
        suffix = record.record_id.removeprefix("record-")
        seq = int(suffix) if suffix.isdecimal() else 0
        self.next_sequence = max(seq + 1, self.next_sequence + 1)

    def query(
        self,
        action_type: ActionType | None = None,
        risk_level: RiskLevel | None = None,
        outcome: PolicyOutcome | None = None,
        object_ref: str | None = None,
        start_at: datetime | None = None,
        end_at: datetime | None = None,
        policy_version: str | None = None,
    ) -> list[ActionLedgerRecord]:
        if start_at is not None:
            start_at = _aware(start_at)
        if end_at is not None:
            end_at = _aware(end_at)
        if start_at is not None and end_at is not None and start_at > end_at:
            raise ValueError("start_at exceeds end_at")
        return [
            r
            for r in self._records
            if (action_type is None or r.action_type == action_type)
            and (risk_level is None or r.risk_level == risk_level)
            and (outcome is None or r.outcome == outcome)
            and (object_ref is None or r.object_ref == object_ref)
            and (policy_version is None or r.policy_version == policy_version)
            and (start_at is None or r.created_at is not None and _aware(r.created_at) >= start_at)
            and (end_at is None or r.created_at is not None and _aware(r.created_at) <= end_at)
        ]

    def build_dashboard(
        self,
        action_type: ActionType | None = None,
        risk_level: RiskLevel | None = None,
        outcome: PolicyOutcome | None = None,
        object_ref: str | None = None,
        start_at: datetime | None = None,
        end_at: datetime | None = None,
        policy_version: str | None = None,
    ) -> AuditDashboardReport:
        records = tuple(
            self.query(
                action_type, risk_level, outcome, object_ref, start_at, end_at, policy_version
            )
        )
        counts = self.summarize(records)
        versions = Counter(record.policy_version for record in records)
        return AuditDashboardReport(
            len(records),
            records,
            tuple(sorted(counts["outcome"].items())),
            tuple(sorted(counts["risk_level"].items())),
            tuple(sorted(versions.items())),
        )

    def summarize(
        self, records: Iterable[ActionLedgerRecord] | None = None
    ) -> dict[str, dict[str, int]]:
        outcomes: Counter[str] = Counter()
        risks: Counter[str] = Counter()
        for record in self._records if records is None else records:
            outcomes[record.outcome.value] += 1
            risks[record.risk_level.value] += 1
        return {"outcome": dict(outcomes), "risk_level": dict(risks)}


class RBACGuard:
    _allowed = {
        Role.PLANNER: {"read", "supply_chain_read", "run", "resume", "configure_policy"},
        Role.BUYER: {"read", "supply_chain_read", "run"},
        Role.VIEWER: {"read", "supply_chain_read"},
        Role.APPROVER_MANAGER: {"read", "supply_chain_read", "approve", "reject"},
        Role.APPROVER_FINANCE: {"read", "supply_chain_read", "approve", "reject"},
        Role.APPROVER_DIRECTOR: {"read", "supply_chain_read", "approve", "reject"},
        Role.FINANCE: {"read"},
        Role.ADS_OPERATOR: {"read", "run"},
        Role.CS_AGENT: {"read", "run"},
        Role.SAFETY_OFFICER: {"read"},
        Role.ADMIN: {"read", "supply_chain_read", "run", "resume", "configure_policy"},
    }

    @classmethod
    def require(cls, role: Role, operation: str) -> None:
        if not isinstance(role, Role) or operation not in cls._allowed.get(role, set()):
            raise PermissionDenied(operation)

    @classmethod
    def require_supply_chain_run(cls, role: Role) -> None:
        cls.require(role, "run")
        if role not in (Role.PLANNER, Role.BUYER, Role.ADMIN):
            raise PermissionDenied("Supply chain run role required")


@dataclass(frozen=True)
class PolicyReplayResult:
    policy_version: str
    risk_level: RiskLevel
    outcome: PolicyOutcome
    required_approvers: tuple[str, ...]


@dataclass(frozen=True)
class ControlPlaneDecision:
    risk_level: RiskLevel
    outcome: PolicyOutcome
    policy_version: str
    approval_id: str | None
    required_approvers: tuple[str, ...]


def _decide(intent: ActionIntent, risk: RiskLevel, mode: AutonomyLevel) -> PolicyOutcome:
    if intent.action_type == ActionType.READ:
        return PolicyOutcome.AUTO
    if intent.action_type == ActionType.PAYMENT or mode == AutonomyLevel.ASSISTED:
        return PolicyOutcome.DENY
    if risk == RiskLevel.HIGH:
        return PolicyOutcome.MULTI_APPROVAL
    if (
        mode == AutonomyLevel.AUTONOMOUS
        and risk == RiskLevel.LOW
        and intent.reversibility
        and intent.action_type == ActionType.DRAFT
    ):
        return PolicyOutcome.AUTO
    return PolicyOutcome.APPROVAL


_APPROVERS = {
    Role.APPROVER_MANAGER: "采购经理",
    Role.APPROVER_FINANCE: "财务",
    Role.APPROVER_DIRECTOR: "负责人",
}


def approver_name(role: Role, action_type: ActionType | None = None) -> str:
    if role == Role.APPROVER_MANAGER and action_type == ActionType.AD_ADJUSTMENT:
        return "运营经理"
    if role not in _APPROVERS:
        raise PermissionDenied("No assigned approver")
    return _APPROVERS[role]


def _chain_approver(role: Role, chain: tuple[str, ...]) -> str:
    manager = approver_name(Role.APPROVER_MANAGER, ActionType.AD_ADJUSTMENT)
    return approver_name(role, ActionType.AD_ADJUSTMENT if manager in chain else None)


def _approval_chain(
    outcome: PolicyOutcome, action_type: ActionType | None = None
) -> tuple[str, ...]:
    chain: tuple[str, ...] = ()
    if outcome == PolicyOutcome.APPROVAL:
        chain = (approver_name(Role.APPROVER_MANAGER, action_type),)
    elif outcome == PolicyOutcome.MULTI_APPROVAL:
        chain = (approver_name(Role.APPROVER_MANAGER, action_type), "财务", "负责人")
    return chain


def _assess(
    intent: ActionIntent,
    policy: PolicyVersion,
    risk: RiskLevel,
    *,
    mode: AutonomyLevel | None = None,
) -> PolicyReplayResult:
    RBACGuard.require(intent.actor_role, "read" if intent.action_type == ActionType.READ else "run")
    outcome = _decide(intent, risk, mode or policy.autonomy_level)
    chain = _approval_chain(outcome, intent.action_type)
    return PolicyReplayResult(policy.version, risk, outcome, chain)


class _AdTransition:
    def __init__(self, plane: ControlPlane) -> None:
        self.plane = plane
        self.lock = plane._transition_lock

    def __enter__(self) -> None:
        self.lock.__enter__()
        try:
            self.rollback = self.plane._ad_rollback()
        except BaseException as exc:
            self.lock.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> None:
        try:
            if exc_type is not None:
                self.rollback()
        finally:
            self.lock.__exit__(exc_type, exc, tb)


class ControlPlane:
    __slots__ = (
        "_approvals",
        "_task_approvals",
        "_clock",
        "ledger",
        "_policies",
        "_mutex",
        "_transition_lock",
        "_active",
        "_autonomy_override",
    )

    def __init__(
        self,
        registry: PolicyRegistry,
        ledger: ActionLedger | None = None,
        clock: Callable[[], datetime] | None = None,
        state_lock: StateLock | None = None,
    ) -> None:
        self._mutex: StateLock = state_lock if state_lock is not None else _NoLock()
        self._transition_lock: StateLock = _NoLock()
        self._active: dict[str, object] = {}
        self._policies = registry
        self._autonomy_override: AutonomyLevel | None = None
        self.ledger = ledger if ledger is not None else ActionLedger()
        self._approvals: dict[str, ApprovalRequest] = {}
        self._task_approvals: set[str] = set()
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)

    @property
    def policy_registry(self) -> PolicyRegistry:
        return self._policies

    @property
    def autonomy_level(self) -> AutonomyLevel:
        return self.policy_snapshot()[1]

    def policy_snapshot(self) -> tuple[PolicyVersion, AutonomyLevel]:
        """Read the active version once so denials are stamped with the assessed policy."""
        policy = self._policies.active
        return policy, self._autonomy_override or policy.autonomy_level

    def set_autonomy_level(self, level: AutonomyLevel, *, actor_role: Role) -> AutonomyLevel:
        RBACGuard.require(actor_role, "configure_policy")
        if not isinstance(level, AutonomyLevel):
            raise TypeError("expected AutonomyLevel")
        with self._mutex:
            self._autonomy_override = level
        return level

    def register_policy(
        self, policy: PolicyVersion, *, actor_role: Role, activate: bool = False
    ) -> PolicyVersion:
        RBACGuard.require(actor_role, "configure_policy")
        with self._mutex:
            self._policies.register(policy)
            if activate:
                self._policies.activate(policy.version)
            return self._policies.active

    def rollback_policy(self, version: str, *, actor_role: Role) -> PolicyVersion:
        RBACGuard.require(actor_role, "configure_policy")
        with self._mutex:
            self._policies.rollback(version)
            return self._policies.active

    def replay_across_versions(
        self, intent: ActionIntent, versions: Sequence[str], *, fx: ExchangeRate | None = None
    ) -> tuple[PolicyReplayResult, ...]:
        if not versions:
            raise PolicyNotFoundError("at least one policy version required")
        policies = tuple(self._policies.get(version) for version in versions)
        mode = self.autonomy_level
        return tuple(
            _assess(intent, policy, policy.assess_risk(intent.amount, fx=fx), mode=mode)
            for policy in policies
        )

    def get_approval(self, approval_id: str) -> ApprovalSnapshot:
        with self._mutex:
            request = self._approvals[approval_id]
            return ApprovalSnapshot(
                request.approval_id,
                request.intent_id,
                request.required_approvers,
                request.state,
                request.approved_by,
                request.rejected_by,
                request.reason,
                request.execution_locked,
            )

    def _purchase_rollback(self) -> Callable[[], None]:
        with self._mutex:
            requests = {key: r._snapshot() for key, r in self._approvals.items()}
            records = self.ledger._records.copy()
            sequence = self.ledger.next_sequence

        def rollback() -> None:
            with self._mutex:
                # Denied attempts are audit evidence even when the business action aborts.
                retained = [
                    r
                    for r in self.ledger._records[len(records) :]
                    if r.outcome is PolicyOutcome.DENY
                    or r.action_type not in (ActionType.DRAFT, ActionType.PURCHASE_ORDER)
                ]
                for row in retained:
                    if row.approval_id and row.approval_id in self._approvals:
                        requests[row.approval_id] = self._approvals[row.approval_id]
                self._approvals = requests
                self.ledger._records = records
                self.ledger.next_sequence = sequence
                for record in retained:
                    self.ledger.append(record)

        return rollback

    def restore_purchase_approval(
        self, approval: ApprovalSnapshot, record: ActionLedgerRecord
    ) -> None:
        """Replay a persisted purchase decision through the same approval state machine."""
        if (
            record.action_type not in (ActionType.PURCHASE_ORDER, ActionType.DRAFT)
            or not approval.intent_id
            or approval.required_approvers != _approval_chain(record.outcome)
            or record.approval_id != approval.approval_id
            or (
                record.action_type is ActionType.PURCHASE_ORDER
                and record.object_ref != approval.intent_id
            )
            or approval.execution_locked
        ):
            raise InvalidStateTransitionError("Invalid purchase approval snapshot")
        try:
            restored = ApprovalRequest(
                approval.approval_id, approval.intent_id, approval.required_approvers
            )
            restored.submit()
            for actor in approval.approved_by:
                restored.approve(actor)
            if approval.state is ApprovalState.REJECTED:
                restored.reject(approval.rejected_by or "", approval.reason or "")
            elif approval.state is ApprovalState.EXECUTED:
                restored.mark_executed()
        except (ValueError, UnauthorizedApproverError) as exc:
            raise InvalidStateTransitionError("Invalid purchase approver") from exc
        if (
            restored.state is not approval.state
            or restored.required_approvers != approval.required_approvers
            or restored.rejected_by != approval.rejected_by
            or restored.reason != approval.reason
        ):
            raise InvalidStateTransitionError("Incomplete purchase approval snapshot")
        with self._mutex:
            previous = self._approvals.get(approval.approval_id)
            if previous is None:
                self.ledger.append(record)
            else:
                if (
                    previous.intent_id != approval.intent_id
                    or previous.required_approvers != approval.required_approvers
                    or approval.approved_by[: len(previous.approved_by)] != previous.approved_by
                    or previous.execution_locked
                    or approval.approval_id in self._active
                    or record not in self.ledger.query(object_ref=record.object_ref)
                ):
                    raise InvalidStateTransitionError("Conflicting purchase approval")
                if previous.state in (ApprovalState.EXECUTED, ApprovalState.REJECTED):
                    if (
                        previous.state is not approval.state
                        or previous.approved_by != approval.approved_by
                        or previous.rejected_by != approval.rejected_by
                        or previous.reason != approval.reason
                    ):
                        raise InvalidStateTransitionError("Closed purchase approval")
                    return
            self._approvals[approval.approval_id] = restored

    def _bind_shared_lock(self, reentrant: StateLock) -> None:
        # A shared API instance serializes ledger snapshots with nested state changes.
        if isinstance(self._transition_lock, _NoLock):
            self._transition_lock = reentrant
            if isinstance(self._mutex, _NoLock):
                self._mutex = reentrant

    def _ad_task_transition(self) -> _AdTransition:
        return _AdTransition(self)

    def _ad_rollback(self) -> Callable[[], None]:
        approvals = {
            key: request._snapshot() if key in self._task_approvals else request
            for key, request in self._approvals.items()
        }
        bound = self._task_approvals.copy()
        records = self.ledger._records.copy()
        sequence = self.ledger.next_sequence

        def rollback() -> None:
            denied = [
                row
                for row in self.ledger._records[len(records) :]
                if row.outcome is PolicyOutcome.DENY
            ]
            self._approvals = approvals
            self._task_approvals = bound
            self.ledger._records = records
            self.ledger.next_sequence = sequence
            for row in denied:
                self.ledger.append(row)

        return rollback

    def _evaluate_ad_task(
        self, intent: ActionIntent, fx: ExchangeRate | None
    ) -> tuple[ControlPlaneDecision, datetime]:
        if intent.action_type != ActionType.AD_ADJUSTMENT:
            raise PermissionDenied("Not an ad approval")
        # Bind before generic routes can observe the newly created approval.
        with self._mutex:
            timestamp = _aware(self._clock())
            decision = self._evaluate_locked(intent, fx, timestamp)
            if decision.approval_id is not None:
                self._task_approvals.add(decision.approval_id)
            return decision, timestamp

    def _require_unbound(self, approval_id: str) -> None:
        if approval_id in self._task_approvals:
            raise PermissionDenied("Use the authorized ad task workflow")

    def _sync_ad_approval(
        self,
        snapshot: ApprovalSnapshot,
        risk: RiskLevel,
        *,
        policy: str,
        outcome: PolicyOutcome | None,
        idempotency_key: str,
        object_ref: str,
        created_at: datetime | None,
        legacy: bool,
    ) -> None:
        """Rebuild only from a persisted task, never from client-supplied approval fields."""
        expected = (
            PolicyOutcome.MULTI_APPROVAL if risk == RiskLevel.HIGH else PolicyOutcome.APPROVAL
        )
        chain = _approval_chain(expected, ActionType.AD_ADJUSTMENT)
        key = snapshot.approval_id
        if legacy and snapshot.required_approvers == _approval_chain(expected):
            chain = snapshot.required_approvers
        if (
            not key
            or not (key == snapshot.intent_id if legacy else key.startswith("ad-"))
            or snapshot.required_approvers != chain
            or (outcome is not None and outcome != expected)
        ):
            raise PermissionDenied("Invalid ad approval")
        with self._mutex:
            request = self._approvals.get(key)
            if request is None:
                request = ApprovalRequest(
                    key, snapshot.intent_id, chain, action_type=ActionType.AD_ADJUSTMENT
                )
                request.submit()
                for name in snapshot.approved_by:
                    request.approve(name)
            if (
                request.action_type != ActionType.AD_ADJUSTMENT
                or request.intent_id != snapshot.intent_id
                or request.state != snapshot.state
                or request.approved_by != snapshot.approved_by
                or request.required_approvers != chain
            ):
                raise PermissionDenied("Ad approval mismatch")
            matches = [
                row
                for row in self.ledger.query(action_type=ActionType.AD_ADJUSTMENT)
                if row.approval_id == key
            ]
            if not matches:
                self.ledger.append(
                    ActionLedgerRecord(
                        f"record-{self.ledger.next_sequence}",
                        ActionType.AD_ADJUSTMENT,
                        object_ref,
                        risk,
                        expected,
                        key,
                        idempotency_key,
                        policy,
                        created_at,
                    )
                )
            elif len(matches) != 1 or (
                matches[0].object_ref != object_ref
                or matches[0].risk_level != risk
                or matches[0].outcome != expected
                or matches[0].idempotency_key != idempotency_key
                or matches[0].policy_version != policy
            ):
                raise PermissionDenied("Ad ledger mismatch")
            self._approvals[key] = request
            self._task_approvals.add(key)

    def _record_ad_execution(self, approval_id: str) -> None:
        with self._mutex:
            if (
                self._approvals[approval_id].action_type != ActionType.AD_ADJUSTMENT
                or self.autonomy_level == AutonomyLevel.ASSISTED
            ):
                raise PermissionDenied("Manual ad execution unavailable")
            self._approvals[approval_id].mark_executed()

    def approve_request(self, approval_id: str, actor_role: Role) -> None:
        with self._mutex:
            self._require_unbound(approval_id)
            self._approve(approval_id, actor_role)

    def reject_request(self, approval_id: str, actor_role: Role, reason: str = "") -> None:
        with self._mutex:
            self._require_unbound(approval_id)
        self.reject(approval_id, actor_role, reason)

    def approve(self, approval_id: str, actor_role: Role) -> None:
        with self._mutex:
            self._approve(approval_id, actor_role)

    def _approve(self, approval_id: str, actor_role: Role) -> None:
        RBACGuard.require(actor_role, "approve")
        request = self._approvals[approval_id]
        request.approve(_chain_approver(actor_role, request.required_approvers))

    def reject(self, approval_id: str, actor_role: Role, reason: str = "") -> None:
        RBACGuard.require(actor_role, "reject")
        request = self._approvals[approval_id]
        request.reject(_chain_approver(actor_role, request.required_approvers), reason)

    def _require_approved_execution(self, actor_role: Role) -> None:
        RBACGuard.require(actor_role, "resume")
        if self.autonomy_level is AutonomyLevel.ASSISTED:
            raise PermissionDenied("Assisted mode blocks approved execution")

    def execute_approved(self, approval_id: str, actor_role: Role) -> None:
        with self._mutex:
            self._require_unbound(approval_id)
            self._require_approved_execution(actor_role)
            self._approvals[approval_id].mark_executed()

    def run_approved_execution(
        self,
        approval_id: str,
        actor_role: Role,
        runner: Callable[[], tuple[ExecutionOutcome, T]],
        *,
        _recovery_key: object | None = None,
    ) -> T:
        """An uncertain execution can only resume with its original non-null key."""
        # A live runner is exclusive even when a previous attempt left a retryable claim.
        token = object()
        with self._mutex:
            self._require_unbound(approval_id)
            self._require_approved_execution(actor_role)
            request = self._approvals[approval_id]
            if self._active.setdefault(approval_id, token) is not token:
                raise InvalidStateTransitionError("Execution already running")
        try:
            request._lock_for_execution(_recovery_key)
            outcome, payload = runner()
            with self._mutex:
                if outcome is ExecutionOutcome.CONFIRMED:
                    request._finish_execution()
                elif (
                    outcome is ExecutionOutcome.EXTERNAL_REJECTED
                    or outcome is ExecutionOutcome.ABORTED_BEFORE_SUBMIT
                ):
                    request._release_execution_lock()
            return payload
        finally:
            with self._mutex:
                self._active.pop(approval_id)

    def replay(
        self,
        intent: ActionIntent,
        policy_version: str | None = None,
        *,
        fx: ExchangeRate | None = None,
    ) -> PolicyReplayResult:
        policy, mode = self.policy_snapshot()
        if policy_version is not None and policy_version != policy.version:
            policy = self._policies.get(policy_version)
            mode = policy.autonomy_level
        return _assess(intent, policy, policy.assess_risk(intent.amount, fx=fx), mode=mode)

    def evaluate(
        self,
        intent: ActionIntent,
        *,
        fx: ExchangeRate | None = None,
        now: datetime | None = None,
    ) -> ControlPlaneDecision:
        with self._mutex:
            return self._evaluate_locked(intent, fx, now)

    def _evaluate_locked(
        self, intent: ActionIntent, fx: ExchangeRate | None, now: datetime | None
    ) -> ControlPlaneDecision:
        policy, mode = self.policy_snapshot()
        risk = policy.assess_risk(intent.amount, fx)
        timestamp = _aware(self._clock() if now is None else now)
        seq = self.ledger.next_sequence

        def record(outcome: PolicyOutcome, approval_id: str | None = None) -> None:
            self.ledger.append(
                ActionLedgerRecord(
                    f"record-{seq}",
                    intent.action_type,
                    intent.object_ref,
                    risk,
                    outcome,
                    approval_id,
                    intent.idempotency_key,
                    policy.version,
                    timestamp,
                )
            )

        try:
            result = _assess(intent, policy, risk, mode=mode)
        except PermissionDenied:
            record(PolicyOutcome.DENY)
            raise
        outcome = result.outcome
        chain = result.required_approvers
        approval_id = None
        if chain:
            approval_id = (
                f"ad-{uuid4().hex}"
                if intent.action_type == ActionType.AD_ADJUSTMENT
                else f"approval-{seq}"
            )
            request = ApprovalRequest(
                approval_id, intent.intent_id, chain, action_type=intent.action_type
            )
            request.submit()
            self._approvals[approval_id] = request
        record(outcome, approval_id)
        return ControlPlaneDecision(risk, outcome, policy.version, approval_id, chain)
