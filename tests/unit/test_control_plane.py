from dataclasses import FrozenInstanceError, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from threading import Lock
from unittest import TestCase
from unittest.mock import Mock

from jun_commerce.domain.shared import (
    ActionIntent,
    ActionLedger,
    ActionType,
    ApprovalRequest,
    ApprovalState,
    AutonomyLevel,
    ControlPlane,
    CurrencyMismatchError,
    ExchangeRate,
    InvalidStateTransitionError,
    LLMMessage,
    LLMPort,
    Money,
    PermissionDenied,
    PolicyNotFoundError,
    PolicyOutcome,
    PolicyRegistry,
    PolicyReplayResult,
    PolicyVersion,
    RiskLevel,
    Role,
)
from jun_commerce.domain.shared.control_plane import ExecutionOutcome, RBACGuard
from jun_commerce.infrastructure.llm import StubLLMAdapter


def intent(cents: int, action: ActionType = ActionType.DRAFT) -> ActionIntent:
    return ActionIntent("i", action, "sku", Money(cents, "CNY"), True, "k", Role.PLANNER)


class ControlTests(TestCase):
    def setUp(self) -> None:
        self.registry = PolicyRegistry()
        self.registry.register(PolicyVersion("v1"))
        self.ledger = ActionLedger()
        self.plane = ControlPlane(self.registry, self.ledger)

    def test_assisted_blocks_legacy_execute_approved(self) -> None:
        key = self.plane.evaluate(intent(1)).approval_id
        self.plane.approve_request(key, Role.APPROVER_MANAGER)
        before = self.plane.get_approval(key)
        self.assertIs(before.state, ApprovalState.APPROVED)
        self.registry.register(PolicyVersion("assisted", autonomy_level=AutonomyLevel.ASSISTED))
        self.registry.activate("assisted")
        with self.assertRaisesRegex(PermissionDenied, "Assisted mode blocks approved execution"):
            self.plane.execute_approved(key, Role.PLANNER)
        self.assertEqual(self.plane.get_approval(key), before)
        self.registry.activate("v1")
        self.plane.execute_approved(key, Role.PLANNER)
        self.assertIs(self.plane.get_approval(key).state, ApprovalState.EXECUTED)

    def test_assisted_mode_blocks_approved_execution_before_locking(self) -> None:
        self.assertIs(self.plane.policy_registry, self.registry)
        key = self.plane.evaluate(intent(1)).approval_id
        self.plane.approve_request(key, Role.APPROVER_MANAGER)
        before = self.plane.get_approval(key)
        self.registry.register(PolicyVersion("assisted", autonomy_level=AutonomyLevel.ASSISTED))
        self.registry.activate("assisted")
        runner = Mock(return_value=(ExecutionOutcome.CONFIRMED, None))
        with self.assertRaisesRegex(PermissionDenied, "Assisted mode blocks approved execution"):
            self.plane.run_approved_execution(key, Role.PLANNER, runner)
        runner.assert_not_called()
        self.assertEqual(self.plane.get_approval(key), before)
        self.assertFalse(self.plane.get_approval(key).execution_locked)
        self.registry.activate("v1")
        self.plane.run_approved_execution(key, Role.PLANNER, runner)
        runner.assert_called_once_with()
        self.assertIs(self.plane.get_approval(key).state, ApprovalState.EXECUTED)

    def test_execution_lock_guards_and_release(self) -> None:
        key = self.plane.evaluate(intent(1)).approval_id
        run = self.plane.run_approved_execution
        self.assertFalse(hasattr(self.plane, "release_approval_execution_lock"))
        self.assertFalse(hasattr(ApprovalRequest, "release_execution_lock"))
        with self.assertRaises(InvalidStateTransitionError):
            run(key, Role.PLANNER, lambda: (ExecutionOutcome.CONFIRMED, None))
        self.plane.approve_request(key, Role.APPROVER_MANAGER)
        with self.assertRaises(PermissionDenied):
            run(key, Role.BUYER, lambda: (ExecutionOutcome.CONFIRMED, None))
        for outcome in (ExecutionOutcome.EXTERNAL_REJECTED, ExecutionOutcome.ABORTED_BEFORE_SUBMIT):
            with self.subTest(outcome=outcome):
                self.assertEqual(run(key, Role.PLANNER, lambda result=outcome: (result, 42)), 42)
                snapshot = self.plane.get_approval(key)
                self.assertIs(snapshot.state, ApprovalState.APPROVED)
                self.assertFalse(snapshot.execution_locked)
        self.plane.reject_request(key, Role.APPROVER_MANAGER)
        self.assertIs(self.plane.get_approval(key).state, ApprovalState.REJECTED)

    def test_runner_runs_outside_injected_state_lock(self) -> None:
        state_lock = Lock()
        plane = ControlPlane(self.registry, state_lock=state_lock)
        key = plane.evaluate(intent(1)).approval_id
        plane.approve_request(key, Role.APPROVER_MANAGER)

        def submit() -> tuple[ExecutionOutcome, None]:
            self.assertFalse(state_lock.locked())
            self.assertTrue(plane.get_approval(key).execution_locked)
            with self.assertRaises(InvalidStateTransitionError):
                plane.reject_request(key, Role.APPROVER_MANAGER)
            return ExecutionOutcome.CONFIRMED, None

        plane.run_approved_execution(key, Role.PLANNER, submit)
        self.assertFalse(state_lock.locked())
        self.assertIs(plane.get_approval(key).state, ApprovalState.EXECUTED)

    def test_timeout_without_recovery_key_blocks_every_outcome(self) -> None:
        key = self.plane.evaluate(intent(1)).approval_id
        self.plane.approve_request(key, Role.APPROVER_MANAGER)
        run = self.plane.run_approved_execution
        with self.assertRaises(TimeoutError):
            run(key, Role.PLANNER, Mock(side_effect=TimeoutError))
        locked = self.plane.get_approval(key)
        self.assertIs(locked.state, ApprovalState.APPROVED)
        self.assertTrue(locked.execution_locked)
        for outcome in ExecutionOutcome:
            with self.subTest(outcome=outcome):
                forged = Mock(return_value=(outcome, None))
                with self.assertRaises(InvalidStateTransitionError):
                    run(key, Role.PLANNER, forged)
                with self.assertRaises(InvalidStateTransitionError):
                    run(key, Role.ADMIN, forged, _recovery_key=object())
                forged.assert_not_called()
                with self.assertRaises(InvalidStateTransitionError):
                    self.plane.reject_request(key, Role.APPROVER_MANAGER)
                self.assertEqual(self.plane.get_approval(key), locked)

    def test_execution_lock_retry_and_completion(self) -> None:
        key = self.plane.evaluate(intent(1)).approval_id
        self.plane.approve_request(key, Role.APPROVER_MANAGER)
        run = self.plane.run_approved_execution

        def timeout() -> tuple[ExecutionOutcome, None]:
            self.assertTrue(self.plane.get_approval(key).execution_locked)
            raise TimeoutError

        recovery_key = object()
        with self.assertRaises(TimeoutError):
            run(key, Role.PLANNER, timeout, _recovery_key=recovery_key)
        self.assertTrue(self.plane.get_approval(key).execution_locked)
        self.assertEqual(
            run(
                key,
                Role.PLANNER,
                lambda: (ExecutionOutcome.UNCERTAIN_KEEP_LOCK, 1),
                _recovery_key=recovery_key,
            ),
            1,
        )
        with self.assertRaises(InvalidStateTransitionError):
            self.plane.reject_request(key, Role.APPROVER_MANAGER)
        with self.assertRaises(InvalidStateTransitionError):
            self.plane.execute_approved(key, Role.ADMIN)
        self.assertTrue(self.plane.get_approval(key).execution_locked)
        self.assertEqual(
            run(
                key, Role.ADMIN, lambda: (ExecutionOutcome.CONFIRMED, 2), _recovery_key=recovery_key
            ),
            2,
        )
        snapshot = self.plane.get_approval(key)
        self.assertIs(snapshot.state, ApprovalState.EXECUTED)
        self.assertFalse(snapshot.execution_locked)
        with self.assertRaises(InvalidStateTransitionError):
            run(key, Role.PLANNER, lambda: (ExecutionOutcome.CONFIRMED, None))

    def test_zero_amount_and_threshold_boundaries(self) -> None:
        for cents, risk in [
            (0, RiskLevel.LOW),
            (999999, RiskLevel.LOW),
            (1000000, RiskLevel.MEDIUM),
            (50000000, RiskLevel.MEDIUM),
            (50000001, RiskLevel.HIGH),
        ]:
            self.assertEqual(self.registry.active.assess_risk(Money(cents, "CNY")), risk)
        for low in ("0", "-1", "500000", "500001", "NaN"):
            with self.assertRaises(ValueError):
                PolicyVersion("bad", Decimal(low))
        with self.assertRaises(TypeError):
            PolicyVersion("bad", 1.0)

    def test_default_evaluation_has_created_at(self) -> None:
        self.plane.evaluate(intent(1))
        self.assertIs(self.ledger.query()[0].created_at.tzinfo, UTC)
        fixed = datetime(2026, 1, 1, tzinfo=UTC)
        plane = ControlPlane(self.registry, clock=lambda: fixed)
        plane.evaluate(intent(1))
        self.assertEqual(plane.ledger.query()[0].created_at, fixed)

    def test_legacy_naive_time_filters(self) -> None:
        naive = datetime(2026, 1, 1)
        self.plane.evaluate(intent(1), now=naive.replace(tzinfo=UTC))
        self.ledger.append(replace(self.ledger.query()[0], record_id="old", created_at=naive))
        self.assertEqual(
            self.ledger.query(start_at=naive, end_at=naive.replace(tzinfo=UTC)), self.ledger.query()
        )

    def test_policy_rejects_unmatched_currency(self) -> None:
        usd = Money(100, "USD")
        with self.assertRaises(CurrencyMismatchError):
            self.plane.evaluate(replace(intent(1), amount=usd))
        self.assertEqual(len(self.ledger), 0)
        fx = ExchangeRate.create("7", date(2026, 1, 1), "fixture")
        with self.assertRaises(CurrencyMismatchError):
            PolicyVersion("eur", currency="EUR").assess_risk(usd, fx)
        with self.assertRaises(CurrencyMismatchError):
            self.registry.active.assess_risk(Money(1, "EUR"), fx)

    def test_policy_converts_currency_with_valid_fx(self) -> None:
        fx = ExchangeRate.create("7", date(2026, 1, 1), "fixture")
        action = replace(intent(1), amount=Money(200000, "USD"))
        self.assertEqual(self.plane.evaluate(action, fx=fx).risk_level, RiskLevel.MEDIUM)
        usd = PolicyVersion("usd", currency="USD")
        self.assertEqual(usd.assess_risk(Money(7000000, "CNY"), fx), RiskLevel.MEDIUM)
        precise = ExchangeRate.create("5.00000001", fx.fx_date, "fixture")
        self.assertEqual(
            self.registry.active.assess_risk(Money(10000000, "USD"), precise), RiskLevel.HIGH
        )

    def test_matrix(self) -> None:
        for mode, expected in [
            (AutonomyLevel.ASSISTED, ["deny"] * 3),
            (AutonomyLevel.SEMI_AUTO, ["approval", "approval", "multi_approval"]),
            (AutonomyLevel.AUTONOMOUS, ["auto", "approval", "multi_approval"]),
        ]:
            self.registry.register(PolicyVersion(mode.value, autonomy_level=mode))
            self.registry.activate(mode.value)
            for index, cents in enumerate([1, 1000000, 50000001]):
                result = expected[index]
                decision = self.plane.evaluate(intent(cents))
                self.assertEqual(decision.outcome, result)
                self.assertEqual(self.ledger.query()[-1].policy_version, mode.value)
                if decision.approval_id:
                    request = self.plane.get_approval(decision.approval_id)
                    self.assertEqual(request.state, ApprovalState.PENDING)
                    self.assertEqual(
                        request.required_approvers,
                        ("采购经理",) if result == "approval" else ("采购经理", "财务", "负责人"),
                    )
                else:
                    self.assertIn(result, ("auto", "deny"))
                self.assertEqual(
                    self.plane.evaluate(intent(cents, ActionType.READ)).outcome,
                    PolicyOutcome.AUTO,
                )
        self.assertEqual(len(self.ledger), 18)

    def test_historical_replay_creates_no_executable_approval(self) -> None:
        self.registry.register(PolicyVersion("locked", autonomy_level=AutonomyLevel.ASSISTED))
        self.registry.activate("locked")
        result = self.plane.replay(intent(50000001), "v1")
        self.assertEqual(
            result,
            PolicyReplayResult(
                "v1", RiskLevel.HIGH, PolicyOutcome.MULTI_APPROVAL, ("采购经理", "财务", "负责人")
            ),
        )
        with self.assertRaises(FrozenInstanceError):
            result.outcome = PolicyOutcome.AUTO
        self.assertFalse(hasattr(result, "approval_id"))
        self.assertEqual(self.plane._approvals, {})

    def test_historical_replay_does_not_mutate_live_ledger(self) -> None:
        live = self.plane.evaluate(intent(1))
        before = self.ledger.query()
        snapshot = self.plane.get_approval(live.approval_id)
        self.plane.replay(intent(50000001), "v1")
        self.assertEqual(self.ledger.query(), before)
        self.assertEqual(self.plane.get_approval(live.approval_id), snapshot)

    def test_active_policy_rollback_changes_live_decision(self) -> None:
        self.registry.register(PolicyVersion("locked", autonomy_level=AutonomyLevel.ASSISTED))
        self.registry.activate("locked")
        self.assertEqual(self.plane.evaluate(intent(1)).outcome, PolicyOutcome.DENY)
        self.registry.rollback("v1")
        self.assertEqual(self.plane.evaluate(intent(1)).outcome, PolicyOutcome.APPROVAL)
        self.assertEqual([r.policy_version for r in self.ledger.query()], ["locked", "v1"])

    def test_replay_foreign_currency_with_locked_historical_fx(self) -> None:
        action = replace(intent(1), amount=Money(10000000, "USD"))
        fx = ExchangeRate.create("5.00000001", date(2025, 1, 1), "fixture")
        self.assertEqual(self.plane.replay(action, "v1", fx=fx).risk_level, RiskLevel.HIGH)
        self.assertEqual(
            self.registry.evaluate_risk_for_version(action.amount, "v1", fx=fx), RiskLevel.HIGH
        )

    def test_replay_foreign_currency_without_fx_fails_closed(self) -> None:
        action = replace(intent(1), amount=Money(100, "USD"))
        with self.assertRaises(CurrencyMismatchError):
            self.plane.replay(action, "v1")
        with self.assertRaises(CurrencyMismatchError):
            self.registry.evaluate_risk_for_version(action.amount, "v1")
        self.assertEqual(len(self.ledger), 0)

    def test_replay_same_fx_across_policy_versions(self) -> None:
        self.registry.register(PolicyVersion("v2", Decimal("15000")))
        action = replace(intent(1), amount=Money(200000, "USD"))
        fx = ExchangeRate.create("7", date(2025, 1, 1), "fixture")
        self.assertEqual(self.plane.replay(action, "v1", fx=fx).risk_level, RiskLevel.MEDIUM)
        self.assertEqual(self.plane.replay(action, "v2", fx=fx).risk_level, RiskLevel.LOW)
        self.assertEqual(self.registry.active.version, "v1")

    def test_versions(self) -> None:
        self.registry.register(PolicyVersion("v2", Decimal(1)))
        self.registry.activate("v2")
        a = intent(100)
        self.assertEqual(self.plane.evaluate(a).risk_level, RiskLevel.MEDIUM)
        self.assertEqual(self.registry.evaluate_risk_for_version(a.amount, "v1"), RiskLevel.LOW)
        self.registry.rollback("v1")
        self.assertEqual(self.plane.evaluate(a).risk_level, RiskLevel.LOW)
        self.assertEqual([r.policy_version for r in self.ledger.query()], ["v2", "v1"])
        with self.assertRaises(PolicyNotFoundError):
            self.registry.activate("missing")
        with self.assertRaises(ValueError):
            self.registry.register(PolicyVersion("v1"))
        self.assertEqual(self.registry.active.version, "v1")

    def test_audit(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        later = now + timedelta(days=1)
        self.plane.evaluate(intent(1), now=now)
        self.ledger.append(replace(self.ledger.query()[0], created_at=None, record_id="legacy"))
        self.plane.evaluate(intent(50000001, ActionType.READ), now=later)
        b, a, c = self.ledger.query()
        self.assertEqual(self.ledger.query(start_at=now), [b, c])
        self.assertEqual(self.ledger.query(end_at=now), [b])
        self.assertEqual(self.ledger.query(start_at=later, end_at=later), [c])
        self.assertEqual(
            self.ledger.query(ActionType.DRAFT, RiskLevel.LOW, PolicyOutcome.APPROVAL, "sku"),
            [b, a],
        )
        self.assertEqual(self.ledger.query(object_ref="other"), [])
        self.assertEqual(
            self.ledger.summarize(),
            {"outcome": {"approval": 2, "auto": 1}, "risk_level": {"low": 2, "high": 1}},
        )
        self.assertEqual(self.ledger.summarize([]), {"outcome": {}, "risk_level": {}})

    def test_approval(self) -> None:
        request = ApprovalRequest("a", "i", ("采购经理", "财务", "负责人"))
        self.assertEqual(request.state, ApprovalState.DRAFT)
        request.submit()
        for name in ("采购经理", "财务"):
            request.approve(name)
            self.assertEqual(request.state, ApprovalState.PENDING)
        request.approve("负责人")
        self.assertEqual(request.approved_by, request.required_approvers)
        self.assertEqual(request.state, ApprovalState.APPROVED)
        request.mark_executed()
        self.assertEqual(request.state, ApprovalState.EXECUTED)

    def test_stub(self) -> None:
        stub = StubLLMAdapter("fallback", ["one", "two"], {"sku": "matched"})
        port: LLMPort = stub
        messages = [LLMMessage("user", "sku")]
        for expected in ("one", "two", "matched"):
            self.assertEqual(port.complete(messages, max_tokens=7).content, expected)
        messages.clear()
        self.assertEqual(port.complete(messages).content, "fallback")
        self.assertEqual(len(stub.calls), 4)
        self.assertEqual(stub.calls[0].messages[0].content, "sku")
        self.assertEqual(stub.calls[0].max_tokens, 7)
        self.assertEqual(stub.calls[0].temperature, 0.3)


class SupplyChainReadTests(TestCase):
    def test_acc_017_read_roles(self) -> None:
        for role in Role:
            with self.subTest(role=role):
                RBACGuard.require(role, "read")
                if role in {
                    Role.VIEWER,
                    Role.PLANNER,
                    Role.BUYER,
                    Role.ADMIN,
                    Role.APPROVER_MANAGER,
                    Role.APPROVER_FINANCE,
                    Role.APPROVER_DIRECTOR,
                }:
                    RBACGuard.require(role, "supply_chain_read")
                else:
                    with self.assertRaises(PermissionDenied):
                        RBACGuard.require(role, "supply_chain_read")
