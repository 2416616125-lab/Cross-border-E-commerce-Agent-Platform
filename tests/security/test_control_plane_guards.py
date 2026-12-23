from dataclasses import FrozenInstanceError
from unittest import TestCase

from jun_commerce.domain.shared import (
    ActionIntent,
    ActionType,
    ApprovalRequest,
    ApprovalState,
    AutonomyLevel,
    ControlPlane,
    DuplicateApprovalError,
    InvalidStateTransitionError,
    Money,
    PermissionDenied,
    PolicyOutcome,
    PolicyRegistry,
    PolicyVersion,
    RBACGuard,
    Role,
    UnauthorizedApproverError,
)


class GuardTests(TestCase):
    def setUp(self) -> None:
        registry = PolicyRegistry()
        registry.register(PolicyVersion("v", autonomy_level=AutonomyLevel.AUTONOMOUS))
        self.registry = registry
        self.plane = ControlPlane(registry)

    def evaluate_write(self, action, cents=1):
        return self.plane.evaluate(
            ActionIntent("i", action, "sku", Money(cents, "CNY"), True, "k", Role.ADMIN)
        )

    def test_historical_policy_cannot_bypass_active_assisted_mode(self):
        self.registry.register(PolicyVersion("locked", autonomy_level=AutonomyLevel.ASSISTED))
        self.registry.activate("locked")
        action = ActionIntent("i", ActionType.DRAFT, "sku", Money(1, "CNY"), True, "k", Role.ADMIN)
        with self.assertRaises(TypeError):
            self.plane.evaluate(action, policy_version="v")
        with self.assertRaises(TypeError):
            self.plane.evaluate(action, "v")
        self.assertEqual(self.plane.replay(action, "v").outcome, PolicyOutcome.AUTO)
        self.assertEqual(self.plane.evaluate(action).outcome, PolicyOutcome.DENY)
        (record,) = self.plane.ledger.query()
        self.assertEqual(record.policy_version, "locked")

    def test_replay_rejects_viewer_without_ledger_write(self):
        action = ActionIntent("i", ActionType.DRAFT, "sku", Money(1, "CNY"), True, "k", Role.VIEWER)
        with self.assertRaises(PermissionDenied):
            self.plane.replay(action, "v")
        self.assertEqual(len(self.plane.ledger), 0)

    def test_bulk_refund_never_auto(self):
        self.assertEqual(
            self.evaluate_write(ActionType.BULK_REFUND).outcome, PolicyOutcome.APPROVAL
        )

    def test_listing_update_never_auto(self):
        self.assertEqual(
            self.evaluate_write(ActionType.LISTING_UPDATE).outcome, PolicyOutcome.APPROVAL
        )

    def test_cannot_replace_approval_request(self):
        aid = self.evaluate_write(ActionType.PURCHASE_ORDER).approval_id
        with self.assertRaises(AttributeError):
            self.plane.approvals = {}
        snapshot = self.plane.get_approval(aid)
        with self.assertRaises(FrozenInstanceError):
            snapshot.state = ApprovalState.APPROVED
        with self.assertRaises(InvalidStateTransitionError):
            self.plane.execute_approved(aid, Role.PLANNER)
        self.plane.reject_request(aid, Role.APPROVER_MANAGER, "budget")
        self.assertEqual(snapshot.state, ApprovalState.PENDING)
        self.assertEqual(self.plane.get_approval(aid).rejected_by, "采购经理")
        self.assertEqual(self.plane.get_approval(aid).reason, "budget")

    def test_cannot_forge_approver_identity(self):
        aid = self.evaluate_write(ActionType.PURCHASE_ORDER).approval_id
        for actor in ("采购经理", "approver_manager", Role.ADMIN, Role.FINANCE):
            with self.assertRaises(PermissionDenied):
                self.plane.approve_request(aid, actor)
            with self.assertRaises(PermissionDenied):
                self.plane.reject_request(aid, actor)
        with self.assertRaises(UnauthorizedApproverError):
            self.plane.approve_request(aid, Role.APPROVER_FINANCE)
        self.plane.approve_request(aid, Role.APPROVER_MANAGER)
        for actor in ("planner", Role.BUYER):
            with self.assertRaises(PermissionDenied):
                self.plane.execute_approved(aid, actor)
        self.plane.execute_approved(aid, Role.PLANNER)
        self.assertEqual(self.plane.get_approval(aid).state, ApprovalState.EXECUTED)

    def test_mutable_approver_input_cannot_change_chain(self):
        names = ["manager", "finance", "manager"]
        request = ApprovalRequest("a", "i", names)
        names.clear()
        self.assertEqual(request.required_approvers, ("manager", "finance"))

    def test_negative_amount_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluate_write(ActionType.DRAFT, -1)
        with self.assertRaises(ValueError):
            self.registry.active.assess_risk(Money(-1, "CNY"))

    def test_unauthorized_draft_rejection(self):
        request = ApprovalRequest("a", "i", ("manager",))
        with self.assertRaises(UnauthorizedApproverError):
            request.reject("viewer")
        self.assertEqual(request.state, ApprovalState.DRAFT)

    def test_duplicate_pending_approval_rejected(self):
        aid = self.evaluate_write(ActionType.BULK_REFUND, 50000001).approval_id
        self.plane.approve_request(aid, Role.APPROVER_MANAGER)
        with self.assertRaises(DuplicateApprovalError):
            self.plane.approve_request(aid, Role.APPROVER_MANAGER)
        self.plane.approve_request(aid, Role.APPROVER_FINANCE)
        self.plane.approve_request(aid, Role.APPROVER_DIRECTOR)
        self.assertEqual(self.plane.get_approval(aid).state, ApprovalState.APPROVED)

    def test_viewer_run_audited_then_permission_denied(self) -> None:
        registry = PolicyRegistry()
        registry.register(PolicyVersion("v", autonomy_level=AutonomyLevel.AUTONOMOUS))
        plane = ControlPlane(registry)
        intent = ActionIntent("i", ActionType.DRAFT, "sku", Money(1, "CNY"), True, "k", Role.VIEWER)
        with self.assertRaises(PermissionDenied):
            plane.evaluate(intent)
        self.assertEqual(plane.ledger.query()[0].outcome, PolicyOutcome.DENY)
        (record,) = plane.ledger.query()
        self.assertEqual(record.policy_version, "v")
        self.assertIsNone(record.approval_id)

    def test_direct_state_override(self) -> None:
        request = ApprovalRequest("a", "i", ("manager",))
        with self.assertRaises(FrozenInstanceError):
            request.state = ApprovalState.APPROVED
        with self.assertRaises(InvalidStateTransitionError):
            request.mark_executed()

    def test_write_guards(self) -> None:
        registry = PolicyRegistry()
        plane = ControlPlane(registry)
        for mode in AutonomyLevel:
            registry.register(PolicyVersion(mode.value, autonomy_level=mode))
            registry.activate(mode.value)
            for action in (
                ActionType.PAYMENT,
                ActionType.PURCHASE_ORDER,
                ActionType.AD_ADJUSTMENT,
                ActionType.LISTING_UPDATE,
                ActionType.BULK_REFUND,
                ActionType.DRAFT,
            ):
                for cents in (1, 1000000, 50000001):
                    for reversible in (True, False):
                        if action == ActionType.DRAFT and reversible:
                            continue
                        intent = ActionIntent(
                            "i", action, "obj", Money(cents, "CNY"), reversible, "key", Role.ADMIN
                        )
                        decision = plane.evaluate(intent)
                        if action == ActionType.PAYMENT or mode == AutonomyLevel.ASSISTED:
                            self.assertEqual(decision.outcome, PolicyOutcome.DENY)
                            self.assertIsNone(decision.approval_id)
                        else:
                            self.assertIn(
                                decision.outcome,
                                (PolicyOutcome.APPROVAL, PolicyOutcome.MULTI_APPROVAL),
                            )
                            self.assertEqual(
                                plane.get_approval(decision.approval_id).state,
                                ApprovalState.PENDING,
                            )

    def test_skips(self) -> None:
        a = ApprovalRequest("a", "i", ("manager",))
        with self.assertRaises(InvalidStateTransitionError):
            a.mark_executed()
        with self.assertRaises(InvalidStateTransitionError):
            a.approve("manager")
        a.submit()
        with self.assertRaises(InvalidStateTransitionError):
            a.submit()
        with self.assertRaises(InvalidStateTransitionError):
            a.mark_executed()
        a.reject("manager", "budget")
        self.assertEqual(a.reason, "budget")
        self.assertEqual(a.rejected_by, "manager")
        with self.assertRaises(InvalidStateTransitionError):
            a.approve("manager")
        with self.assertRaises(InvalidStateTransitionError):
            a.mark_executed()

    def test_unauthorized(self) -> None:
        a = ApprovalRequest("a", "i", ("manager",))
        a.submit()
        with self.assertRaises(UnauthorizedApproverError):
            a.approve("admin")
        with self.assertRaises(UnauthorizedApproverError):
            a.reject("admin")
        self.assertEqual(a.approved_by, ())
        a.approve("manager")
        with self.assertRaises(UnauthorizedApproverError):
            a.reject("admin")
        a.mark_executed()
        with self.assertRaises(InvalidStateTransitionError):
            a.reject("manager")
        with self.assertRaises(InvalidStateTransitionError):
            a.mark_executed()

    def test_rbac(self) -> None:
        RBACGuard.require(Role.PLANNER, "resume")
        RBACGuard.require(Role.BUYER, "run")
        RBACGuard.require(Role.VIEWER, "read")
        for role, operation in (
            (Role.BUYER, "resume"),
            (Role.VIEWER, "run"),
            (Role.ADMIN, "unknown"),
        ):
            with self.assertRaises(PermissionDenied):
                RBACGuard.require(role, operation)
