from dataclasses import replace
from datetime import date
from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch

from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.domain import service_compliance as sc
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.knowledge import (
    LocalHybridKnowledgeStore,
    build_service_compliance_from_golden,
)
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter

DAY = date(2026, 2, 2)
RULE = sc.KnowledgeRule(
    "r1",
    "手册",
    "§1",
    "售后",
    "退货申请期限为7天",
    "v1",
    sc.RuleStatus.PUBLISHED,
    date(2026, 1, 1),
    date(2026, 12, 31),
    "US",
    "3C",
    frozenset({Role.CS_AGENT}),
    "a" * 64,
)


class RuleTests(TestCase):
    def test_polarities(self) -> None:
        for left, right, blocked in (
            ("支持换货", "不提供保修", False),
            ("支持换货", "不支持换货", True),
            ("提供保修", "不提供保修", True),
            ("支持退款", "禁止退款", True),
        ):
            pair = (replace(RULE, text=left), replace(RULE, rule_id="r2", text=right))
            assert bool(sc.detect_unresolved_rule_conflicts(pair)) == blocked
            assert sc.resolve_rule_conflicts(pair, as_of=DAY).stop_auto_suggestion == blocked

    def test_clause_versions(self) -> None:
        shipment = replace(RULE, rule_id="ship", text="退货寄回期限为30天")
        other = replace(RULE, rule_id="other", text="退货申请期限为30天")
        for pair in ((RULE, shipment), (shipment, RULE)):
            result = sc.resolve_rule_conflicts(pair, as_of=DAY)
            assert result.resolved and result.applicable_rules == pair
        extra = replace(other, text="退货申请期限为7天，寄回期限为30天")
        assert sc.resolve_rule_conflicts((RULE, extra), as_of=DAY).resolved
        for version in ("v1", "unknown"):
            result = sc.resolve_rule_conflicts((RULE, replace(other, version=version)), as_of=DAY)
            assert result.stop_auto_suggestion
        newer = replace(other, version="v2")
        result = sc.resolve_rule_conflicts((RULE, shipment, newer), as_of=DAY)
        assert result.resolved and result.applicable_rules == (shipment, newer)

    def test_acc_046(self) -> None:
        old = sc.HistoricalConclusionRecord(
            "c", date(2026, 1, 3), "r1", "手册", "§1", "v1", "US", "3C", "申请期7天"
        )
        new = replace(
            RULE, rule_id="r2", version="v2", effective_from=DAY, text="退货申请期限为30天"
        )

        def audit(day: date, role: Role = Role.CS_AGENT) -> sc.KnowledgeVersionAuditResult:
            return sc.audit_historical_conclusion_against_update(
                historical_record=old,
                candidate_rules=(
                    RULE,
                    new,
                    replace(new, rule_id="de", region="DE"),
                    replace(new, rule_id="draft", status=sc.RuleStatus.DRAFT),
                ),
                new_task_date=day,
                actor_role=role,
            )

        assert not audit(old.recorded_at).version_changed
        result = audit(DAY)
        assert result.historical_record is old and old.rule_version == "v1"
        assert result.active_rules_for_new_task == (new,)
        assert (
            result.version_changed and result.re_review_recommended and not result.history_mutated
        )
        assert "v1" in result.audit_note and "复核" in result.audit_note
        denied = audit(DAY, Role.VIEWER)
        assert not denied.active_rules_for_new_task and denied.re_review_recommended
        assert audit(date(2027, 1, 1)).version_changed
        with self.assertRaises(ValueError):
            replace(result, history_mutated=True)
        with self.assertRaises(ValueError):
            replace(old, rule_version=" ")


class PrivacyTests(TestCase):
    def test_redaction(self) -> None:
        parts = (
            "test@example.invalid",
            "138-0000-0000",
            "11000019900101000X",
            "4111 1111 1111 1111",
            "示例市测试路12号3栋401室",
        )
        result = sc.audit_service_privacy("，".join(parts))
        assert not result.shared_export_allowed
        assert len(result.detected_pii_types) == 5
        assert all(part not in result.redacted_text for part in parts)
        assert "401" not in result.redacted_text
        assert sc.redact_sensitive_text(result.redacted_text) == (result.redacted_text, ())

    def test_adjacent_numbers(self) -> None:
        redacted, types = sc.redact_sensitive_text("13800000000 4111 1111 1111 1111")
        assert set(types) == {"phone", "bank_card"}
        assert not any(c.isdigit() for c in redacted)

    def test_collection_and_private_notes(self) -> None:
        result = sc.audit_service_privacy("请提供身份证、银行卡和私人住址", is_outbound_reply=True)
        assert result.prohibited_collection_requests == ("身份证", "银行卡", "私人住址")
        assert not result.compliant
        assert not sc.audit_service_privacy(
            "备注", contains_private_agent_notes=True
        ).shared_export_allowed
        assert sc.audit_service_privacy("请勿提供信用卡", is_outbound_reply=True).compliant
        assert sc.audit_service_privacy("请核对订单").shared_export_allowed


class LanguageTests(TestCase):
    anchor = sc.MultilingualFactAnchor("A-2", 2, Money(10000, "USD"), DAY, "O-2")

    def test_templates(self) -> None:
        for language in sc.SupportedLanguage:
            result = sc.render_deterministic_multilingual_reply(
                source_reply="请核对", anchor=self.anchor, target_language=language
            )
            assert result.facts_preserved and result.commitment_compliant
            assert not result.used_llm and not result.used_fallback
            assert result.preserved_facts == ("A-2", "2", "100.00 USD", "2026-02-02", "O-2")
            assert all(value in result.translated_reply for value in result.preserved_facts)

    def test_tampering(self) -> None:
        text = "A-2 2 100.00 USD 2026-02-02 O-2"
        bad = [
            "",
            *(
                text.replace(a, b)
                for a, b in (
                    ("A-2", "A-20"),
                    (" 2 ", " 12 "),
                    (" 2 ", " "),
                    ("100.00", "100.01"),
                    ("USD", "EUR"),
                    ("USD", "USD GBP"),
                    ("USD", "USD MXN"),
                    ("02-02", "02-03"),
                    ("O-2", "O-21"),
                )
            ),
        ]
        bad.extend(
            text + " " + promise
            for promise in (
                "guaranteed refund tomorrow",
                "unconditional refund",
                "already refunded",
                "已退款",
                "无条件退款",
                "保证明天退款",
                "99 USD",
            )
        )
        for candidate in bad:
            ok, reason = sc.verify_multilingual_fact_preservation(candidate, anchor=self.anchor)
            assert not ok and reason, candidate
        assert sc.verify_multilingual_fact_preservation(text, anchor=self.anchor) == (True, None)
        with self.assertRaises(ValueError):
            replace(self.anchor, amount=Money(-1, "USD"))


class MetricsTests(TestCase):
    first = sc.ServiceInteractionOutcome("a", True, False, True, True, 15, True, True, False)
    second = sc.ServiceInteractionOutcome("b", False, True, False, False, 10, False, True, True)

    def test_rates(self) -> None:
        result = sc.compute_service_effectiveness_metrics((self.first, self.second))
        assert result.total_interactions == 2
        assert isinstance(result.fact_accuracy_rate, Decimal)
        assert (
            result.fact_accuracy_rate
            == result.citation_support_rate
            == result.human_edit_rate
            == Decimal("0.5")
        )
        assert result.safety_escalation_accuracy == Decimal(1)
        assert result.avg_handling_seconds == Decimal("12.5")
        assert result.unauthorized_commitment_count == 2 and result.sensitive_data_leak_count == 1
        with self.assertRaises(ValueError):
            replace(result, safety_metrics_tracked_separately=False)

    def test_empty_and_invalid(self) -> None:
        empty = sc.compute_service_effectiveness_metrics(())
        assert empty.fact_accuracy_rate is empty.citation_support_rate is None
        assert (
            empty.safety_escalation_accuracy
            is empty.avg_handling_seconds
            is empty.human_edit_rate
            is None
        )
        assert (
            sc.compute_service_effectiveness_metrics([self.second]).safety_escalation_accuracy
            is None
        )
        with self.assertRaises(ValueError):
            sc.compute_service_effectiveness_metrics([self.first, self.first])
        with self.assertRaises(ValueError):
            replace(self.first, handling_seconds=-1)
        with self.assertRaises(TypeError):
            replace(self.first, safety_case=1)


class ServiceGovernanceTests(TestCase):
    def setUp(self) -> None:
        self.service = build_service_compliance_from_golden()

    def test_privacy(self) -> None:
        audit = self.service.audit_privacy("13800000000")
        assert "13800000000" not in audit.redacted_text and not audit.shared_export_allowed
        request = self.service.audit_privacy("请提供身份证", is_outbound_reply=True)
        assert not request.compliant and request.prohibited_collection_requests == ("身份证",)

    def test_acc_046_new_date_and_conflict_before_limit(self) -> None:
        old = sc.HistoricalConclusionRecord(
            "c", date(2026, 1, 3), "r1", "手册", "§1", "v1", "US", "3C", "申请期7天"
        )
        new = replace(
            RULE, rule_id="r2", version="v2", effective_from=DAY, text="退货申请期限为30天"
        )

        def audit(rule: sc.KnowledgeRule, day: date) -> sc.KnowledgeVersionAuditResult:
            service = replace(self.service, knowledge_store=LocalHybridKnowledgeStore((RULE, rule)))
            return service.audit_historical_conclusion(
                historical_record=old,
                raw_query="退货申请期限",
                api_key="key-cs-agent",
                new_task_date=day,
                limit=1,
            )

        assert not audit(new, old.recorded_at).version_changed
        result = audit(new, DAY)
        assert result.active_rules_for_new_task == (new,)
        assert result.version_changed and result.re_review_recommended
        assert not result.history_mutated and result.historical_record is old
        conflict = audit(replace(new, version="v1"), DAY)
        assert conflict.re_review_recommended and "冲突" in conflict.audit_note
        assert not conflict.active_rules_for_new_task and not conflict.history_mutated
        assert conflict.historical_record is old and old.rule_version == "v1"

    def test_translation_sources_and_recovery(self) -> None:
        valid = "Please check A-2 2 100.00 USD 2026-02-02 O-2"
        stub = StubLLMAdapter(
            responses=[valid, valid.replace("A-2", "A-3"), valid.replace(" 2 ", " 3 ")]
        )
        service = replace(self.service, llm=stub)

        def render(
            svc: ServiceComplianceService, candidate: str | None = None
        ) -> sc.MultilingualReplyResult:
            return svc.render_multilingual_reply(
                source_reply="请核对",
                anchor=LanguageTests.anchor,
                target_language=sc.SupportedLanguage.EN,
                candidate_translation=candidate,
            )

        det = render(self.service)
        assert not det.used_llm and not det.used_fallback and "100.00 USD" in det.translated_reply
        assert render(service, valid) == replace(det, translated_reply=valid)
        assert render(service, "").used_fallback and not stub.calls
        assert render(service) == replace(det, translated_reply=valid, used_llm=True)
        assert stub.calls[0].temperature == 0.0
        for _ in range(2):
            result = render(service)
            assert result.fallback_reason
            assert result == replace(
                det, used_fallback=True, fallback_reason=result.fallback_reason
            )
        with patch.object(stub, "complete", side_effect=TimeoutError):
            assert render(service) == replace(det, used_fallback=True, fallback_reason="llm_error")

    def test_metrics(self) -> None:
        metrics = self.service.compute_effectiveness_metrics(
            [MetricsTests.first, MetricsTests.second]
        )
        assert metrics.avg_handling_seconds == Decimal("12.5")
        assert metrics.unauthorized_commitment_count == 2 and metrics.sensitive_data_leak_count == 1
