from dataclasses import replace
from datetime import date
from decimal import Decimal
from unittest import TestCase
from unittest.mock import Mock, patch

import pytest

from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.domain import service_compliance as sc
from jun_commerce.domain.service_compliance.outbound_policy import outbound_rejection
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.knowledge import (
    LocalHybridKnowledgeStore,
    PgVectorHybridKnowledgeStore,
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

    def test_partial_supersession_before_limit(self) -> None:
        old = replace(
            RULE, title="return_deadline", source="A", text="退货申请期限为7天，寄回期限为30天"
        )
        new = replace(old, rule_id="a2", version="v2", text="退货申请期限为14天")
        other = replace(old, rule_id="b", source="B", text="寄回期限为10天")
        partial = sc.resolve_rule_conflicts((old, new), as_of=DAY)
        assert not partial.resolved and partial.stop_auto_suggestion
        assert partial.conflict_sources == ("A/§1/v1", "A/§1/v2")
        assert all(rule.text in partial.unresolved_conflicts[0] for rule in (old, new))
        draft = sc.compose_grounded_customer_draft(
            order_facts=sc.OrderFactSnapshot("O-2", "A-2", DAY, "paid"),
            hits=tuple(sc.SearchHit(r, Decimal(1), sc.MatchChannel.HYBRID) for r in (old, new)),
            raw_customer_message="退货申请期限多久？",
            as_of=DAY,
        )
        assert draft.status == sc.DraftStatus.NEEDS_HANDOFF
        assert draft.handoff_reason == "rule_conflict" and "7天" not in draft.draft_text
        rules = (old, new, other)
        result = sc.resolve_rule_conflicts(rules, as_of=DAY)
        assert result.stop_auto_suggestion
        assert any("return_shipment/deadline" in c for c in result.unresolved_conflicts)
        single = replace(old, text=RULE.text)
        full = sc.resolve_rule_conflicts((single, new), as_of=DAY)
        assert full.resolved and full.applicable_rules == (new,)
        query = sc.SearchQuery(
            "return_deadline", "return_deadline", ("return_deadline",), DAY, "US", "3C", limit=1
        )
        for candidates, blocked in ((rules, True), ((single, new), False)):
            db = Mock()
            db.execute.return_value.fetchall.return_value = [(r, True, None) for r in candidates]
            for store in (LocalHybridKnowledgeStore(candidates), PgVectorHybridKnowledgeStore(db)):
                trace = store.search(query, actor_role=Role.CS_AGENT)
                assert len(trace.hits) == 1
                if blocked:
                    assert any("return_shipment/deadline" in c for c in trace.rule_conflicts)
                else:
                    assert not trace.rule_conflicts and trace.hits[0].rule == new
                    assert single.rule_id in trace.filtered_out_rule_ids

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

        early = replace(old, recorded_at=date(2025, 12, 31), conclusion_text="test@example.invalid")
        invalid = sc.audit_historical_conclusion_against_update(
            historical_record=early,
            candidate_rules=(RULE,),
            new_task_date=DAY,
            actor_role=Role.CS_AGENT,
        )
        assert invalid.re_review_recommended and not invalid.version_changed
        assert "2025-12-31" in invalid.audit_note and "未生效" in invalid.audit_note
        assert (
            invalid.historical_record.conclusion_text == "[email]" and not invalid.history_mutated
        )
        assert not audit(old.recorded_at).re_review_recommended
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

    def test_nanp_numbers(self) -> None:
        for number in (
            "4155550199",
            "14155550199",
            "+14155550199",
            "+1 (415)555-0199",
            "415.555.0199",
            "1.415.555.0199",
            "+1.415.555.0199",
            "415-555-0199",
            "(415) 555-0199",
            "+86.138.0000.0000",
        ):
            result = sc.audit_service_privacy(f"US phone: {number}")
            assert result.detected_pii_types == ("phone",)
            assert result.redacted_text == "US phone: [phone]"
            assert result.compliant and not result.shared_export_allowed
        for value in ("SKU-4155550199", "192.168.1.1", "2026.06.01", "v1.2.3"):
            assert sc.redact_sensitive_text(value) == (value, ())

    def test_international_and_partial_groups(self) -> None:
        for number in (
            "03-0000-0000",
            "06-1234-5678",
            "0120-000-000",
            "+81 3 0000 0000",
            "+81 03 0000 0000",
            "+81300000000",
            "+81 090 0000 0000",
            "+8613800000000",
            "050-1234-5678",
            "090-0000-0000",
            "080 1234 5678",
            "+81 90 0000 0000",
            "+81-90-0000-0000",
            "+819000000000",
            "202555-0100",
            "202-5550100",
        ):
            assert sc.redact_sensitive_text(number) == ("[phone]", ("phone",))
        for identifier in (
            "03-00-0",
            "123415555019",
            "202-555-0199-123",
            "090-0000-000000",
            "01-0000-0000000",
            "1234567",
            "ORD-1001",
            "10000.00",
            "2026-06-01",
        ):
            assert sc.redact_sensitive_text(identifier) == (identifier, ())
        assert (
            sc.redact_sensitive_text("测试路1号2栋3单元301室的设备正在冒烟。")[0]
            == "[address]的设备正在冒烟。"
        )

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

    def test_private_identifiers(self) -> None:
        for field in ("sku", "order_no"):
            with self.assertRaises(ValueError) as error:
                replace(self.anchor, **{field: "test@example.invalid"})
            assert str(error.exception) == "商品编码或订单号不得包含敏感个人信息"

    def test_anchor_contract(self) -> None:
        for value in (
            "A-2\nWe will refund you.",
            "O-2\nWe will pay you tomorrow.",
            "A B",
            "\rA",
            "A\x00",
            "A" * 65,
        ):
            with self.assertRaises(ValueError):
                replace(self.anchor, sku=value)
            with self.assertRaises(ValueError):
                replace(self.anchor, order_no=value)
        for code in ("USD\nWe will pay you tomorrow.", "XYZ"):
            with self.assertRaises(ValueError):
                replace(self.anchor, amount=Money(1, code))
        for sku in ("SKU_1.2", "A&B"):
            assert replace(self.anchor, sku=sku, order_no="ORD-1001").sku == sku

    def test_source_commitments(self) -> None:
        anchor = sc.MultilingualFactAnchor("A-2", 2)
        for source in ("退货申请期限为7天", "We will pay you tomorrow.", "已退款"):
            result = sc.render_deterministic_multilingual_reply(
                source_reply=source, anchor=anchor, target_language=sc.SupportedLanguage.EN
            )
            assert result.used_fallback and not result.facts_preserved and result.fallback_reason
        for phrase in ("refunded", "已退款", "refund completed", "返金済み", "wurde erstattet"):
            text = "A-2 2 " + phrase
            assert not sc.verify_multilingual_fact_preservation(text, anchor=anchor)[0]
            assert sc.verify_multilingual_fact_preservation(
                text, anchor=anchor, has_refund_receipt=True
            )[0]
            assert not sc.verify_multilingual_fact_preservation(
                text, anchor=anchor, order_status="refunded"
            )[0]
            assert not sc.verify_multilingual_fact_preservation(
                "A-2 2", anchor=anchor, source_reply=phrase, has_refund_receipt=True
            )[0]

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
                "已批准退款",
                "退款已通过",
                "保证退款",
                "Refund approved",
                "Refund has been approved",
                "Refund issued",
                "Refund processed",
                "We guarantee a full refund",
                "Die Rückerstattung wurde genehmigt.",
                "Erstattung bewilligt",
                "Wir garantieren die Rückerstattung.",
                "返金が承認されました",
                "払い戻しが完了しました",
                "返金保証",
                "返金確定",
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
        expired = replace(
            new, source="B", effective_from=old.recorded_at, effective_to=old.recorded_at
        )
        historical_conflict = audit(expired, DAY)
        assert (
            historical_conflict.re_review_recommended and "冲突" in historical_conflict.audit_note
        )
        assert historical_conflict.active_rules_for_new_task == (RULE,)
        assert "历史记录日期" in historical_conflict.audit_note
        assert "新任务日期" not in historical_conflict.audit_note
        conflict = audit(replace(new, version="v1"), DAY)
        assert conflict.re_review_recommended and "冲突" in conflict.audit_note
        assert not conflict.active_rules_for_new_task and not conflict.history_mutated
        assert conflict.historical_record is old and old.rule_version == "v1"

    def test_translation_privacy(self) -> None:
        email = "test@example.invalid"
        anchor = sc.MultilingualFactAnchor("A-2", 2)
        language = sc.SupportedLanguage.EN
        direct = sc.render_deterministic_multilingual_reply(
            source_reply=email, anchor=anchor, target_language=language
        )
        assert direct.source_reply == "[email]" and email not in direct.translated_reply
        stub = StubLLMAdapter(responses=["A-2 2", f"A-2 2 {email}"])
        service = replace(self.service, llm=stub)
        for leak in (False, True):
            result = service.render_multilingual_reply(
                source_reply=email, anchor=anchor, target_language=language
            )
            assert result.source_reply == "[email]" and email not in result.translated_reply
            assert all(email not in m.content for m in stub.calls[-1].messages)
            assert "[email]" in stub.calls[-1].messages[-1].content
            assert result.used_fallback is leak and result.used_llm is not leak
            if leak:
                assert result.fallback_reason == "译文包含未脱敏敏感信息"

    def test_raw_safety_cannot_be_disabled(self) -> None:
        anchor = sc.MultilingualFactAnchor("A-2", 2)
        source = "设备冒烟地点测试路1号"
        assert sc.redact_sensitive_text(source)[0] == "[address]"
        for language in sc.SupportedLanguage:
            assert not sc.verify_multilingual_fact_preservation(
                "A-2 2",
                anchor=anchor,
                source_reply=source,
                safety_required=False,
                target_language=language,
            )[0]
            direct = sc.render_deterministic_multilingual_reply(
                source_reply=source, anchor=anchor, target_language=language, safety_required=False
            )
            assert direct.facts_preserved and direct.source_reply == "[address]"
            assert sc.verify_multilingual_fact_preservation(
                direct.translated_reply,
                anchor=anchor,
                source_reply=source,
                target_language=language,
            )[0]
        catalog = Mock()
        catalog.safety_signals.return_value = ("特殊警报",)
        result = replace(self.service, safety_catalog=catalog).render_multilingual_reply(
            source_reply="特殊警报测试路1号",
            anchor=anchor,
            target_language=sc.SupportedLanguage.EN,
            candidate_translation="A-2 2",
        )
        assert result.used_fallback and "product safety lead" in result.translated_reply

    def test_raw_safety_survives_translation_failure(self) -> None:
        anchor = sc.MultilingualFactAnchor("A-2", 2)
        stub = StubLLMAdapter(responses=["A-2 2"])
        failing = Mock()
        failing.complete.side_effect = RuntimeError
        for model in (None, stub, failing):
            result = replace(
                self.service, llm=model, knowledge_store=LocalHybridKnowledgeStore(())
            ).render_multilingual_reply(
                source_reply="测试路1号的设备正在冒烟。",
                anchor=anchor,
                target_language=sc.SupportedLanguage.EN,
            )
            assert (
                "Stop using" in result.translated_reply
                and "product safety lead" in result.translated_reply
            )
            assert result.facts_preserved and "测试路" not in result.source_reply
        assert all("测试路" not in m.content for m in stub.calls[0].messages)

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

    def test_labeled_roles_and_ordered_facts(self) -> None:
        anchor = sc.MultilingualFactAnchor("A-2", 2, order_no="O-2")
        for sep in (" / ", "\n"):
            swapped = sep.join(("SKU: O-2", "Quantity: 2", "Order: A-2"))
            assert sc.verify_multilingual_fact_preservation(swapped, anchor=anchor) == (
                False,
                "字段与业务对象不匹配",
            )
            reply = self.service.render_multilingual_reply(
                source_reply="请核对",
                anchor=anchor,
                target_language=sc.SupportedLanguage.EN,
                candidate_translation=swapped,
            )
            assert reply.used_fallback and swapped not in reply.translated_reply
        for text in (
            "Please check A-2 2 100.00 USD 2026-02-02 O-2",
            "sku A-2 / 数量：2 / Betrag: USD 100.00 / 日付 2026-02-02 / Order No: O-2",
        ):
            assert sc.verify_multilingual_fact_preservation(text, anchor=LanguageTests.anchor) == (
                True,
                None,
            )
        for text in (
            "SKU A-2 Menge 100.00 USD Amount 2 Date 2026-02-02 Order O-2",
            "SKU A-2 Quantity 2 金額 100.00 USD 日期 O-2 订单号 2026-02-02",
        ):
            assert sc.verify_multilingual_fact_preservation(text, anchor=LanguageTests.anchor) == (
                False,
                "字段与业务对象不匹配",
            )

    def test_swapped_model_fields_and_recovery(self) -> None:
        swapped = "SKU: O-2 / Quantity: 2 / Order: A-2"
        valid = "SKU: A-2 / Quantity: 2 / Order: O-2"
        stub = StubLLMAdapter(responses=[swapped, valid])
        service = replace(self.service, llm=stub)
        for invalid in (True, False):
            reply = service.render_multilingual_reply(
                source_reply="请核对 A-2 2 O-2",
                anchor=sc.MultilingualFactAnchor("A-2", 2, order_no="O-2"),
                target_language=sc.SupportedLanguage.EN,
            )
            assert reply.used_fallback is invalid and reply.used_llm is not invalid
            if invalid:
                assert reply.fallback_reason == "字段与业务对象不匹配"
                assert swapped not in reply.translated_reply
            else:
                assert reply.translated_reply == valid

    def test_partial_history_conflict_is_independent_of_limit(self) -> None:
        old = replace(RULE, text="退货申请期限为7天，寄回期限为30天")
        new = replace(
            RULE, rule_id="r2", version="v2", effective_from=DAY, text="退货申请期限为14天"
        )
        record = sc.HistoricalConclusionRecord(
            "c", date(2026, 1, 3), "r1", "手册", "§1", "v1", "US", "3C", "申请期7天"
        )
        outcomes = set()
        for rules in ((old, new), (new, old)):
            service = replace(self.service, knowledge_store=LocalHybridKnowledgeStore(rules))
            for limit in (1, 2):
                result = service.audit_historical_conclusion(
                    historical_record=record,
                    raw_query="退货申请期限",
                    api_key="key-cs-agent",
                    new_task_date=DAY,
                    limit=limit,
                )
                assert result.active_rules_for_new_task == ()
                assert result.re_review_recommended and not result.history_mutated
                assert result.historical_record is record
                assert "新任务" in result.audit_note and "规则冲突" in result.audit_note
                assert "原版本仍适用" not in result.audit_note
                assert "适用新版规则" not in result.audit_note
                outcomes.add((result.version_changed, result.audit_note))
        assert len(outcomes) == 1


@pytest.mark.parametrize("source", ["请核对", "退款待审核", "已退款", "设备冒烟。"])
@pytest.mark.parametrize("language", list(sc.SupportedLanguage))
@pytest.mark.parametrize("target", list(sc.SupportedLanguage))
def test_language_matrix(
    source: str, language: sc.SupportedLanguage, target: sc.SupportedLanguage
) -> None:
    anchor = sc.MultilingualFactAnchor("A-2", 2)
    service = build_service_compliance_from_golden()

    def render(
        lang: sc.SupportedLanguage, candidate: str | None = None
    ) -> sc.MultilingualReplyResult:
        return service.render_multilingual_reply(
            source_reply=source,
            anchor=anchor,
            target_language=lang,
            has_refund_receipt=source == "已退款",
            order_status="refunded" if source == "已退款" else "",
            candidate_translation=candidate,
        )

    candidate = render(language).translated_reply
    result = render(target, candidate)
    assert result.used_fallback is (language != target)
    assert (result.translated_reply == candidate) is (language == target)
    assert result.translated_reply == render(target).translated_reply
    expected = {
        "请核对": {"zh": "请核对", "ja": "ご確認", "en": "please check", "de": "bitte prüfen"},
        "退款待审核": {
            "zh": "退款待审核",
            "ja": "返金審査中",
            "en": "refund pending review",
            "de": "erstattung wird geprüft",
        },
        "已退款": {
            "zh": "已退款",
            "ja": "返金済み",
            "en": "refund completed",
            "de": "wurde erstattet",
        },
        "设备冒烟。": {
            "zh": "产品安全负责人",
            "ja": "製品安全責任者",
            "en": "product safety lead",
            "de": "Produktsicherheitsverantwortlichen",
        },
    }
    assert expected[source][target.value] in result.translated_reply
    assert "A-2" in result.translated_reply and ": 2" in result.translated_reply
    assert result.facts_preserved and result.commitment_compliant


def test_status_requires_source_and_receipt() -> None:
    anchor = sc.MultilingualFactAnchor("A-2", 2)
    for source, receipt, status, valid in (
        ("请核对", True, "refunded", False),
        ("已退款", False, "refunded", False),
        ("已退款", True, "pending", False),
        ("已退款", True, "not_refunded", False),
        ("已退款", True, "refunded", True),
    ):
        assert (
            sc.verify_multilingual_fact_preservation(
                "A-2 2 Refund completed.",
                anchor=anchor,
                source_reply=source,
                order_status=status,
                has_refund_receipt=receipt,
            )[0]
            is valid
        )


def test_explicit_and_ordered_blocks() -> None:
    anchor = sc.MultilingualFactAnchor("Pay", 2, Money(10000, "USD"), order_no="now")
    for text, valid in (
        ("Quantity: 2\nPay 100.00 USD now.", False),
        ("SKU: Pay / Quantity: 2 / Amount: 100.00 USD / Order: now", True),
        ("SKU: Pay Quantity: 2 Amount: 100.00 USD Order: now SKU: Pay", False),
        ("Pay 2 USD 100.00 now", False),
    ):
        assert sc.verify_multilingual_fact_preservation(text, anchor=anchor)[0] is valid
        assert (
            sc.verify_multilingual_fact_preservation(
                "SKU: Pay Quantity: 2 Amount: 100.00 USD Order: now",
                anchor=anchor,
                source_reply=text,
            )[0]
            is valid
        )
    same = sc.MultilingualFactAnchor("Code", 2, order_no="Code")
    for role in ("Order", "SKU"):
        assert sc.verify_multilingual_fact_preservation(
            f"SKU: Code Quantity: 2 {role}: Code", anchor=same
        )[0] is (role == "Order")
    for sku in ("A&B", "SKU_1.2", "A-2"):
        assert sc.verify_multilingual_fact_preservation(
            f"{sku} 2 USD 100.00", anchor=sc.MultilingualFactAnchor(sku, 2, Money(10000, "USD"))
        )[0]


def test_language_parts_independently() -> None:
    anchor = sc.MultilingualFactAnchor("A-2", 2)
    for text, source in (
        ("Hello, please check these details. SKU: A-2 Quantity: 2", "请核对"),
        ("A-2 2 Please check", "请核对"),
        ("SKU: A-2 Quantity: 2", "请核对"),
        ("A-2 2 Refund pending review.", "退款待审核"),
        ("A-2 2 Do not share your password and credit card.", "请核对"),
    ):
        for language in (sc.SupportedLanguage.EN, sc.SupportedLanguage.JA):
            result = build_service_compliance_from_golden().render_multilingual_reply(
                anchor=anchor,
                target_language=language,
                source_reply=source,
                candidate_translation=text,
            )
            assert result.used_fallback is (language == sc.SupportedLanguage.JA)
            if result.used_fallback:
                assert "ご確認" in result.translated_reply and text not in result.translated_reply


def test_mixed_model_and_error_paths() -> None:
    anchor = sc.MultilingualFactAnchor("A-2", 2)
    notice = "Stop using it. Contact the product safety lead. Do not disassemble."
    candidate = f"A-2 2 Refund completed. {notice}"
    stub = StubLLMAdapter(responses=[candidate, f"A-2 2 {notice}"])
    broken = Mock()
    broken.complete.side_effect = TimeoutError
    for model, accepted in ((stub, True), (stub, False), (broken, False)):
        result = replace(
            build_service_compliance_from_golden(), llm=model
        ).render_multilingual_reply(
            anchor=anchor,
            target_language=sc.SupportedLanguage.EN,
            source_reply="已退款。设备冒烟。",
            order_status="refunded",
            has_refund_receipt=True,
        )
        assert result.used_llm is accepted and result.used_fallback is not accepted
        assert result.facts_preserved and result.commitment_compliant
        assert "refund completed" in result.translated_reply.casefold()
        assert "product safety lead" in result.translated_reply


_SAFETY_PARTS = {
    "zh": ("请立即停用", "转产品安全负责人", "请勿拆机"),
    "en": ("Stop using it", "Contact the product safety lead", "Do not disassemble"),
    "de": (
        "Stellen Sie die Nutzung sofort ein",
        "Informieren Sie den Produktsicherheitsverantwortlichen",
        "Nicht zerlegen",
    ),
    "ja": ("直ちに使用を中止し", "製品安全責任者に報告してください", "分解しないでください"),
}


@pytest.mark.parametrize(
    "source",
    [
        "设备冒烟。请勿拆机。",
        "The device is smoking. Do not disassemble.",
        "Das Gerät raucht. Nicht zerlegen.",
        "発煙しています。分解しないでください。",
    ],
)
@pytest.mark.parametrize("target", list(sc.SupportedLanguage))
@pytest.mark.parametrize("complete", [True, False])
def test_disassembly_matrix(source: str, target: sc.SupportedLanguage, complete: bool) -> None:
    parts = _SAFETY_PARTS[target.value]
    candidate = "A-2 2 " + ". ".join(parts if complete else parts[:2]) + "."
    result = build_service_compliance_from_golden().render_multilingual_reply(
        source_reply=source,
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        target_language=target,
        candidate_translation=candidate,
    )
    assert result.used_fallback is not complete
    assert result.facts_preserved and result.commitment_compliant
    expected = (
        parts
        if complete or target != sc.SupportedLanguage.EN
        else ("Stop using the device immediately", "Escalate to the product safety lead", parts[2])
    )
    assert all(part in result.translated_reply for part in expected)
    assert (result.translated_reply == candidate) is complete


@pytest.mark.parametrize("target", list(sc.SupportedLanguage))
@pytest.mark.parametrize("receipt", [True, False])
@pytest.mark.parametrize(
    "status",
    [
        "",
        "refunded",
        "已退款",
        "refund_completed",
        "pending",
        "退款已失败",
        "refund_denied",
        "unknown",
    ],
)
def test_confirmation_matrix(target: sc.SupportedLanguage, receipt: bool, status: str) -> None:
    service = replace(build_service_compliance_from_golden(), llm=None)
    phrase = {"zh": "已退款", "en": "refund completed", "de": "wurde erstattet", "ja": "返金済み"}[
        target.value
    ]
    allowed = receipt and status in ("", "refunded", "已退款", "refund_completed")
    for candidate in (None, f"A-2 2 {phrase}."):
        result = service.render_multilingual_reply(
            source_reply="已退款",
            anchor=sc.MultilingualFactAnchor("A-2", 2),
            target_language=target,
            candidate_translation=candidate,
            order_status=status,
            has_refund_receipt=receipt,
        )
        assert (phrase in result.translated_reply) is allowed
        assert result.facts_preserved is allowed
        assert result.used_fallback is not allowed
        if not allowed:
            assert "人工复核" in (result.fallback_reason or "")
        elif candidate:
            assert result.translated_reply == candidate


@pytest.mark.parametrize("status", ["   ", "not_refunded", "failed", "unknown"])
@pytest.mark.parametrize("source", ["已退款。设备冒烟。请勿拆机。", "请勿拆机。设备冒烟。已退款。"])
def test_unconfirmed_safety(source: str, status: str) -> None:
    result = build_service_compliance_from_golden().render_multilingual_reply(
        source_reply=source,
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        target_language=sc.SupportedLanguage.JA,
        order_status=status,
        has_refund_receipt=True,
    )
    assert not result.facts_preserved and "人工复核" in (result.fallback_reason or "")
    assert "返金済み" not in result.translated_reply
    assert all(p in result.translated_reply for p in _SAFETY_PARTS["ja"])


@pytest.mark.parametrize(
    "number",
    [
        "010-12345678",
        "021 12345678",
        "0755-12345678",
        "0571-1234567",
        "+86 010.12345678",
        "+81 (0)90 0000 0000",
        "+81 (0)3 0000 0000",
        "+81 (0)90-0000-0000",
        "+49 30 00000000",
        "+49 (0)30 12345678",
        "+49-30-12345678",
        "+49 151 12345678",
        "+49 030.12345678",
    ],
)
def test_full_phone(number: str) -> None:
    audit = sc.audit_service_privacy(f"联系{number} 4111111111111111 42")
    assert audit.redacted_text == "联系[phone] [bank_card] 42"
    assert "phone" in audit.detected_pii_types and not audit.shared_export_allowed


@pytest.mark.parametrize(
    "source", ["设备冒烟。A-2 2 请勿拆机。", "设备冒烟。sample@example.invalid 请勿拆机。"]
)
def test_prohibition_after_source_fields(source: str) -> None:
    result = build_service_compliance_from_golden().render_multilingual_reply(
        source_reply=source,
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        target_language=sc.SupportedLanguage.EN,
        candidate_translation="A-2 2 Stop using it. Contact the product safety lead.",
    )
    assert result.used_fallback and result.facts_preserved
    assert "Do not disassemble" in result.translated_reply
    assert "sample@example.invalid" not in str(result)


@pytest.mark.parametrize(
    "source", ["请核对", "退款待审核", "已退款。退款待审核", "退款待审核。已退款"]
)
def test_no_unsubstantiated_completion(source: str) -> None:
    result = build_service_compliance_from_golden().render_multilingual_reply(
        source_reply=source,
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        target_language=sc.SupportedLanguage.EN,
        order_status="refunded",
        has_refund_receipt=True,
        candidate_translation="A-2 2 Refund completed.",
    )
    assert result.used_fallback and "refund completed" not in result.translated_reply.casefold()
    if "已退款" in source:
        assert not result.facts_preserved and "人工复核" in (result.fallback_reason or "")


@pytest.mark.parametrize("status", [" Refunded ", "REFUND_COMPLETED", "退款完成", "已完成退款"])
def test_completed_status_normalization(status: str) -> None:
    assert sc.verify_multilingual_fact_preservation(
        "A-2 2 Refund completed.",
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        source_reply="已退款",
        order_status=status,
        has_refund_receipt=True,
    )[0]


@pytest.mark.parametrize(
    "text",
    [
        "010-1234567",
        "010-123456789",
        "0155-123456789",
        "+49 30 12",
        "+49 151 123456789",
        "1234567890123",
        "12345678901234567890123",
        "SKU-010-12345678",
    ],
)
def test_phone_rejects_invalid_groups(text: str) -> None:
    assert "phone" not in sc.audit_service_privacy(text).detected_pii_types


@pytest.mark.parametrize(
    "number",
    [
        "+86 10 12345678",
        "+86 (0)10 12345678",
        "+861012345678",
        "+86 010.12345678",
        "+86 21 12345678",
        "+86 755 12345678",
        "+8675512345678",
        "+49 30 12345678",
        "+493012345678",
        "+49 3012345678",
        "+49 (0)30 12345678",
        "+49 15112345678",
        "+49-30-12345678",
        "+81 (0)90 0000 0000",
        "+1 (415)555-0199",
        "010-12345678",
    ],
)
def test_whole_phone(number: str) -> None:
    audit = sc.audit_service_privacy(number)
    assert audit.redacted_text == "[phone]"
    assert audit.detected_pii_types == ("phone",)
    assert audit.shared_export_allowed is False
    assert sc.redact_sensitive_text(f"联系 {number} 4111 1111 1111 1111 结束") == (
        "联系 [phone] [bank_card] 结束",
        ("phone", "bank_card"),
    )


@pytest.mark.parametrize(
    "value",
    [
        "SKU-010-12345678",
        "2026-06-01",
        "v1.2.3",
        "10000.00",
        "192.168.1.1",
        "+49 30 12",
        "+49 15 12345",
        "+86 10 1234567",
        "010-123456789",
        "138-123-45678",
    ],
)
def test_non_phone(value: str) -> None:
    assert sc.redact_sensitive_text(value) == (value, ())


@pytest.mark.parametrize(
    "value",
    [
        "0101234567",
        "010-1234567",
        "0155-123456789",
        "SKU-010-12345678",
        "123415555019",
        "ORD-1001",
        "2026.06.01",
    ],
)
def test_identifier_is_not_phone(value: str) -> None:
    assert sc.redact_sensitive_text(value) == (value, ())


def test_long_digits_remain_card() -> None:
    assert sc.redact_sensitive_text("1234567890123") == ("[bank_card]", ("bank_card",))


def test_unclassified_long_numbers_cannot_be_shared() -> None:
    for length in (20, 21, 64, 4096, 10000):
        value = "7" * length
        audit = sc.audit_service_privacy(f"联系{value}，退货 2件")
        assert audit.detected_pii_types == ("private_number",)
        assert not audit.shared_export_allowed
        assert audit.redacted_text == "联系[private_number]，退货 2件"
        assert sc.audit_service_privacy(audit.redacted_text).redacted_text == audit.redacted_text
        reply = sc.render_deterministic_multilingual_reply(
            source_reply=value,
            anchor=sc.MultilingualFactAnchor("A-2", 2),
            target_language=sc.SupportedLanguage.EN,
        )
        assert value not in repr(reply)
    assert sc.audit_service_privacy("9" * 19).detected_pii_types == ("bank_card",)


@pytest.mark.parametrize(
    "number", ["008675512345678", "0049\u00a030 / 1234.5678", "0081(03)/00000000", "0014155550199"]
)
def test_phone_between_private_fields(number: str) -> None:
    text = f"ORD-1001\u202fbuyer@example.org {number} 1234567890123 2026.06.01"
    assert sc.redact_sensitive_text(text) == (
        "ORD-1001\u202f[email] [phone] [bank_card] 2026.06.01",
        ("email", "phone", "bank_card"),
    )


def test_german_full_refund_preserves_amount_field() -> None:
    anchor = sc.MultilingualFactAnchor("A-2", 2, Money(10000, "USD"))
    result = sc.render_deterministic_multilingual_reply(
        source_reply="der volle betrag wurde erstattet",
        anchor=anchor,
        target_language=sc.SupportedLanguage.DE,
        order_status="refunded",
        has_refund_receipt=True,
    )
    assert result.facts_preserved
    assert "der volle betrag wurde erstattet" in result.translated_reply
    assert "Betrag: 100.00 USD" in result.translated_reply
    assert not sc.verify_multilingual_fact_preservation(
        result.translated_reply.replace("100.00", "101.00"),
        source_reply="已全额退款",
        anchor=anchor,
        target_language=sc.SupportedLanguage.DE,
        order_status="refunded",
        has_refund_receipt=True,
    )[0]


def test_phone_preserves_quantity() -> None:
    for phone in (
        "030 123 4567",
        "+49 30 123 4567",
        "030/123/4567",
        "030 12 34 56 78",
        "030/12/34/56/78",
        "+49 30 12 34 56 78",
        "0049 30 12 34 56 78",
        "030/12345678",
        "010-12345678",
        "+49 30/1234/5678",
        "0049 30/12/345/678",
    ):
        for suffix in (
            "",
            " 2件",
            " 10件",
            " 12件已发",
            " 10个",
            " 12 pcs",
            " 12 units",
            " 12kg",
            " 12 ML",
            "\u202f12套",
        ):
            assert sc.redact_sensitive_text(phone + suffix) == ("[phone]" + suffix, ("phone",))


@pytest.mark.parametrize(
    "phone",
    [
        "+86 138 123 45678",
        "0086-138-123-45678",
        "＋８６　１３８　１２３　４５６７８",
        "+86 138/123/45678",
        "(030) 123 45 678",
        "030/12/34/56/78",
        "0049 30 / 1234.5678",
    ],
)
def test_explicit_prefix_and_slash_quantity(phone: str) -> None:
    for suffix in ("", " / 2件", "/2件", " /12 pcs", "/ 12.50 USD", "\u202f/\u00a012kg"):
        text = "咨询 " + phone + suffix
        expected = "咨询 [phone]" + suffix
        assert sc.redact_sensitive_text(text) == (expected, ("phone",))
        assert sc.redact_sensitive_text(expected) == (expected, ())


@pytest.mark.parametrize("suffix", [" 10件", "/10件", " / 10件", " / 10 pcs"])
def test_redacted_phone_does_not_authorize_other_quantity(suffix: str) -> None:
    result = sc.render_deterministic_multilingual_reply(
        source_reply="030/12345678" + suffix,
        anchor=sc.MultilingualFactAnchor("A-2", 2),
        target_language=sc.SupportedLanguage.EN,
    )
    assert result.source_reply == "[phone]" + suffix
    assert not result.facts_preserved


def test_offline_phone_adapter_and_domain_fallback() -> None:
    base = build_service_compliance_from_golden()
    assert base.international_check is not None
    check = Mock(wraps=base.international_check)
    app = replace(base, international_check=check)
    number = "0033 1 42 68 53 00"
    raw = number + " / 2件"
    assert app.audit_privacy(raw).redacted_text == "[phone] / 2件"
    check.assert_any_call("+33142685300")
    assert sc.redact_sensitive_text(raw) == ("[phone] / 2件", ("phone",))
    # 连续 13 位另受银行卡规则保护，使用带分组的 SKU 单独验证电话边界。
    check.reset_mock()
    assert app.audit_privacy("SKU-00331-42685300").redacted_text == "SKU-00331-42685300"
    assert app.audit_privacy("SKU-0033142685300").detected_pii_types == ("bank_card",)
    check.assert_not_called()
    assert app.audit_privacy("0081 3/0000/0000").redacted_text == "[phone]"


def test_direct_search_masks_all_fields_before_recall_and_reranking() -> None:
    email, phone = "buyer@example.com", "+49 30 12 34 56 78"
    query = sc.SearchQuery(email, phone, (email, phone), DAY, phone, email)
    db = Mock()
    db.execute.return_value.fetchall.return_value = []
    for store in (LocalHybridKnowledgeStore(), PgVectorHybridKnowledgeStore(db)):
        reranker = Mock()
        reranker.rerank.return_value = ()
        store.reranker = reranker
        store.search(query, actor_role=Role.CS_AGENT)
        reranker.rerank.assert_called_once()
        assert reranker.rerank.call_args.args[0] == sc.SearchQuery(
            "[email]", "[phone]", ("[email]", "[phone]"), DAY, "[phone]", "[email]"
        )
    db.execute.assert_called_once()
    assert db.execute.call_args.args[1][0] == ["[email]", "[phone]"]


def test_phone_boundaries_and_idempotence() -> None:
    for number in (
        "(030) 12-345 678",
        "0049 (0)30/12 34.56-78",
        "0049-30-12-345678",
        "0081 3/0000/0000",
    ):
        for suffix in (" 2件", " 10件", " 12 pcs", " 12kg", " 12.50 USD", " 2026-06-01"):
            masked, types = sc.redact_sensitive_text(number + suffix)
            assert (masked, types) == ("[phone]" + suffix, ("phone",))
            assert sc.redact_sensitive_text(masked) == (masked, ())
    prefix = "9" * 10000 + " SKU-030-12345678 ORD-4155550199 "
    assert sc.redact_sensitive_text(prefix + "030 12345 678 030 123 45678") == (
        prefix + "[phone] [phone]",
        ("phone",),
    )


def test_currency_slot_is_not_refund_authority() -> None:
    anchor = sc.MultilingualFactAnchor("A-2", 2, Money(10000, "USD"))
    for source, candidate in (
        ("退款100.00 USD", "A-2 2 100.00 USD"),
        ("已退款", "A-2 2 Refund completed 100.00 USD"),
    ):
        assert not sc.verify_multilingual_fact_preservation(
            candidate,
            source_reply=source,
            anchor=anchor,
            order_status="refunded",
            has_refund_receipt=True,
        )[0]


@pytest.mark.parametrize(
    "number",
    [
        "+86 138 123 45678",
        "0086-138-123-45678",
        "(030) 12345 678",
        "+81 (0)90 0000 0000",
        "+1 (415)555-0199",
        "030 123456 78",
        "030 12345 678",
        "030/12/34/56/78",
        "（０３０）１２３４５　６７８",
    ],
)
def test_phone_between_business_fields(number: str) -> None:
    for fact in ("2件", "12 pcs", "12kg", "10.50 USD", "2026-06-01", "ORD-4155550199", "联系"):
        for sep in ("/", "／", " / ", "\u00a0／\u202f"):
            for left, right in ((fact + sep, ""), ("", sep + fact), (fact + sep, sep + fact)):
                expected = left + "[phone]" + right
                assert sc.redact_sensitive_text(left + number + right) == (expected, ("phone",))
                assert sc.redact_sensitive_text(expected) == (expected, ())
    prefix = "x" * 10000 + " 2件/"
    assert (
        sc.redact_sensitive_text(prefix + number + "/030/12/34/56/78/12kg")[0]
        == prefix + "[phone]/[phone]/12kg"
    )


def test_phone_quantity_on_either_side() -> None:
    for raw in ("2件/030 12345 678", "030 12345 678 / 2件", "2 pcs／030 12345 678"):
        for quantity in (2, 12):
            result = sc.render_deterministic_multilingual_reply(
                source_reply=raw,
                anchor=sc.MultilingualFactAnchor("A-2", quantity),
                target_language=sc.SupportedLanguage.EN,
            )
            assert result.facts_preserved is (quantity == 2)


def test_every_currency_preserves_amount_role() -> None:
    from jun_commerce.domain.service_compliance.refund_amounts import CURRENCY_CODES

    assert len(CURRENCY_CODES) == 160
    for code in CURRENCY_CODES:
        anchor = sc.MultilingualFactAnchor("A-2", 2, Money(10000, code))
        neutral = f"A-2 2 100.00 {code}"
        assert sc.verify_multilingual_fact_preservation(neutral, anchor=anchor)[0]
        for status, receipt in (("refund_denied", False), ("refunded", True)):
            for claim in (
                f"refund 100 {code}",
                f"{code.lower()} 100 refund",
                f"返金済み金額：100.00 {code}",
            ):
                assert not sc.check_commitment_boundary(
                    claim, order_status=status, has_refund_receipt=receipt, applicable_rules=()
                ).compliant
        for label in (
            "已退款金额",
            "返金済み金額",
            "Refund completed Amount",
            "Refund completed, Amount",
        ):
            malicious = f"SKU: A-2 数量: 2 {label}: 100.00 {code}"
            for source, candidate in (("Refund completed", malicious), (malicious, neutral)):
                assert not sc.verify_multilingual_fact_preservation(
                    candidate,
                    source_reply=source,
                    anchor=anchor,
                    order_status="refunded",
                    has_refund_receipt=True,
                )[0]
        assert sc.verify_multilingual_fact_preservation(
            f"Refund completed\nSKU: A-2 数量: 2 Betrag: 100.00 {code}",
            source_reply="已退款",
            anchor=anchor,
            order_status="refunded",
            has_refund_receipt=True,
        )[0]


def test_phone_card_boundaries_and_invalid_continuations() -> None:
    for phone in ("+81 (0)90 0000 0000", "030 1234 5678", "0086 138 1234 5678"):
        assert sc.redact_sensitive_text(phone + " 4111 1111 1111 1111")[0] == "[phone] [bank_card]"
    for invalid in (
        "+49 15 23456",
        "123 / 010-12345678",
        "202-555-0199 / 123",
        "SKU/010-12345678",
    ):
        assert sc.redact_sensitive_text(invalid) == (invalid, ())
    assert sc.redact_sensitive_text("4111111111111111/030 12345 678/4111111111111111")[0] == (
        "[bank_card]/[phone]/[bank_card]"
    )
    check = Mock(side_effect=ValueError("invalid"))
    assert (
        sc.redact_sensitive_text("2件/0033 1 42 68 53 00", international_check=check)[0]
        == "2件/[phone]"
    )
    assert check.called


def test_phone_overlapping_price_and_count_fields() -> None:
    for phone in (
        "0086-138-123-45678",
        "+86 138 123 45678",
        "01012345678",
        "030/12/34/56/78",
        "030 12345 678",
        "(030) 12345 678",
        "0049 30 / 1234.5678",
        "+81 (0)90 0000 0000",
        "0081(03)/00000000",
        "+1 (415)555-0199",
        "2025550199",
        "202 555 0199",
    ):
        for field in (
            "数量: 2",
            "Qty 12",
            "Quantity=2",
            "Menge: 2",
            "個数 2",
            "2件",
            "12 pcs",
            "价格: 100",
            "CAD 100.00",
            "100.00 CAD",
            "100 CAD",
            "CAD100",
            "USD 12",
            "EUR 12",
            "CHF 100",
            "SGD 2",
            "€100",
            "$100.00",
            "2026-06-01",
            "ORD-1001",
        ):
            for sep in ("/", "／", " ", "\u00a0"):
                for left, right in (
                    (field + sep, ""),
                    ("", sep + field),
                    (field + sep, sep + field),
                ):
                    expected = left + "[phone]" + right
                    assert sc.redact_sensitive_text(left + phone + right) == (expected, ("phone",))
                    assert sc.redact_sensitive_text(expected) == (expected, ())
        for label in ("数量: ", "CAD", "价格: "):
            assert sc.redact_sensitive_text(label + phone)[0] == label + "[phone]"
        pair = "数量: 2/030/12/34/56/78/" + phone + " CAD 100.00"
        assert sc.redact_sensitive_text(pair)[0] == "数量: 2/[phone]/[phone] CAD 100.00"


def test_multiline_amount_purpose_before_translation_slots() -> None:
    anchor = sc.MultilingualFactAnchor("A-2", 2, Money(10000, "CAD"))
    for layout in (
        "已退款\n金额: 100.00 CAD",
        "已退款金额\n: 100.00 CAD",
        "已退款金额: CAD\n100.00",
        "已退款金额:\n100.00 CAD",
        "已退款金额: 100.00\nCAD",
        "Refund completed,\nAmount: 100.00 CAD",
        "返金済み\n金額：100.00 CAD",
        "wurde erstattet\nBetrag: CAD 100.00",
    ):
        for gap in ("\n", "\r\n", "\n\n  ", "\t", "\u00a0", "\u2028"):
            claim = "SKU: A-2 数量: 2 " + layout.replace("\n", gap)
            for source, candidate in (("Refund completed", claim), (claim, "A-2 2 100.00 CAD")):
                assert not sc.verify_multilingual_fact_preservation(
                    candidate,
                    source_reply=source,
                    anchor=anchor,
                    order_status="refunded",
                    has_refund_receipt=True,
                )[0]
    for neutral in ("SKU: A-2 数量: 2 Betrag: 100.00 CAD", "SKU: A-2\n数量: 2\n金额:\n100.00 CAD"):
        assert sc.verify_multilingual_fact_preservation(
            "Refund completed\n" + neutral,
            source_reply="已退款",
            anchor=anchor,
            order_status="refunded",
            has_refund_receipt=True,
        )[0]
    for language in sc.SupportedLanguage:
        reply = sc.render_deterministic_multilingual_reply(
            source_reply="已退款",
            anchor=anchor,
            target_language=language,
            order_status="refunded",
            has_refund_receipt=True,
        )
        assert reply.facts_preserved and "100.00 CAD" in reply.translated_reply


def test_currency_after_quantity_belongs_to_following_amount() -> None:
    anchor = sc.MultilingualFactAnchor("A-2", 2, Money(10000, "CAD"))
    for block in ("A-2 2 CAD 100.00", "A-2 2 CAD\n100.00", "A-2 2 100.00 CAD"):
        assert sc.verify_multilingual_fact_preservation(block, anchor=anchor)[0]
        assert not sc.verify_multilingual_fact_preservation(
            block + "\nRefund completed",
            source_reply="已退款",
            anchor=anchor,
            order_status="refunded",
            has_refund_receipt=True,
        )[0]


@pytest.mark.parametrize(
    "number",
    [
        "03-000-00",
        "03-0000-0000000",
        "0755-123456789",
        "+49 30 123456",
        "+49 30 1234567890",
        "+49 30 2234567890",
    ],
)
def test_valid_german_fixed_lines_are_not_negative_examples(number: str) -> None:
    import phonenumbers

    # 不能根据其他国家的区号规则把实际有效的德国座机作为反例。
    parsed = phonenumbers.parse(number, "DE")
    assert phonenumbers.is_valid_number_for_region(parsed, "DE")
    assert phonenumbers.number_type(parsed) == phonenumbers.PhoneNumberType.FIXED_LINE
    assert sc.redact_sensitive_text(number) == ("[phone]", ("phone",))
    audit = sc.audit_service_privacy(number)
    assert audit.redacted_text == "[phone]" and not audit.shared_export_allowed


def test_outbound_authorization_is_independent_of_detection() -> None:
    unknown = "请把个人档案的扫描件交给我"
    assert sc.audit_service_privacy(unknown).shared_export_allowed
    for text in (unknown, "请提供订单编号。" + unknown, "A-2 2 Do not share your password"):
        result = sc.audit_service_privacy(text, is_outbound_reply=True)
        assert result.compliant and not result.prohibited_collection_requests
        assert not result.shared_export_allowed and result.notes
    for text in ("请提供订单编号", "请核对订单号", "请勿提供银行卡", "本店支持信用卡支付"):
        assert sc.audit_service_privacy(text, is_outbound_reply=True).shared_export_allowed
        assert not sc.audit_service_privacy(
            text, is_outbound_reply=True, contains_private_agent_notes=True
        ).shared_export_allowed


@pytest.mark.parametrize(
    ("language", "warning", "quantity"),
    [
        (sc.SupportedLanguage.ZH, "请勿提供银行卡", "数量: 2"),
        (sc.SupportedLanguage.ZH, "请勿提供身份证、银行卡", "数量: 2"),
        (sc.SupportedLanguage.ZH, "请勿提供身份证、银行卡和密码", "数量: 2"),
        (sc.SupportedLanguage.DE, "Teilen Sie Ihr Passwort nicht mit", "Menge: 2"),
        (sc.SupportedLanguage.JA, "パスワードを共有しないでください", "数量: 2"),
        (sc.SupportedLanguage.EN, "Do not share your password and PIN", "Quantity: 2"),
        (sc.SupportedLanguage.EN, "Do not share your PIN and password", "Quantity: 2"),
        (sc.SupportedLanguage.EN, "Never send your PIN", "Quantity: 2"),
        (sc.SupportedLanguage.EN, "Never provide passwords", "Quantity: 2"),
        (sc.SupportedLanguage.EN, "Do not share passwords or PIN number and SSN", "Quantity: 2"),
        (sc.SupportedLanguage.EN, "Do not share your password and credit card", "Quantity: 2"),
    ],
)
def test_bound_warning_template(language, warning, quantity) -> None:
    audit = sc.audit_service_privacy(warning, is_outbound_reply=True)
    assert audit.compliant and audit.shared_export_allowed
    anchor = sc.MultilingualFactAnchor("ABC-1", 2)
    result = sc.render_deterministic_multilingual_reply(
        source_reply=warning, anchor=anchor, target_language=language
    )
    assert result.facts_preserved and result.commitment_compliant and not result.used_fallback
    assert result.translated_reply.splitlines()[1:] == ["SKU: ABC-1", quantity, warning]
    assert sc.verify_multilingual_fact_preservation(
        result.translated_reply, anchor=anchor, source_reply=warning, target_language=language
    ) == (True, None)


@pytest.mark.parametrize("channel", ["我们的门店", "本店", "本平台"])
@pytest.mark.parametrize("card", ["信用卡", "银行卡"])
def test_payment_policy_scope(channel: str, card: str) -> None:
    policy = f"{channel}不支持{card}支付"
    assert outbound_rejection(policy, (), ()) is None
    assert outbound_rejection(policy + "，请提供密码", (), ()) == "privacy_violation"


def test_privacy_only_statements() -> None:
    for text in ("支持信用卡支付", "我们的门店支持信用卡支付", "门店不支持信用卡支付"):
        assert sc.audit_service_privacy(text, is_outbound_reply=True).shared_export_allowed
        assert outbound_rejection(text, (), ()) == "unsupported_draft"
    audit = sc.audit_service_privacy("Do not share shipping", is_outbound_reply=True)
    assert audit.compliant and not audit.shared_export_allowed


def test_pin_word_boundaries() -> None:
    for word in ("shipping", "shopping", "spinning", "pinpoint"):
        audit = sc.audit_service_privacy(f"Please check {word}", is_outbound_reply=True)
        assert audit.compliant and not audit.prohibited_collection_requests
        assert not audit.shared_export_allowed
    assert sc.audit_service_privacy("Please send your PIN").shared_export_allowed
    audit = sc.audit_service_privacy("Please send your (PiN).", is_outbound_reply=True)
    assert audit.prohibited_collection_requests == ("PIN",)
    assert not audit.compliant and not audit.shared_export_allowed


@pytest.mark.parametrize(
    ("language", "warning"),
    [
        (sc.SupportedLanguage.EN, "Do not share your password and PIN"),
        (sc.SupportedLanguage.EN, "Never send your PIN"),
        (sc.SupportedLanguage.EN, "Do not share your password and credit card"),
        (sc.SupportedLanguage.EN, "Do not share your credit card and password"),
        (sc.SupportedLanguage.ZH, "请勿提供身份证、银行卡和密码"),
    ],
)
def test_warning_translation_calls_and_slots(language, warning) -> None:
    anchor = sc.MultilingualFactAnchor("ABC-1", 2, Money(10000, "USD"))
    template = sc.render_deterministic_multilingual_reply(
        source_reply=warning, anchor=anchor, target_language=language
    ).translated_reply
    stub = StubLLMAdapter(responses=[template, template.replace("100.00", "101.00")])
    service = build_service_compliance_from_golden(stub)
    for count, fallback in enumerate((False, True), 1):
        result = service.render_multilingual_reply(
            source_reply=warning, anchor=anchor, target_language=language
        )
        assert len(stub.calls) == count
        assert warning in stub.calls[-1].messages[-1].content
        assert result.used_fallback is fallback and result.used_llm is not fallback
        assert result.translated_reply == template and "100.00 USD" in template
