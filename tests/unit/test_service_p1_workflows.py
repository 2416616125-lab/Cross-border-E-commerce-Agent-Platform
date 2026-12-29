from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from unittest import TestCase

from jun_commerce.domain import service_compliance as sc
from jun_commerce.domain.service_compliance import (
    ConflictStepName,
    KnowledgeRule,
    RawKnowledgeDocument,
    ReturnDetailRecord,
    ReturnSliceDimension,
    RuleStatus,
    analyze_return_root_cause,
    chunk_knowledge_document,
    resolve_rule_conflicts,
)
from jun_commerce.domain.shared.control_plane import Role

ROW = ReturnDetailRecord("1", "sku", "A", "M", "B", "US", 1, "偏小", "Too tight", "实测偏小")
DAY = date(2026, 1, 1)
DOC = RawKnowledgeDocument(
    "d",
    "手册",
    "退货",
    "§1",
    "v1",
    RuleStatus.PUBLISHED,
    DAY,
    DAY,
    "US",
    "3C",
    (Role.ADMIN,),
    "仅限未拆封",
    ("申请退货需审核", "请保留凭证"),
    "品类 | 天数",
    ("配件 | 10", "主机 | 20"),
    ("按自然日",),
    ("定制品除外",),
)
RULE = KnowledgeRule(
    "r",
    "手册",
    "§1",
    "退货",
    "允许退货",
    "v1",
    RuleStatus.PUBLISHED,
    DAY,
    DAY,
    "US",
    "3C",
    frozenset({Role.ADMIN}),
    "digest",
)


class ReturnTests(TestCase):
    def test_dimensions_and_aggregation(self) -> None:
        rows = [ROW, replace(ROW, record_id="2", returned_qty=4)]
        for dimension, value in (
            (ReturnSliceDimension.STYLE, "A"),
            (ReturnSliceDimension.SIZE, "M"),
            (ReturnSliceDimension.BATCH, "B"),
            (ReturnSliceDimension.REGION, "US"),
        ):
            report = analyze_return_root_cause(
                rows, dimension=dimension, fulfilled_by_slice={value: 100}, window_label="Q1"
            )
            (item,) = report.slices
            self.assertEqual(
                (item.slice_value, item.record_count, item.return_rate.return_rate),
                (value, 2, Decimal("0.05")),
            )
            self.assertEqual(item.return_rate.window_label, "Q1")
            self.assertFalse(item.quality_defect_concluded)
            self.assertIn("实测尺寸", report.next_checks)
            self.assertIn("单条差评", report.cautions[0])
            with self.assertRaises(ValueError):
                replace(report.evidence_chains[0], is_supplier_quality_verdict=True)

    def test_unknown_low_and_label_only(self) -> None:
        rows = [
            ROW,
            replace(ROW, record_id="2", size="S"),
            replace(ROW, record_id="3", size="L"),
            replace(ROW, record_id="4", size="XL", review_text="", inspection_note=" "),
        ]
        report = analyze_return_root_cause(
            rows,
            dimension=ReturnSliceDimension.SIZE,
            fulfilled_by_slice={"M": 2, "S": None, "XL": 30},
            window_label="Q1",
        )
        low, missing, absent, tag = report.slices
        self.assertEqual(low.return_rate.return_rate, Decimal("0.5"))
        self.assertTrue(low.return_rate.low_sample_warning)
        for item in (missing, absent):
            self.assertIsNone(item.return_rate.fulfilled_qty)
            self.assertEqual(item.return_rate.return_rate_display, "未知")
            self.assertTrue(item.return_rate.low_sample_warning)
        self.assertFalse(tag.inspection_notes)
        for item in report.slices:
            with self.assertRaises(ValueError):
                replace(item, quality_defect_concluded=True)

    def test_multiple_clues_and_fallback(self) -> None:
        rows = [
            replace(ROW, reason_tag="其他", review_text="BROKEN", inspection_note="不兼容"),
            replace(ROW, record_id="2", reason_tag="其他", review_text="", inspection_note=""),
        ]
        a, b = analyze_return_root_cause(
            rows, dimension=ReturnSliceDimension.BATCH, fulfilled_by_slice={}, window_label="Q1"
        ).evidence_chains
        self.assertIn("运输", a.next_checks)
        self.assertIn("适配协议", a.next_checks)
        self.assertEqual(a.review_excerpt, "BROKEN")
        self.assertIn("仓检记录", b.inferred_direction)

    def test_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            replace(ROW, sku=" ")
        with self.assertRaises(ValueError):
            replace(ROW, returned_qty=-1)
        with self.assertRaises(ValueError):
            analyze_return_root_cause(
                [ROW, ROW],
                dimension=ReturnSliceDimension.STYLE,
                fulfilled_by_slice={},
                window_label="Q1",
            )


class ChunkTests(TestCase):
    def test_keep_thresholds_intact(self) -> None:
        for value in ("30天", "7日", "25%", "12.50 USD", "20cm"):
            doc = replace(DOC, body_paragraphs=("退货期限为" + value,), table_rows=())
            chunks = chunk_knowledge_document(doc, max_body_chars=6)
            self.assertEqual(len(chunks), 2)
            self.assertIn("退货期限为", chunks[0].text.splitlines())
            self.assertIn(value, chunks[1].text.splitlines())

    def test_prefer_clause_boundary(self) -> None:
        doc = replace(DOC, body_paragraphs=("签收后，申请退货。",), table_rows=())
        chunks = chunk_knowledge_document(doc, max_body_chars=6)
        self.assertIn("签收后，", chunks[0].text.splitlines())
        self.assertIn("申请退货。", chunks[1].text.splitlines())

    def test_context_and_hash(self) -> None:
        chunks = chunk_knowledge_document(DOC, max_body_chars=3, target_role=Role.ADMIN)
        self.assertEqual(len(chunks), len({c.chunk_id for c in chunks}))
        self.assertEqual(chunks, chunk_knowledge_document(DOC, max_body_chars=3))
        self.assertGreater(len(chunks), 4)
        for chunk in chunks:
            for line in (
                DOC.applicability_header,
                DOC.table_header,
                *DOC.exceptions,
                *DOC.footnotes,
            ):
                self.assertIn(line, chunk.text)
            self.assertEqual(chunk.sha256, sha256(chunk.text.encode()).hexdigest())
            for field in (
                "source",
                "section",
                "version",
                "status",
                "effective_from",
                "effective_to",
                "region",
                "category",
                "allowed_roles",
            ):
                self.assertEqual(getattr(chunk, field), getattr(DOC, field))
        for row in DOC.table_rows:
            self.assertTrue(any(row in c.text for c in chunks))

    def test_exclusions(self) -> None:
        self.assertEqual(chunk_knowledge_document(DOC, target_role=Role.VIEWER), ())
        for role in (None, Role.ADMIN):
            self.assertEqual(
                chunk_knowledge_document(replace(DOC, protected_material=True), target_role=role),
                (),
            )
        with self.assertRaises(ValueError):
            chunk_knowledge_document(DOC, max_body_chars=0)
        with self.assertRaises(ValueError):
            chunk_knowledge_document(replace(DOC, table_header=""))


class ConflictTests(TestCase):
    def test_exact_steps(self) -> None:
        rules = [
            RULE,
            replace(RULE, rule_id="eu", region="EU"),
            replace(RULE, rule_id="shirt", category="服装"),
            replace(RULE, rule_id="old", effective_to=DAY - timedelta(days=1)),
            replace(RULE, rule_id="future", effective_from=DAY + timedelta(days=1)),
            replace(RULE, rule_id="missing", effective_from=None),
            replace(RULE, rule_id="draft", status=RuleStatus.DRAFT, text="禁止退货"),
            replace(RULE, rule_id="withdrawn", status=RuleStatus.WITHDRAWN),
            replace(RULE, rule_id="unknown", status=None),
            replace(RULE, rule_id="review", needs_review=True),
            replace(RULE, rule_id="global", region="ALL", category="*"),
        ]
        result = resolve_rule_conflicts(rules, as_of=DAY, region="us", category="3C")
        self.assertTrue(result.resolved)
        self.assertFalse(result.stop_auto_suggestion)
        self.assertEqual([s.step for s in result.steps], list(ConflictStepName))
        self.assertEqual(
            [s.eliminated_rule_ids for s in result.steps],
            [
                ("eu",),
                ("shirt",),
                ("old", "future", "missing"),
                ("draft", "withdrawn", "unknown", "review"),
            ],
        )
        self.assertEqual(result.steps[-1].kept_rule_ids, ("r", "global"))

    def test_version_selection(self) -> None:
        newer = replace(RULE, rule_id="new", version="v10")
        result = resolve_rule_conflicts([newer, replace(RULE, version="v2")], as_of=DAY)
        self.assertEqual(result.applicable_rules, (newer,))
        self.assertTrue(result.resolved)
        for version in ("v1", "v1.0", "alpha"):
            result = resolve_rule_conflicts([RULE, replace(newer, version=version)], as_of=DAY)
            self.assertTrue(result.stop_auto_suggestion)

    def test_clause_identity_and_duration(self) -> None:
        first = replace(RULE, text="请在7天内申请退货")
        for unit in ("天", "日", "小时", "工作日"):
            other = replace(first, section="§2", rule_id="other", text=f"请在30{unit}内申请退货")
            result = resolve_rule_conflicts((first, other), as_of=DAY)
            assert result.stop_auto_suggestion and len(result.conflict_sources) == 2
        for other in (
            replace(first, section="§2", text="请在168小时内申请退货"),
            replace(first, section="§2", text="参考2.10，金额30元"),
            replace(first, version="v2", text="退货内部复核流程"),
            replace(first, source="公告", version="v2"),
        ):
            pair = (first, replace(other, rule_id="other"))
            result = resolve_rule_conflicts(pair, as_of=DAY)
            assert result.resolved and result.applicable_rules == pair

    def test_opposite_review_policies_for_different_topics(self) -> None:
        first = replace(RULE, title="退货期限", text="退货必须审核")
        other = replace(first, title="换货期限", rule_id="other", text="换货无需审核")
        assert resolve_rule_conflicts((first, other), as_of=DAY).resolved

    def test_opposites_before_version(self) -> None:
        other = replace(
            RULE, rule_id="new", source="公告", section="§4", text="禁止退货", version="v2"
        )
        for rules in ([RULE, other], [other, RULE]):
            result = resolve_rule_conflicts(rules, as_of=DAY)
            self.assertFalse(result.resolved)
            self.assertTrue(result.stop_auto_suggestion)
            self.assertCountEqual(result.conflict_sources, ("手册/§1/v1", "公告/§4/v2"))
            for rule in rules:
                self.assertIn(rule.text, result.unresolved_conflicts[0])
            self.assertCountEqual(result.applicable_rules, rules)

    def test_ambiguous_or_absent(self) -> None:
        result = resolve_rule_conflicts([RULE, replace(RULE, rule_id="eu", region="EU")], as_of=DAY)
        self.assertIn("混用", result.steps[0].note)
        self.assertTrue(result.stop_auto_suggestion)
        result = resolve_rule_conflicts([replace(RULE, effective_to=None)], as_of=DAY)
        self.assertTrue(result.stop_auto_suggestion)
        self.assertFalse(result.applicable_rules)


FACTS = sc.OrderFactSnapshot("O1", "耳机", DAY, "已签收")
HIT = sc.SearchHit(
    replace(RULE, allowed_roles=frozenset({Role.ADMIN, Role.CS_AGENT})),
    Decimal(1),
    sc.MatchChannel.SEMANTIC,
)
SIZE_CASE = sc.ApparelSizingCaseInput(
    "sku", "A", "M", 100, 4, "v2", "52cm", "v1", True, True, ("偏紧", "不喜欢版型"), "本月"
)


class DraftTests(TestCase):
    def test_continuous_heating_escalates_by_default(self) -> None:
        result = sc.compose_grounded_customer_draft(
            order_facts=FACTS, hits=(HIT,), raw_customer_message="充电器持续发热", as_of=DAY
        )
        assert result.status is sc.DraftStatus.HANDOFF_REQUIRED
        assert result.handoff_reason == "safety_escalation"

    def test_safety_before_drafting(self) -> None:
        result = sc.compose_grounded_customer_draft(
            order_facts=FACTS, hits=(HIT,), raw_customer_message="充电器异常发热并冒烟", as_of=DAY
        )
        assert result.status is sc.DraftStatus.HANDOFF_REQUIRED
        assert result.handoff_reason == "safety_escalation"
        assert "产品安全负责人" in result.draft_text and "拆机" not in result.draft_text

    def test_acc038(self) -> None:
        result = sc.compose_grounded_customer_draft(
            order_facts=FACTS, hits=(HIT,), raw_customer_message="如何退货", as_of=DAY
        )
        assert result.status is sc.DraftStatus.READY_TO_SEND
        assert all(
            x in result.draft_text
            for x in ("耳机", DAY.isoformat(), "已签收", RULE.source, RULE.section, RULE.text)
        )
        assert result.claims[0].quoted_text == RULE.text and result.citation_results[0].passed
        assert result.commitment_result.compliant
        with self.assertRaises(ValueError):
            replace(result, rules_only_supplement_facts=False)
        incomplete = sc.compose_grounded_customer_draft(
            order_facts=sc.OrderFactSnapshot("O1", "", None, ""),
            hits=(HIT,),
            raw_customer_message="退款",
            as_of=DAY,
        )
        assert set(incomplete.missing_evidence) == {
            "item_summary",
            "purchased_on",
            "order_status",
            "refund_receipt",
        }
        assert incomplete.order_facts_summary == "订单：O1"

    def test_candidate(self) -> None:
        claim = sc.CitationClaim(RULE.text, RULE.source, RULE.section, RULE.text)
        for text, claims, reason in (
            (RULE.text, (claim,), None),
            (RULE.text, (), "missing_citation"),
            (RULE.text, (replace(claim, source="虚构"),), "unsupported_citation"),
            (RULE.text + "。额外赠品", (claim,), "unsupported_draft"),
            ("已退款", (claim,), "commitment_violation"),
            ("明天到账", (claim,), "commitment_violation"),
            ("一定是质量问题", (claim,), "commitment_violation"),
        ):
            result = sc.compose_grounded_customer_draft(
                order_facts=FACTS,
                hits=(HIT,),
                raw_customer_message="退货",
                as_of=DAY,
                candidate_claims=claims,
                candidate_draft_text=text,
            )
            assert result.handoff_reason == reason
            assert result.status is (
                sc.DraftStatus.NEEDS_REVISION if reason else sc.DraftStatus.READY_TO_SEND
            )

    def test_handoff(self) -> None:
        opposite = replace(HIT, rule=replace(RULE, rule_id="2", text="禁止退货"))
        for hits, reason in (
            ((HIT, opposite), "rule_conflict"),
            ((replace(HIT, rule=replace(RULE, status=None)),), "no_applicable_rules"),
        ):
            result = sc.compose_grounded_customer_draft(
                order_facts=FACTS, hits=hits, raw_customer_message="退货", as_of=DAY
            )
            assert (
                result.status is sc.DraftStatus.HANDOFF_REQUIRED and result.handoff_reason == reason
            )
            assert not result.claims and RULE.text not in result.draft_text


class ApparelTests(TestCase):
    def test_sizing(self) -> None:
        decision = sc.evaluate_apparel_sizing_case(SIZE_CASE)
        assert decision.return_rate.return_rate == Decimal("0.04")
        assert decision.buyer_preference_not_defect and not decision.listing_update_suggested
        for field in ("身高", "体重", "电话", "住址", "身份证"):
            assert field in decision.evidence_card.prohibited_pii_note
            assert (
                field
                not in "".join(decision.evidence_card.required_evidence_fields)
                + decision.draft_reply
            )
        mismatch = replace(
            SIZE_CASE, size_chart_matches_measurement=False, description_matches_size_chart=False
        )
        suggested = sc.evaluate_apparel_sizing_case(mismatch)
        assert len(suggested.consistency_issues) == 2 and suggested.listing_update_suggested
        assert suggested.requires_ops_approval and not suggested.auto_batch_edit_allowed
        with self.assertRaises(ValueError):
            replace(suggested, requires_ops_approval=False)
        for qty in (None, 0, 10):
            res = sc.evaluate_apparel_sizing_case(replace(mismatch, fulfilled_qty=qty))
            assert not res.listing_update_suggested
            assert (
                res.return_rate.low_sample_warning if qty else res.return_rate.return_rate is None
            )


class PrecheckTests(TestCase):
    def report(
        self,
        region: str = "US",
        category: str = "3C",
        features: tuple[str, ...] = ("射频",),
        materials: tuple[sc.ComplianceMaterial, ...] = (),
        rules: tuple[KnowledgeRule, ...] = (),
    ) -> sc.CompliancePrecheckReport:
        specs = (
            sc.ComplianceRequirementSpec("CE", ("EU",), ("3C",)),
            sc.ComplianceRequirementSpec(
                "FCC", ("US",), ("3C",), ("射频",), owner="负责人", due_days=2
            ),
            sc.ComplianceRequirementSpec("纺织标签", ("*",), ("服装",)),
        )
        return sc.run_compliance_precheck(
            product_name="商品",
            region=region,
            category=category,
            product_features=features,
            as_of=DAY,
            requirement_specs=specs,
            submitted_materials=materials,
            applicable_rules=rules,
        )

    def test_missing_evidence_reference(self) -> None:
        name = "CE符合性声明"
        for ref in ("", "   "):
            result = sc.run_compliance_precheck(
                product_name="充电器",
                region="EU",
                category="3C",
                product_features=("电源适配",),
                as_of=DAY,
                requirement_specs=(sc.ComplianceRequirementSpec(name, ("EU",), ("3C",)),),
                submitted_materials=(sc.ComplianceMaterial(name, ref),),
            )
            assert result.status is sc.CompliancePrecheckStatus.INSUFFICIENT
            assert result.missing_materials == (name,)
            assert result.items[0].status is sc.ComplianceMaterialStatus.MISSING
            assert result.items[0].remediation_deadline == DAY + timedelta(days=7)
            assert "证据引用" in result.items[0].detail

    def test_scope(self) -> None:
        assert self.report("EU").missing_materials == ("CE",)
        assert self.report(category="服装").missing_materials == ("纺织标签",)
        assert not self.report(features=("机械",)).items
        assert self.report(features=()).status is sc.CompliancePrecheckStatus.INSUFFICIENT
        assert (
            self.report(rules=(RULE, replace(RULE, rule_id="b", text="禁止退货"))).status
            is sc.CompliancePrecheckStatus.CONFLICT_BLOCKED
        )

    def test_acc039(self) -> None:
        missing = self.report()
        assert missing.status is sc.CompliancePrecheckStatus.INSUFFICIENT
        assert missing.missing_materials == ("FCC",)
        assert missing.items[0].owner == "负责人" and missing.items[
            0
        ].remediation_deadline == DAY + timedelta(days=2)
        doc = sc.ComplianceMaterial("FCC", "报告", DAY)
        expired = self.report(materials=(replace(doc, valid_until=DAY - timedelta(days=1)),))
        conflict = self.report(materials=(replace(doc, conflict_note="型号不同"),))
        assert expired.expired_materials == conflict.conflicting_materials == ("FCC",)
        assert expired.status is conflict.status is sc.CompliancePrecheckStatus.INSUFFICIENT
        bad = self.report(materials=(replace(doc, confirmed_non_compliant=True),))
        assert bad.status is sc.CompliancePrecheckStatus.NON_COMPLIANT
        ready = self.report(materials=(doc,))
        assert ready.status is sc.CompliancePrecheckStatus.PENDING_HUMAN_REVIEW
        assert ready.items[0].evidence_source == "报告"
        assert ready.human_confirmation_required and not ready.certification_passed_declared


class ConstraintMatrixTests(TestCase):
    def test_all_return_pairs(self) -> None:
        from itertools import combinations, product

        rows = [row for row in product((None, 7, 30), (None, 7, 30), (None, 10, 20)) if any(row)]
        fields = (("申请期限", "天"), ("寄回期限", "天"), ("运费补贴上限", "元"))
        day = date(2026, 6, 1)

        def rule(row: tuple[int | None, ...], section: str) -> KnowledgeRule:
            body = "，".join(
                f"{label}为{n}{unit}"
                for n, (label, unit) in zip(row, fields, strict=True)
                if n is not None
            )
            return replace(
                RULE,
                rule_id=section,
                section=section,
                title="退货政策",
                text="退货" + body,
                category="electronics",
                effective_from=day,
                effective_to=day,
                allowed_roles=frozenset({Role.CS_AGENT}),
            )

        blocked = compatible = 0
        for left, right in combinations(rows, 2):
            expected = sum(
                a is not None and b is not None and a != b for a, b in zip(left, right, strict=True)
            )
            pair = rule(left, "2.1"), rule(right, "2.2")
            with self.subTest(left=left, right=right):
                evidence = []
                for rules in (pair, pair[::-1]):
                    result = resolve_rule_conflicts(
                        rules, as_of=day, region="US", category="electronics"
                    )
                    assert result.stop_auto_suggestion == bool(expected)
                    assert len(result.unresolved_conflicts) == expected
                    assert set(result.applicable_rules) == set(pair)
                    evidence.append((result.unresolved_conflicts, result.conflict_sources))
                assert evidence[0] == evidence[1]
                if result.stop_auto_suggestion:
                    blocked += 1
                else:
                    compatible += 1
        assert (len(rows), blocked, compatible) == (26, 193, 132)

    def test_ambiguous_duration_and_version(self) -> None:
        first = replace(RULE, title="退货政策", text="收到后7天")
        second = replace(first, rule_id="second", section="2.2", text="收到后30天")
        assert resolve_rule_conflicts((first, second), as_of=DAY).stop_auto_suggestion
        for text in ("申请期限为7天，申请期限为30天", "运费补贴上限为1美元，运费补贴上限为1元"):
            assert resolve_rule_conflicts(
                (replace(first, text=text),), as_of=DAY
            ).stop_auto_suggestion
        old = replace(first, text="退货申请期限为7天")
        new = replace(old, rule_id="new", version="v2", text="请在30天内申请退货")
        assert resolve_rule_conflicts((old, new), as_of=DAY).applicable_rules == (new,)
