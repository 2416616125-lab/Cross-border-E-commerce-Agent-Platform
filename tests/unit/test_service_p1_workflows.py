from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from unittest import TestCase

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
