"""FR-088 号码区间、业务事实边界与共享权限。"""

from itertools import product

import pytest

from jun_commerce.domain.service_compliance.privacy import (
    analyze_privacy,
    audit_service_privacy,
    redact_sensitive_text,
)


@pytest.mark.parametrize("count", ["2", "01", "02", "03", "05", "002", "０００２"])
def test_padded_quantity_protects_whole_phone(count: str) -> None:
    for phone, label, sep, cost in product(
        ("030/12/34/56/78", "0049 30/123456/78", "0086-138-123-45678", "202 555 0199"),
        ("数量: ", "Qty=", "Menge: ", "個数 "),
        ("/", "／", " ", "\u00a0/\u202f"),
        (" CAD 100.00", "/100 USD", " 02 pcs"),
    ):
        prefix = "退货 " + label + count + sep
        decision = analyze_privacy(prefix + phone + cost)
        assert decision.redacted_text == prefix + "[phone]" + cost
        assert decision.detected_types == ("phone",)
        assert not decision.has_ambiguity and not decision.original_export_allowed
        assert decision.sanitized_export_allowed and not decision.requires_human_review
        again = analyze_privacy(decision.redacted_text)
        assert again.redacted_text == decision.redacted_text
        assert again.original_export_allowed and not again.detected_types


def test_adjacent_phones_and_reversible_currency_fields() -> None:
    numbers = (
        "030 12 34 56 78",
        "0049 30 12345 678",
        "+81 (0)90 0000 0000",
        "0086 138 123 45678",
        "+1 (415)555-0199",
    )
    for first, last, sep in product(numbers, numbers, ("/", " ", " / ")):
        text = f"100.00 CAD {first}{sep}{last} CAD 02.50"
        expected = f"100.00 CAD [phone]{sep}[phone] CAD 02.50"
        assert redact_sensitive_text(text) == (expected, ("phone",))
        assert analyze_privacy(text).redacted_text == expected
    for number in numbers:
        assert analyze_privacy("价格：" + number).redacted_text == "价格：[phone]"


@pytest.mark.parametrize(
    "text",
    ("123 / 010-12345678", "202-555-0199 / 123", "联系电话：138-123-45678"),
)
def test_unresolved_number_is_not_a_shareable_negative(text: str) -> None:
    assert redact_sensitive_text(text) == (text, ())
    result = analyze_privacy(text)
    assert result.has_ambiguity and result.requires_human_review
    assert not result.original_export_allowed and not result.sanitized_export_allowed
    assert result.detected_types == ("private_number",)
    assert not any(char.isdecimal() for char in result.redacted_text)
    assert not audit_service_privacy(text).shared_export_allowed
    assert analyze_privacy(result.redacted_text).redacted_text == result.redacted_text


def test_only_business_identifiers_remain_shareable() -> None:
    text = "SKU-010-12345678 ORD-4155550199 2026-06-01 2件 100.00 CAD"
    result = analyze_privacy(text)
    assert result.original_export_allowed and result.sanitized_export_allowed
    assert result.redacted_text == text and not result.detected_types
    assert not audit_service_privacy(text, contains_private_agent_notes=True).shared_export_allowed


@pytest.mark.parametrize(
    "number",
    ("030/2026/06/01", "０３０－１２３４５６７８", "٠٣٠/١٢٣٤٥٦٧٨", "030\u200b12345\u2009678"),
)
def test_original_offsets_and_date_shaped_subscriber(number: str) -> None:
    text = f"退货 2026-06-01/{number} USD 2.00"
    assert analyze_privacy(text).redacted_text == "退货 2026-06-01/[phone] USD 2.00"


def test_explicit_prices_do_not_turn_into_a_phone() -> None:
    fields = "CAD 300.00 / 200.00 USD"
    assert analyze_privacy(fields).original_export_allowed
    assert analyze_privacy(fields + "/030/12/34/56/78").redacted_text == fields + "/[phone]"
    paired = "CAD 300.00 / 202555.0199 USD"
    assert analyze_privacy(paired).redacted_text == "CAD 300.00 / [phone] USD"


@pytest.mark.parametrize("prefix", ("Tel.", "Tel．", "Mobile", "連絡先：", "Telefon-", "电话", ""))
def test_date_shaped_number_does_not_expose_subscriber(prefix: str) -> None:
    for number, suffix in product(
        (
            "030/2026/06/01",
            "030 2026-06-01",
            "030\n2026-06-01",
            "(030)2026-06-01",
            "+49 30 2026.06.01",
            "0049 30/2026/06/01",
            "010-2026-06-01",
            "030/12/34/56/78",
        ),
        ("", "x123", " ext. 123", " 转123"),
    ):
        raw = f"退货 {prefix}{number}{suffix} 2件"
        result = analyze_privacy(raw)
        assert result.redacted_text == f"退货 {prefix}[phone] 2件"
        assert result.detected_types == ("phone",)
        assert not result.original_export_allowed and result.sanitized_export_allowed
    ambiguous = analyze_privacy(f"退货 {prefix}030/2026/06/01 / 123")
    assert ambiguous.has_ambiguity and not ambiguous.sanitized_export_allowed
    assert "2026" not in ambiguous.redacted_text


def test_distinct_date_business_fields_are_preserved() -> None:
    for text in (
        "2026-06-01 2件",
        "2026-06-01 100 CAD",
        "CAD 100.00 / 2026-06-01",
        "2026-06-01 / 2026-06-02",
    ):
        result = analyze_privacy(text)
        assert result.redacted_text == text and result.original_export_allowed


@pytest.mark.parametrize(
    "label",
    ["订单号 ", "单号: ", "Order No. ", "Order #", "order_id=", "注文番号：", "Bestellnummer "],
)
def test_order_identifier_cannot_take_the_area_code(label):
    for order, sep, number in product(
        ("2345678", "234567", "23456789"),
        (" ", "/", "\n"),
        ("030/2026/06/01", "030/12/34/56/78", "(030)12345678", "(030) 12345 678", "010-2026-06-01"),
    ):
        prefix = f"退货 {label}{order}{sep}"
        result = analyze_privacy(prefix + number)
        assert result.redacted_text == prefix + "[phone]"
        assert not result.original_export_allowed and result.sanitized_export_allowed


@pytest.mark.parametrize("prefix", ["2345678 ", "234 5678 ", "234-5678 "])
def test_incomplete_overlap_cannot_leave_a_subscriber_visible(prefix):
    for suffix in ("030/2026/06/01", "(030)12345678", "030 12 34 56 78"):
        result = analyze_privacy(prefix + suffix)
        assert not any(ch.isdecimal() for ch in result.redacted_text)
        assert result.requires_human_review and not result.sanitized_export_allowed


@pytest.mark.parametrize(
    "number",
    [
        "2345678 / 030-12-3456-789",
        "01 / 030 1234 5678 2025-01-01",
        "2 / 010-12-3456-78",
        "010/ 1234 5678 9999 0000",
    ],
)
def test_conflicting_sensitive_regions_mask_the_whole_number(number: str) -> None:
    raw = "退货 " + number
    decision = analyze_privacy(raw)
    assert decision.redacted_text == "退货 [private_number]"
    assert decision.requires_human_review and decision.has_ambiguity
    assert not decision.original_export_allowed and not decision.sanitized_export_allowed
    assert redact_sensitive_text(raw) == (decision.redacted_text, ("private_number",))
    assert analyze_privacy(decision.redacted_text).redacted_text == decision.redacted_text


def test_nonoverlapping_sensitive_numbers_retain_their_type() -> None:
    raw = "030-12-3456-789，234-56-7890，4111 1111 1111 1111，PO-2026-0001 2026-01-01"
    decision = analyze_privacy(raw)
    assert decision.redacted_text == "[phone]，[ssn]，[bank_card]，PO-2026-0001 2026-01-01"
    assert decision.sanitized_export_allowed and not decision.original_export_allowed


@pytest.mark.parametrize(
    "extension",
    [
        " ext. 9876",
        "x9876",
        " #9876",
        " 分机号：9876",
        "内線９８７６",
        "\nEXT 9876",
        ";ext=9876",
        " (ext. 9876)",
        ", ext. 9876",
        " x 98-76",
    ],
)
def test_extension_belongs_to_selected_and_overlapping_intervals(extension):
    for number in (
        "订单号 202-555 / 0201 2026-06-01",
        "2345678 / 030-12-3456-789",
        "123 / 010-12345678",
        "2345678 / 030 2026-06-01",
    ):
        result = analyze_privacy("退货 " + number + extension)
        assert not any(c.isdecimal() for c in result.redacted_text)
        assert result.has_ambiguity and not result.sanitized_export_allowed
    for suffix in ("", " 2件", " 12 pcs", " 100.00 CAD", " 2026-06-01"):
        for phone in ("0201 2026-06-01", "+49 30 1234 5678"):
            result = analyze_privacy(phone + extension + suffix)
            assert result.redacted_text == "[phone]" + suffix
            assert result.sanitized_export_allowed


def test_bare_overlapping_date_is_not_authorized_by_format_alone():
    for text in (
        "202 555 0201 2026-06-01",
        "订单号 202-555 / 0755/2026/06/01",
        "Order No. 202-555 0201 2026-06-01",
    ):
        result = analyze_privacy(text)
        assert not any(c.isdecimal() for c in result.redacted_text)
        assert not result.sanitized_export_allowed
    separate = analyze_privacy("Order No. 202.555 0201 2026-06-01")
    assert separate.redacted_text == "Order No. 202.555 [phone]"
    assert separate.sanitized_export_allowed
    for phone in ("+1 (415)555-0199", "001 415/555/0199"):
        assert analyze_privacy(phone + " 2026-06-01").redacted_text == "[phone] 2026-06-01"


@pytest.mark.parametrize("sep", ["-", "－", "—", ".", " ／ ", "\n", ""])
def test_numeric_region_coverage_does_not_depend_on_candidate_starts(sep: str):
    # 前方编号可以与电话的前几组组成另一合法号码，不能留下短尾号。
    for label, order, phone, extension in product(
        ("订单号 ", "Order No. ", ""),
        ("0201", "(0201)", "2345678", "202-555"),
        ("(202) 555 0198", "(030) 2026-06-01", "(030) 12 34 56 78", "(010)12345678"),
        ("", " ext. 9876", "分机：9876"),
    ):
        prefix = label + order + sep
        raw = prefix + phone + extension
        result = analyze_privacy(raw)
        assert not result.original_export_allowed
        shown = result.redacted_text.removeprefix(label + order)
        assert not any(c.isdecimal() for c in shown), (raw, shown)
        assert analyze_privacy(result.redacted_text).redacted_text == result.redacted_text


def test_short_subscriber_and_extension_must_be_covered_together():
    for text in (
        "0201-(202) 555 0198 ext. 9876",
        "(0201)(202) 555 0198",
        "2345678-(030) 2026-06-01",
        "2345678-030 12 34 56 78",
    ):
        result = analyze_privacy("退货 订单号 " + text)
        assert result.has_ambiguity and not result.sanitized_export_allowed
        assert not any(c.isdecimal() for c in result.redacted_text)


@pytest.mark.parametrize("area", ["0755", "0201", "0571"])
def test_two_landlines_can_overlap_one_grouped_card(area):
    first = area + "-0000-0001"
    second = area + "-00000002"
    for phone in (first, second):
        decision = analyze_privacy(phone)
        assert decision.redacted_text == "[phone]" and decision.sanitized_export_allowed
    for separator in (" ", "-", "\u202f"):
        raw = first + separator + second
        result = analyze_privacy(raw)
        assert result.redacted_text == "[private_number]"
        assert not result.original_export_allowed and result.requires_human_review
        assert not result.sanitized_export_allowed
        assert redact_sensitive_text(raw)[0] == result.redacted_text


@pytest.mark.parametrize(
    "extension", [" ext 123", " x0000", " ext. 9876", "分机号：1999", " (ext. 9876)"]
)
def test_extension_does_not_claim_next_subscriber(extension):
    for number in ("0201 2026-06-01", "0755/00000002", "030 2026.06.01"):
        raw = "0755-0000-0001" + extension + " " + number
        result = analyze_privacy(raw)
        assert result.redacted_text == "[phone] [phone]"
        assert result.sanitized_export_allowed and not result.original_export_allowed


def test_extension_does_not_justify_leaving_dial_prefix_in_order_field():
    for raw in (
        "订单号 001 415/555/0199 分机号：2222 (0201) 01234567",
        "订单号 030 1234 5678/001 415/555/0199 分机号：2222",
    ):
        result = analyze_privacy(raw)
        assert result.redacted_text.count("[phone]") == 2
        assert not any(c.isdecimal() for c in result.redacted_text)


@pytest.mark.parametrize(
    "label", ["SKU-A1", "ORD-B2", "SKU/A1", "PO-2026-0001", "ORD-1001", "SKU-010-12345678"]
)
def test_business_identifier_does_not_consume_following_phone(label):
    for sep, phone, ext in product(
        ("—", "‐", "－", "-", "/", " ", "\n"),
        ("0755-0000-0001", "010-12345678", "(202) 555 0198", "030/2026/06/01"),
        ("（分机123）", " ext. 9876", ""),
    ):
        raw = "退货 " + label + sep + phone + ext
        result = analyze_privacy(raw)
        assert result.redacted_text == "退货 " + label + sep + "[phone]", raw
        assert result.sanitized_export_allowed and not result.original_export_allowed


def test_identifier_exemption_requires_a_complete_field_without_contact_evidence():
    for raw in (
        "SKU-010-12345678",
        "ORD-4155550199",
        "SKU-00331-42685300",
        "PO-2026-0001 2件",
        "PO-2026-0001 2026-01-01T12:34:56",
    ):
        assert analyze_privacy(raw).original_export_allowed
    for raw in (
        "SKU-010-12345678（分机123）",
        "ORD-4155550199 x9876",
        "SKU-001 415/555/0199",
        "SKU-0755 0000 0001",
        "PO-2026-0755 2026-06-01",
    ):
        decision = analyze_privacy(raw)
        assert not decision.original_export_allowed
        assert not any(c.isdecimal() for c in decision.redacted_text)


@pytest.mark.parametrize("label", ["ORD-1001", "SKU-1234", "ORD-0201", "PO-2026-0001"])
def test_dialable_suffix_crossing_a_numeric_identifier_boundary(label):
    for digits, cut, sep in product(
        ("075500000001", "01012345678", "13812345678", "00861012345678"),
        (4, 6, 7, 8, 9, 10),
        ("-", " ", ".", "/"),
    ):
        number = digits[:cut] + sep + digits[cut:]
        raw = "退货 " + label + "-" + number
        result = analyze_privacy(raw)
        assert not result.original_export_allowed, raw
        kept = "".join(c for c in result.redacted_text if c.isdecimal())
        assert "".join(c for c in label if c.isdecimal()).startswith(kept), raw


def test_partial_subscriber_cannot_be_reserved_as_a_price_or_an_order_number():
    prefix = "退货 ORD-1001-"
    for tail, safe in (
        ("0001 USD", " USD"),
        ("0001 100 USD", " 100 USD"),
        ("0001 2件", " 2件"),
    ):
        assert (
            analyze_privacy(prefix + "07550000 " + tail).redacted_text == prefix + "[phone]" + safe
        )
    ambiguous = analyze_privacy(prefix + "07550000 0001 0755-0000-0001")
    assert ambiguous.redacted_text == prefix + "[private_number]"
    assert ambiguous.requires_human_review and not ambiguous.sanitized_export_allowed


@pytest.mark.parametrize("identifier", ["ORD-1001-", "SKU-1001-", "ORD-0201-", "SKU-"])
def test_suffix_cannot_undo_an_existing_phone_boundary(identifier):
    for phone, suffix in product(
        ("07550000-0001", "0755000.00001", "01012345-678", "2025550 198", "13812345-678"),
        ("0", "001", "1000积分", "2026款", "1200mAh", "12345", "12345678", "1234567890"),
    ):
        raw = "退货 " + identifier + phone + " " + suffix
        decision = analyze_privacy(raw)
        assert not decision.original_export_allowed, raw
        assert phone[:7] not in decision.redacted_text, raw


def test_recognized_postfix_does_not_have_to_be_masked_with_phone():
    for suffix in ("1000件", "1000 USD"):
        result = analyze_privacy("退货 ORD-1001-07550000-0001 " + suffix)
        assert result.redacted_text == "退货 ORD-1001-[phone] " + suffix
        assert result.sanitized_export_allowed


def test_accepted_dial_punctuation_is_protected_without_importing_a_separator_table():
    import unicodedata

    import phonenumbers

    # 使用离线元数据和公有解析接口独立发现分隔符。验证原号码
    # 确实相同，避免把被解析器丢弃的尾段当作有效数字。
    accepted = set()
    for code in range(0x110000):
        sep = chr(code)
        category = unicodedata.category(sep)
        if sep not in "xXーｰ" and category[0] not in "PSZC":
            continue
        if category in ("Cn", "Co", "Cs"):
            continue
        number = f"202{sep}555{sep}0198"
        try:
            parsed = phonenumbers.parse(number, "US")
        except phonenumbers.NumberParseException:
            continue
        if parsed.national_number != 2025550198 or not phonenumbers.is_valid_number(parsed):
            continue
        accepted.add(sep)
        for prefix in ("", "退货 ORD-1001-", "设备冒烟 "):
            decision = analyze_privacy(prefix + number)
            assert not decision.original_export_allowed, repr(number)
            visible = "".join(c for c in decision.redacted_text if c.isdecimal())
            assert visible in ("", "1001") and (not visible or visible in prefix)
    assert {"-", "−", "ー", "\u00ad"} <= accepted


@pytest.mark.parametrize(
    "extension",
    [
        "转分机1234",
        " （转接分机号：1234）",
        "轉分機號碼1234",
        " 内線番号：１２３４",
        " extn. 1234",
        " Extension Number: 1234",
        " Ext. No. 1234",
        " DW. 1234",
        " Nebenstelle 1234",
        " Durchwahl: 1234",
        " ext#12/34",
        ";ext=1234",
        ",,1234",
        ";1234",
    ],
)
def test_composite_extension_markers_and_dial_pauses(extension):
    for number in ("010-12345678", "202−555−0198", "03ー1234ー5678"):
        decision = analyze_privacy("退货 ORD-1001-" + number + extension)
        assert decision.redacted_text == "退货 ORD-1001-[phone]"
        assert decision.sanitized_export_allowed and not decision.original_export_allowed
    assert analyze_privacy("原价 1,200 USD").original_export_allowed


def test_de_fixed_line_length_range_and_standard_formats():
    import phonenumbers as pn

    lengths = set()
    for area, n in product(("30", "40", "69", "89", "201", "221", "711"), range(3, 14)):
        original = "0" + area + "1234567890123"[:n]
        parsed = pn.parse(original, "DE")
        if not pn.is_valid_number_for_region(parsed, "DE"):
            continue
        assert pn.number_type(parsed) == pn.PhoneNumberType.FIXED_LINE
        lengths.add(len(str(parsed.national_number)))
        for fmt in (
            pn.PhoneNumberFormat.NATIONAL,
            pn.PhoneNumberFormat.INTERNATIONAL,
            pn.PhoneNumberFormat.E164,
            pn.PhoneNumberFormat.RFC3966,
        ):
            number = pn.format_number(parsed, fmt)
            for prefix in ("退货 SKU-A1 / ", "退货 ORD-1001-", ""):
                decision = analyze_privacy(prefix + number)
                assert not decision.original_export_allowed, number
                assert not any(
                    c.isdecimal() for c in decision.redacted_text.removeprefix(prefix)
                ), number
    assert lengths == set(range(5, 16))


def test_short_dial_fields_keep_distinct_identifiers_and_values():
    for phone in ("030 1234", "0301234", "+49 30 1234", "0049301234", "(030) 1234"):
        for suffix in ("", " 2件", " 100 USD"):
            decision = analyze_privacy("退货 SKU-A1 / " + phone + suffix)
            assert decision.redacted_text == "退货 SKU-A1 / [phone]" + suffix
    for field in ("SKU-010-12345678", "ORD-1001", "2026-06-01", "价格 100 USD", "12345"):
        assert analyze_privacy(field).original_export_allowed


@pytest.mark.parametrize("first", ["030 6789", "030123", "0201 1234", "+49301234", "0049 30 1234"])
def test_later_extension_is_protected_regardless_of_initial_length(first):
    for ext, sep, last in product(
        (" x345", " x123", "转分机345", ",,123"),
        (" / ", "／", " ", "—"),
        (",,9876", ";9876", ",,98 76", " ; 9876", " , , 9876", "转分机9876"),
    ):
        raw = first + ext + sep + "030 1234" + last
        result = analyze_privacy(raw)
        assert not result.original_export_allowed, raw
        assert not any(c.isdecimal() for c in result.redacted_text), raw
    assert analyze_privacy("日期 2026-05-01, 2件").original_export_allowed
