from unittest.mock import Mock

from jun_commerce.infrastructure.knowledge.redaction import embed_safe
from jun_commerce.logging import redact_pii, redact_sensitive_data


def test_ambiguous_number_blocked_before_embedding_or_log() -> None:
    adapter = Mock(return_value=(1,))
    text = "咨询 123 / 010-12345678"
    assert embed_safe(adapter, text) == (1,)
    adapter.assert_called_once_with("[private_number]")
    assert redact_pii(text) == "咨询 [REDACTED]"
    event = redact_sensitive_data(None, "info", {"event": [text]})
    assert event["event"] == ["咨询 [REDACTED]"]


def test_complete_log_mask_preserves_padded_business_values() -> None:
    for count in ("01", "02", "03", "05", "002", "００２"):
        for phone in (
            "030/12/34/56/78",
            "030/123456/78",
            "010-12345678",
            "００８１（０３）/００００００００",
        ):
            raw = f"退货 数量: {count}/{phone} CAD 100.00"
            expected = f"退货 数量: {count}/[REDACTED] CAD 100.00"
            assert redact_pii(raw) == expected
            assert redact_pii(expected) == expected
            assert redact_sensitive_data(None, "info", {"event": raw}) == {"event": expected}


def test_date_cannot_split_contact_in_logs() -> None:
    for prefix in ("Tel.", "PHONE", "Telefon:", "連絡先：", "电话"):
        for number in (
            "030/2026/06/01",
            "030/2026/06/01x123",
            "030 12 34 56 78",
            "030\n2026-06-01",
        ):
            text = f"退货 {prefix}{number} CAD 100.00"
            # 日志对键值形式的敏感字段整体遮盖，包括其后同一字段中的内容。
            suffix = "" if prefix == "Telefon:" else " CAD 100.00"
            expected = f"退货 {prefix}[REDACTED]{suffix}"
            assert redact_pii(text) == expected
            assert redact_sensitive_data(None, "info", {"event": [text]}) == {"event": [expected]}
    assert redact_pii("PO-2026-0001 2026-01-01T12:34:56") == "PO-2026-0001 2026-01-01T12:34:56"


def test_ambiguous_prefix_does_not_leave_a_partial_number_in_nested_logs():
    for number in ("030/2026/06/01", "030 12 34 56 78", "(030)12345678"):
        raw = "退货 订单号 2345678 " + number
        assert redact_pii(raw) == "退货 订单号 2345678 [REDACTED]"
        for prefix in ("2345678 ", "234-5678 ", "123456789012 / "):
            event = redact_sensitive_data(None, "info", {"messages": [prefix + number]})
            assert not any(d.isdecimal() for d in event["messages"][0])


def test_overlapping_sensitive_regions_do_not_disclose_fragments() -> None:
    for separator in (" / ", "／", "\u00a0/\u202f"):
        for number in ("030-12-3456-789", "030 1234 5678 2025-01-01", "010-12-3456-78"):
            raw = "退货 01" + separator + number
            adapter = Mock(return_value=(1,))
            assert embed_safe(adapter, raw) == (1,)
            adapter.assert_called_once_with("[private_number]")
            assert redact_pii(raw) == "退货 [REDACTED]"
            assert redact_sensitive_data(None, "info", {"event": [raw]}) == {
                "event": ["退货 [REDACTED]"]
            }
    for prefix in ("+49 30 1234 5678 ", "+86 10 1234 5678 "):
        text = prefix + "234-56-7890"
        assert not any(c.isdecimal() for c in redact_pii(text))


def test_ambiguous_phone_and_extension_never_survive_log_or_embed():
    for text in (
        "订单号 202-555 / 0201 2026-06-01",
        "订单号 0201-(202) 555 0198",
        "订单号 (0201)(202) 555 0198",
        "订单号 2345678-(030) 2026-06-01",
        "2345678 / 030-12-3456-789",
        "2345678 / 030 2026-06-01",
        "123 / 010-12345678",
    ):
        for extension in (" ext. 9876", " 转9876", " #9876", "\nEXT 9876", " 内線9876"):
            raw = "退货 " + text + extension
            clean = redact_pii(raw)
            assert not any(c.isdecimal() for c in clean)
            assert redact_sensitive_data(None, "info", {"detail": [raw]}) == {"detail": [clean]}
            adapter = Mock(return_value=(1,))
            assert embed_safe(adapter, raw) == (1,)
            adapter.assert_called_once_with("[private_number]")


def test_contact_in_unlabelled_numeric_log_fields():
    for raw in (
        "0201-(202) 555-0198",
        "0201-202-555-0198",
        "2345678-030-12345678",
        "(0201)(202) 555-0198",
        "2345678-(030) 2026-06-01",
    ):
        assert redact_pii(raw) == "[REDACTED]"
        assert redact_sensitive_data(None, "info", {"details": [raw]}) == {
            "details": ["[REDACTED]"]
        }


def test_price_decimal_and_date_do_not_create_an_international_number():
    for text in ("CAD 100.00 / 2026-06-01", "USD 120.00 / 2026-06-01 2件", "EUR 3.50 / 2026/06/01"):
        assert redact_pii(text) == text
        assert redact_sensitive_data(None, "info", {"event": text}) == {"event": text}


def test_entire_unlabelled_contact_sequence_masked_in_each_log_projection():
    values = (
        "0755-0000-0001",
        "0755-00000002",
        "0201 1234 5678",
        "0081 3 0000 0000",
        "+86 138 1234 5678",
        "(202) 555 0198",
        "030/2026/06/01",
        "4111 1111 1111 1111",
        "234-56-7890",
    )
    for first in values:
        for second in values:
            for sep in (" ", "-", "\u202f", " / ", "\n"):
                raw = first + sep + second
                rendered = redact_pii(raw)
                event = redact_sensitive_data(None, "info", {"event": [raw]})["event"][0]
                for output in (rendered, event):
                    assert "[REDACTED]" in output and not any(c.isdecimal() for c in output)
                    assert redact_pii(output) == output


def test_contact_context_never_inherits_isolated_identifier_exception():
    for value in ("010-123456789", "138-123-45678", "+1234567890123456"):
        raw = "联系电话 " + value
        assert redact_pii(raw) == "联系电话 [REDACTED]"
        assert redact_sensitive_data(None, "info", {"detail": raw})["detail"] == redact_pii(raw)


def test_first_extension_must_not_leave_fragments_of_the_following_phones():
    for extension in (" ext 123", " x0000", " ext. 9876", "分机：0000", " (ext. 9876)"):
        for separator in (" ", "\n", "/", "／", ".", " - "):
            for following in (
                "0201 2026-06-01",
                "0755/00000002",
                "030 2026.06.01",
                "010-12345678 x9876 030/2026/06/01",
                "4111 1111 1111 1111",
            ):
                raw = "0755-0000-0001" + extension + separator + following
                for text in (raw, "退货 " + raw):
                    outputs = (
                        redact_pii(text),
                        redact_sensitive_data(None, "info", {"detail": [text]})["detail"][0],
                    )
                    for output in outputs:
                        assert "[REDACTED]" in output and not any(c.isdecimal() for c in output)
                    adapter = Mock(return_value=(1,))
                    assert embed_safe(adapter, text) == (1,)
                    assert adapter.call_count == 1
                    assert not any(c.isdecimal() for c in adapter.call_args.args[0])


def test_logs_do_not_absorb_contacts_into_business_identifiers():
    for identifier in ("SKU-A1", "ORD-B2", "PO-2026-0001"):
        for separator in ("—", "－", "-", "/", " / "):
            prefix = "退货 " + identifier + separator
            raw = prefix + "0755-0000-0001（分机123）"
            expected = prefix + "[REDACTED]"
            assert redact_pii(raw) == expected
            assert redact_sensitive_data(None, "info", {"details": [raw]}) == {
                "details": [expected]
            }
            embed = Mock(return_value=(1,))
            assert embed_safe(embed, raw) == (1,)
            embed.assert_called_once_with(prefix + "[phone]")


def test_numeric_identifiers_do_not_hide_partial_numbers_from_export_checks():
    for label in ("ORD-1001", "SKU-1234", "ORD-0201", "PO-2026-0001"):
        for number in ("07550000-0001", "0755000.00001", "07550000 0001"):
            raw = "退货 " + label + "-" + number + "（分机123）"
            embed = Mock(return_value=(1,))
            assert embed_safe(embed, raw) == (1,)
            assert embed.call_count == 1
            for out in (
                redact_pii(raw),
                redact_sensitive_data(None, "info", {"event": [raw]})["event"][0],
                embed.call_args.args[0],
            ):
                kept = "".join(c for c in out if c.isdecimal())
                assert "".join(c for c in label if c.isdecimal()).startswith(kept)
                assert "分机" not in out


def test_ambiguous_suffix_cannot_publish_subscriber_digits():
    for label in ("ORD-1001", "SKU-1001"):
        for tail in ("1000积分", "2026款", "1200mAh"):
            raw = "退货 " + label + "-07550000-0001 " + tail
            embed = Mock(return_value=(1,))
            assert embed_safe(embed, raw) == (1,)
            embed.assert_called_once_with("[private_number]")
            event = redact_sensitive_data(None, "info", {"details": [raw]})
            for out in (redact_pii(raw), event["details"][0]):
                assert "0755" not in out and "0001" not in out
                assert "[REDACTED]" in out


def test_copy_pasted_numbers_are_masked_even_on_safety_escalation():
    for phone in (
        "202−555−0198",
        "202\u00ad555\u00ad0198",
        "03ー1234ー5678 内線番号：9876",
        "010-12345678转分机1234",
        "010-12345678,,1234",
    ):
        for prefix in ("退货 ORD-1001-", "设备冒烟 ", ""):
            raw = prefix + phone
            expected = prefix + "[REDACTED]"
            assert redact_pii(raw) == expected
            assert redact_sensitive_data(None, "info", {"event": [raw]}) == {"event": [expected]}
            embed = Mock(return_value=(1,))
            assert embed_safe(embed, raw) == (1,)
            embed.assert_called_once_with(prefix + "[phone]")


def test_short_fixed_lines_do_not_inherit_the_log_exception_for_identifiers():
    for raw in ("030 123", "030 1234", "+49301234", "0049 30 1234", "+86 57 11234", "+867551234"):
        for prefix in ("", "退货 SKU-A1 / ", "设备冒烟 "):
            original = prefix + raw
            safe = prefix + "[REDACTED]"
            assert redact_pii(original) == safe
            assert redact_sensitive_data(None, "info", {"text": [original]})["text"] == [safe]
            adapter = Mock(return_value=(1,))
            assert embed_safe(adapter, original) == (1,)
            adapter.assert_called_once_with(prefix + "[phone]")


def test_later_dial_pause_after_short_numbers_is_not_exported():
    for suffix in (",,9876", ";9876", " , , 9876", ",,98-76", "；９８７６"):
        raw = "退货 030 6789 x345 / 030 1234" + suffix
        assert redact_pii(raw) == "退货 [REDACTED]"
        assert redact_sensitive_data(None, "info", {"event": [raw]}) == {
            "event": ["退货 [REDACTED]"]
        }
        embed = Mock(return_value=(1,))
        assert embed_safe(embed, raw) == (1,)
        embed.assert_called_once_with("[private_number]")
