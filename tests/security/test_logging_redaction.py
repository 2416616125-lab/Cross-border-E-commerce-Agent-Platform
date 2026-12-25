import json

import pytest
import structlog

from jun_commerce.logging import configure_logging, get_logger, redact_pii, redact_sensitive_data

GAPS = [
    ("Authorization: Basic synthetic_marker", "synthetic_marker"),
    ("收货地址：synthetic_marker", "synthetic_marker"),
    ("buyer_name=Test synthetic_marker", "synthetic_marker"),
    ("收货地址：测试路（东门） synthetic_marker order_no=P1", "synthetic_marker"),
    ("收货地址：测试路（东门；二楼） synthetic_marker order_no=P1", "synthetic_marker"),
    ("buyer_name=Test (VIP) synthetic_marker order_no=P1", "synthetic_marker"),
    ("buyer_name=Test (VIP [tier A | B]) synthetic_marker order_no=P1", "synthetic_marker"),
    ("联系电话+44 20 7946 0958", "7946"),
]


@pytest.mark.parametrize(("message", "fragment"), GAPS)
def test_free_text_redaction_gaps(message, fragment):
    result = redact_sensitive_data(None, "info", {"event": message})["event"]
    assert fragment not in result
    assert "[REDACTED]" in result


@pytest.mark.parametrize(
    ("prefix", "value"),
    [
        ("收货地址：", "测试路（东门）"),
        ("收货地址：", "测试路（东门；二楼）"),
        ("buyer_name=", "Test (VIP)"),
        ("buyer_name=", "Test (VIP [tier A | B])"),
        ("buyer_name=", "Test [【{((VIP))}】]"),
    ],
)
def test_paired_brackets_inside_sensitive_value(prefix: str, value: str) -> None:
    message: str = f"{prefix}{value} synthetic_marker order_no=P1"
    result: object = redact_sensitive_data(None, "info", {"event": message})["event"]
    assert result == f"{prefix}[REDACTED] order_no=P1"


@pytest.mark.parametrize("separator", [" ", ", ", ",", "；", "|", "）", "\r\n"])
def test_free_text_redaction_preserves_following_safe_key(separator):
    message = f"buyer_name=Test synthetic_marker{separator}order_no=ORD-2026"
    result = redact_sensitive_data(None, "info", {"event": message})["event"]
    assert result == f"buyer_name=[REDACTED]{separator}order_no=ORD-2026"


@pytest.mark.parametrize(
    "value",
    [
        "Basic YWJjZA==",
        "Bearer synthetic_marker",
        "Token synthetic_marker",
        'Digest username="test", realm="private", response="synthetic_marker"',
        '"private; order_no=synthetic_marker"',
    ],
)
@pytest.mark.parametrize("separator", [" ", ", "])
def test_authorization_value(value, separator):
    message = f"Authorization: {value}{separator}order_no=P1"
    result = redact_sensitive_data(None, "info", {"event": message})["event"]
    assert result == f"Authorization: [REDACTED]{separator}order_no=P1"


def test_nested_fields():
    keys = [
        "openai_api_key",
        "secret",
        "accessToken",
        "password",
        "Authorization",
        "X-API-Key",
        "erp_app_secret",
        "phone",
        "email",
        "id_card",
        "shipping_address",
        "buyer_name",
        "customerName",
        "address_line1",
        "recipient_full_name",
        "contactName",
        "full_name",
        "userPasswd",
        "authHeader",
        "credentials",
        "tel",
        "mail",
        "passportNumber",
        "SSN",
        "X.API.Key",
        "mobileNumber",
    ]
    payload = dict.fromkeys(keys, "sensitive-marker")
    event = {"items": [payload], "sku_key": "SKU-42", "order_no": "PO-2026-0001"}
    result = redact_sensitive_data(None, "info", event)
    assert "sensitive-marker" not in str(result)
    assert payload["secret"] == "sensitive-marker"
    assert result["sku_key"] == event["sku_key"]
    assert result["order_no"] == event["order_no"]


def test_free_text():
    values = ["sk-" + "example", "buyer@example.invalid", "+86 138 0000 0000", "13800000000"]
    result = redact_sensitive_data(None, "info", {"items": [" ".join(values)]})
    assert result["items"] == [" ".join(["[REDACTED]"] * len(values))]


def test_rendered_log(capsys):
    previous = structlog.get_config() if structlog.is_configured() else None
    try:
        configure_logging()
        logger = get_logger("orders")
        logger.debug("filtered")
        logger.info("Authorization: Bearer marker", details=["password=marker"], order_no="P1")
        try:
            raise ValueError("+14155552671 buyer@example.invalid api_key=sk_live_abc,123!tail")
        except ValueError:
            logger.exception("failed", buyer_name="private-marker", address_line1="private-marker")
        output = capsys.readouterr().out
        assert "marker" not in output
        first, second = map(json.loads, output.splitlines())
        assert first["order_no"] == "P1"
        assert "Traceback" in second["exception"]
        assert "ValueError" in second["exception"]
        for fragment in ("14155552671", "buyer@example", "sk_live", "123!tail"):
            assert fragment not in output
    finally:
        structlog.reset_defaults()
        if previous is not None:
            structlog.configure(**previous)


def test_international_phone_id_and_credentials():
    for value in ("+8613800138000", "+14155552671", "11010519491231002X", "415-555-2671"):
        assert redact_sensitive_data(None, "info", {"event": value})["event"] == "[REDACTED]"
    event = {"event": "api_key=opaque,123!&more"}
    assert redact_sensitive_data(None, "info", event)["event"] == "api_key=[REDACTED]"


def test_international_phone_with_country_specific_separators():
    for phone in ("+44 20 7946 0958", "+8613800138000", "+1-415-555-2671"):
        assert redact_sensitive_data(None, "info", {"event": phone})["event"] == "[REDACTED]"
    safe = "PO-2026-0001 2026-01-01T12:34:56+08:00 +1234567 +1234567890123456"
    assert redact_sensitive_data(None, "info", {"event": safe})["event"] == safe


def test_dotted_credential_assignment_with_comma():
    event = {"event": "X.API.Key=marker,tail; order_no=P1"}
    assert (
        redact_sensitive_data(None, "info", event)["event"] == "X.API.Key=[REDACTED]; order_no=P1"
    )


def test_chinese_buyer_fields_redacted():
    event = {"event": "买家姓名=marker", "details": {"收件人": "marker", "收货地址": "marker"}}
    result = redact_sensitive_data(None, "info", event)
    assert result["event"] == "买家姓名=[REDACTED]"
    assert "marker" not in str(result)


@pytest.mark.parametrize(("sample", "fragment"), GAPS)
def test_exception_traceback_redacts_international_phone(capsys, sample, fragment):
    previous = structlog.get_config() if structlog.is_configured() else None
    phone = "+44 20 7946 0958"
    message = f"X.API.Key=marker,tail; contact {phone}; {sample}"
    try:
        configure_logging()
        try:
            raise ValueError(message)
        except ValueError:
            get_logger("orders").exception(sample)
        output = capsys.readouterr().out
        rendered = json.loads(output)
        assert fragment not in output
        if "order_no=P1" in sample:
            assert "order_no=P1" in output
            assert rendered["event"].endswith(" order_no=P1")
        assert fragment not in rendered["event"]
        assert fragment not in rendered["exception"]
        assert "[REDACTED]" in rendered["event"]
        assert rendered["exception"].rstrip().endswith(rendered["event"])
        assert phone not in output
        assert "marker" not in output
        assert (
            "ValueError: X.API.Key=[REDACTED]; contact [REDACTED]"
            in json.loads(output)["exception"]
        )
    finally:
        structlog.reset_defaults()
        if previous is not None:
            structlog.configure(**previous)


def test_structured_and_free_text_redaction_parity():
    keys = [
        "买家姓名",
        "买家",
        "收件人",
        "客户姓名",
        "手机号",
        "手机",
        "电话",
        "联系电话",
        "收货地址",
        "地址",
        "身份证",
        "邮箱",
        "密码",
        "密钥",
        "令牌",
        "凭据",
        "X.API.Key",
        "X-API-Key",
        "api_key",
        "recipient.full_name",
        "API Key",
        "Full Name",
    ]
    for key in keys:
        event = {key: "marker", "event": f"{key}: marker,!tail) sku=ABC"}
        result = redact_sensitive_data(None, "info", event)
        assert result[key] == "[REDACTED]"
        assert result["event"] == f"{key}: [REDACTED]) sku=ABC"


def test_deepseek_transport_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    import traceback

    from jun_commerce.config import Settings
    from jun_commerce.infrastructure.llm import LLMProviderError, OpenAICompatibleLLMAdapter

    marker = "synthetic-private-marker"
    monkeypatch.setenv("DEEPSEEK_API_KEY", marker)
    key = Settings(_env_file=None).deepseek_api_key
    assert key is not None

    def fail(
        url: str, headers: dict[str, str], payload: dict[str, object], timeout: float
    ) -> tuple[int, str]:
        raise TimeoutError(str(headers))

    adapter = OpenAICompatibleLLMAdapter(
        key.get_secret_value(), "https://example.invalid", "test", transport=fail
    )
    with pytest.raises(LLMProviderError) as caught:
        adapter.complete([])
    rendered = (
        repr(adapter) + repr(caught.value) + "".join(traceback.format_exception(caught.value))
    )
    assert marker not in rendered
    assert "Authorization" not in rendered
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "contact",
    [
        "１３８\u3000１２３４\u3000５６７８",
        "１３８－１２３４－５６７８",
        "微信号是：buyer_123",
        "微信号为：buyer_456",
        "QQ号是：12345",
    ],
)
def test_contact_in_customer_text(contact: str) -> None:
    assert redact_pii(f"咨询，{contact}，退货") == "咨询，[REDACTED]，退货"


def test_database_credentials_in_fields_and_text() -> None:
    for key in ("DATABASE_URL", "dsn", "connection_string"):
        assert redact_sensitive_data(None, "info", {key: "private"})[key] == "[REDACTED]"
    for message in (
        "DATABASE_URL=opaque-private order_no=P1",
        "failed postgres://demo:private@db.invalid/app order_no=P1",
        "failed postgresql://demo:private@db.invalid/app order_no=P1",
    ):
        result = redact_sensitive_data(None, "info", {"event": message})["event"]
        assert "private" not in result
        assert "[REDACTED]" in result and "order_no=P1" in result
