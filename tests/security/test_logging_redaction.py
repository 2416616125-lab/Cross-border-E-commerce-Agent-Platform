import json

import structlog

from jun_commerce.logging import configure_logging, get_logger, redact_sensitive_data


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
        output = capsys.readouterr().out
        assert "marker" not in output
        assert json.loads(output)["order_no"] == "P1"
    finally:
        structlog.reset_defaults()
        if previous is not None:
            structlog.configure(**previous)
