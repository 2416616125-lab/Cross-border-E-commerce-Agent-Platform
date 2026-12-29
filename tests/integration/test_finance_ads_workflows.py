"""Read-only profit sources and preview-only ad proposals use real API permissions."""

import httpx
import pytest
from pydantic import ValidationError

from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.view_ads import _sample_design

_LINE = {
    "store_id": "US",
    "order_no": "P1",
    "sku_key": "manual",
    "business_date": "2026-01-05",
    "as_of": "2026-01-31",
    "gross_sales": "50",
    "discount": "1",
    "refund": "4",
    "cogs_usd": "20",
    "platform_fee": "2",
    "fulfillment_fee": "1",
    "ad_fee": "3",
}


def test_profit_sources_are_scoped_and_never_overwrite_orders() -> None:
    with WorkbenchApiClient() as client:
        client.login("ops_demo", "ops_demo-demo")
        original = client.profit_bridge("P1")
        manual = client.profit_preview(**_LINE)
        assert manual["contribution_profit"] == "19.00"
        assert manual["contribution_rate_display"] == "42.22%"
        assert len(manual["calibers"]) == 4
        assert client.profit_bridge("P1") == original
        with pytest.raises(ValidationError):
            client.profit_preview(**_LINE, cogs_cny="140")
        partial = client.profit_preview(**{**_LINE, "ad_fee": None})
        assert partial["contribution_profit"] is None
        query = {"store_id": "US", "period": "2026-01", "sku_key": "SKU-1"}
        report = client.profit_sku(**query)
        assert all(row["sku_key"] == "SKU-1" for row in report["lines"])
        assert report["summary"]["contribution_rate"] is None
        with pytest.raises(httpx.HTTPStatusError) as absent:
            client.profit_sku(**{**query, "period": "2026-02"})
        assert absent.value.response.status_code == 404
        assert client.supply_chain_audit_dashboard()["total_count"] == 0


def test_new_api_permissions_and_preview_before_approval() -> None:
    with WorkbenchApiClient() as client:
        client.login("buyer_demo", "buyer_demo-demo")
        for action, payload in (
            (client.profit_sku, {"store_id": "US", "period": "2026-01", "sku_key": "SKU-1"}),
            (client.profit_preview, _LINE),
            (client.ads_experiment_preview, _sample_design()),
        ):
            with pytest.raises(httpx.HTTPStatusError) as denied:
                action(**payload)
            assert denied.value.response.status_code == 403
        client.logout()
        client.login("ops_demo", "ops_demo-demo")
        body = _sample_design()
        preview = client.ads_experiment_preview(**body)
        assert preview["approval_state"] == "draft"
        assert preview["approval_id"] is None and not preview["executed_externally"]
        assert client.supply_chain_audit_dashboard()["total_count"] == 0
        submitted = client.ads_experiments(**body)
        assert submitted["approval_state"] == "pending"
        assert submitted["approval_id"] and not submitted["executed_externally"]

        # Ad approval data belongs to the maintenance ledger, never the buying dashboard.
        report = client.supply_chain_audit_dashboard()
        assert not report["records"] and not report["by_risk_level"] and not report["by_outcome"]
        client.logout()
        client.login("maintainer", "maintainer-demo")
        assert any(row["approval_id"] == submitted["approval_id"] for row in client.audit_ledger())
