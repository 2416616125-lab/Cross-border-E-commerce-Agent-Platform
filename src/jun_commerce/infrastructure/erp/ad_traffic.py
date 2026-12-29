"""Read-only ERP ad traffic. Monetary values must be exact to the cent."""

import re
from datetime import date
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, ConfigDict, Field

from jun_commerce.domain.ads_operations import AdTrafficFact, AdTrafficRepository
from jun_commerce.domain.shared.control_plane import PermissionDenied

from .jun_commerce_erp import JunCommerceERPAdapter


class _TrafficRow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    fact_id: str
    business_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    store_id: str
    campaign_id: str
    sku: str
    currency: str = Field(pattern="^[A-Z]{3}$")
    attribution_window_days: int = Field(gt=0, le=365)
    impressions: int = Field(ge=0)
    clicks: int = Field(ge=0)
    attributed_orders: int = Field(ge=0)
    spend: str | int | Decimal | None = None
    attributed_sales: str | int | Decimal | None = None
    spend_cents: int | None = Field(default=None, ge=0)
    attributed_sales_cents: int | None = Field(default=None, ge=0)
    keyword_text: str | None = None
    match_type: str | None = None
    search_term: str | None = None
    placement: str | None = None

    @staticmethod
    def cents(amount: str | int | Decimal | None, cents: int | None) -> int:
        if amount is None and cents is not None:
            return cents
        if amount is None or cents is not None:
            raise ValueError("Expected one monetary representation")
        if isinstance(amount, str) and not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", amount):
            raise ValueError("Invalid monetary amount")
        try:
            value = Decimal(amount)
            if not value.is_finite() or value < 0 or value != value.quantize(Decimal("0.01")):
                raise ValueError("Invalid monetary precision")
            return int(value * 100)
        except InvalidOperation:
            raise ValueError("Invalid monetary amount") from None

    def fact(self) -> AdTrafficFact:
        return AdTrafficFact(
            self.fact_id,
            date.fromisoformat(self.business_date),
            self.store_id,
            self.campaign_id,
            self.sku,
            self.currency,
            self.attribution_window_days,
            self.impressions,
            self.clicks,
            self.attributed_orders,
            self.cents(self.spend, self.spend_cents),
            self.cents(self.attributed_sales, self.attributed_sales_cents),
            self.keyword_text,
            self.match_type,
            self.search_term,
            self.placement,
        )


class ERPAdTrafficRepository(AdTrafficRepository):
    def __init__(
        self, erp: JunCommerceERPAdapter, *, allowed_store_ids: frozenset[str] = frozenset()
    ) -> None:
        self._erp = erp
        self._allowed_store_ids = allowed_store_ids

    def list_facts(
        self,
        store_id: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        campaign_id: str | None = None,
        sku: str | None = None,
        attribution_window_days: int | None = None,
    ) -> tuple[AdTrafficFact, ...]:
        if store_id not in self._allowed_store_ids:
            raise PermissionDenied("Unauthorized store for ERP ad traffic")
        if (
            not store_id.strip()
            or (start_date and end_date and start_date > end_date)
            or (
                attribution_window_days is not None
                and (
                    type(attribution_window_days) is not int
                    or not 1 <= attribution_window_days <= 365
                )
            )
            or any(v is not None and not v.strip() for v in (sku, campaign_id))
        ):
            raise ValueError("Invalid traffic scope")
        params: dict[str, object] = dict(
            store_id=store_id,
            start_date=start_date.isoformat() if start_date else None,
            end_date=end_date.isoformat() if end_date else None,
            campaign_id=campaign_id,
            sku=sku,
            attribution_window_days=attribution_window_days,
        )
        response = self._erp.list_ad_traffic(**{k: v for k, v in params.items() if v is not None})
        items = response.get("items")
        if not isinstance(items, list):
            raise ValueError("Missing traffic items")
        facts: dict[str, AdTrafficFact] = {}
        for item in items:
            row = _TrafficRow.model_validate(item).fact()
            if row.store_id != store_id or row.fact_id in facts:
                raise ValueError("Unexpected store or duplicate traffic fact")
            if (
                (start_date and row.business_date < start_date)
                or (end_date and row.business_date > end_date)
                or (campaign_id is not None and row.campaign_id != campaign_id)
                or (sku is not None and row.sku != sku)
                or (
                    attribution_window_days is not None
                    and row.attribution_window_days != attribution_window_days
                )
            ):
                continue
            facts[row.fact_id] = row
        return tuple(facts.values())
