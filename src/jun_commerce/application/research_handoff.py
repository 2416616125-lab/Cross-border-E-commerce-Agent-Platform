"""Validated research inputs and immutable handoff receipts."""

import hashlib
import json
import unicodedata
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.logging import _clean_text

Currency = Literal["CNY", "USD"]
Positive = Annotated[StrictInt, Field(gt=0, le=10**9)]
Days = Annotated[StrictInt, Field(gt=0, le=3650)]
Text = Annotated[str, Field(min_length=1, max_length=128)]


class ResearchHandoffConflictError(Exception):
    pass


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @field_validator("*", mode="before")
    @classmethod
    def safe_text(cls, value: object) -> object:
        if isinstance(value, str):
            if any(unicodedata.category(c) in {"Cc", "Cs"} for c in value):
                raise ValueError("Invalid text")
            value = value.strip()
            if not analyze_privacy(value).original_export_allowed or _clean_text(value) != value:
                raise ValueError("Invalid text")
        return value


class HandoffSupplierInput(_Input):
    supplier_code: str = Field(min_length=1, max_length=64, pattern=r"^[^/\\]+$")
    supplier_name: Text
    platform: Literal["1688", "Alibaba", "other"] = "1688"
    currency: Currency
    unit_price_cents: Positive
    moq: Positive
    lead_days: Days = 14
    quality_note: str = Field(default="", max_length=500)

    @property
    def review_note(self) -> str:
        suffix = f"来自选品寻源（{self.platform}），待合规审核"
        if not self.quality_note:
            return suffix
        marked = f"{self.quality_note} · {suffix}"
        return marked if len(marked) <= 500 else self.quality_note

    @model_validator(mode="after")
    def check_offer(self) -> Self:
        if (
            self.supplier_code in {".", ".."}
            or not analyze_privacy(self.review_note).original_export_allowed
        ):
            raise ValueError("Invalid supplier")
        return self


class ResearchHandoffRequest(_Input):
    idempotency_key: Text
    store_name: Text = "default"
    sku: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    product_name: Text
    marketplace: Literal["US", "UK", "DE", "JP", "CA"] = "US"
    source_kind: Literal["full_pipeline", "profit_estimate", "supplier_sourcing"] = "full_pipeline"
    source_record_id: str | None = Field(default=None, max_length=128)
    cost_currency: Currency = "CNY"
    cost_cents: Positive
    budget_currency: Currency = "CNY"
    budget_cents: Positive
    unit_profit_cents: StrictInt | None = Field(default=None, ge=-(10**9), le=10**9)
    gross_margin_rate: Decimal | None = Field(default=None, ge=0, le=1)
    daily_sales: Decimal = Field(
        default=Decimal("1"), ge=0, le=1000000, max_digits=15, decimal_places=6
    )
    lead_days: Days = 14
    safety_days: StrictInt = Field(default=14, ge=0, le=3650)
    moq: Positive = 100
    carton: Positive = 10
    notes: str = Field(default="", max_length=500)
    suppliers: list[HandoffSupplierInput] = Field(default_factory=list, max_length=20)

    @field_validator("gross_margin_rate", mode="before")
    @classmethod
    def precise(cls, value: object) -> object:
        if isinstance(value, float):
            raise ValueError("Use decimal text")
        return value

    @model_validator(mode="after")
    def unique_codes(self) -> Self:
        if len({q.supplier_code for q in self.suppliers}) != len(self.suppliers):
            raise ValueError("Duplicate supplier")
        return self

    def fingerprint(self, owner: str) -> str:
        data = json.dumps(
            [owner, self.model_dump(mode="json")], sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(data.encode()).hexdigest()


class ResearchHandoffResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    handoff_id: str = Field(default_factory=lambda: uuid4().hex)
    idempotency_key: str
    idempotent_replay: bool = False
    store_name: str
    sku: str
    product_name: str
    stock_source: str
    imported_supplier_codes: tuple[str, ...]
    pending_compliance_count: int
    compliance_status: Literal["pending"] = "pending"
    message: str = "已立项，导入的供应商需通过合规审核后方可下单"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
