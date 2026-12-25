from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date, datetime
from enum import Enum


class Confidence(str, Enum):  # noqa: UP042
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class StopReason(str, Enum):  # noqa: UP042
    MISSING_SALES = "missing_sales"
    NEGATIVE_INVENTORY = "negative_inventory"
    INVALID_CARTON = "invalid_carton"
    BUDGET_CONFLICT = "budget_conflict"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    NO_COMPLIANT_SUPPLIER = "no_compliant_supplier"
    MISSING_FX = "missing_fx"
    MISSING_FEE_RATE = "missing_fee_rate"
    MISSING_ATTRIBUTION_OR_CURRENCY = "missing_attribution_or_currency"
    SALES_WITHOUT_SPEND_SYNC = "sales_without_spend_sync"
    RULE_CONFLICT = "rule_conflict"
    SAFETY_ESCALATION = "safety_escalation"
    PERMISSION_DENIED = "permission_denied"


@dataclass(frozen=True)
class CrossModuleKey:
    store_id: str
    sku_key: str
    as_of: date
    currency: str
    attribution_window_days: int | None = None

    def assert_aligned(self, other: CrossModuleKey) -> None:
        diff = [f.name for f in fields(self) if getattr(self, f.name) != getattr(other, f.name)]
        if diff:
            raise ValueError("unaligned fields: " + ", ".join(diff))


@dataclass(frozen=True)
class Evidence:
    source: str
    evidence: str
    confidence: Confidence
    updated_at: datetime
    version: str | None = None


@dataclass(frozen=True)
class Citation:
    source: str
    section: str
    quoted_text: str
    version: str | None = None
