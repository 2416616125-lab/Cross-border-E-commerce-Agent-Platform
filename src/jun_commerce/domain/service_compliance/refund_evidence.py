"""Refund facts from a trusted source, never from a customer draft or model output."""

from dataclasses import dataclass

from jun_commerce.domain.shared.currencies import CURRENCY_CODES
from jun_commerce.domain.shared.money import Money


def _present(value: str | None) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


@dataclass(frozen=True, slots=True, repr=False)
class RefundEvidence:
    """One store-scoped return. Execution does not prove bank settlement."""

    order_no: str
    return_no: str
    store_name: str
    state: str
    evidence_status: str
    refund_reference: str | None = None
    requested: Money | None = None
    authorized: Money | None = None
    actual: Money | None = None

    def matches(self, *, order_no: str, return_no: str) -> bool:
        return (
            _present(self.store_name)
            and _present(order_no)
            and _present(return_no)
            and self.order_no == order_no
            and self.return_no == return_no
        )

    @property
    def execution_confirmed(self) -> bool:
        """An amount can be hidden by access policy even for a matched receipt."""
        if (
            not self.matches(order_no=self.order_no, return_no=self.return_no)
            or self.state != "refunded"
            or self.evidence_status != "matched"
            or not _present(self.refund_reference)
        ):
            return False
        previous: Money | None = None
        for amount in (self.requested, self.authorized, self.actual):
            if amount is None:
                continue
            if amount.currency not in CURRENCY_CODES or amount.cents <= 0:
                return False
            if previous is not None and (
                previous.currency != amount.currency or previous.cents < amount.cents
            ):
                return False
            previous = amount
        return True

    @property
    def verified_amount(self) -> Money | None:
        """Only the actual disbursement can support a numeric claim."""
        return self.actual if self.execution_confirmed else None
