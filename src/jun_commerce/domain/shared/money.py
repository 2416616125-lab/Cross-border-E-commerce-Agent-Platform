from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from functools import total_ordering


class InvalidMoneyError(ValueError): ...


class CurrencyMismatchError(ValueError): ...


def _decimal(value: Decimal | int) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise TypeError("expected Decimal or int")
    result = Decimal(value)
    if not result.is_finite():
        raise InvalidMoneyError("non-finite value")
    return result


def _product(a: Decimal, b: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, len(a.as_tuple().digits) + len(b.as_tuple().digits))
        return a * b


@total_ordering
@dataclass(frozen=True)
class Money:
    cents: int
    currency: str

    def __post_init__(self) -> None:
        if isinstance(self.cents, bool) or not isinstance(self.cents, int):
            raise TypeError("expected integer cents")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise InvalidMoneyError("currency required")
        object.__setattr__(self, "currency", self.currency.strip().upper())

    @classmethod
    def from_cents(cls, cents: int, currency: str) -> Money:
        return cls(cents, currency)

    @classmethod
    def from_decimal(cls, amount: Decimal, currency: str, rounding: str = ROUND_HALF_UP) -> Money:
        if not isinstance(amount, Decimal):
            raise TypeError("expected Decimal")
        cents = _product(_decimal(amount), Decimal(100))
        return cls(int(cents.to_integral_value(rounding=rounding)), currency)

    @classmethod
    def from_str(cls, amount: str, currency: str) -> Money:
        if not isinstance(amount, str):
            raise TypeError("expected str")
        try:
            return cls.from_decimal(Decimal(amount), currency)
        except InvalidOperation as exc:
            raise InvalidMoneyError("invalid decimal amount") from exc

    @property
    def amount_decimal(self) -> Decimal:
        return _product(Decimal(self.cents), Decimal("0.01"))

    def to_display_str(self) -> str:
        return f"{self.amount_decimal:.2f}"

    def _same_currency(self, other: Money) -> None:
        if self.currency != other.currency:
            raise CurrencyMismatchError(f"{self.currency} != {other.currency}")

    def __add__(self, other: Money) -> Money:
        self._same_currency(other)
        return Money(self.cents + other.cents, self.currency)

    def __sub__(self, other: Money) -> Money:
        return self + (-other)

    def __neg__(self) -> Money:
        return Money(-self.cents, self.currency)

    def __abs__(self) -> Money:
        return Money(abs(self.cents), self.currency)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        self._same_currency(other)
        return self.cents == other.cents

    def __lt__(self, other: Money) -> bool:
        self._same_currency(other)
        return self.cents < other.cents

    def multiply(self, factor: Decimal | int) -> Money:
        value = _product(Decimal(self.cents), _decimal(factor))
        return Money(int(value.to_integral_value(rounding=ROUND_HALF_UP)), self.currency)


def safe_ratio(numerator: Decimal | int, denominator: Decimal | int) -> Decimal | None:
    a, b = _decimal(numerator), _decimal(denominator)
    if not b:
        return None
    with localcontext() as ctx:
        ctx.prec = max(28, ctx.prec, len(a.as_tuple().digits) + len(b.as_tuple().digits) + 4)
        return a / b


def format_percentage(ratio: Decimal | None, places: int = 2) -> str | None:
    if ratio is None:
        return None
    if places < 0:
        raise ValueError("negative places")
    percent = _product(_decimal(ratio), Decimal(100))
    with localcontext() as ctx:
        ctx.rounding = ROUND_HALF_UP
        return f"{percent:.{places}f}%"
