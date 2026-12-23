from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Protocol

from .money import CurrencyMismatchError, Money, _product, safe_ratio


class MissingExchangeRateError(ValueError): ...


class InvalidExchangeRateError(ValueError): ...


@dataclass(frozen=True)
class ExchangeRate:
    rate: Decimal
    fx_date: date
    fx_source: str
    base_currency: str = "USD"
    quote_currency: str = "CNY"

    def __post_init__(self) -> None:
        if (
            self.rate is None
            or not self.fx_source
            or not self.fx_source.strip()
            or self.fx_date is None
        ):
            raise MissingExchangeRateError("rate, fx_date and fx_source required")
        if not isinstance(self.rate, Decimal) or not self.rate.is_finite() or self.rate <= 0:
            raise InvalidExchangeRateError("expected positive Decimal rate")
        if not isinstance(self.fx_date, date) or (self.base_currency, self.quote_currency) != (
            "USD",
            "CNY",
        ):
            raise InvalidExchangeRateError("expected dated USD/CNY rate")

    @classmethod
    def create(
        cls,
        rate: Decimal | str | int | None,
        fx_date: date | None,
        fx_source: str | None,
        base_currency: str = "USD",
        quote_currency: str = "CNY",
    ) -> ExchangeRate:
        if (
            rate is None
            or fx_date is None
            or not fx_source
            or isinstance(rate, str)
            and not rate.strip()
        ):
            raise MissingExchangeRateError("rate, fx_date and fx_source required")
        if isinstance(rate, bool) or not isinstance(rate, (Decimal, str, int)):
            raise TypeError("invalid rate type")
        try:
            return cls(Decimal(rate), fx_date, fx_source.strip(), base_currency, quote_currency)
        except InvalidOperation as exc:
            raise InvalidExchangeRateError("invalid rate") from exc


class RateConverter(Protocol):
    def convert(self, amount: Money, fx: ExchangeRate | None) -> tuple[Money, Decimal]: ...


class USDToCNYConverter:
    def convert(self, amount: Money, fx: ExchangeRate | None) -> tuple[Money, Decimal]:
        if amount.currency == "USD":
            return self.usd_to_cny(amount, fx)
        return self.cny_to_usd(amount, fx)

    @staticmethod
    def _rate(amount: Money, currency: str, fx: ExchangeRate | None) -> Decimal:
        if fx is None:
            raise MissingExchangeRateError("historical exchange rate required")
        if amount.currency != currency:
            raise CurrencyMismatchError(f"expected {currency}")
        if (fx.base_currency, fx.quote_currency) != ("USD", "CNY"):
            raise InvalidExchangeRateError("expected USD/CNY")
        return fx.rate

    def cny_to_usd(self, amount_cny: Money, fx: ExchangeRate | None) -> tuple[Money, Decimal]:
        rate = self._rate(amount_cny, "CNY", fx)
        exact = safe_ratio(amount_cny.amount_decimal, rate)
        if exact is None:
            raise InvalidExchangeRateError("zero rate")
        return Money.from_decimal(exact, "USD"), exact

    def usd_to_cny(self, amount_usd: Money, fx: ExchangeRate | None) -> tuple[Money, Decimal]:
        rate = self._rate(amount_usd, "USD", fx)
        exact = _product(amount_usd.amount_decimal, rate)
        return Money.from_decimal(exact, "CNY"), exact
