from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Protocol

from .currencies import CURRENCY_CODES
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
        if (
            not isinstance(self.fx_date, date)
            or not isinstance(self.base_currency, str)
            or not isinstance(self.quote_currency, str)
            or self.base_currency not in CURRENCY_CODES
            or self.quote_currency not in CURRENCY_CODES
            or self.base_currency == self.quote_currency
        ):
            raise InvalidExchangeRateError("expected dated rate between distinct currencies")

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


class MultiCurrencyConverter:
    def convert(self, amount: Money, fx: ExchangeRate | None) -> tuple[Money, Decimal]:
        if fx is None:
            raise MissingExchangeRateError("historical exchange rate required")
        target = fx.quote_currency if amount.currency == fx.base_currency else fx.base_currency
        return self.convert_to(amount, target, fx)

    def convert_to(
        self, amount: Money, target_currency: str, fx: ExchangeRate | None
    ) -> tuple[Money, Decimal]:
        if amount.currency == target_currency:
            return amount, amount.amount_decimal
        if fx is None:
            raise MissingExchangeRateError("historical exchange rate required")
        pair = fx.base_currency, fx.quote_currency
        if pair == (amount.currency, target_currency):
            exact = _product(amount.amount_decimal, fx.rate)
        elif pair == (target_currency, amount.currency):
            quotient = safe_ratio(amount.amount_decimal, fx.rate)
            if quotient is None:
                raise InvalidExchangeRateError("zero rate")
            exact = quotient
        else:
            raise InvalidExchangeRateError("exchange rate does not match currency pair")
        return Money.from_decimal(exact, target_currency), exact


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
