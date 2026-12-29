from datetime import date
from decimal import ROUND_DOWN, Decimal, localcontext
from operator import add, eq, ge, lt, sub
from unittest import TestCase

from jun_commerce.domain.shared import (
    CrossModuleKey,
    CurrencyMismatchError,
    ExchangeRate,
    InvalidExchangeRateError,
    InvalidMoneyError,
    MissingExchangeRateError,
    Money,
    MultiCurrencyConverter,
    USDToCNYConverter,
    format_percentage,
    safe_ratio,
)

DAY = date(2026, 1, 1)


class MoneyTests(TestCase):
    def test_precision(self) -> None:
        a = Money.from_str("0.1", " usd ")
        b = Money.from_cents(20, "USD")
        self.assertEqual((a + b).to_display_str(), "0.30")
        self.assertEqual(a - b, -a)
        self.assertEqual(abs(-a), a)
        self.assertLess(a, b)
        self.assertEqual(a.multiply(2), b)
        self.assertEqual(a.multiply(Decimal("-0.15")).cents, -2)
        self.assertEqual(Money.from_str("1.005", "USD").cents, 101)
        self.assertEqual(Money.from_decimal(Decimal("1.005"), "USD", ROUND_DOWN).cents, 100)
        with localcontext() as ctx:
            ctx.prec = 3
            self.assertEqual(Money(123456, "USD").amount_decimal, Decimal("1234.56"))

    def test_invalid_inputs(self) -> None:
        for bad in (True, 1.2):
            for factory in (Money, Money.from_cents, Money.from_decimal, Money.from_str):
                with self.assertRaises(TypeError):
                    factory(bad, "USD")
            with self.assertRaises(TypeError):
                Money(1, "USD").multiply(bad)
            with self.assertRaises(TypeError):
                safe_ratio(bad, 0)
            with self.assertRaises(TypeError):
                safe_ratio(1, bad)
        for value in ("NaN", "Infinity", "oops"):
            with self.assertRaises(InvalidMoneyError):
                Money.from_str(value, "USD")
        with self.assertRaises(InvalidMoneyError):
            Money(0, " ")
        for op in (add, sub, lt, eq, ge):
            with self.assertRaises(CurrencyMismatchError):
                op(Money(1, "USD"), Money(1, "CNY"))

    def test_threshold(self) -> None:
        self.assertIsNone(safe_ratio(3, 0))
        self.assertIsNone(format_percentage(None))
        ratio = safe_ratio(24995, 100000)
        self.assertEqual(format_percentage(ratio), "25.00%")
        self.assertLess(ratio, Decimal("0.25"))
        self.assertEqual(format_percentage(ratio, 3), "24.995%")

    def test_missing_fx(self) -> None:
        for args in [(None, DAY, "bank"), (7, None, "bank"), (7, DAY, None), (7, DAY, " ")]:
            with self.assertRaises(MissingExchangeRateError):
                ExchangeRate.create(*args)
        with self.assertRaises(MissingExchangeRateError):
            USDToCNYConverter().cny_to_usd(Money(1, "CNY"), None)

    def test_invalid_fx(self) -> None:
        for rate in (0, -1, "bad", "NaN", "Infinity", True, 7.0):
            with self.assertRaises((InvalidExchangeRateError, TypeError)):
                ExchangeRate.create(rate, DAY, "bank")
        with self.assertRaises(InvalidExchangeRateError):
            ExchangeRate.create(7, DAY, "bank", "CNY", "CNY")
        with self.assertRaises(InvalidExchangeRateError):
            ExchangeRate.create(7, DAY, "bank", "BAD", "USD")
        reverse = ExchangeRate.create(7, DAY, "bank", "CNY", "USD")
        with self.assertRaises(InvalidExchangeRateError):
            USDToCNYConverter().convert(Money(1, "CNY"), reverse)
        with self.assertRaises(CurrencyMismatchError):
            USDToCNYConverter().cny_to_usd(Money(1, "USD"), ExchangeRate.create(7, DAY, "bank"))

    def test_multi_currency(self):
        converter = MultiCurrencyConverter()
        for currency, rate in (("EUR", "8"), ("GBP", "9"), ("JPY", "0.05")):
            fx = ExchangeRate.create(rate, DAY, "bank", currency, "CNY")
            local = Money(100, currency)
            cny = Money.from_str(rate, "CNY")
            self.assertEqual(converter.convert(local, fx), (cny, Decimal(rate)))
            self.assertEqual(converter.convert_to(cny, currency, fx), (local, Decimal(1)))
            self.assertIs(converter.convert_to(local, currency, None)[0], local)
            with self.assertRaises(InvalidExchangeRateError):
                converter.convert_to(cny, "USD", fx)
            with self.assertRaises(MissingExchangeRateError):
                converter.convert_to(local, "CNY", None)

    def test_historical_fx(self) -> None:
        c = USDToCNYConverter()
        cost = Money(140000, "CNY")
        old = ExchangeRate.create(7, DAY, "bank")
        new = ExchangeRate.create("6.5", DAY, "scenario")
        rounded, exact = c.cny_to_usd(cost, new)
        self.assertEqual(rounded, Money(21538, "USD"))
        self.assertEqual(exact, Decimal(1400) / Decimal("6.5"))
        self.assertEqual(c.convert(cost, old), (Money(20000, "USD"), Decimal(200)))
        self.assertEqual(c.usd_to_cny(Money(1, "USD"), new), (Money(7, "CNY"), Decimal(".065")))

    def test_alignment(self) -> None:
        key = CrossModuleKey("a", "s", DAY, "USD", 7)
        key.assert_aligned(key)
        with self.assertRaisesRegex(
            ValueError, "store_id.*sku_key.*as_of.*currency.*attribution_window_days"
        ):
            key.assert_aligned(CrossModuleKey("b", "t", date(2026, 1, 2), "CNY", 14))
