import math
from fractions import Fraction

import pytest

from test.test_recursive_ratio_decay import assert_all_paths
from volas import DataFrame


def _assert_exact_cci(data, period, split):
    bars = zip(data['high'][-period:], data['low'][-period:], data['close'][-period:], strict=True)
    prices = [sum(map(Fraction, bar)) / 3 for bar in bars]
    mean = sum(prices) / period
    mean_deviation = sum(abs(price - mean) for price in prices) / period
    expected = float((prices[-1] - mean) / (Fraction(0.015) * mean_deviation))
    directive = f'cci:{period}'
    actual = DataFrame(data).exec(directive)[-1]
    assert abs(actual - expected) <= math.ulp(expected), (actual, expected)
    assert_all_paths(data, directive, {}, splits=(split,))


@pytest.mark.parametrize('leading_missing', [False, True])
def test_cci_preserves_fractional_subnormal_typical_prices(leading_missing):
    quantum = math.ulp(0.0)
    base = math.ldexp(1.0, -1022)
    # All three prices are normal. Their exact sums are [20, 22, 28, 24, 20]
    # subnormal quanta, so division by three must keep the fractional quanta.
    high = [2 * base + 2 * units * quantum for units in (10, 11, 14, 12, 10)]
    low = [-base] * len(high)
    if leading_missing:
        high.insert(0, math.nan)
        low.insert(0, math.nan)
    _assert_exact_cci({'high': high, 'low': low, 'close': low}, 5, len(high) - 2)


@pytest.mark.parametrize(('base', 'deviation'), [(1e200, 1e184), (1e-200, 1e-216)])
def test_cci_preserves_near_constant_extreme_prices(base, deviation):
    prices = [base, base + deviation, base + 3 * deviation]
    _assert_exact_cci({'high': prices, 'low': prices, 'close': prices}, 3, 2)
