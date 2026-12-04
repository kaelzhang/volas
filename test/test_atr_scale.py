import math
import sys

import pytest

from test.test_recursive_ratio_decay import assert_all_paths


@pytest.mark.parametrize(
    ('directive', 'row', 'expected'),
    [
        ('atr:5', 29, 0.0),
        ('keltner.upper:5,5,2', 29, sys.float_info.min),
        ('keltner.lower:5,5,2', 29, sys.float_info.min),
        ('supertrend:5,3', 29, sys.float_info.min),
        ('supertrend.direction:5,3', 30, 1.0),
    ],
)
def test_wilder_decay_at_the_bottom_of_the_price_range(directive, row, expected):
    base = sys.float_info.min
    quantum = math.ulp(0.0)
    close = [base] * 30 + [base + 3 * quantum]
    high = close.copy()
    high[1] += 50 * quantum
    # By row 29, the seed of 10 quanta has decayed below half a quantum.
    assert_all_paths(
        {'close': close, 'high': high, 'low': close},
        directive,
        {row: expected},
        splits=(6, 29),
        exact_bits=True,
    )


@pytest.mark.parametrize(('band', 'sign'), [('upper', 1.0), ('lower', -1.0)])
def test_keltner_applies_its_multiplier_to_an_underflowing_seed(band, sign):
    base = sys.float_info.min
    quantum = math.ulp(0.0)
    close = [base] * 7
    high = close.copy()
    high[1] += 2 * quantum
    width = math.ldexp(math.ldexp(1.0, -573) / 5.0 * 1e300, -500)
    assert_all_paths(
        {'close': close, 'high': high, 'low': close},
        f'keltner.{band}:5,5,1e300',
        {5: sign * width},
        splits=(5, 6),
        exact_bits=True,
    )
