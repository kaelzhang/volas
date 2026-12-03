"""Purpose-built regressions for skew third-moment cancellation and wide recovery."""

from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np
import pytest

from volas import DataFrame


def _exact_skew(values):
    """Exact Fisher-Pearson sample skewness from Fraction moments."""
    n = len(values)
    xs = [Fraction(v) for v in values]
    mean = sum(xs) / n
    diffs = [x - mean for x in xs]
    m2 = sum(d * d for d in diffs) / n
    m3 = sum(d * d * d for d in diffs) / n
    with localcontext() as ctx:
        ctx.prec = 100
        d_m2 = Decimal(m2.numerator) / Decimal(m2.denominator)
        d_m3 = Decimal(m3.numerator) / Decimal(m3.denominator)
        return float((Decimal(n * (n - 1)).sqrt() / Decimal(n - 2)) * d_m3 / (d_m2 * d_m2.sqrt()))


def _bits(value):
    return int(np.float64(value).view(np.uint64))


@pytest.mark.parametrize('eps', [1e-15, 1e-16, 1e-20, 1e-100])
def test_skew_ordinary_cancellation_matches_fraction_across_entries(eps):
    """[1, -1, eps] and its 300-row counterpart cancel in rounded deviations; every entry recovers."""
    xs3 = [1.0, -1.0, eps]
    expected3 = _exact_skew(xs3)
    df3 = DataFrame({'close': xs3})
    s3 = df3['close']
    padded3 = DataFrame({'close': [float('nan')] * 297 + xs3})['close']

    results3 = {
        'series': s3.skew(),
        'frame_axis0': df3.skew()['close'],
        'frame_axis_none': df3.skew(axis=None),
        'rolling_3': s3.rolling(3).skew().iloc[-1],
        'expanding_3': s3.expanding(min_periods=3).skew().iloc[-1],
        'rolling_frame_3': df3.rolling(3).skew()['close'].iloc[-1],
        'expanding_frame_3': df3.expanding(min_periods=3).skew()['close'].iloc[-1],
        'rolling_300_3pres': padded3.rolling(300, min_periods=3).skew().iloc[-1],
        'directive_exec_3': df3.exec('skew:3').tolist()[-1],
        'directive_cached_3': df3['skew:3'].iloc[-1],
    }
    ref_bits3 = _bits(results3['rolling_300_3pres'])
    for name, got in results3.items():
        assert got == pytest.approx(expected3, rel=1e-14, abs=0), f'n=3 eps={eps} {name}: {got:e} vs {expected3:e}'
        assert _bits(got) == ref_bits3, f'n=3 eps={eps} {name}: {got:e} != sliding'

    xs300 = [1.0, -1.0] * 149 + [eps, 0.0]
    expected300 = _exact_skew(xs300)
    df300 = DataFrame({'close': xs300})
    s300 = df300['close']
    results300 = {
        'series': s300.skew(),
        'frame_axis0': df300.skew()['close'],
        'rolling_300': s300.rolling(300).skew().iloc[-1],
        'expanding_300': s300.expanding(min_periods=3).skew().iloc[-1],
        'directive_exec_300': df300.exec('skew:300').tolist()[-1],
    }
    ref_bits300 = _bits(results300['rolling_300'])
    for name, got in results300.items():
        assert got == pytest.approx(expected300, rel=1e-14, abs=0), f'n=300 eps={eps} {name}: {got:e} vs {expected300:e}'
        assert _bits(got) == ref_bits300, f'n=300 eps={eps} {name}: {got:e} != sliding'


def test_expanding_skew_is_invariant_across_direct_rows_nan_boundary():
    """A trailing NaN crossing DIRECT_ROWS=256 leaves the sample unchanged and must keep the exact skew."""
    arr = [float('nan')] * 253 + [1.0, -1.0, 1e-16, float('nan')]
    expected = _exact_skew([1.0, -1.0, 1e-16])
    df = DataFrame({'close': arr})
    series_exp = df['close'].expanding(min_periods=3).skew().to_list()
    frame_exp = df.expanding(min_periods=3).skew()['close'].to_list()
    for exp in (series_exp, frame_exp):
        assert _bits(exp[255]) == _bits(exp[256])
        assert exp[255] == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize(
    'xs',
    [
        [-1e308, 1e308, 1e200],
        [-1e308, 1e308, 1e-10],
        [1e100, -1e100, 1e-10],
    ],
)
def test_skew_extreme_magnitudes_recover_through_cancellation(xs):
    """Extreme opposite terms with a tiny third value must not collapse to 0 in whole-column or short windows."""
    expected = _exact_skew(xs)
    df = DataFrame({'close': xs})
    s = df['close']
    padded = DataFrame({'close': [float('nan')] * 297 + xs})['close']
    results = {
        'series': s.skew(),
        'frame_axis0': df.skew()['close'],
        'frame_axis_none': df.skew(axis=None),
        'rolling_3': s.rolling(3).skew().iloc[-1],
        'expanding_3': s.expanding(min_periods=3).skew().iloc[-1],
        'rolling_frame_3': df.rolling(3).skew()['close'].iloc[-1],
        'expanding_frame_3': df.expanding(min_periods=3).skew()['close'].iloc[-1],
        'rolling_300_3pres': padded.rolling(300, min_periods=3).skew().iloc[-1],
        'directive_exec_3': df.exec('skew:3').tolist()[-1],
    }
    ref_bits = _bits(results['rolling_300_3pres'])
    for name, got in results.items():
        assert math.isfinite(got) and got != 0.0, f'{xs} {name}: {got}'
        assert got == pytest.approx(expected, rel=1e-14, abs=0), f'{xs} {name}: {got:e} vs {expected:e}'
        assert _bits(got) == ref_bits, f'{xs} {name}: {got:e} != sliding'
