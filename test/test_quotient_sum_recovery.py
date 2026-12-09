"""Exact quotient-sum cancellation recovery across all execution paths."""

from fractions import Fraction
import math
import pickle

import numpy as np
import pytest

from volas import DataFrame

B = 2.0 ** 600
D = 2.0 ** -600

PATHS = [
    'batch',
    'cache',
    'append',
    'slice',
    'slice-append',
    'windowed',
    'pickle-append',
    'slice-pickle-append',
    'windowed-pickle-append',
]


def _eval_last(cols, cmd, lookback, path):
    n = len(next(iter(cols.values())))
    if path == 'batch':
        return DataFrame(cols).exec(cmd)[-1]
    if path == 'cache':
        return DataFrame(cols)[cmd].to_numpy()[-1]
    if path == 'slice':
        frame = DataFrame(cols)
        frame[cmd]
        return frame.iloc[-lookback - 1:][cmd].to_numpy()[-1]

    if path in {'windowed', 'windowed-pickle-append'}:
        frame = DataFrame({k: v[:1] for k, v in cols.items()}, window=1, max_lookback=[cmd])
        frame[cmd]
        for row in range(1, n - 1):
            frame.append(DataFrame({k: v[row:row + 1] for k, v in cols.items()}, index=[row]))
            frame.fulfill()
    else:
        frame = DataFrame({k: v[:-1] for k, v in cols.items()})
        frame[cmd]

    if path in {'slice-append', 'slice-pickle-append'}:
        frame = frame.iloc[-lookback:]
    if path in {'pickle-append', 'slice-pickle-append', 'windowed-pickle-append'}:
        frame = pickle.loads(pickle.dumps(frame))
    frame.append(DataFrame({k: v[-1:] for k, v in cols.items()}, index=[n - 1]))
    return frame[cmd].to_numpy()[-1]


def _assert_bits(actual, expected):
    assert np.float64(actual).view('u8') == np.float64(expected).view('u8'), (
        f'{actual!r} != {expected!r}'
    )


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize(('ulps', 'expected'), [(1, -2.0**-53), (3, -3 * 2.0**-53)])
def test_emv_recovers_half_subnormal_distance_with_normal_box(path, ulps, expected):
    normal = 2.0**-1022
    ulp = math.ulp(0.0)
    # The prior midpoint is ulps * ulp / 2, and the current box is normal.
    cols = {'high': [normal + ulps * ulp, 1.0], 'low': [-normal, -1.0],
            'volume': [1.0, 2e8 * normal]}
    _assert_bits(_eval_last(cols, 'emv:1', 1, path), expected)


@pytest.mark.parametrize('path', PATHS)
def test_emv_recovers_distance_that_rounds_up_to_minimum_normal(path):
    normal = 2.0**-1022
    # Half of (2 * normal - ulp(0)) rounds to normal, losing half an ULP.
    cols = {'high': [normal, 1.0], 'low': [math.nextafter(normal, 0.0), -1.0],
            'volume': [1.0, 2e8 * normal]}
    _assert_bits(_eval_last(cols, 'emv:1', 1, path), math.nextafter(-1.0, 0.0))


@pytest.mark.parametrize('path', PATHS)
def test_emv_preserves_half_subnormal_distance_when_overflowing_terms_cancel(path):
    normal = 2.0**-1022
    ulp = math.ulp(0.0)
    # The last two terms have equal boxes and opposite movements of 2**50.
    cols = {'high': [normal + ulp, 1.0, 2.0**50 + 1.0, 1.0],
            'low': [-normal, -1.0, 2.0**50 - 1.0, -1.0],
            'volume': [1.0, 2e8 * normal, 2e8 * normal, 2e8 * normal]}
    _assert_bits(_eval_last(cols, 'emv:3', 3, path), -(2.0**-53) / 3)


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize(('prior', 'current', 'expected'), [
    (math.nextafter(1.0, 0.0), 1.0, float.fromhex('0x1.0000000000001p-53')),
    (-1.5e308, 1e308, -1.6666666666666667),
])
def test_change_subtracts_prices_before_dividing(path, prior, current, expected):
    cols = {'close': [prior, current]}
    _assert_bits(_eval_last(cols, 'change:2', 1, path), expected)
    _assert_bits(_eval_last(cols, 'rocp:1', 1, path), expected)


@pytest.mark.parametrize(('prior', 'current', 'expected'), [
    (2.0, 3.0, 0.5),
    (-2.0, -2.0, 0.0),
    (math.ulp(0.0), 2 * math.ulp(0.0), 1.0),
    (1e-320, 1e308, math.inf),
    (math.inf, 1.0, math.nan),
    (1.0, -math.inf, -math.inf),
    (1.0, math.nan, math.nan),
])
def test_change_and_rocp_agree_for_nonzero_bases(prior, current, expected):
    frame = DataFrame({'close': [prior, current]})
    for command in ('change:2', 'rocp:1'):
        actual = frame.exec(command)[-1]
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            _assert_bits(actual, expected)


@pytest.mark.parametrize('prior', [0.0, -0.0])
def test_change_and_rocp_keep_their_own_zero_base_results(prior):
    frame = DataFrame({'close': [prior, 1.0]})
    assert math.isnan(frame.exec('change:2')[-1])
    _assert_bits(frame.exec('rocp:1')[-1], 0.0)


def _exact_roc(current, prior):
    value = (current / prior - 1.0) * 100.0
    if math.isfinite(value):
        return Fraction(value)
    return Fraction(100) * (Fraction(current) / Fraction(prior) - 1)


def _exact_beta(x, y):
    def returns(prices):
        out = []
        for prev, curr in zip(prices, prices[1:]):
            value = (curr - prev) / prev if prev else 0.0
            if math.isfinite(value):
                out.append(Fraction(value))
            else:
                out.append(Fraction(curr) / Fraction(prev) - 1)
        return out

    rx, ry = returns(x), returns(y)
    mx = sum(rx) / len(rx)
    dx = [r - mx for r in rx]
    xx = sum(d * d for d in dx)
    return float(sum(d * r for d, r in zip(dx, ry)) / xx) if xx else 0.0


@pytest.mark.parametrize('path', PATHS)
def test_beta_exact_cancellation_across_distinct_denominators(path):
    x = [1., 2., 2., 4., 4., 8., 8.]
    y = [3 * D, B, 6 * D, B, -2 * D, B, 3 * D]
    expected = _exact_beta(x, y)
    assert expected == 0.0
    _assert_bits(_eval_last({'x': x, 'y': y}, 'beta:6@x,y', 6, path), expected)


@pytest.mark.parametrize('path', PATHS)
def test_kst_exact_cancellation_across_distinct_denominators(path):
    close = [1.] * 45
    close[25:28] = [3 * D, 6 * D, -2 * D]
    close[35:38] = [B, B, B]
    legs = [(10, 10, 1), (15, 10, 2), (20, 10, 3), (30, 15, 4)]
    total = Fraction(0)
    for lag, width, mult in legs:
        for bar in range(45 - width, 45):
            total += _exact_roc(close[bar], close[bar - lag]) * mult / width
    expected = float(total)
    assert expected == 9.543885808426284e182
    _assert_bits(_eval_last({'close': close}, 'kst', 44, path), expected)


@pytest.mark.parametrize('path', PATHS)
def test_coppock_exact_cancellation_across_distinct_denominators(path):
    close = [3 * D, 12 * D, D, 8 * D, B, B, 0., -B]
    total = Fraction(0)
    for weight, bar in enumerate(range(4, 8), 1):
        for lag in (4, 4):
            total += _exact_roc(close[bar], close[bar - lag]) * weight
    expected = float(total / Fraction(10))
    assert expected == -200.0
    _assert_bits(_eval_last({'close': close}, 'coppock:4,4,4', 7, path), expected)


@pytest.mark.parametrize('path', PATHS)
def test_rvi_signal_exact_cancellation_across_distinct_denominators(path):
    open_ = [0.] * 7
    low = [0.] * 7
    high = [0., 0., 0., 3 * D, 6 * D, -14 * D, 16 * D]
    close = [0., 0., 0., B, -B, -B, 3 * B]
    swma_weights = (1, 2, 2, 1)
    rvis = []
    for row in range(3, 7):
        num = sum(w * (Fraction(close[row - k]) - Fraction(open_[row - k])) for k, w in enumerate(swma_weights))
        den = sum(w * (Fraction(high[row - k]) - Fraction(low[row - k])) for k, w in enumerate(swma_weights))
        rvis.append(num / den)
    expected = float(sum(w * v for w, v in zip(swma_weights, reversed(rvis))) / Fraction(6))
    assert expected == 0.0
    cols = {'open': open_, 'high': high, 'low': low, 'close': close}
    _assert_bits(_eval_last(cols, 'relative_vigor.signal:1', 6, path), expected)


@pytest.mark.parametrize('path', PATHS)
def test_emv_exact_cancellation_across_distinct_denominators(path):
    r = 2.0 ** 550
    high = [r, B + r, 2 * B + r, r]
    low = [0., B, 2 * B, 0.]
    volume = [0., 1e8 * 3 * D * r, 1e8 * 6 * D * r, 1e8 * 4 * D * r]
    total = Fraction(0)
    for i in range(1, 4):
        mid = (Fraction(high[i]) + Fraction(low[i])) / 2
        prev_mid = (Fraction(high[i - 1]) + Fraction(low[i - 1])) / 2
        box = (Fraction(volume[i]) / Fraction(100_000_000)) / (Fraction(high[i]) - Fraction(low[i]))
        total += (mid - prev_mid) / box
    expected = float(total / Fraction(3))
    assert expected == 0.0
    cols = {'high': high, 'low': low, 'volume': volume}
    _assert_bits(_eval_last(cols, 'emv:3', 3, path), expected)


@pytest.mark.parametrize('path', PATHS)
def test_cmf_exact_cancellation_across_distinct_denominators(path):
    high = [3 * D, 6 * D, 2 * D]
    low = [0., 0., 0.]
    close = [B, B, -B]
    volume = [1., 1., 1.]
    flow = sum(
        (2 * Fraction(c) - Fraction(h) - Fraction(l)) / (Fraction(h) - Fraction(l)) * Fraction(v)
        for h, l, c, v in zip(high, low, close, volume)
    )
    expected = float(flow / sum(map(Fraction, volume)))
    assert expected == -1.0
    cols = {'high': high, 'low': low, 'close': close, 'volume': volume}
    _assert_bits(_eval_last(cols, 'cmf:3', 2, path), expected)
