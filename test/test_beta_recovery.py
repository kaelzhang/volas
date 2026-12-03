"""BETA reads the same recoverable return window through every calculation path."""

from fractions import Fraction
import math
import pickle

import numpy as np
import pytest

from volas import DataFrame


def _beta(x, y, *, rounded_returns):
    if any(not math.isfinite(v) for v in (*x, *y)):
        return math.nan

    def returns(prices):
        if rounded_returns:
            return [Fraction((b - a) / a) if a else Fraction(0) for a, b in zip(prices, prices[1:])]
        prices = list(map(Fraction, prices))
        return [(b - a) / a if a else Fraction(0) for a, b in zip(prices, prices[1:])]

    rx, ry = returns(x), returns(y)
    dx = [r - sum(rx) / len(rx) for r in rx]
    xx = sum(d * d for d in dx)
    return float(sum(d * r for d, r in zip(dx, ry)) / xx) if xx else 0.0


def _read_beta(x, y, period, path):
    cmd = f'beta:{period}@x,y'
    cols = {'x': x, 'y': y}
    if path == 'batch':
        return DataFrame(cols).exec(cmd)[-1]
    if path == 'cache':
        return DataFrame(cols)[cmd].to_numpy()[-1]
    if path == 'slice':
        full = DataFrame(cols)
        full[cmd]
        return full.iloc[-period - 1:][cmd].to_numpy()[-1]
    if path == 'fresh-window':
        return DataFrame({k: v[-period - 1:] for k, v in cols.items()}).exec(cmd)[-1]

    if path == 'windowed':
        frame = DataFrame({k: v[:1] for k, v in cols.items()}, window=1, max_lookback=[cmd])
        frame[cmd]
        for row in range(1, len(x) - 1):
            frame.append(DataFrame({k: v[row:row + 1] for k, v in cols.items()}, index=[row]))
            frame.fulfill()
    else:
        frame = DataFrame({k: v[:-1] for k, v in cols.items()})
        frame[cmd]
    if path == 'slice-pickle-append':
        frame = frame.iloc[-period:]
    if path in {'pickle-append', 'slice-pickle-append'}:
        frame = pickle.loads(pickle.dumps(frame))
    frame.append(DataFrame({k: v[-1:] for k, v in cols.items()}, index=[len(x) - 1]))
    return frame[cmd].to_numpy()[-1]


PATHS = ['batch', 'cache', 'append', 'pickle-append', 'slice', 'slice-pickle-append', 'fresh-window', 'windowed']


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('exponent,factor', [(600, 1), (600, 2), (600, -1), (600, 0), (511, 1), (512, 1)])
def test_beta_recovers_overflowing_returns_from_finite_prices(exponent, factor, path):
    a, b = 2.0 ** -exponent, 2.0 ** exponent
    x = [a, b, a]
    y = {1: x, 2: [a, 2 * b, a], -1: [b, a, b], 0: [1., 2., 4.]}[factor]
    assert _read_beta(x, y, 2, path) == _beta(x, y, rounded_returns=False) == factor


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('start', range(4))
def test_beta_recovers_cancelled_cross_moment_independent_of_history(start, path):
    big = 2.0 ** 53
    x = [-big, big - 1, 0., 0., -big, 0., big, big / 2, 1.][start:]
    y = [big, 0., big / 2, big / 2, 1., 1., big + 2, 1., big + 2][start:]
    expected = _beta(x[-6:], y[-6:], rounded_returns=True)
    assert expected == 0.7000000000000004
    assert _read_beta(x, y, 5, path) == expected


big = 2.0 ** 53
half = big / 2


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('period,x,y', [
    pytest.param(5,
        [half + 1, big, 3.0, 1000000000000001.0, 0.5, 0.0, half + 1, big, big, big + 2, big + 2, 0.0],
        [0.5, big + 2, 0.5, big + 2, 1.0, 1000000000000001.0, 1.0, 0.0, half + 1, 0.0, 3.0, 0.0],
        id='window-213'),
    pytest.param(3,
        [0.0, 3.0, big + 2, big + 2, half + 1, 0.0, 1.0],
        [3.0, big + 2, 0.0, 0.5, big + 2, big, half + 1],
        id='window-607'),
    pytest.param(3,
        [big, big + 2, big, 0.0, 0.5, 0.0, 1000000000000001.0, 0.5, half + 1, 0.5],
        [1.0, 1000000000000001.0, big + 2, 0.0, big + 2, big, big + 2, 0.5, 0.5, 1.0],
        id='window-742'),
    pytest.param(3,
        [0.0, big + 2, 0.0, big, big + 2, 1.0, 1.0, big + 2, big, half + 1],
        [1.0, 1000000000000001.0, 0.5, 1000000000000001.0, 0.5, 3.0, big + 2, half + 1, 0.0, 1000000000000001.0],
        id='window-2165'),
    pytest.param(7,
        [0.0, 1.0, half + 1, half + 1, half + 1, 1000000000000001.0, 1000000000000001.0, 0.0, 3.0, big + 2],
        [big, big + 2, 0.5, big, 0.0, 1000000000000001.0, big, 0.0, 3.0, big],
        id='window-2296'),
    pytest.param(3,
        [big + 2, big, big + 2, 1.0, big + 2],
        [0.5, half + 1, big + 2, 0.5, 0.5],
        id='window-2432'),
    pytest.param(3,
        [0.0, 1.0, 0.0, 0.0, 1000000000000001.0, 1.0, 1.0, 0.5, 0.0],
        [1.0, 1.0, big, 0.0, 0.0, big, 3.0, big, 1.0],
        id='window-2795'),
    pytest.param(3,
        [1000000000000001.0, 0.0, 1000000000000001.0, 1000000000000001.0, big + 2, 0.5, 0.0, 0.5, half + 1, 0.5, big, 3.0],
        [3.0, 1000000000000001.0, 1000000000000001.0, 0.0, 0.5, 0.0, 1.0, 0.5, big + 2, big + 2, half + 1, 0.0],
        id='window-2949'),
])
def test_beta_recovers_the_searched_cancellation_windows(period, x, y, path):
    reference = _beta(x[-period - 1:], y[-period - 1:], rounded_returns=True)
    actual = _read_beta(x, y, period, path)
    assert np.float64(actual).view('u8') == np.float64(reference).view('u8')


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_beta_recovery_keeps_missing_prices_local(bad):
    a, b = 2.0 ** -600, 2.0 ** 600
    x = [a, b, a, bad, a, b, a, 0., 1., 1.]
    frame = DataFrame({'x': x, 'y': x})
    actual = frame.exec('beta:2@x,y')
    # Rows 2 and 6 need wider returns. In row 7 the two representable returns
    # both round to -1, giving the ordinary zero-variance result.
    expected = [math.nan] * 2 + [
        _beta(x[i - 2:i + 1], x[i - 2:i + 1], rounded_returns=i not in {2, 6})
        for i in range(2, len(x))
    ]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('path', ['batch', 'cache', 'append', 'pickle-append', 'windowed'])
@pytest.mark.parametrize('indicator,close_magnitudes', [
    ('coppock:3,2,1', False), ('kst', False), ('kst', True),
])
def test_return_smoothers_recover_before_rounding_overflowing_roc(indicator, path, close_magnitudes):
    tiny = 2.0 ** -1018
    if indicator == 'kst':
        prices = [1.] * 45
        if close_magnitudes:
            a, next_a, b = _opposite_return_bases(close_magnitudes)
            prices[34], prices[29], prices[24], prices[44] = a, a, -next_a, b
        else:
            prices[14] = tiny
        legs = [(10, 10, 1), (15, 10, 2), (20, 10, 3), (30, 15, 4)]
    else:
        prices = [1., tiny, 1., 1., 1.]
        legs = [(1, 3, 1), (2, 3, 1)]
    end = len(prices)
    exact = Fraction(0)
    for lag, width, multiplier in legs:
        weights = list(range(1, width + 1)) if indicator.startswith('coppock') else [1] * width
        for row, weight in zip(range(end - width, end), weights):
            roc = 100 * (Fraction(prices[row]) / Fraction(prices[row - lag]) - 1)
            exact += roc * weight * multiplier / sum(weights)

    if path == 'batch':
        actual = DataFrame({'close': prices}).exec(indicator)[-1]
    elif path == 'cache':
        actual = DataFrame({'close': prices})[indicator].to_numpy()[-1]
    else:
        window = {'window': 1, 'max_lookback': [indicator]} if path == 'windowed' else {}
        frame = DataFrame({'close': prices[:-1]}, **window)
        frame[indicator]
        if path == 'pickle-append':
            frame = pickle.loads(pickle.dumps(frame))
        frame.append(DataFrame({'close': prices[-1:]}, index=[end - 1]))
        actual = frame[indicator].to_numpy()[-1]
    assert actual == float(exact)


def test_beta_overflow_recovery_feeds_the_recursive_period_bank():
    a, b = 2.0 ** -600, 2.0 ** 600
    prices = [a, b] * 8
    periods = [2., 3., 4., 4.] * 4
    beta = 'beta:2@x,y'
    mavp = f'mavp:2,4,1@({beta}),p'
    cols = {'x': prices, 'y': prices, 'p': periods}
    expected = DataFrame({'returns': [math.nan, math.nan] + [1.] * 14, 'p': periods}).exec(
        'mavp:2,4,1@returns,p',
    )
    np.testing.assert_array_equal(DataFrame(cols).exec(mavp), expected)
    live = DataFrame({k: v[:5] for k, v in cols.items()}, window=2, max_lookback=[mavp])
    live[mavp]
    for row in range(5, len(prices)):
        live = pickle.loads(pickle.dumps(live))
        live.append(DataFrame({k: v[row:row + 1] for k, v in cols.items()}, index=[row]))
        np.testing.assert_array_equal(live[mavp].to_numpy(), expected[row - 1:row + 1])


@pytest.mark.parametrize('path', ['batch', 'cache', 'append', 'pickle-append', 'windowed'])
@pytest.mark.parametrize('case', ['overflow', 'cancellation', 'zero-denominator'])
def test_relative_vigor_signal_recovers_an_overflowing_internal_ratio(path, case):
    cmd = 'relative_vigor.signal:1'
    if case == 'cancellation':
        a, next_a, b = _opposite_return_bases(True)
        step = 2.0 ** -515
        high = [0.5 * step] + [0.25 * step] * 5 + [(0.5 + 2.0 ** -52) * step]
        prices = [b] + [0.] * 5 + [-b]
        expected = float((Fraction(b) / Fraction(a) - Fraction(b) / Fraction(next_a)) / 6)
    elif case == 'zero-denominator':
        high, prices, expected = [0.] * 7, [2.0 ** 510] * 7, math.inf
    else:
        width = 2.0 ** -1022
        high, prices = [width] * 7, [0.] * 6 + [64.]
        expected = float(Fraction(64) / (36 * Fraction(width)))
    cols = {'open': [0.] * 7, 'high': high, 'low': [0.] * 7, 'close': prices}
    if path == 'batch':
        actual = DataFrame(cols).exec(cmd)[-1]
    elif path == 'cache':
        actual = DataFrame(cols)[cmd].to_numpy()[-1]
    else:
        window = {'window': 1, 'max_lookback': [cmd]} if path == 'windowed' else {}
        frame = DataFrame({k: v[:-1] for k, v in cols.items()}, **window)
        frame[cmd]
        if path == 'pickle-append':
            frame = pickle.loads(pickle.dumps(frame))
        frame.append(DataFrame({k: v[-1:] for k, v in cols.items()}, index=[6]))
        actual = frame[cmd].to_numpy()[-1]
    assert actual == expected


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('close_magnitudes', [False, True])
def test_beta_keeps_low_return_terms_after_opposite_overflows_cancel(path, close_magnitudes):
    a, next_a, b = _opposite_return_bases(close_magnitudes)
    x, y = [1., 2., 2., 4., 4.], [a, b, -next_a, b, a]
    exact = _beta(x, y, rounded_returns=False)
    assert math.isfinite(exact) and (exact > 0.0 if close_magnitudes else exact == 0.0)
    assert _read_beta(x, y, 4, path) == exact


def _opposite_return_bases(close_magnitudes):
    if close_magnitudes:
        step = 2.0 ** -515
        return 1.75 * step, math.nextafter(1.75, math.inf) * step, 2.0 ** 510
    return 2.0 ** -600, 2.0 ** -600, 2.0 ** 600


@pytest.mark.parametrize('path', ['batch', 'cache', 'append', 'pickle-append', 'windowed'])
@pytest.mark.parametrize('close_magnitudes', [False, True])
def test_coppock_keeps_low_roc_terms_after_opposite_overflows_cancel(path, close_magnitudes):
    a, next_a, b = _opposite_return_bases(close_magnitudes)
    prices = [a, -next_a, b]
    directive = 'coppock:1,2,1'
    expected = float(sum(100 * (Fraction(b) / Fraction(prior) - 1) for prior in prices[:-1]))
    if path == 'batch':
        actual = DataFrame({'close': prices}).exec(directive)[-1]
    elif path == 'cache':
        actual = DataFrame({'close': prices})[directive].to_numpy()[-1]
    else:
        window = {'window': 1, 'max_lookback': [directive]} if path == 'windowed' else {}
        frame = DataFrame({'close': prices[:-1]}, **window)
        frame[directive]
        if path == 'pickle-append':
            frame = pickle.loads(pickle.dumps(frame))
        frame.append(DataFrame({'close': prices[-1:]}, index=[len(prices) - 1]))
        actual = frame[directive].to_numpy()[-1]
    assert math.isfinite(expected) and (expected > 0.0 if close_magnitudes else expected == -200.0)
    assert actual == expected


def test_beta_cancellation_bound_depends_on_the_current_window():
    x = [1., 1.25, 2., 2.5, 3., 4., 5.5]
    y = [1., 1., 2.0 ** 60, 1., 1.5, 3., 2.5]
    expected = _read_beta(x, y, 3, 'fresh-window')
    for path in PATHS:
        value = _read_beta(x, y, 3, path)
        assert np.float64(value).view('u8') == np.float64(expected).view('u8')
