"""Reference statistics formed from the exact values of binary64 observations."""

import math
import pickle
from fractions import Fraction

import numpy as np
import pytest

from test.exact import assert_exact
from volas import DataFrame


def _deviations(values):
    values = list(map(Fraction, values))
    center = sum(values) / len(values)
    return [value - center for value in values]


def _moment(kind, values, other=None):
    x = _deviations(values)
    n = len(x)
    xx = sum(d**2 for d in x)
    if kind == 'var':
        return float(xx / (n - 1))
    if kind == 'std':
        return math.sqrt(float(xx / (n - 1)))
    if kind == 'sem':
        return math.sqrt(float(xx / (n * (n - 1))))
    if kind == 'skew':
        # Keep the square of the standardized moment rational until the root.
        m3 = sum(d**3 for d in x)
        square = n**2 * (n - 1) * m3**2 / ((n - 2)**2 * xx**3)
        return math.copysign(math.sqrt(float(square)), float(m3))
    if kind == 'kurt':
        ratio = n * sum(d**4 for d in x) / xx**2
        return float(((n + 1) * ratio - 3 * (n - 1)) * (n - 1) / ((n - 2) * (n - 3)))
    if kind in ('dev', 'cci'):
        mad = sum(map(abs, x)) / n
        return float(mad if kind == 'dev' else x[-1] / (Fraction(0.015) * mad))
    y = _deviations(other)
    xy = sum(a * b for a, b in zip(x, y, strict=True))
    if kind == 'cov':
        return float(xy / (n - 1))
    yy = sum(d**2 for d in y)
    return math.copysign(math.sqrt(float(xy**2 / (xx * yy))), float(xy))


def _assert_moment(actual, expected):
    assert actual == pytest.approx(expected, rel=8e-15, abs=0)


@pytest.mark.parametrize('kind', ['var', 'std', 'sem', 'skew', 'kurt', 'cov', 'corr'])
@pytest.mark.parametrize('scope', ['series', 'frame', 'rolling', 'expanding'])
def test_moments_use_the_exact_center_of_adjacent_floats(kind, scope):
    n = 4 if kind == 'kurt' else 3
    upper = math.nextafter(1., math.inf)
    for base in (1., 0.):
        x = [base] * (n - 1) + [base + (upper - 1.)]
        y = [base, x[-1], base]
        paired = kind in ('cov', 'corr')
        frame = DataFrame({'x': x, 'y': y if paired else x})
        s = frame['x']
        if scope == 'frame':
            result = getattr(frame, kind)()['x']
            if paired:
                result = result.iloc[1]
        else:
            source = {'series': lambda: s, 'rolling': lambda: s.rolling(n),
                      'expanding': lambda: s.expanding(n)}[scope]()
            result = getattr(source, kind)(*[frame['y']] if paired else [])
            if scope != 'series':
                result = result.iloc[-1]
        _assert_moment(result, _moment(kind, x, y))


@pytest.mark.parametrize('kind,period', [
    ('skew', 3), ('kurt', 4), ('dev', 3), ('cci', 3), ('dev', 257),
])
@pytest.mark.parametrize('path', ['exec', 'cache', 'append', 'batch_append', 'pickle', 'slice', 'window'])
def test_directive_center_survives_batch_and_cache_lifecycle(kind, period, path):
    upper = math.nextafter(1., math.inf)
    prices = ([1.] * (period - 1) + [upper]) * 3
    data = dict.fromkeys(('high', 'low', 'close'), prices)
    directive = f'{kind}:{period}'
    full = DataFrame(data)
    expected = full.exec(directive, dtype='float64').tolist()
    want = _moment(kind, prices[-period:])
    if path == 'exec':
        _assert_moment(expected[-1], want)
        return
    if path == 'cache':
        live = full
    else:
        cut = period + 1
        options = {'window': 2, 'max_lookback': [directive]} if path == 'window' else {}
        live = DataFrame({key: values[:cut] for key, values in data.items()}, **options)
        live[directive]
        if path == 'slice':
            live = live.iloc[1:].iloc[1:]
        if path in ('pickle', 'slice'):
            live = pickle.loads(pickle.dumps(live))
        if path == 'batch_append':
            live.append(DataFrame(dict.fromkeys(data, prices[cut:])))
        else:
            for i in range(cut, len(prices)):
                if path == 'window' and i == cut + period:
                    live = pickle.loads(pickle.dumps(live))
                live.append(dict.fromkeys(data, prices[i]))
        if path == 'window':
            live = pickle.loads(pickle.dumps(live))
    actual = live[directive].to_numpy(dtype='float64')
    _assert_moment(actual[-1], want)
    assert_exact(actual, np.asarray(expected[-len(actual):]))


@pytest.mark.parametrize('kind,power', [
    ('skew', -600), ('kurt', 600), ('dev', 1023), ('dev', -1020),
    ('cci', 1023), ('cci', -1022),
])
def test_exact_center_survives_binary_range_recovery(kind, power):
    period = 4 if kind == 'kurt' else 3
    level = math.ldexp(1., power)
    prices = [level] * (period - 1) + [math.nextafter(level, math.inf)]
    frame = DataFrame(dict.fromkeys(('high', 'low', 'close'), prices))
    actual = frame.exec(f'{kind}:{period}', dtype='float64').tolist()[-1]
    _assert_moment(actual, _moment(kind, prices))


def test_covariance_retains_the_exact_center_without_common_binary_units():
    big, small = 2.**1023, 2.**-70
    high = math.nextafter(1., math.inf)
    x = [big, big, -big, -big, small]
    y = [1., high, high, 1., 1.]
    frame = DataFrame({'x': x, 'y': y})
    _assert_moment(frame['x'].cov(frame['y']), _moment('cov', x, y))


def test_exact_cci_center_feeds_the_period_bank_after_pickle():
    prices = ([1., 1., math.nextafter(1., math.inf)]) * 6
    periods = [2, 3, 4] * 6
    data = dict.fromkeys(('high', 'low', 'close'), prices)
    data['p'] = periods
    directive = 'mavp:2,4,0@(cci:3),p'
    expected = DataFrame(data).exec(directive, dtype='float64').tolist()
    want = sum(_moment('cci', prices[i - 2:i + 1]) for i in range(len(prices) - 4, len(prices))) / 4
    live = DataFrame({name: rows[:10] for name, rows in data.items()})
    live[directive]
    live = pickle.loads(pickle.dumps(live))
    for i in range(10, len(prices)):
        live.append({name: rows[i] for name, rows in data.items()})
    actual = live[directive].to_numpy(dtype='float64')
    _assert_moment(actual[-1], want)
    assert_exact(actual, np.asarray(expected))
