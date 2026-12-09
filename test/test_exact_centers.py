"""Reference statistics formed from the exact values of binary64 observations."""

from decimal import Decimal, localcontext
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


def _fraction_sqrt(value):
    with localcontext() as ctx:
        ctx.prec = 80
        return float((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


def _ewm_reference(kind, x, y, alpha, adjust, bias, ignore_na=False):
    """Exact rational EWM moment over the full sequence (skipping NaN rows)."""
    alpha = Fraction(alpha)
    decay = 1 - alpha
    weights, xs, ys = [], [], []
    for a, b in zip(x, y, strict=True):
        if math.isnan(a) or math.isnan(b):
            if weights and not ignore_na:
                weights = [w * decay for w in weights]
            continue
        if not weights:
            weights = [Fraction(1)]
        else:
            weights = [w * decay for w in weights]
            weights.append(Fraction(1) if adjust else alpha)
            if not adjust:
                total = sum(weights)
                weights = [w / total for w in weights]
        xs.append(Fraction(a))
        ys.append(Fraction(b))
    total = sum(weights)
    mx = sum(w * v for w, v in zip(weights, xs)) / total
    my = sum(w * v for w, v in zip(weights, ys)) / total
    dx = [v - mx for v in xs]
    dy = [v - my for v in ys]
    cov = sum(w * a * b for w, a, b in zip(weights, dx, dy)) / total
    if kind == 'corr':
        vx = sum(w * a * a for w, a in zip(weights, dx)) / total
        vy = sum(w * b * b for w, b in zip(weights, dy)) / total
        return math.copysign(_fraction_sqrt(cov * cov / (vx * vy)), float(cov))
    if not bias:
        denom = total * total - sum(w * w for w in weights)
        cov = cov * total * total / denom
    if kind == 'std':
        return _fraction_sqrt(cov)
    return float(cov)


@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
@pytest.mark.parametrize('bias', [False, True], ids=['unbiased', 'biased'])
@pytest.mark.parametrize('steps', [2, 3], ids=['two_points', 'three_points'])
def test_ewm_moments_use_the_exact_center_of_adjacent_floats(adjust, bias, steps):
    upper = math.nextafter(1., math.inf)
    x = [1., upper, upper][:steps]
    y = [upper, 1., 1.][:steps]
    frame = DataFrame({'x': x, 'y': y})
    ewm_x = frame['x'].ewm(alpha=.5, adjust=adjust)
    ewm_df = frame.ewm(alpha=.5, adjust=adjust)

    expected_var = _ewm_reference('var', x, x, .5, adjust, bias)
    expected_std = _ewm_reference('std', x, x, .5, adjust, bias)
    expected_cov = _ewm_reference('cov', x, y, .5, adjust, bias)

    _assert_moment(ewm_x.var(bias=bias).iloc[-1], expected_var)
    _assert_moment(ewm_x.std(bias=bias).iloc[-1], expected_std)
    _assert_moment(ewm_df.var(bias=bias)['x'].iloc[-1], expected_var)
    _assert_moment(ewm_df.std(bias=bias)['x'].iloc[-1], expected_std)
    _assert_moment(ewm_x.cov(frame['y'], bias=bias).iloc[-1], expected_cov)
    if bias:
        assert ewm_x.corr(frame['y']).iloc[-1] == -1.0


@pytest.mark.parametrize('alpha', [.5, 1. / 3.], ids=['half', 'third'])
@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
@pytest.mark.parametrize('bias', [False, True], ids=['unbiased', 'biased'])
def test_ewm_moments_are_shift_invariant_under_large_offset(alpha, adjust, bias):
    offset = 2.**40
    step = math.ulp(offset)
    dx = [0., step, step, 0., step]
    dy = [step, 0., 0., step, 0.]
    shifted = DataFrame({'x': [offset + v for v in dx], 'y': [offset + v for v in dy]})
    unshifted = DataFrame({'x': dx, 'y': dy})

    for kind in ('var', 'std', 'cov', 'corr'):
        if kind == 'corr' and not bias:
            continue
        ewm_s = shifted['x'].ewm(alpha=alpha, adjust=adjust)
        ewm_u = unshifted['x'].ewm(alpha=alpha, adjust=adjust)
        if kind in ('cov', 'corr'):
            kw = {'bias': bias} if kind == 'cov' else {}
            got = getattr(ewm_s, kind)(shifted['y'], **kw).iloc[-1]
            plain = getattr(ewm_u, kind)(unshifted['y'], **kw).iloc[-1]
            want = _ewm_reference(kind, dx, dy, alpha, adjust, bias)
        else:
            got = getattr(ewm_s, kind)(bias=bias).iloc[-1]
            plain = getattr(ewm_u, kind)(bias=bias).iloc[-1]
            got_df = getattr(shifted.ewm(alpha=alpha, adjust=adjust), kind)(bias=bias)['x'].iloc[-1]
            want = _ewm_reference(kind, dx, dx, alpha, adjust, bias)
            _assert_moment(got_df, want)
        _assert_moment(got, want)
        _assert_moment(got, plain)


@pytest.mark.parametrize('power', [-600, 600], ids=['underflow_band', 'overflow_band'])
@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
def test_ewm_wide_state_preserves_the_exact_center(power, adjust):
    level = math.ldexp(1., power)
    upper = math.nextafter(level, math.inf)
    x = [level, upper, upper]
    y = [upper, level, level]
    frame = DataFrame({'x': x, 'y': y})
    ewm = frame['x'].ewm(alpha=.5, adjust=adjust)
    _assert_moment(ewm.std(bias=False).iloc[-1], _ewm_reference('std', x, x, .5, adjust, False))
    assert ewm.corr(frame['y']).iloc[-1] == -1.0


def test_ewm_native_to_wide_promotion_carries_the_center_residual():
    upper = math.nextafter(1., math.inf)
    gap = [math.nan] * 60
    x = [1., upper, *gap, upper]
    y = [upper, 1., *gap, 1.]
    frame = DataFrame({'x': x, 'y': y}, nan_to_na=True)
    ewm = frame['x'].ewm(alpha=.5, adjust=False, ignore_na=False)
    _assert_moment(ewm.var(bias=True).iloc[-1], _ewm_reference('var', x, x, .5, False, True))
    _assert_moment(ewm.cov(frame['y'], bias=True).iloc[-1], _ewm_reference('cov', x, y, .5, False, True))
    assert ewm.corr(frame['y']).iloc[-1] == -1.0


def test_ewm_anchors_at_new_observation_after_long_gap_with_large_jump():
    x = [1., *([math.nan] * 500), 1e20, 1e20]
    series = DataFrame({'x': x}, nan_to_na=True)['x']
    actual = series.ewm(alpha=.5, adjust=False, ignore_na=False).var(bias=True).iloc[-1]
    want = _ewm_reference('var', x, x, .5, False, True)
    _assert_moment(actual, want)


@pytest.mark.parametrize('alpha', [.25, .5, .75], ids=['quarter', 'half', 'three_quarters'])
@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
@pytest.mark.parametrize('bias', [False, True], ids=['unbiased', 'biased'])
@pytest.mark.parametrize('power', [0, -600, 600], ids=['native', 'small_wide', 'large_wide'])
def test_ewm_mixed_magnitude_retains_center_residual(alpha, adjust, bias, power):
    # Row 1 jumps from 1 to 2^54 so fl(2^54 - 1) drops the small term if
    # deviation is rounded before updating the two-word weighted centre.
    # For adjust=True, the third row hits the rounded exact centre after row 1
    # so weight-division rounding errors of O(2^-54 * 2^54) = O(1) also surface.
    if adjust:
        # Use x0 = 2 (still a half-ULP tie at 2^54 so fl(2^54 - 2) == 2^54)
        # so the dropped x0 and the 1-ULP ratio error do not cancel by chance.
        exact_m1 = (Fraction(1 - Fraction(alpha)) * 2 + Fraction(2**54)) / (2 - Fraction(alpha))
        base_x = [2., 2.**54, float(exact_m1)]
    else:
        base_x = [1., 2.**54, alpha * 2.**54]
    base_y = [0., 0., 4.]
    x = [math.ldexp(v, power) for v in base_x]
    y = [math.ldexp(v, -power) for v in base_y]
    frame = DataFrame({'x': x, 'y': y})

    ewm_x = frame['x'].ewm(alpha=alpha, adjust=adjust)
    ewm_y = frame['y'].ewm(alpha=alpha, adjust=adjust)
    want_cov = _ewm_reference('cov', x, y, alpha, adjust, bias)
    _assert_moment(ewm_x.cov(frame['y'], bias=bias).iloc[-1], want_cov)
    _assert_moment(ewm_y.cov(frame['x'], bias=bias).iloc[-1], want_cov)
    if bias:
        want_corr = _ewm_reference('corr', x, y, alpha, adjust, True)
        _assert_moment(ewm_x.corr(frame['y']).iloc[-1], want_corr)
        _assert_moment(ewm_y.corr(frame['x']).iloc[-1], want_corr)


@pytest.mark.parametrize('bias', [False, True], ids=['unbiased', 'biased'])
def test_ewm_mixed_magnitude_survives_native_to_wide_promotion(bias):
    # 60 missing rows decay the weight past the native floor and promote the
    # state to wide exponents after row 1 has formed a non-zero centre residual.
    gap = [math.nan] * 60
    x = [1., 2.**54, *gap, .5 * 2.**54]
    y = [0., 0., *gap, 4.]
    frame = DataFrame({'x': x, 'y': y}, nan_to_na=True)
    ewm = frame['x'].ewm(alpha=.5, adjust=False, ignore_na=False)
    want_cov = _ewm_reference('cov', x, y, .5, False, bias, ignore_na=False)
    _assert_moment(ewm.cov(frame['y'], bias=bias).iloc[-1], want_cov)
    if bias:
        want_corr = _ewm_reference('corr', x, y, .5, False, True, ignore_na=False)
        _assert_moment(ewm.corr(frame['y']).iloc[-1], want_corr)


@pytest.mark.parametrize('alpha', [1. / 3., .3], ids=['third', 'three_tenths'])
@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
@pytest.mark.parametrize('bias', [False, True], ids=['unbiased', 'biased'])
def test_ewm_mixed_magnitude_keeps_non_dyadic_weight_remainder(alpha, adjust, bias):
    # Non-dyadic alpha makes 1 - alpha inexact in one float64 word and makes
    # the normalisation denominator non-power-of-two; row 2 lands on the
    # rounded centre so any 1-ULP error in decay or ratio shifts dx by O(1).
    a = Fraction(alpha)
    decay = 1 - a
    new = Fraction(1) if adjust else a
    exact_m1 = (decay * 1 + new * Fraction(2**54)) / (decay + new)
    x = [1., 2.**54, float(exact_m1)]
    y = [0., 0., 4.]
    frame = DataFrame({'x': x, 'y': y})
    ewm = frame['x'].ewm(alpha=alpha, adjust=adjust)
    _assert_moment(ewm.cov(frame['y'], bias=bias).iloc[-1], _ewm_reference('cov', x, y, alpha, adjust, bias))
    if bias:
        _assert_moment(ewm.corr(frame['y']).iloc[-1], _ewm_reference('corr', x, y, alpha, adjust, True))
