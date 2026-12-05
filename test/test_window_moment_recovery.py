"""Exact and scale-invariant reference cases for paired and central moments."""

from decimal import Decimal, localcontext
from fractions import Fraction
import math
import sys

import numpy as np
import pytest

from volas import DataFrame


def test_covariance_recovers_zero_cross_sum_in_every_api():
    a = 2.0**500
    frame = DataFrame({'x': [a, 1., -a, -1., a, -a], 'y': [a, 1., a, -1., -a, -a]})
    x, y = frame['x'], frame['y']
    np.testing.assert_array_equal([
        x.cov(y), x.rolling(6).cov(y).iloc[-1], x.expanding().cov(y).iloc[-1],
        frame.cov()['x'].iloc[1],
    ], [0.4] * 4)


@pytest.mark.parametrize('length', [2, 3])
@pytest.mark.parametrize('power', [520, -480, 600, -600, 1000, -1000])
@pytest.mark.parametrize('kind', ['var', 'std', 'sem', 'directive'])
def test_adjacent_floats_keep_exact_second_moment_after_scaling(length, power, kind):
    base = [1.0, math.nextafter(1.0, math.inf), 1.0][:length]
    degree = 2 if kind == 'var' else 1
    if kind == 'directive':
        ordinary = DataFrame({'x': base}).exec(f'sem:{length}@x').tolist()[-1]
    else:
        ordinary = getattr(DataFrame({'x': base})['x'].rolling(length), kind)().iloc[-1]
    with np.errstate(over='ignore'):
        expected = float(np.ldexp(ordinary, power * degree))
    frame = DataFrame({'x': [math.ldexp(value, power) for value in base]})
    if kind == 'directive':
        actual = [frame.exec(f'sem:{length}@x').tolist()[-1]]
    else:
        actual = [getattr(window, kind)().iloc[-1] for window in
                  (frame['x'].rolling(length), frame['x'].expanding(length))]
    np.testing.assert_array_equal(actual, [expected] * len(actual))


@pytest.mark.parametrize('power', [-1000, -990, -900, -600, -520, 505, 508, 520, 600, 900, 1000])
@pytest.mark.parametrize('kind', [
    'rolling_std', 'expanding_std', 'rolling_sem', 'expanding_sem', 'directive_sem',
    'rolling_var', 'expanding_var', 'rolling_corr', 'expanding_corr',
    'rolling_skew', 'expanding_skew', 'rolling_kurt', 'expanding_kurt',
    'rolling_cov', 'expanding_cov', 'series_cov', 'frame_cov',
    'series_corr', 'frame_corr', 'ewm_var', 'ewm_std', 'ewm_cov', 'ewm_corr',
])
def test_power_of_two_recovery_uses_ordinary_rounding(power, kind):
    rng = np.random.default_rng(1)
    samples = np.stack([level + rng.normal(size=60).cumsum() for level in (100, 50)])
    mode, moment = kind.split('_')

    def calculate(values):
        frame = DataFrame(dict(zip(('x', 'y'), values.tolist())))
        x, y = frame['x'], frame['y']
        if mode == 'directive':
            return np.asarray(frame.exec('sem:5@x').tolist())
        if mode == 'series':
            return np.array([getattr(x, moment)(y)])
        if mode == 'frame':
            return np.array([getattr(frame, moment)()['x'].iloc[1]])
        window = {'rolling': lambda: x.rolling(5), 'expanding': x.expanding,
                  'ewm': lambda: x.ewm(span=5)}[mode]()
        return getattr(window, moment)(*[y] if moment in ('corr', 'cov') else []).to_numpy()

    degree = {'corr': 0, 'skew': 0, 'kurt': 0, 'std': 1, 'sem': 1, 'var': 2, 'cov': 2}[moment]
    with np.errstate(over='ignore', under='ignore'):
        expected = np.ldexp(calculate(samples), power * degree)
    comparable = np.isfinite(expected) & (np.abs(expected) >= sys.float_info.min)
    actual = calculate(np.ldexp(samples, power))
    np.testing.assert_array_equal(actual[comparable].view(np.uint64), expected[comparable].view(np.uint64))


def _weighted_pair(x, y, alpha, adjust):
    alpha = Fraction(alpha)
    decay = 1 - alpha
    weights = [decay**(len(x) - 1)] + [
        (1 if adjust else alpha) * decay**i for i in reversed(range(len(x) - 1))
    ]
    total = sum(weights)
    mx, my = [sum(w * Fraction(v) for w, v in zip(weights, values)) / total for values in (x, y)]
    dx = [Fraction(v) - mx for v in x]
    dy = [Fraction(v) - my for v in y]
    cross = sum(w * a * b for w, a, b in zip(weights, dx, dy))
    vx, vy = [sum(w * v**2 for w, v in zip(weights, values)) for values in (dx, dy)]
    product = vx * vy
    with localcontext() as ctx:
        ctx.prec = 80
        denominator = (Decimal(product.numerator) / Decimal(product.denominator)).sqrt()
        corr = (Decimal(cross.numerator) / Decimal(cross.denominator)) / denominator
    cov = cross * total / (total**2 - sum(w**2 for w in weights))
    return float(cov), float(corr)


@pytest.mark.parametrize('kind', ['cov', 'corr'])
@pytest.mark.parametrize('case,adjust', [
    ('decay', False), ('decay', True), ('decay_cov_only', False),
    ('cancellation', False), ('tiny_update', False), ('guarded_deviation', False),
])
@pytest.mark.parametrize('appended', [False, True])
def test_ewm_preserves_small_means_and_weighted_products(kind, case, adjust, appended):
    big, small = 2.**480, 2.**-380
    if case == 'decay':
        x, y, alpha = [big] + [0.] * 1560, [0.] * 1560 + [big], .5
    elif case == 'decay_cov_only':
        x, y, alpha = [1.] + [0.] * 1080, [0.] * 1080 + [big], .5
    elif case == 'cancellation':
        x, y, alpha = [0., 2 * small, -2 * small + 2.**-431, 0.], [0., 0., 0., small], 2.**-156
    else:
        alpha = 2.**-100 if case == 'guarded_deviation' else 1.3 * 2.**-156
        x, y = [0., small, 0.], [0., 0., small]
    expected = _weighted_pair(x, y, alpha, adjust)[kind == 'corr']
    if appended:
        frame = DataFrame({'x': x[:-1], 'y': y[:-1]})
        getattr(frame['x'].ewm(alpha=alpha, adjust=adjust), kind)(frame['y'])
        frame.append({'x': x[-1], 'y': y[-1]})
    else:
        frame = DataFrame({'x': x, 'y': y})
    actual = getattr(frame['x'].ewm(alpha=alpha, adjust=adjust), kind)(frame['y']).iloc[-1]
    assert actual == pytest.approx(expected, rel=2e-14, abs=0)


@pytest.mark.parametrize('command', ['dev:300', 'mode:300', 'skew:300', 'kurt:300', 'sem:300'])
def test_long_directive_window_is_bit_identical_after_append_and_slice(command):
    values = (100.0 + np.random.default_rng(220).normal(size=705).cumsum()).tolist()
    command += '@x'
    incremental = DataFrame({'x': values[:-1]})
    incremental[command]
    incremental.append({'x': values[-1]})
    full = DataFrame({'x': values})
    fresh_window = DataFrame({'x': values[-300:]})
    expected = np.asarray(full[command].to_list()[-1]).view(np.uint64)
    for frame in (incremental, fresh_window):
        assert np.asarray(frame[command].to_list()[-1]).view(np.uint64) == expected


def test_ewm_keeps_pair_moments_when_one_scale_cannot_hold_a_column():
    frame = DataFrame({'x': [2.**-500, 2.**400, 2.**-450]})
    assert frame['x'].ewm(alpha=.5).corr(frame['x']).to_list()[1:] == [1.0, 1.0]


def test_orthogonal_nonconstant_columns_have_zero_correlation():
    frame = DataFrame({'x': [1., -1., 1., -1.], 'y': [1., 1., -1., -1.]})
    x, y = frame['x'], frame['y']
    assert x.corr(y) == 0.0
    assert frame.corr()['x'].iloc[1] == 0.0
    assert x.rolling(4).corr(y).iloc[-1] == 0.0
    assert x.expanding().corr(y).iloc[-1] == 0.0


def test_whole_column_correlation_retains_a_column_wider_than_binary_scaling():
    big, tiny = 2.**1023, math.ulp(0.)
    x = DataFrame({'x': [big, tiny, -big, -tiny]})['x']
    assert x.corr(x) == 1.0


def _exact_skew_kurt(values):
    n = len(values)
    xs = [Fraction(v) for v in values]
    mean = sum(xs) / n
    diffs = [x - mean for x in xs]
    m2 = sum(d * d for d in diffs) / n
    m3 = sum(d * d * d for d in diffs) / n
    m4 = sum(d * d * d * d for d in diffs) / n
    kurt = ((n + 1) * m4 / (m2 * m2) - 3 * (n - 1)) * (n - 1) / ((n - 2) * (n - 3))
    with localcontext() as ctx:
        ctx.prec = 80
        d_m2 = Decimal(m2.numerator) / Decimal(m2.denominator)
        d_m3 = Decimal(m3.numerator) / Decimal(m3.denominator)
        skew = (Decimal(n * (n - 1)).sqrt() / Decimal(n - 2)) * d_m3 / (d_m2 * d_m2.sqrt())
    return float(skew), float(kurt)


@pytest.mark.parametrize('power', [0, 200, -200, 300, -300, 400, -400, 500, -500, 560, -560])
def test_long_window_higher_moments_preserve_scale_across_exponents(power):
    """Rolling(300), expanding, and kurt:300/skew:300 must be invariant to 2^k scaling."""
    base = [((i * 139) % 223) / 128.0 for i in range(310)]
    ref_df = DataFrame({'close': base})
    ref = (
        ref_df['close'].rolling(300).kurt().iloc[-1],
        ref_df['close'].rolling(300).skew().iloc[-1],
        ref_df['close'].expanding().kurt().iloc[-1],
        ref_df['close'].expanding().skew().iloc[-1],
        ref_df['kurt:300'].iloc[-1],
        ref_df['skew:300'].iloc[-1],
    )
    scaled_df = DataFrame({'close': [math.ldexp(v, power) for v in base]})
    got = (
        scaled_df['close'].rolling(300).kurt().iloc[-1],
        scaled_df['close'].rolling(300).skew().iloc[-1],
        scaled_df['close'].expanding().kurt().iloc[-1],
        scaled_df['close'].expanding().skew().iloc[-1],
        scaled_df['kurt:300'].iloc[-1],
        scaled_df['skew:300'].iloc[-1],
    )
    np.testing.assert_array_equal(
        np.asarray(got, dtype=np.float64).view(np.uint64),
        np.asarray(ref, dtype=np.float64).view(np.uint64),
    )


def test_long_window_higher_moments_match_fraction_reference_on_wide_span():
    """A ±2^500-span 300-row window must never emit NaN and must match exact Fraction math."""
    values = [
        math.ldexp(1.0 + ((i * 29) % 32) / 32.0, ((i * 53) % 1001) - 500) * (1.0 if i % 2 == 0 else -1.0)
        for i in range(310)
    ]
    df = DataFrame({'close': values})
    got_skew = df['close'].rolling(300).skew().iloc[-1]
    got_kurt = df['close'].rolling(300).kurt().iloc[-1]
    dir_skew = df['skew:300'].iloc[-1]
    dir_kurt = df['kurt:300'].iloc[-1]
    ref_skew, ref_kurt = _exact_skew_kurt(values[-300:])
    assert got_skew == pytest.approx(ref_skew, rel=1e-12, abs=1e-12)
    assert got_kurt == pytest.approx(ref_kurt, rel=1e-12, abs=1e-12)
    assert dir_skew == pytest.approx(ref_skew, rel=1e-12, abs=1e-12)
    assert dir_kurt == pytest.approx(ref_kurt, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize('power', [0, 300, -300, 500, -500])
def test_window_256_direct_path_agrees_with_sliding_path(power):
    """The same 256 present rows give matching skew/kurt on direct (w=256) and sliding (w=300) paths."""
    sample = [math.ldexp(((i * 139) % 223) / 128.0, power) for i in range(256)]
    padded = [float('nan')] * 44 + sample
    direct_s = DataFrame({'x': sample})['x']
    sliding_s = DataFrame({'x': padded})['x']
    assert sliding_s.rolling(300, min_periods=256).kurt().iloc[-1] == pytest.approx(
        direct_s.rolling(256).kurt().iloc[-1], rel=1e-12, abs=1e-12
    )
    assert sliding_s.rolling(300, min_periods=256).skew().iloc[-1] == pytest.approx(
        direct_s.rolling(256).skew().iloc[-1], rel=1e-12, abs=1e-12
    )


@pytest.mark.parametrize('append', [False, True])
def test_correl_keeps_exact_self_correlation_in_wide_recovery(append):
    # The squared spread exceeds float64, and the three distinct powers need
    # three sum words. The final window is nonconstant and identical on both sides.
    large, medium, small = (math.ldexp(1.0, e) for e in (600, 480, 360))
    closes = [large, large, medium]
    directive = 'correl:3@close,peer'
    if append:
        frame = DataFrame({'close': closes, 'peer': closes})
        frame[directive]
        frame.append({'close': small, 'peer': small})
    else:
        closes.append(small)
        frame = DataFrame({'close': closes, 'peer': closes})
    assert frame[directive].iloc[-1] == 1.0
