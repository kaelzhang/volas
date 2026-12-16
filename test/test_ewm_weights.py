"""Check EWM at the limits of the float64 weight and result ranges."""

from fractions import Fraction
import math

import numpy as np
import pytest

from volas import NA, DataFrame


def _moments(values, alpha, adjust, bias):
    """Direct weighted sums for each short prefix, with exact weights."""
    alpha = Fraction(alpha)
    decay = 1 - alpha
    weights = [Fraction(1)]
    for n in range(1, len(values) + 1):
        total = sum(weights)
        mean = sum(w * x for w, x in zip(weights, values)) / total
        var = sum(w * (x - mean) ** 2 for w, x in zip(weights, values)) / total
        denominator = total ** 2 - sum(w ** 2 for w in weights)
        if not bias:
            var = var * total ** 2 / denominator if denominator else None
        yield mean, var
        weights = [w * decay / total for w in weights] if not adjust else [w * decay for w in weights]
        weights.append(1 if adjust else alpha)


def _sqrt(value):
    # Scale before taking the root, even when float(value) rounds to zero.
    if value is None:
        return math.nan
    return math.ldexp(math.sqrt(float(value * 2**1400)), -700)


def _check_moment(kind, values, alpha, adjust, bias, other_scale=1):
    series = DataFrame({'x': values, 'y': [-x * other_scale for x in values]})
    x, y = series['x'], series['y']
    window = x.ewm(alpha=alpha, adjust=adjust)
    mean, var = zip(*_moments([Fraction(v) for v in values], alpha, adjust, bias))
    if kind == 'mean':
        result, expected = window.mean(), [float(v) for v in mean]
    elif kind == 'std':
        result, expected = window.std(bias=bias), [_sqrt(v) for v in var]
    elif kind in ('var', 'cov'):
        result = window.var(bias=bias) if kind == 'var' else window.cov(y, bias=bias)
        scale = 1 if kind == 'var' else -other_scale
        expected = [float(scale * v) if v is not None else math.nan for v in var]
    else:
        other, sign = (x, 1.) if kind == 'self_corr' else (y, -1.)
        result, expected = window.corr(other), [math.nan] + [sign] * (len(values) - 1)
    got, expected = result.to_numpy(), np.array(expected)
    np.testing.assert_allclose(got, expected, rtol=2e-15, atol=0)
    zero = expected == 0
    np.testing.assert_array_equal(np.signbit(got[zero]), np.signbit(expected[zero]))


@pytest.mark.parametrize('kind', ['mean', 'var', 'std', 'cov', 'self_corr', 'corr'])
@pytest.mark.parametrize('alpha', [2.**-900, 2.**-1074], ids=['normal', 'subnormal'])
@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
@pytest.mark.parametrize('bias', [False, True], ids=['unbiased', 'biased'])
def test_ewm_tiny_new_weight_preserves_first_and_later_moments(kind, alpha, adjust, bias):
    _check_moment(kind, [0., 2.**-300, -2.**-299], alpha, adjust, bias)


@pytest.mark.parametrize('alpha', [2.**-900, 2.**-1074], ids=['normal', 'subnormal'])
@pytest.mark.parametrize('bias', [False, True], ids=['unbiased', 'biased'])
def test_ewm_tiny_new_weight_preserves_representable_asymmetric_covariance(alpha, bias):
    _check_moment('cov', [0., 2.**-300, -2.**-299], alpha, False, bias, 2**650)


@pytest.mark.parametrize('ignore_na', [False, True])
def test_ewm_tiny_new_weight_accumulates_subnormal_mean(ignore_na):
    values = [0., .5, .5, .25]
    x = DataFrame({'x': [NA, *values[:2], NA, *values[2:]]})['x']
    alpha = 2.**-1074
    expected = [float(mean) for mean, _ in _moments([Fraction(v) for v in values], alpha, False, True)]
    actual = x.ewm(alpha=alpha, adjust=False, ignore_na=ignore_na, min_periods=2).mean()
    np.testing.assert_array_equal(actual.to_numpy(), [math.nan, math.nan, expected[1], expected[1], *expected[2:]])
    assert actual.isna().to_list() == [True, True, False, False, False, False]


@pytest.mark.parametrize('alpha, gap', [(.9, 350), (.5, 1074)])
@pytest.mark.parametrize('x', [1., 1e308], ids=['ordinary', 'extreme'])
@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
@pytest.mark.parametrize('ignore_na', [False, True])
@pytest.mark.parametrize('min_periods', [1, 2])
def test_ewm_mean_preserves_old_weight_across_missing_rows(alpha, gap, x, adjust, ignore_na, min_periods):
    values = [NA, x, *([NA] * gap), 0., NA, 3.]
    fraction_alpha = Fraction(alpha)
    decay = 1 - fraction_alpha
    old = decay ** (1 if ignore_na else gap + 1)
    # Recursive alpha=.5 uses the complement of the decayed old weight.
    new = 1 if adjust else (1 - old if alpha == .5 else fraction_alpha)
    resumed = old * Fraction(x) / (old + new)
    old = (old + new if adjust else 1) * decay ** (1 if ignore_na else 2)
    new = 1 if adjust else (1 - old if alpha == .5 else fraction_alpha)
    continued = (old * resumed + new * 3) / (old + new)
    before = x if min_periods == 1 else math.nan
    expected = [math.nan, *([before] * (gap + 1)), float(resumed), float(resumed), float(continued)]
    series = DataFrame({'x': values})['x']
    actual = series.ewm(alpha=alpha, adjust=adjust, ignore_na=ignore_na, min_periods=min_periods).mean()
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-13, atol=0)
    assert actual.isna().to_list() == [math.isnan(value) for value in expected]


@pytest.mark.parametrize('x', [1., 1e308], ids=['ordinary', 'extreme'])
@pytest.mark.parametrize('ignore_na', [False, True])
def test_ewm_sum_decays_the_value_across_missing_rows(x, ignore_na):
    gap = 350
    series = DataFrame({'x': [x, *([NA] * gap), 0.]})['x']
    actual = series.ewm(alpha=.9, adjust=True, ignore_na=ignore_na).sum().to_numpy()
    decay = 1 - Fraction(.9)
    rows = [0, 1, 100, gap, gap + 1]
    weights = [decay ** (int(i > gap) if ignore_na else i) for i in rows]
    expected = [float(Fraction(x) * w) for w in weights]
    np.testing.assert_allclose(actual[rows], expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize('ignore_na', [False, True])
@pytest.mark.parametrize('minimum', [1, 3])
@pytest.mark.parametrize('sign', [1, -1])
def test_ewm_sum_recovers_from_overflow_across_gaps_and_new_observations(ignore_na, minimum, sign):
    maximum = sign * np.finfo(float).max
    values = [NA, maximum, maximum, NA, 0.0, maximum, -maximum, 0.0, NA]
    expected = [math.nan, maximum, sign * math.inf,
                sign * (math.inf if ignore_na else abs(maximum) * 0.75)]
    after_gap = 0.75 if ignore_na else 0.375
    # Evaluate the second overflowing subtotal at half scale so its
    # significand rounding is visible before the next row's cancellation.
    recovered = (maximum * after_gap * 0.25 + maximum * 0.5) - maximum
    expected += [maximum * after_gap, sign * math.inf, recovered, recovered * 0.5,
                 recovered * (0.5 if ignore_na else 0.25)]
    if minimum == 3:
        expected[:4] = [math.nan] * 4

    def sums(rows):
        series = DataFrame({'x': rows})['x']
        return series.ewm(alpha=0.5, ignore_na=ignore_na, min_periods=minimum).sum().to_numpy()

    actual = sums(values)
    np.testing.assert_array_equal(actual, expected)
    for cut in range(1, len(values)):
        np.testing.assert_array_equal(sums(values[:cut]), actual[:cut])
    with_infinity = values.copy()
    with_infinity[3] = math.inf
    result = sums(with_infinity)
    np.testing.assert_array_equal(result[:3], expected[:3])
    np.testing.assert_array_equal(result[3:], [math.inf] * (len(values) - 3))
    for cut in range(1, len(values)):
        np.testing.assert_array_equal(sums(with_infinity[:cut]), result[:cut])


@pytest.mark.parametrize('kind', ['mean', 'var', 'std', 'cov', 'self_corr', 'corr'])
@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
@pytest.mark.parametrize('bias', [False, True], ids=['unbiased', 'biased'])
@pytest.mark.parametrize('x', [1.5 * 2.**-600, 2.**-538, 2.**-537, 1.5 * 2.**-537, 1.6 * 2.**-537])
def test_ewm_wide_moments_round_at_the_subnormal_boundary(kind, x, adjust, bias):
    _check_moment(kind, [0., x, -x], .5, adjust, bias)


@pytest.mark.parametrize('kind', ['var', 'std', 'cov'])
@pytest.mark.parametrize('adjust', [False, True], ids=['recursive', 'adjusted'])
@pytest.mark.parametrize('x', [1., 2.**-400], ids=['ordinary', 'wide'])
def test_unbiased_ewm_moments_survive_a_long_missing_gap(kind, adjust, x):
    gap = [NA] * 350
    frame = DataFrame({'x': [0., x, *gap, 2 * x], 'y': [0., -x, *gap, -2 * x]})
    window = frame['x'].ewm(alpha=.9, adjust=adjust, ignore_na=False)
    result = window.cov(frame['y'], bias=False) if kind == 'cov' else getattr(window, kind)(bias=False)
    got = result.to_numpy()
    initial = x * x / 2
    # At the next observation the previous group's total weight is tiny. The
    # cross-weight correction cancels it, leaving half its mean squared distance
    # to the new value. Corrections proportional to that weight round away.
    p = 1 / 1.1 if adjust else .9
    resumed = x * x * (p * (1 - p) + (2 - p)**2) / 2
    if kind == 'std':
        initial, resumed = math.sqrt(initial), math.sqrt(resumed)
    elif kind == 'cov':
        initial, resumed = -initial, -resumed
    np.testing.assert_allclose(got, [math.nan, *([initial] * (len(gap) + 1)), resumed], rtol=2e-15, atol=0)
    np.testing.assert_array_equal(got[1:-1], got[1])


def test_unbiased_ewm_resumes_before_a_small_moment_underflows():
    x = 2.**-380
    y = math.nextafter(x, math.inf)
    decay = Fraction(3, 2**53)
    alpha = 1 - decay
    # At resumption, the two old weights have decayed three more times.
    first, second, third = decay**4, decay**3 * alpha, alpha
    cross = first * (second + third) + second * third
    variance = first * (second + third) * Fraction(y - x)**2 / (2 * cross)
    series = DataFrame({'x': [x, y, NA, NA, y]})['x']
    result = series.ewm(alpha=float(alpha), adjust=False, ignore_na=False).var(bias=False)
    assert result.to_list()[-1] == pytest.approx(float(variance), rel=2e-15, abs=0)
