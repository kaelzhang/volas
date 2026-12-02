"""Check EWM at the limits of the float64 weight and result ranges."""

from fractions import Fraction
import math

import numpy as np
import pytest

from volas import DataFrame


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
    x = DataFrame({'x': [math.nan, *values[:2], math.nan, *values[2:]]})['x']
    alpha = 2.**-1074
    expected = [float(mean) for mean, _ in _moments([Fraction(v) for v in values], alpha, False, True)]
    actual = x.ewm(alpha=alpha, adjust=False, ignore_na=ignore_na, min_periods=2).mean().to_numpy()
    np.testing.assert_array_equal(actual, [math.nan, math.nan, expected[1], expected[1], *expected[2:]])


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
    gap = [math.nan] * 350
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
    series = DataFrame({'x': [x, y, math.nan, math.nan, y]})['x']
    result = series.ewm(alpha=float(alpha), adjust=False, ignore_na=False).var(bias=False)
    assert result.to_list()[-1] == pytest.approx(float(variance), rel=2e-15, abs=0)
