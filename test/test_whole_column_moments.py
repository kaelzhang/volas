"""Whole-column moments recover finite results from extreme finite inputs."""

import numpy as np
import pytest

from volas import DataFrame


def _seeded_close_random_walk():
    rng = np.random.default_rng(0)
    return np.abs(64 + np.cumsum(rng.normal(scale=1.5, size=400))) + 1


@pytest.mark.parametrize('exponent', [505, -530])
@pytest.mark.parametrize('ddof', [0, 1, 12])
def test_whole_column_variance_divides_before_scaling_back(ddof, exponent):
    close = _seeded_close_random_walk()
    normal = DataFrame({'close': close})
    large = DataFrame({'close': np.ldexp(close, exponent)})
    want = np.ldexp(normal['close'].var(ddof=ddof), 2 * exponent)
    np.testing.assert_allclose(want, np.ldexp(np.var(close, ddof=ddof), 2 * exponent), rtol=2e-15, atol=0)
    assert np.isfinite(want)
    assert large['close'].var(ddof=ddof) == want
    assert large.var(ddof=ddof)['close'] == want
    assert large.var(axis=None, ddof=ddof) == want


@pytest.mark.parametrize('exponents', [(510, 510), (-530, -530), (1021, -1019), (-1019, 1021), (1021, 1021)])
def test_whole_column_covariance_scales_each_side_after_pairwise_drop(exponents):
    x = np.tile([0.7, 3.3], 200)
    y = np.tile([3.1, 0.9], 200)
    x[0], y[1] = np.nan, np.nan
    normal = DataFrame(dict(x=x, y=y), nan_to_na=True)
    large = DataFrame(dict(x=np.ldexp(x, exponents[0]), y=np.ldexp(y, exponents[1])), nan_to_na=True)
    with np.errstate(over='ignore'):
        want = np.ldexp(normal['x'].cov(normal['y']), sum(exponents))
    assert large['x'].cov(large['y']) == want
    assert large.cov()['x'].iloc[1] == want
    assert large.cov()['y'].iloc[0] == want


@pytest.mark.parametrize('infinite', [np.inf, -np.inf])
def test_whole_column_moments_keep_inf_as_a_present_value(infinite):
    frame = DataFrame(dict(x=[infinite, 1., 3.], y=[2., 1., 3.], z=[None, 1., 3.]))
    assert np.isnan(frame['x'].var())
    assert np.isnan(frame['x'].std())
    assert np.isnan(frame['x'].cov(frame['y']))
    assert np.isnan(frame['x'].corr(frame['y']))
    assert frame['x'].cov(frame['z']) == 2.
    assert frame['x'].corr(frame['z']) == 1.
    np.testing.assert_array_equal(frame.cov()['x'].to_numpy(), [np.nan, np.nan, 2.])


@pytest.mark.parametrize('x,y,expected', [
    ([2.**600, -2.**600, 2.**-500, -2.**-500], [0., 0., 2.**-500, -2.**-500], 2.**-999 / 3),
    ([2.**800, 2.**800, -2.**800, -2.**800, 1., -1.],
     [2.**800, -2.**800, 2.**800, -2.**800, 1., -1.], .4),
])
def test_covariance_preserves_cross_products_across_mixed_exponents(x, y, expected):
    frame = DataFrame(dict(x=x, y=y))
    left, right = frame['x'], frame['y']
    assert left.cov(right) == expected
    assert left.rolling(len(x)).cov(right).iloc[-1] == expected
    assert frame.cov()['x'].iloc[1] == frame.cov()['y'].iloc[0] == expected


def test_correlation_keeps_small_cross_products_between_cancelling_large_terms():
    large, small = 2.**600, 2.**-450
    frame = DataFrame(dict(x=[large, small, large, -large, -small, -large],
                           y=[1., 1., -1., 1., -1., -1.]))
    left, right = frame['x'], frame['y']
    expected = 2.**-1050 / np.sqrt(6.)
    assert left.corr(right) == expected
    assert left.rolling(6).corr(right).iloc[-1] == expected
    assert frame.corr()['x'].iloc[1] == expected
