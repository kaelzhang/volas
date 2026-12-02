"""Check whole-column statistics and clipping at numeric boundaries."""

import math

import numpy as np
import pytest

from volas import DataFrame, NA


@pytest.mark.parametrize('tiny', [1.6e-162, 1.2e-154])
def test_correlation_scales_each_side_before_losing_variance_precision(tiny):
    frame = DataFrame({'x': [1e150, -1e150], 'y': [tiny, -tiny]})
    assert frame['x'].corr(frame['y']) == pytest.approx(1., rel=2e-15)
    assert frame['y'].corr(frame['x']) == pytest.approx(1., rel=2e-15)
    np.testing.assert_allclose(frame.corr().to_numpy(), np.ones((2, 2)), rtol=2e-15)


@pytest.mark.parametrize(('values', 'q', 'expected'), [
    ([1., math.inf], 1., math.inf),
    ([-math.inf, 1.], 0., -math.inf),
    ([1., math.inf, math.inf], .75, math.inf),
    ([-math.inf, -math.inf, 1.], .25, -math.inf),
    ([-math.inf, 1.], .75, -math.inf),
    ([-math.inf, math.inf], .5, math.nan),
])
def test_quantile_interpolates_infinite_values(values, q, expected):
    frame = DataFrame({'x': values})
    np.testing.assert_equal(frame['x'].quantile(q), expected)
    np.testing.assert_equal(frame.quantile(q)['x'], expected)


@pytest.mark.parametrize(('lower', 'upper', 'dtype', 'expected'), [
    (-1., None, 'float64', [0., 1.]),
    (None, -1., 'float64', [-1., -1.]),
    (.5, 1., 'float64', [.5, 1.]),
    (None, 2., 'float64', [0., 1.]),
    (math.nan, None, 'bool', [False, True]),
    (1., None, 'bool', [True, True]),
    (None, 0., 'bool', [False, False]),
    (0., 1., 'bool', [False, True]),
])
def test_bool_clip_compares_bounds_as_numbers(lower, upper, dtype, expected):
    frame = DataFrame({'x': [False, True, NA]})
    for result in (frame['x'].clip(lower, upper), frame.clip(lower, upper)['x']):
        assert result.to_list()[:2] == expected
        assert result.dtype == dtype
        assert result.isna().to_list() == [False, False, True]


def test_bool_clip_rejects_inverted_bounds():
    frame = DataFrame({'x': [False, True]})
    for value in (frame['x'], frame):
        with pytest.raises(ValueError, match=r'clip lower \(1\) must be <= upper \(0\)'):
            value.clip(1., 0.)
