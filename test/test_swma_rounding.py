"""The finite-range rescue keeps each four-term smoother's ordinary rounding."""

import numpy as np
import pytest

from test.exact import assert_exact
from test.test_magnitude_robustness import _assert_paths_match, _run


@pytest.mark.parametrize('seed', [0, 5, 9])
@pytest.mark.parametrize('directive', ['swma', 'relative_vigor:1', 'relative_vigor.signal:1'])
def test_four_term_smoothers_keep_their_rounding_when_scaled(directive, seed):
    rng = np.random.default_rng(seed)
    close = np.abs(64 + np.cumsum(rng.normal(scale=1.5, size=300))) + 1
    normal = dict(close=close, open=np.zeros_like(close), high=np.ones_like(close), low=np.zeros_like(close))
    large = dict(normal, close=np.ldexp(close, 1017))
    expected = np.ldexp(_run(normal, directive), 1017)
    actual = _run(large, directive)
    assert_exact(actual, expected, directive)
    _assert_paths_match(directive, large, actual, len(close) - 30)


@pytest.mark.parametrize('price', [np.nextafter(2., 0.), -np.nextafter(2., 0.)])
@pytest.mark.parametrize('directive', ['swma', 'relative_vigor:1'])
def test_antisymmetric_windows_cancel_at_every_scale(directive, price):
    close = np.array([price, price, -price, -price])
    other = dict(open=np.zeros_like(close), high=np.ones_like(close), low=np.zeros_like(close))
    for exponent in (0, 1023):
        data = dict(other, close=np.ldexp(close, exponent))
        assert_exact(_run(data, directive), [np.nan, np.nan, np.nan, 0.], directive)
