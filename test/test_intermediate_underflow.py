"""Native continuation retains results after subnormal intermediate arithmetic."""

import pickle

import numpy as np
import pytest

from test.exact import assert_exact
from test.test_magnitude_robustness import _assert_paths_match, _run
from volas import DataFrame


Q = float.fromhex('0x0.0000000000001p-1022')


def _check_continuation(data, directive, value, prefix):
    _assert_paths_match(directive, data, value, prefix)
    live = DataFrame({name: series[:prefix] for name, series in data.items()})
    assert_exact(live[directive].to_numpy(dtype='float64'), value[:prefix])
    restored = pickle.loads(pickle.dumps(live))
    for row in range(prefix, len(value)):
        restored.append({name: float(series[row]) for name, series in data.items()})
        assert_exact(restored[directive].to_numpy(dtype='float64'), value[:row + 1])


@pytest.mark.parametrize('sign', [1., -1.])
def test_alma_keeps_a_weight_below_float_range_until_after_multiplication(sign):
    data = {'close': np.array([0., sign * 1e308, 0., sign * 1e308])}
    directive = 'alma:2,0,80'
    actual = _run(data, directive)
    expected = [np.nan, sign * 3.667874584178154e-40] * 2
    expected[2] = sign * 1e308
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=0)
    _check_continuation(data, directive, actual, 1)


@pytest.mark.parametrize('directive,lookback', [
    ('alma:2,0.5,6', 1), ('swma', 3), ('t3:1,0.4', 0), ('t3:3,0', 12),
    ('mavp:3,4,8@close,periods', 18),
])
@pytest.mark.parametrize('q', [Q, -Q])
def test_price_weighting_preserves_a_subnormal_constant(directive, lookback, q):
    data = {'close': np.full(23, q), 'periods': np.resize(np.array([3., 4.]), 23)}
    expected = np.full(23, q)
    expected[:lookback] = np.nan
    assert_exact(_run(data, directive), expected)
    _check_continuation(data, directive, expected, max(lookback + 1, 1))


def test_adosc_keeps_a_constant_subnormal_ad_line_flat():
    data = {'high': np.ones(6), 'low': np.zeros(6), 'close': np.ones(6),
            'volume': np.array([Q, 0., 0., 0., 0., 0.])}
    directive = 'adosc:3,4'
    expected = np.array([np.nan] * 3 + [0.] * 3)
    assert_exact(_run(data, directive), expected)
    _check_continuation(data, directive, expected, 4)


@pytest.mark.parametrize('directive', ['kdj.k:1,2,5e-324', 'kdj.d:1,2,2,5e-324', 'kdj.j:1,2,2,5e-324'])
def test_kdj_preserves_a_constant_subnormal_rsv(directive):
    data = {'high': np.full(5, 100.), 'low': np.zeros(5), 'close': np.full(5, Q)}
    expected = np.full(5, Q)
    assert_exact(_run(data, directive), expected)
    _check_continuation(data, directive, expected, 2)


@pytest.mark.parametrize('directive', ['rsi:2', 'cmo:2', 'crsi:2,2,2', 'stochrsi.k:2,2', 'stochrsi.d:2,2,2'])
@pytest.mark.parametrize('direction', [1., -1.])
def test_oscillators_keep_ratios_from_one_ulp_changes(directive, direction):
    a = np.finfo(float).tiny
    moves = np.array([1., 1., 2., 2., 3., 2., 1., 2., 4., 4., 3.])
    close = a + direction * Q * moves
    data = {'close': close}
    expected = _run({'close': np.ldexp(close, 1022)}, directive)
    assert_exact(_run(data, directive), expected)
    _check_continuation(data, directive, expected, 3)


def test_default_stochrsi_d_keeps_ratios_from_one_ulp_changes():
    moves = np.resize(np.array([1., 1., 2., 2., 3., 2., 1., 2., 4., 4., 3.]), 36)
    close = np.finfo(float).tiny + Q * moves
    directive = 'stochrsi.d'
    expected = _run({'close': np.ldexp(close, 1022)}, directive)
    assert_exact(_run({'close': close}, directive), expected)
    _check_continuation({'close': close}, directive, expected, 22)


@pytest.mark.parametrize('directive', ['rsi:2', 'cmo:2', 'crsi:2,2,2', 'stochrsi.k:2,2', 'stochrsi.d:2,2,2'])
def test_oscillator_decay_keeps_its_ratio_through_a_long_flat_run(directive):
    close = np.full(1088, 1.5)
    close[:2] = [1., 2.]
    data = {'close': close}
    expected = _run({'close': np.ldexp(close, 100)}, directive)
    assert_exact(_run(data, directive), expected)
    _check_continuation(data, directive, expected, 1074)
