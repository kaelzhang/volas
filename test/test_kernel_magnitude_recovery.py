"""Range recovery and cached continuation on the affected kernel families."""

import pickle
from fractions import Fraction
from math import exp

import numpy as np
import pytest

from test.exact import assert_exact
from test.test_magnitude_robustness import _assert_paths_match, _run
from volas import DataFrame


Q = float.fromhex('0x0.0000000000001p-1022')


@pytest.mark.parametrize('period,offset,sigma,weights', [
    (2, 0.5, 1000., [0.5, 0.5]),
    (2, 0.5001, 154., None),
    (2, 0.5001, 1000., None),
    (2, 0.5, 1.7e308, [0.5, 0.5]),
    (3, 0.2, 1.7e308, [1., 0., 0.]),
    (1, 0.85, 1.7e308, [1.]),
])
def test_alma_keeps_relative_weights_at_extreme_sigma(period, offset, sigma, weights):
    close = np.array([1., 3., 7., 2., 5., 11.])
    directive = f'alma:{period},{offset},{sigma}'
    # With two samples the squared-distance gap is 2 * offset - 1.
    # Specify weights relative to the nearest sample without tiny absolute exponentials.
    if weights is None:
        weights = [exp(-(2. * offset - 1.) * sigma ** 2 / 8.), 1.]
    weights = np.asarray(weights) / sum(weights)
    expected = np.array([np.nan] * (period - 1) + [
        sum(close[end - period:end] * weights) for end in range(period, len(close) + 1)
    ])
    data = {'close': close}
    result = _run(data, directive)
    np.testing.assert_allclose(result, expected, rtol=2e-14, atol=0)
    _assert_paths_match(directive, data, result, prefix=max(1, period - 1))


@pytest.mark.parametrize('directive', ['ppo:1,3,0', 'bias:3'])
@pytest.mark.parametrize('sign', [1., -1.])
def test_percentage_oscillator_recovers_an_overflowing_difference(directive, sign):
    x = sign * 1.6e308
    data = {'close': np.array([-x, -x, x, x, -x, -x])}
    result = _run(data, directive)
    np.testing.assert_allclose(result, [np.nan, np.nan, -400., 200., -400., 200.], rtol=4e-16, atol=0)
    _assert_paths_match(directive, data, result, prefix=2)


@pytest.mark.parametrize('directive,volume', [
    ('nvi', [4., 3., 2., 1.]),
    ('pvi', [1., 2., 3., 4.]),
])
@pytest.mark.parametrize('big,small', [
    (2. ** 54, 1.),
    (2. ** 54, -1.),
    (2. ** 1000, 2. ** -75),
    (2. ** 1000, 3. * 2. ** -75),
])
def test_volume_index_keeps_growth_after_a_large_price_drop(directive, volume, big, small):
    data = {'close': np.array([1., big, small, 2. * small]), 'volume': np.array(volume)}
    expected = np.array([1000., 1000. * big, 1000. * small, 2000. * small])
    assert_exact(_run(data, directive), expected)
    _assert_paths_match(directive, data, expected, prefix=2)
    for cut in (2, 3):
        live = DataFrame({name: values[:cut] for name, values in data.items()})
        assert_exact(live[directive].to_numpy(), expected[:cut])
        restored = pickle.loads(pickle.dumps(live))
        for row in range(cut, len(expected)):
            restored.append({name: float(values[row]) for name, values in data.items()})
            assert_exact(restored[directive].to_numpy(), expected[:row + 1])


@pytest.mark.parametrize('small, large', [
    (2. ** -700, 2. ** 700),
    (3 * 2. ** -375, 2. ** 700),
    (2. ** -800, 2. ** 300),
])
@pytest.mark.parametrize('path', ['exec', 'cache', 'append'])
def test_wvad_retains_a_flow_with_an_underflowing_quotient(small, large, path):
    data = {
        'open': np.array([0., 0., small, small, 0., 0., 0.]),
        'high': np.array([4., large, large, large, large, 0., -1.]),
        'low': np.zeros(7),
        'close': np.array([2., small, 0., small, small, small, small]),
        'volume': np.array([2., large, large, large, 0., large, large]),
    }
    directive = 'wvad:1'
    expected = np.array([1., small, -small, 0., 0., 0., 0.])
    if path == 'exec':
        assert_exact(_run(data, directive), expected)
    elif path == 'cache':
        assert_exact(DataFrame(data)[directive].to_numpy(dtype='float64'), expected)
    else:
        live = DataFrame({name: values[:1] for name, values in data.items()})
        assert_exact(live[directive].to_numpy(dtype='float64'), expected[:1])
        for row in range(1, len(expected)):
            live.append({name: float(values[row]) for name, values in data.items()})
            assert_exact(live[directive].to_numpy(dtype='float64'), expected[:row + 1])


def test_wvad_retains_a_subnormal_move_when_the_range_overflows():
    largest = np.finfo(float).max
    data = dict(open=np.zeros(2), high=np.full(2, largest), low=np.full(2, -largest / 2),
                close=np.array([0., Q]), volume=np.full(2, largest))
    _assert_last(data, 'wvad:1', Q, exact=True)


@pytest.mark.parametrize('directive, low, want', [
    ('rsv:1', 0., 25 * Q),
    ('kdj.k:1,1', 0., 25 * Q),
    ('stoch_momentum:1,1', -2. ** 699, 50 * Q),
    ('stoch_momentum.signal:1,1,1', -2. ** 699, 50 * Q),
])
def test_range_oscillator_retains_a_scaled_subnormal_result(directive, low, want):
    high = 2. ** 700 if low == 0. else -low
    data = dict(high=np.array([high, high]), low=np.array([low, low]),
                close=np.array([0., 2. ** -376]))
    _assert_last(data, directive, want, exact=True)


def test_rocr100_retains_a_scaled_subnormal_result():
    _assert_last(_bars([2. ** 700, 2. ** -376]), 'rocr100:1', 25 * Q, exact=True)


def test_natr_retains_a_scaled_subnormal_result_after_decay():
    # Seed ATR at 1, then halve it until ATR is 2⁻¹⁰⁷⁴ and the close is still 4.
    data = dict(high=np.array([4., 6.] + [4.] * 1075), low=np.full(1077, 4.),
                close=np.full(1077, 4.))
    _assert_last(data, 'natr:2', 25 * Q, exact=True)


def test_vr_retains_a_scaled_subnormal_result():
    _assert_last(_bars([1., 2., 1.], [0., 2. ** -376, 2. ** 700]), 'vr:2', 25 * Q, exact=True)


@pytest.mark.parametrize('directive', ['brar.ar:1', 'brar.br:1'])
def test_brar_retains_a_scaled_subnormal_result(directive):
    data = dict(open=np.zeros(2), high=np.full(2, 2. ** -376),
                low=np.full(2, -2. ** 700), close=np.zeros(2))
    _assert_last(data, directive, 25 * Q, exact=True)


def test_ema_seed_retains_a_mean_when_the_lowered_quotient_underflows():
    largest = np.finfo(float).max
    data = _bars([largest, largest, -largest, -largest, 0., 0., 0., 2. ** -1010])
    _assert_last(data, 'ema:8', 2. ** -1013, exact=True)


@pytest.mark.parametrize('large, small', [(2. ** 700, 2. ** -376), (2. ** 300, 2. ** -776)])
@pytest.mark.parametrize('directive, units', [
    ('rsi:2', 25), ('imi:2', 25), ('plus_di:2', 17), ('minus_di:2', 17), ('ultosc:1,1,1', 25),
])
def test_percentage_keeps_a_representable_result_when_the_quotient_is_too_small(directive, units, large, small):
    inputs = {
        'rsi:2': dict(close=[large, 0., small]),
        'imi:2': dict(open=[large, 0.], close=[0., small]),
        'plus_di:2': dict(high=[0., 0., small], low=[-large] * 3, close=[0., 0., small]),
        'minus_di:2': dict(high=[large] * 3, low=[0., 0., -small], close=[0., 0., -small]),
        'ultosc:1,1,1': dict(high=[large] * 2, low=[0.] * 2, close=[0., small]),
    }
    data = {name: np.array(values) for name, values in inputs[directive].items()}
    _assert_last(data, directive, units * Q, exact=True)


@pytest.mark.parametrize('directive', ['ad', 'iii', 'adosc:1,2', 'cmf:1'])
@pytest.mark.parametrize('exponent', [699, 1023])
def test_close_location_retains_a_small_move_inside_a_symmetric_range(directive, exponent):
    high = 2. ** exponent
    if directive == 'cmf:1':
        volume, close, flow = 1., 2. ** (exponent - 1000), 2. ** -1000
    elif exponent == 699:
        volume, close, flow = 2. ** 700, 2. ** -700, 2. ** -699
    else:
        volume, close, flow = high, 2. ** -50, 2. ** -50
    expected = flow - (2. / 3.) * flow if directive == 'adosc:1,2' else flow
    data = dict(high=np.full(4, high), low=np.full(4, -high),
                close=np.array([0., 0., 0., close]), volume=np.full(4, volume))
    _assert_last(data, directive, expected, exact=True)


@pytest.mark.parametrize('close', [2. ** -700, 3 * 2. ** -675])
def test_iii_retains_flow_from_a_tiny_quotient_with_bounded_prices(close):
    # Before multiplying by volume, the quotient rounds to zero or to 2 * Q.
    high = 2. ** 400
    data = dict(high=np.full(3, high), low=np.full(3, -high),
                close=np.array([0., 0., close]), volume=np.full(3, high))
    expected = np.array([0., 0., close])
    assert_exact(_run(data, 'iii'), expected)
    _assert_paths_match('iii', data, expected, prefix=1)


def test_ema_seed_retains_a_term_before_dividing_the_wide_sum():
    largest = np.finfo(float).max
    data = _bars([largest, largest, -largest, -largest, 0., 0., 0., 2. ** -1011])
    _assert_last(data, 'ema:8', 2. ** -1014, exact=True)


@pytest.mark.parametrize('directive', ['dema:8', 'tema:8', 'trix:8', 'ma:8,8'])
def test_cascaded_ema_preserves_the_first_seed_after_overflow_and_cancellation(directive):
    small = 2. ** -1011
    reference = np.array([0.] * 7 + [small] + [0.] * 39)
    prices = reference.copy()
    largest = np.finfo(float).max
    prices[:4] = [largest, largest, -largest, -largest]
    expected = _run(_bars(reference), directive)[-1]
    assert np.isfinite(expected) and expected != 0.
    _assert_last(_bars(prices), directive, expected, prefix=45, exact=True)


def test_bop_divides_two_smallest_positive_differences():
    data = dict(open=np.zeros(2), high=np.full(2, Q), low=np.zeros(2), close=np.full(2, Q))
    _assert_last(data, 'bop', 1., exact=True)


def test_chop_divides_the_unrounded_sum_of_subnormal_true_ranges():
    data = dict(high=np.array([2., 2., 3.]) * Q, low=np.zeros(3), close=np.array([1., 1., 2.]) * Q)
    expected = 100. * np.log10(5. / 3.) / np.log10(2.)
    _assert_last(data, 'chop:2', expected)
    frame = DataFrame(data)
    frame.exec('atr:2')
    np.testing.assert_allclose(frame.exec('chop:2', dtype='float64')[-1], expected, rtol=1e-12, atol=0.)


def _bars(prices, volume=None):
    close = np.asarray(prices, dtype=float)
    data = dict(high=close, low=close, close=close)
    if volume is not None:
        data['volume'] = np.broadcast_to(volume, close.shape).astype(float)
    return data


def _assert_last(data, directive, expected, *, prefix=None, exact=False):
    batch = _run(data, directive)
    if prefix is None:
        prefix = len(batch) - 1
    _assert_paths_match(directive, data, batch, prefix)
    if exact:
        assert_exact(batch[-1:], np.array([expected], dtype=float), directive)
    else:
        np.testing.assert_allclose(batch[-1], expected, rtol=1e-12, atol=0, err_msg=directive)
    return batch


@pytest.mark.parametrize('directive, expected', [
    ('var:3', 1.8e307), ('stddev:3', np.sqrt(1.8e307)),
    ('boll.upper:3', 6e153 + 2 * np.sqrt(1.8e307)),
    ('bbw:3', 4 * np.sqrt(1.8e307) / 6e153), ('correl:3@close,high', 1.),
])
def test_dispersion_recovers_an_overflowing_centering_product(directive, expected):
    data = _bars([1., 9e153, 9e153, 1.])
    batch = _assert_last(data, directive, expected, prefix=2)
    np.testing.assert_allclose(batch[2:], expected, rtol=1e-12, atol=0)


def test_money_flow_recovers_an_overflowing_subtotal_after_append():
    d = 'mfi:2'
    data = _bars([1., 2., 3., 4., 5.], 2. ** 1021)
    live = DataFrame({name: values[:-1] for name, values in data.items()})
    live[d]
    restored = pickle.loads(pickle.dumps(live))
    restored.append({name: float(values[-1]) for name, values in data.items()})
    batch = _run(data, d)
    assert_exact(restored[d].to_numpy(dtype='float64'), batch, 'restored cache')
    assert_exact(batch, np.array([np.nan, np.nan, 100., 100., 100.]))
    _assert_paths_match(d, data, batch, 3)


def test_money_flow_does_not_infer_direction_from_an_overflowing_first_typical_price():
    data = dict(high=np.array([1e308, .5e308]), low=np.array([1e308, .5e308]),
                close=np.array([-1.5e308, .5e308]), volume=np.array([1., 1e-100]))
    batch = _assert_last(data, 'mfi:1', 100., exact=True)
    longer = {name: np.append(values, np.nan) for name, values in data.items()}
    assert_exact(_run(longer, 'mfi:1')[:2], batch)


def test_vwma_recovers_an_overflowing_volume_sum():
    data = _bars(np.arange(1., 6.) * 1e-290, 1e308)
    batch = _assert_last(data, 'vwma:3', 4e-290, prefix=2)
    np.testing.assert_allclose(batch[2:], np.arange(2., 5.) * 1e-290, rtol=1e-12, atol=0)


def test_vwma_rounds_an_inexact_first_window_sum():
    # The 1 pushes the half-ulp term above the tie but cannot fit in its compensation.
    data = _bars([2. ** 120, 2. ** 67, 1., 0., 3.], 1.)
    expected = np.array([np.nan] * 3 + [(2. ** 120 + 2. ** 68) / 4, 2. ** 65])
    assert_exact(_run(data, 'vwma:4'), expected)
    _assert_paths_match('vwma:4', data, expected, 4)


@pytest.mark.parametrize('exponent', [-520, -600])
def test_vwma_recovers_a_tiny_product_after_the_first_window(exponent):
    tiny = 2. ** exponent
    data = _bars([1., 3., tiny, tiny, 2., 4.], [1., 1., tiny, tiny, 1., 1.])
    expected = np.array([np.nan, 2., 3., tiny, 2., 3.])
    assert_exact(_run(data, 'vwma:2'), expected)
    _assert_paths_match('vwma:2', data, expected, 2)


def test_vwma_distinguishes_zero_volume_from_zero_weighted_price():
    data = _bars([5., 3., 0., 0.], [0., 0., 2., 3.])
    expected = np.array([np.nan, np.nan, 0., 0.])
    assert_exact(_run(data, 'vwma:2'), expected)
    _assert_paths_match('vwma:2', data, expected, 1)


@pytest.mark.parametrize('subtotal', ['weighted-price', 'volume'])
@pytest.mark.parametrize('offset', [0, 1], ids=['first-window', 'later-window'])
def test_vwma_recovers_a_subtotal_that_overflows_when_read(subtotal, offset):
    largest = float.fromhex('0x1.fffffffffffffp+1023')
    small = 2. ** 969
    # Both small terms fit exactly in compensation. Together they are half an
    # ulp at MAX, so reading the subtotal rounds to infinity even with exact words.
    terms = [0.] * offset + [largest, small, 0., small, 0.]
    if subtotal == 'volume':
        data = _bars([0.5] * len(terms), terms)
        expected = [0.5] * (2 + offset)
    else:
        data = _bars(terms, 1.)
        # Dividing by 4 puts the overflowing total at the mid-point below 2**1022.
        expected = [largest / 4] * offset + [2. ** 1022, 2. ** 968]
    expected = np.array([np.nan] * 3 + expected)
    # The overflowing window can be the last output or precede an ordinary one.
    for end in (len(terms) - 1, len(terms)):
        prefix = {name: values[:end] for name, values in data.items()}
        assert_exact(_run(prefix, 'vwma:4'), expected[:end])
        _assert_paths_match('vwma:4', prefix, expected[:end], 3)
    # Also append from a cache whose batch pass ended on the overflowing window.
    _assert_paths_match('vwma:4', data, expected, len(terms) - 1)


@pytest.mark.parametrize('directive, weights', [
    ('ma:4', (1, 1, 1, 1)),
    ('wma:4', (1, 2, 3, 4)),
    ('ma:4,2', (1, 2, 3, 4)),
])
@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('length', [4, 5])
@pytest.mark.parametrize('path', ['exec', 'cache', 'append', 'batch'])
def test_moving_average_recovers_a_subtotal_that_overflows_when_read(
    directive, weights, sign, length, path,
):
    largest = float.fromhex('0x1.fffffffffffffp+1023')
    small = 2. ** 969
    # The two small weighted terms sum to the half-ulp above MAX. Each
    # accumulator word is finite, and MAX drops out of the next window.
    close = sign * np.array([largest, small / weights[1], 0., small / weights[3], 0.])[:length]
    expected = np.array([np.nan] * 3 + [
        float(sum(Fraction(x) * w for x, w in zip(close[end - 4:end], weights, strict=True)) / sum(weights))
        for end in range(4, length + 1)
    ])
    if path == 'exec':
        actual = _run({'close': close}, directive)
    else:
        prefix = length if path == 'cache' else 2
        frame = DataFrame({'close': close[:prefix]})
        actual = frame[directive].to_numpy(dtype='float64')
        if path == 'append':
            for end in range(prefix + 1, length + 1):
                frame.append({'close': float(close[end - 1])})
                actual = frame[directive].to_numpy(dtype='float64')
                assert_exact(actual, expected[:end], f'{directive}: append to {end} rows')
        elif path == 'batch':
            frame.append(DataFrame({'close': close[prefix:]}))
            actual = frame[directive].to_numpy(dtype='float64')
    assert_exact(actual, expected, f'{directive}: {path} with {length} rows')


@pytest.mark.parametrize('directive', ['trima:3', 'ma:3,5'])
def test_triangular_average_recovers_an_outer_subtotal_that_overflows_when_read(directive):
    largest = float.fromhex('0x1.fffffffffffffp+1023')
    small = 2. ** 969
    close = np.array([0., -largest / 3., 2. * small, largest, small, -largest, largest / 3.])
    # TRIMA(3) is two consecutive two-row averages.
    def average_pairs(values):
        return [float((Fraction(a) + Fraction(b)) / 2) for a, b in zip(values[:-1], values[1:], strict=True)]

    expected = np.array([np.nan, np.nan, *average_pairs(average_pairs(close))])
    data = {'close': close}
    assert_exact(_run(data, directive), expected)
    _assert_paths_match(directive, data, expected, 2)


def test_cci_recovers_a_typical_price_subtotal_that_overflows_when_read():
    largest = float.fromhex('0x1.fffffffffffffp+1023')
    small = 2. ** 969
    prices = np.array([largest, small, 0., small, 0.])
    # A common exact scaling keeps the reference's absolute deviations in range.
    scaled = prices / 2. ** 64
    expected = [np.nan] * 3
    for end in (4, 5):
        window = scaled[end - 4:end]
        mean = float(sum(map(Fraction, window)) / 4)
        deviation = 0.0
        for price in window:
            deviation += abs(float(price) - mean)
        expected.append((window[-1] - mean) / (0.015 * (deviation / 4)))
    data = _bars(prices)
    assert_exact(_run(data, 'cci:4'), np.array(expected))
    _assert_paths_match('cci:4', data, np.array(expected), 3)


def test_vortex_recovers_identical_movement_and_range_subtotals_that_overflow_when_read():
    largest = float.fromhex('0x1.fffffffffffffp+1023')
    small = 2. ** 969
    high = np.array([0., largest, small, 0., small, 0.])
    data = dict(high=high, low=np.zeros_like(high), close=np.zeros_like(high))
    # Movement and true range are each equal to high on every complete window.
    expected = np.array([np.nan] * 4 + [1., 1.])
    assert_exact(_run(data, 'vortex.plus:4'), expected)
    _assert_paths_match('vortex.plus:4', data, expected, 3)


def test_fast_stochastic_recovers_a_smoothing_subtotal_that_overflows_when_read():
    largest = float.fromhex('0x1.fffffffffffffp+1023')
    small = 2. ** 969
    fast_k = [largest, small, small, 0.]
    # The constant high and low give a power-of-two divisor for raw %K.
    divisor = 2. ** -1022
    close = np.array([0.] * 4 + [x * divisor for x in fast_k])
    data = dict(high=np.full(close.size, 100 * divisor), low=np.zeros_like(close), close=close)
    expected = np.array([np.nan] * 6 + [
        float(sum(map(Fraction, fast_k[end - 3:end])) / 3)
        for end in (3, 4)
    ])
    assert_exact(_run(data, 'stochf.d'), expected)
    _assert_paths_match('stochf.d', data, expected, 5)


@pytest.mark.parametrize('exponent', [-538, -700])
@pytest.mark.parametrize('directive', ['vwma:2', 'mfi:2'])
def test_weighted_indicators_recover_a_subnormal_or_underflowing_product(directive, exponent):
    scale = 2. ** exponent
    data = _bars(np.array([1., 4., 2., 3.]) * scale, scale * np.array([1., 2., 1., 1.]))
    expected = 2.5 * scale if directive.startswith('vwma') else 60.
    _assert_last(data, directive, expected, prefix=2)


@pytest.mark.parametrize('directive, x, y', [
    ('correl:2@close,open', [1e308, 1e308], [1., 2.]),
    ('correl:2@close,open', [1., 2.], [1e308, 1e308]),
    ('beta:2@close,open', [1., 2., 4.], [1e-308, 1., 1.5e308]),
    ('beta:2@close,open', [1e-308, 1., 1e308], [1., 2., 5.]),
])
def test_constant_pair_has_zero_directive_dispersion_even_when_sums_overflow(directive, x, y):
    _assert_last(dict(close=np.asarray(x), open=np.asarray(y)), directive, 0., exact=True)


@pytest.mark.parametrize('mult, high, low, prices, scale', [
    ('2,1.5', 1.875, 1.125, [1.25, 1.75, 1.875, 1.25, 1.75], 2. ** 1023),
    ('1e308,1.5e308', 7., 1., [1.25, 6.25, 6.75, 1.25, 6.25], 1.),
])
def test_squeeze_compares_bands_before_unrepresentable_boundaries(mult, high, low, prices, scale):
    data = dict(high=np.full(5, high * scale), low=np.full(5, low * scale),
                close=np.asarray(prices) * scale)
    batch = _assert_last(data, f'ttm_squeeze.on:3,{mult}', 1., prefix=3, exact=True)
    assert_exact(batch, np.array([np.nan, np.nan, np.nan, 1., 1.]))


@pytest.mark.parametrize('width', [Q, 20 * Q, 81 * Q])
@pytest.mark.parametrize('directive', ['stochf.k:1,1', 'stochf.k:2,1'])
def test_stochastic_keeps_subnormal_width(width, directive):
    data = _bars([np.finfo(float).tiny + width] * 4)
    data['low'] = np.full(4, np.finfo(float).tiny)
    _assert_last(data, directive, 100., prefix=2, exact=True)


def test_cci_keeps_subnormal_mean_deviation():
    _assert_last(_bars([0., 20 * Q, 0., 20 * Q]), 'cci:2', 1. / 0.015, prefix=2)


def test_stochastic_momentum_keeps_its_subnormal_half_width():
    data = _bars([Q] * 4)
    data['low'] = np.zeros(4)
    _assert_last(data, 'stoch_momentum:1,1', 100., prefix=2, exact=True)


@pytest.mark.parametrize('directive', ['stoch_momentum:1,1', 'stoch_momentum.signal:1,1,1'])
def test_unsmoothed_stochastic_momentum_preserves_a_narrow_range_after_a_wide_one(directive):
    large = 2. ** 1000
    data = dict(high=np.array([large, 8 * Q, 3 * Q, 8 * Q]),
                low=np.zeros(4), close=np.array([large / 2, 6 * Q, 3 * Q, 2 * Q]))
    batch = _run(data, directive)
    assert_exact(batch, np.array([0., 50., 100., -50.]))
    _assert_paths_match(directive, data, batch, 1)


@pytest.mark.parametrize('directive', ['rsi:1', 'cmo:1', 'tsi:1,1'])
def test_period_one_oscillator_leaves_its_historical_large_scale(directive):
    _assert_last(_bars([1e308, -1e308, 0., 1e-310]), directive, 100., prefix=2, exact=True)


@pytest.mark.parametrize('directive', [
    'ht_trendline', 'mama', 'mama.fama', 'ma:30,7', 'mavp:2,2,7@close,periods',
])
def test_hilbert_can_emit_subnormals_after_a_large_prefix(directive):
    close = np.array([1e308] + [1e-310] * 20_000)
    data = {'close': close, 'periods': np.full(len(close), 2.)}
    batch = _assert_last(data, directive, 1e-310, exact=True)
    if directive == 'ht_trendline':
        assert_exact(batch[100:101], np.array([1e-310]))


def test_historical_volatility_keeps_finite_logs_of_wide_price_ratios():
    expected = 400 * np.log(10.) * np.sqrt(2.)
    _assert_last(_bars([1e-200, 1e200, 1e-200]), 'hv:2,1d,1', expected)


@pytest.mark.parametrize('directive', ['sar', 'sarext'])
def test_sar_compares_both_bootstrap_differences_in_range(directive):
    normal = dict(high=np.array([-1.25, 1.375, 1., 1.]),
                  low=np.array([1.5, -1.5, -1.25, -1.]))
    data = {name: np.ldexp(values, 1023) for name, values in normal.items()}
    expected = np.ldexp(_run(normal, directive), 1023)
    got = _assert_last(data, directive, expected[-1], prefix=2, exact=True)
    assert_exact(got, expected)


def test_keltner_width_recovers_a_product_that_underflows_before_division():
    data = dict(high=np.full(4, 2e-200), low=np.full(4, 1e-200), close=np.full(4, 1.5e-200))
    _assert_last(data, 'kcw:1,1,1e-200', 4. / 3. * 1e-200, prefix=2)


@pytest.mark.parametrize('line', ['upper', 'lower'])
def test_keltner_zero_multiplier_preserves_the_unscaled_basis(line):
    basis = 2. ** -1050
    data = dict(high=np.full(4, 1.5e308), low=np.full(4, -1.5e308), close=np.full(4, basis))
    _assert_last(data, f'keltner.{line}:1,1,0', basis, prefix=2, exact=True)


def test_swing_index_keeps_a_ratio_that_underflows_before_multiplication():
    data = dict(open=np.zeros(4), low=np.zeros(4), close=np.array([0., 0., 0., 1e-125]),
                high=np.full(4, 1e200))
    _assert_last(data, 'asi:1e-108', 7.5e-16, prefix=2)


def test_squeeze_regression_keeps_a_delta_wider_than_float64():
    close = np.array([1.5e308] * 6 + [-1.5e308])
    _assert_last(_bars(close), 'ttm_squeeze:4', -1.3125e308, prefix=5)


def test_center_of_gravity_keeps_a_subnormal_sum_after_large_cancellation():
    _assert_last(_bars([Q, 1e308, -1e308]), 'cog:3', -np.inf, exact=True)


def test_center_of_gravity_keeps_a_zero_sum_after_large_cancellation():
    _assert_last(_bars([Q, -Q, 1e308, -1e308]), 'cog:4', np.nan, exact=True)


@pytest.mark.parametrize('period', [3, 10, 30])
@pytest.mark.parametrize('exponent', range(1012, 1018))
@pytest.mark.parametrize('path', ['exec', 'cache', 'append'])
def test_center_of_gravity_preserves_scale(period, exponent, path):
    close = np.random.default_rng(42).uniform(80., 100., 64)
    directive = f'cog:{period}'
    expected = _run({'close': close}, directive)
    large = np.ldexp(close, exponent)
    if path == 'exec':
        actual = _run({'close': large}, directive)
    elif path == 'cache':
        actual = DataFrame({'close': large})[directive].to_numpy(dtype='float64')
    else:
        prefix = period - 1
        live = DataFrame({'close': large[:prefix]})
        live[directive]
        for price in large[prefix:]:
            live.append({'close': float(price)})
            live[directive]
        actual = live[directive].to_numpy(dtype='float64')
    assert_exact(actual, expected, directive)


def test_center_of_gravity_recovers_a_denominator_overflow_with_finite_numerator():
    close = np.array([-5 / 8, 15 / 16, 7 / 4, 1 / 16])
    directive = 'cog:3'
    expected = _run({'close': close}, directive)
    large = {'close': np.ldexp(close, 1023)}
    assert_exact(_run(large, directive), expected, directive)
    _assert_paths_match(directive, large, expected, prefix=3)


@pytest.mark.parametrize('period, seed', [(10, 5), (30, 2)])
def test_center_of_gravity_keeps_weight_rounding_in_a_mixed_scale_window(period, seed):
    close = np.random.default_rng(seed).uniform(80., 100., period)
    close[0] = 0.
    directive = f'cog:{period}'
    expected = _run({'close': close}, directive)
    large = np.ldexp(close, 1017)
    # This price cannot survive lowering and is too small to change either rounded sum.
    large[0] = Q
    data = {'close': large}
    assert_exact(_run(data, directive), expected, directive)
    _assert_paths_match(directive, data, expected, prefix=period - 1)


def test_marubozu_keeps_the_subnormal_shadow_threshold():
    prices = np.array([2 * Q] * 10 + [20 * Q] * 2)
    data = dict(open=np.zeros(12), low=np.zeros(12), high=prices, close=prices)
    _assert_last(data, 'cdl.marubozu', 100., prefix=10, exact=True)


@pytest.mark.parametrize('line', ['plus', 'minus'])
def test_vortex_does_not_round_the_two_window_means_before_the_ratio(line):
    _assert_last(_bars([Q, 2 * Q, 2 * Q, 2 * Q]), f'vortex.{line}:3', 1., prefix=2, exact=True)


def test_brar_does_not_round_the_two_window_means_before_the_ratio():
    data = dict(open=np.full(3, Q), high=np.array([2 * Q, Q, Q]), low=np.array([0., Q, Q]))
    _assert_last(data, 'brar.ar:3', 100., exact=True)


def test_volume_ratio_keeps_half_weight_on_the_smallest_positive_volume():
    _assert_last(_bars([1., 1., 1.], Q), 'vr:1', 100., exact=True)


def test_relative_vigor_does_not_round_weighted_price_differences_before_the_ratio():
    data = dict(high=np.array([0., 0., 0., Q]), close=np.array([0., 0., 0., Q]),
                low=np.zeros(4), open=np.zeros(4))
    _assert_last(data, 'relative_vigor:1', 1., exact=True)


@pytest.mark.parametrize('directive,warmup', [('relative_vigor:1', 3), ('relative_vigor.signal:1', 6)])
@pytest.mark.parametrize('path', ['exec', 'cache', 'single-append', 'batch-append', 'restore'])
def test_relative_vigor_recovers_cancellation_with_in_band_prices(directive, warmup, path):
    # At row 7 the ordinary weighted sum rounds (1 + 2*big - 2*big + 0) to zero.
    # Both exact sums are 1, so the RVI and its fully warmed signal are 1.
    big = 2. ** 54
    values = np.array([2., 2., 2., 2., 0., -big, big, 1., 2., 2., 2.])
    zeros = np.zeros_like(values)
    data = dict(open=zeros, high=values, low=zeros, close=values)

    def frame(start, end=None):
        return DataFrame({name: column[start:end] for name, column in data.items()})

    expected = np.array([np.nan] * warmup + [1.] * (len(values) - warmup))
    if path == 'exec':
        assert_exact(_run(data, directive), expected)
        return
    if path == 'cache':
        live = frame(0)
    elif path == 'single-append':
        live = frame(0, 7)
        live[directive]
        for i in range(7, len(values)):
            live.append({name: float(column[i]) for name, column in data.items()})
            assert_exact(live[directive].to_numpy(dtype='float64'), expected[:i + 1])
    elif path == 'batch-append':
        live = frame(0, 6)
        live[directive]
        live.append(frame(6))
    else:
        live = frame(0, 8)
        live[directive]
        live = pickle.loads(pickle.dumps(live))
        live.append(frame(8))
        # A restored signal state must carry the recovered row into the next windows.
        assert_exact(live[directive].to_numpy(dtype='float64')[8:], expected[8:])
    assert_exact(live[directive].to_numpy(dtype='float64'), expected)


@pytest.mark.parametrize('signal', [False, True])
def test_relative_vigor_recovers_only_a_cancelled_numerator_with_positive_ranges(signal):
    close = np.array([2., 2., 2., 2., 0., -2. ** 54, 2. ** 54, 1., 2., 3., 4.])
    # Wide but in-band ranges make the recovered ratio visible in the signal at row 10.
    high = np.array([2. ** 55] * 8 + [2. ** 200] * 3)
    data = dict(open=np.zeros(len(close)), high=high, low=-high, close=close)
    directive = 'relative_vigor.signal:1' if signal else 'relative_vigor:1'

    def weighted(values, i):
        a, b, c, d = values[i - 3:i + 1][::-1]
        return (a + 2 * b + 2 * c + d) / 6

    rvi = [np.nan] * 3 + [weighted(close, i) / weighted(2 * high, i) for i in range(3, len(close))]
    rvi[7] = 1. / (12 * high[7])  # The exact weighted numerator is 1, before dividing by 6.
    expected = np.array([np.nan] * 6 + [weighted(rvi, i) for i in range(6, len(close))] if signal else rvi)

    assert_exact(_run({name: values[:8] for name, values in data.items()}, directive), expected[:8])
    assert_exact(_run(data, directive), expected)
    _assert_paths_match(directive, data, expected, prefix=6)
    frame = DataFrame(data)
    frame[directive]
    restored = pickle.loads(pickle.dumps(frame))
    outside = dict(open=0., high=2. ** 401, low=-2. ** 55, close=2.)
    extended = {name: np.append(column, outside[name]) for name, column in data.items()}
    batch = _run(extended, directive)
    assert_exact(batch[:-1], expected)
    restored.append(outside)
    assert_exact(restored[directive].to_numpy(dtype='float64'), batch)


@pytest.mark.parametrize('close, ratio', [(0., np.nan), (1., np.inf), (-1., -np.inf)])
def test_relative_vigor_keeps_its_true_zero_denominator_result(close, ratio):
    zero = np.zeros(5)
    data = dict(open=zero, high=zero, low=zero, close=np.full(5, close))
    expected = np.array([np.nan] * 3 + [ratio] * 2)
    assert_exact(_run(data, 'relative_vigor:1'), expected)
    _assert_paths_match('relative_vigor:1', data, expected, prefix=4)


@pytest.mark.parametrize('method, expected', [('std', 7.442974654445252e-164), ('corr', 1.)])
def test_exponentially_weighted_moments_retain_decayed_magnitudes(method, expected):
    prices = np.array([0.] + [1e-100] * 420)
    close = DataFrame({'close': prices})['close']
    window = close.ewm(alpha=.5, adjust=False)
    actual = window.std() if method == 'std' else window.corr(close)
    np.testing.assert_allclose(actual.to_numpy()[-1], expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize('window', ['rolling', 'expanding'])
@pytest.mark.parametrize('x, y, expected', [
    ([1e154, 3e154, 1e154, 3e154], [1e154, 3e154, 1e154, 3e154], 1e308 * (4. / 3.)),
    ([1.5e308, -1.5e308, 1.5e308], [1., 1., 1.], 0.),
])
def test_window_covariance_recovers_an_unrepresentable_intermediate(window, x, y, expected):
    frame = DataFrame(dict(x=x, y=y))
    rolling = frame['x'].rolling(len(x)) if window == 'rolling' else frame['x'].expanding()
    np.testing.assert_allclose(rolling.cov(frame['y']).to_numpy()[-1], expected, rtol=1e-12, atol=0)
