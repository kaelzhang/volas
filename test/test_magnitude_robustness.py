"""Every directive follows the scale of its inputs, at every magnitude a float holds.

A finite input never gives a wrong number, a zero or a NaN where the true result is a
number, nor a number where it overflows: prices or volumes scaled by a power of two give
the unscaled result scaled by the directive's own degree — whether the arithmetic on the
way passes ``1.8e308`` (a seed's sum, an EMA step between opposite extremes, a typical
price, ``price · volume``, a running total that passes the range and comes back) or a
constant of TA-Lib's compares a price-scaled quantity (a range, a sum of true ranges)
against an absolute ``1e-14``. The live path (rows appended one at a time) gives the
batch result bit for bit.

An input the scaling itself carries past the range is ``±inf``, a missing value: the
reference is the unscaled data with the same rows missing.
"""

import time

import numpy as np
import pytest

from scripts.count_indicators import count
from test.exact import assert_exact
from test.harness.inventory import lines
from test.test_infinity_missing import DIRECTIVES
from test.test_missing_rows import BASE, _production_lines
from volas import DataFrame, directive_stringify

PRICE = ('open', 'high', 'low', 'close')
# 2^1014: the largest power that keeps every volume of BASE (up to 900) finite
EXPONENTS = {'price': (1016, 600, 300, -300, -600, -960), 'volume': (1016, 1014, 600, 300, -300, -600, -960)}


def _run(data, directive):
    return np.asarray(DataFrame(data).exec(directive, dtype='float64'), dtype='float64')


def _scaled(e, which):
    out = {k: v.copy() for k, v in BASE.items()}
    for k in out:
        if (k in PRICE) == (which == 'price') and k != 'periods':
            out[k] = np.ldexp(out[k], e)
    return out


def _masked(probe):
    out = {k: v.copy() for k, v in BASE.items()}
    for k in out:
        out[k][~np.isfinite(probe[k])] = np.nan
    return out


def _degree(base, probe, e):
    ok = np.isfinite(base) & (base != 0)
    if not ok.any():
        return 0
    with np.errstate(all='ignore'):
        g = np.log2(np.abs(probe[ok] / base[ok])) / e
    r = np.round(np.median(g))
    return int(r) if np.allclose(g, r, atol=1e-6) else None


def _appended(data, directive, k=3):
    n = len(data['close'])
    frame = DataFrame({c: v[:n - k] for c, v in data.items()})
    frame.exec(directive, dtype='float64')
    for i in range(n - k, n):
        frame.append({c: float(v[i]) for c, v in data.items()})
    return np.asarray(frame.exec(directive, dtype='float64'), dtype='float64')


def _same_bits(a, b):
    return all(x.tobytes() == y.tobytes() or (np.isnan(x) and np.isnan(y)) for x, y in zip(a, b))


@pytest.mark.parametrize('which', ['price', 'volume'])
@pytest.mark.parametrize('directive', [d for d in DIRECTIVES if not d.startswith('linearreg_angle')])
def test_a_directive_follows_the_scale_of_its_inputs_at_every_magnitude(directive, which):
    base = _run(BASE, directive)
    g = _degree(base, _run(_scaled(10, which), directive), 10)
    assert g is not None, f'{directive} is not homogeneous in its {which}'
    for e in EXPONENTS[which]:
        data = _scaled(e, which)
        got = _run(data, directive)
        ref = _run(_masked(data), directive)
        with np.errstate(all='ignore'):
            want = np.ldexp(ref, e * g)
        asked = np.isfinite(ref) & np.isfinite(want) & ((ref == 0) | (np.abs(want) >= 2.3e-308))
        with np.errstate(all='ignore'):
            wrong = asked & ~(np.isclose(got, want, rtol=1e-6, atol=0) | ((want == 0) & (got == 0)))
        assert not wrong.any(), f'{directive} {which} 2^{e}: row {np.flatnonzero(wrong)[0]} got {got[wrong][0]!r}, want {want[wrong][0]!r}'
        assert _same_bits(_appended(data, directive), got), f'{directive} {which} 2^{e}: live rows differ from the batch'


def test_a_running_total_that_passes_the_range_comes_back():
    big = 2.0 ** 1022  # its multiples up to 2^1023 are exact
    data = {'close': np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 2.0]), 'volume': np.array([big] * 7 + [1.0])}
    # OBV: big, 2·big, 3·big, 4·big (past the range), then back down by big, and +1
    got = _run(data, 'obv')
    assert list(got[:3]) == [big, 2 * big, 3 * big]
    assert got[3] == np.inf
    assert list(got[4:]) == [3 * big, 2 * big, big, big + 1.0]
    assert _same_bits(_appended(data, 'obv', 5), got)


def test_a_bar_range_below_tas_absolute_zero_is_a_range():
    # TA-Lib reads `high - low < 1e-14` as no range at all; prices near 1e-20 have
    # ranges of that size and a balance of power like any other bar
    data = {k: v * 1e-20 for k, v in BASE.items() if k in PRICE}
    data['volume'] = BASE['volume']
    unscaled = _run(BASE, 'bop')
    got = _run(data, 'bop')
    assert np.allclose(got, unscaled, rtol=1e-12)
    assert np.abs(got).max() > 0


def test_a_decayed_true_range_keeps_tas_zero_at_ordinary_prices():
    # After a long flat run Wilder's TR sum decays below 1e-14: at a price level of 1 or
    # more that is TA-Lib's zero (DI 0); scaled with the prices below that level
    n = 900
    close = np.concatenate([100 + np.cumsum(np.random.default_rng(3).standard_normal(60)), np.full(n - 60, 100.0)])
    data = {'high': close + 0.0, 'low': close + 0.0, 'close': close}
    data['high'][:60] += 1.0
    data['low'][:60] -= 1.0
    di = _run(data, 'plus_di:14')
    assert di[-1] == 0.0 and di[-500] > 0.0
    # at prices of 2^-300 the bound scales with the price: DI is the same number until
    # the decayed sum is negligible beside the price, and then zero as well
    small = _run({k: np.ldexp(v, -300) for k, v in data.items()}, 'plus_di:14')
    assert _same_bits(small[:200], di[:200])
    assert small[-1] == 0.0


def test_mavp_trima_appends_in_the_time_of_its_largest_period():
    rng = np.random.default_rng(1)
    n = 3000
    close = 100 + np.cumsum(rng.standard_normal(n + 10))
    periods = rng.integers(1, 60, n + 10).astype(float)

    def per_append(matype):
        frame = DataFrame({'close': close[:n], 'p': periods[:n]})
        directive = f'mavp:1,600,{matype}@close,p'
        frame[directive]
        t = time.process_time()
        for i in range(n, n + 10):
            frame.append({'close': close[i], 'p': periods[i]})
            frame[directive]
        return time.process_time() - t

    # a TRIMA stage carries three slides, as an SMA stage one: per row they cost alike
    assert per_append(5) < 6 * per_append(0)
    frame = DataFrame({'close': close, 'p': periods})
    live = DataFrame({'close': close[:n], 'p': periods[:n]})
    live['mavp:1,600,5@close,p']
    for i in range(n, n + 10):
        live.append({'close': close[i], 'p': periods[i]})
    assert _same_bits(live['mavp:1,600,5@close,p'].to_numpy(), frame.exec('mavp:1,600,5@close,p'))


def test_whole_column_and_ewm_means_of_the_largest_floats():
    big = np.finfo(float).max
    frame = DataFrame({'x': [big, big, big / 2]})
    # the plain sum's roundings in a range that holds it
    low = [x * 2.0 ** -64 for x in (big, big, big / 2)]
    assert frame['x'].mean() == (low[0] + low[1] + low[2]) / 3 * 2.0 ** 64
    assert np.isfinite(frame['x'].ewm(span=3).mean().to_numpy()).all()
    assert np.isfinite(frame.mean().to_numpy()).all()


def _scale_bars(data, exponents):
    return {
        name: np.ldexp(values, exponents[0] if name in PRICE else exponents[1])
        if name != 'periods' else values
        for name, values in data.items()
    }


def _assert_paths_match(directive, large, actual, prefix):
    def frame(start, stop=None):
        return DataFrame({name: values[start:stop] for name, values in large.items()})

    def values(frame):
        return frame[directive].to_numpy(dtype='float64')

    assert_exact(values(frame(0)), actual, f'{directive}: cached batch')
    live = frame(0, prefix)
    assert_exact(values(live), actual[:prefix], f'{directive}: cached prefix')
    for row in range(prefix, len(actual)):
        live.append({name: float(series[row]) for name, series in large.items()})
        assert_exact(values(live), actual[:row + 1], f'{directive}: append {row}')

    bulk = frame(0, prefix)
    values(bulk)
    bulk.append(frame(prefix))
    assert_exact(values(bulk), actual, f'{directive}: bulk append')


def _assert_magnitude_matches(directive, normal, exponents, degree, *, prefix):
    large = _scale_bars(normal, exponents)
    actual = _run(large, directive)
    with np.errstate(over='ignore'):
        expected = np.ldexp(_run(normal, directive), sum(e * g for e, g in zip(exponents, degree)))
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0, err_msg=directive)
    _assert_paths_match(directive, large, actual, prefix)


@pytest.mark.parametrize('directive,price_degree', [('vwma:3', 1), ('mfi:3', 0)])
def test_weighted_price_windows_fit_price_and_volume_together(directive, price_degree):
    close = np.array([1., 1.2, .9, 1.4, .8])
    normal = {name: close for name in PRICE}
    normal['volume'] = np.array([1., 2., 3., 4., 5.])
    _assert_magnitude_matches(directive, normal, (664, 664), (price_degree, 0), prefix=3)


@pytest.mark.parametrize('directive,price_degree', [
    ('atr:3', 1), ('natr:3', 0), ('kcw:3,3,2', 0), ('kama:3', 1), ('ma:3,6', 1),
    ('apo:2,3,6', 1), ('ppo:2,3,6', 0), ('macdext:2,6,3,6', 1), ('mavp:2,3,6@close,periods', 1),
])
def test_large_positive_ranges_keep_their_seed_and_efficiency(directive, price_degree):
    close = np.array([.8, 1.4, .7, 1.5, .6, 1.4, .55, 1.45, .65, 1.3])
    normal = dict(close=close, open=close, high=np.array([1., 1.5, 1.2, 1.6, 1.1, 1.55, 1., 1.6, 1., 1.5]),
                  low=np.array([.5, .6, .5, .6, .5, .6, .5, .6, .5, .6]), periods=np.full(len(close), 3.))
    _assert_magnitude_matches(directive, normal, (1023, 0), (price_degree, 0), prefix=4)


@pytest.mark.parametrize('directive,price_degree', [
    ('rsv:2', 0), ('stoch.k:2,1,0', 0), ('stochf.k:2', 0), ('kdj.k:2,3', 0),
    ('dev:2', 1), ('bbw:2', 0),
])
def test_opposite_sign_values_fit_before_taking_differences(directive, price_degree):
    close = np.array([0., 1.25, -1.375, 1.25, -1.375, .125])
    normal = dict(close=close, high=np.full(len(close), 1.25), low=np.full(len(close), -1.375))
    _assert_magnitude_matches(directive, normal, (1023, 0), (price_degree, 0), prefix=2)


@pytest.mark.parametrize('method', ['var', 'cov'])
def test_large_ewm_mean_does_not_turn_an_overflowing_moment_into_nan(method):
    series = DataFrame({'close': np.ldexp(np.array([1., 1.5, 1.2, 1.6]), 1023)})['close']
    window = series.ewm(span=3)
    moment = window.var() if method == 'var' else window.cov(series)
    np.testing.assert_array_equal(moment.to_numpy(), [np.nan, np.inf, np.inf, np.inf])


def _extreme_bars(kind):
    if kind == 'weighted':
        return {name: values / 128 if name in PRICE else values / 512 if name == 'volume' else values
                for name, values in BASE.items()}, (664, 664)
    rng = np.random.default_rng(7)
    n = len(BASE['close'])
    if kind == 'positive':
        low = rng.integers(48, 80, n) / 128
        high = rng.integers(152, 220, n) / 128
    else:
        low = rng.integers(-220, -144, n) / 128
        high = rng.integers(144, 220, n) / 128
    span = high - low
    close = low + span * (rng.integers(4, 28, n) / 32)
    open_ = low + span * (rng.integers(4, 28, n) / 32)
    return dict(open=open_, high=high, low=low, close=close,
                volume=BASE['volume'], periods=BASE['periods']), (1023, 0)


# The production inventory knows operand-required commands. The harness inventory
# also enumerates every candlestick detector. Repeat needs a boolean operand.
MAGNITUDE_FORMS = sorted(
    {line.form + line.series_suffix for line in _production_lines()}
    | {line.form + line.series_suffix for line in lines() if line.executes}
    | {'repeat:3@(close > open)'}
)


def test_extreme_bar_matrix_covers_every_registered_output_line():
    def head(form):
        return directive_stringify(form).split(':')[0].split('@')[0]

    assert {head(form) for form in count()['forms']} <= {head(form) for form in MAGNITUDE_FORMS}


def _magnitude_reference(directive, normal, exponents):
    if directive.split(':')[0] == 'linearreg_angle':
        # atan is not homogeneous. Apply it to the rescaled slope.
        slope = _run(normal, directive.replace('linearreg_angle', 'linearreg_slope', 1))
        return np.rad2deg(np.arctan(np.ldexp(slope, exponents[0])))
    plain = _run(normal, directive)
    degree = []
    for axes in ((8, 0), (0, 8)):
        probe = _run(_scale_bars(normal, axes), directive)
        g = _degree(plain, probe, 8)
        assert g is not None, f'{directive}: cannot infer scale degree for {axes}'
        degree.append(g)
    return np.ldexp(plain, sum(e * g for e, g in zip(exponents, degree)))


@pytest.mark.parametrize('kind', ['weighted', 'positive', 'opposite'])
@pytest.mark.parametrize('directive', MAGNITUDE_FORMS)
@pytest.mark.parametrize('check', ['scale', 'paths'])
def test_registry_on_extreme_finite_bars(directive, kind, check):
    normal, exponents = _extreme_bars(kind)
    large = _scale_bars(normal, exponents)
    actual = _run(large, directive)
    if check == 'scale':
        with np.errstate(over='ignore'):
            expected = _magnitude_reference(directive, normal, exponents)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0, err_msg=directive)
    else:
        _assert_paths_match(directive, large, actual, len(actual) - 4)


@pytest.mark.parametrize('directive,sign', [('plus_dm:3', 1), ('minus_dm:3', -1)])
@pytest.mark.parametrize('gap', [1, 4])
def test_directional_movement_returns_to_range_after_an_overflowing_gap(directive, sign, gap):
    price = sign * np.array([-1.5] * gap + [1.5] * 8)
    data = {name: price for name in PRICE}
    _assert_magnitude_matches(directive, data, (1023, 0), (1, 0), prefix=3)


@pytest.mark.parametrize('directive', ['plus_dm:1', 'minus_dm:1'])
def test_one_direction_still_wins_when_both_candidate_differences_overflow(directive):
    # Explicit high/low operands may cross. Both raw differences overflow, but
    # the direction with the larger difference still wins.
    high = np.array([-1.5, 1.5, 1.625, 1.625])
    low = np.array([1.25, -1.5, -1.5, -1.5])
    if directive.startswith('minus'):
        high, low = -low, -high
    _assert_magnitude_matches(directive, {'high': high, 'low': low}, (1023, 0), (1, 0), prefix=2)


@pytest.mark.parametrize('directive', ['plus_di:5', 'minus_di:5', 'dx:5', 'adx:5', 'adxr:5',
                                       'mass_index:3', 'imi:5', 'ultosc:3,5,7', 'chop:5',
                                       'vortex.plus:5', 'vortex.minus:5'])
def test_wide_prices_first_enter_after_an_ordinary_prefix(directive):
    data, exponents = _extreme_bars('opposite')
    prefix = 32
    # The unscaled prefix of the live frame is ordinary and already has a state.
    # Scale only the tail, retaining earlier tiny values in the reference.
    actual = {name: vals[:prefix + 12].copy() for name, vals in data.items()}
    reference = {name: vals.copy() for name, vals in actual.items()}
    for name in PRICE:
        actual[name][prefix:] = np.ldexp(actual[name][prefix:], exponents[0])
        reference[name][:prefix] = np.ldexp(reference[name][:prefix], -exponents[0])
    plain = _run(actual, directive)
    expected = _run(reference, directive)
    # The scaled-down prefix is subnormal. Compare the tail after a full
    # window and require bitwise path agreement over the entire history.
    np.testing.assert_allclose(plain[prefix + 7:], expected[prefix + 7:], rtol=1e-6, atol=0)
    _assert_paths_match(directive, actual, plain, prefix)


@pytest.mark.parametrize('directive,degree', [
    ('supertrend:2,0.25', 1),
    ('supertrend.direction:2,0.25', 0),
    ('ttm_squeeze.on:2,0.5,0.1', 0),
])
def test_a_narrow_tr_channel_can_be_read_when_its_true_range_overflows(directive, degree):
    close = np.resize([1.25, -1.25], 9)
    data = {'high': np.full(len(close), 1.75), 'low': np.full(len(close), -1.75), 'close': close}
    _assert_magnitude_matches(directive, data, (1023, 0), (degree, 0), prefix=4)


@pytest.mark.parametrize('directive, setup, trigger, signal', [
    ('style.piercing', (1.25, 1.375, -1.375, -1.25), (-1.5, .5, -1.625, .25), 100.),
    ('style.darkcloudcover:0.75', (-.5, 1.625, -.625, 1.5), (1.75, 1.875, -.375, -.25), -100.),
])
def test_candle_body_is_available_to_the_penetration_threshold(directive, setup, trigger, signal):
    quiet = (.125, .375, -.125, .25)
    normal = dict(zip(PRICE, np.array([quiet] * 10 + [setup, trigger] + [quiet] * 14).T))
    assert _run(normal, directive)[11] == signal
    _assert_magnitude_matches(directive, normal, (1023, 0), (0, 0), prefix=10)


def test_candle_range_recovery_keeps_subnormal_prices_in_a_wide_window():
    tiny = np.nextafter(0., 1.)
    # The wide candle contributes to all the thresholds, but the upper shadow and
    # the body gap on the detection row are both only a few subnormal units.
    wide = (-1.25e308, 1.375e308, -1.375e308, 1.25e308)
    flat = (0., 0., 0., 0.)
    prev = (3 * tiny, 4 * tiny, 3 * tiny, 3 * tiny)
    hammer = (tiny, 2 * tiny, tiny, tiny)
    data = dict(zip(PRICE, np.array([flat, wide] + [flat] * 8 + [prev, hammer] + [flat] * 12).T))
    directive = 'style.invertedhammer'
    actual = _run(data, directive)
    expected = np.zeros(len(actual))
    expected[:11] = np.nan
    expected[11] = 100.
    assert_exact(actual, expected)
    _assert_paths_match(directive, data, actual, 10)


@pytest.mark.parametrize('directive', [
    'rsi:1', 'rsi:3', 'cmo:3', 'crsi:3,2,3', 'stochrsi.k:3,3,2',
    'stochrsi.d:3,3,2', 'stochrsi.d:3,3,2,1', 'tsi:3,2',
    'stoch_momentum:3,2,2', 'stoch_momentum.signal:3,2,2',
    'relative_vigor:3', 'relative_vigor.signal:3', 'brar.ar:3', 'brar.br:3',
    'beta:3@close,periods',
])
def test_oscillator_continuations_cross_into_and_out_of_overflowing_ranges(directive):
    close = np.array([.5, .125, .375, .25, .5, .125, .375, .25, .5,
                      -1.625, 1.625, -1.375, .25, .375, .125, .5, .25, .125, .375, .25])
    high = np.maximum(close, .5) + .125
    low = np.minimum(close, .125) - .125
    normal = dict(close=close, open=np.full_like(close, .375), high=high, low=low,
                  periods=np.resize(np.array([1., 3., 2.]), close.size))
    _assert_magnitude_matches(directive, normal, (1023, 0), (0, 0), prefix=9)


def test_relative_vigor_signal_recovers_a_large_ratio_of_bounded_prices():
    # Each input fits the cached upper bound, but doubling the RVI ratio
    # inside the signal's weighted sum already overflows.
    data = dict(open=np.zeros(12), high=np.full(12, 2. ** -623),
                low=np.zeros(12), close=np.full(12, 2. ** 400))
    directive = 'relative_vigor.signal:1'
    expected = np.full(12, 2. ** 1023)
    expected[:6] = np.nan
    assert_exact(_run(data, directive), expected)
    _assert_paths_match(directive, data, expected, 5)


def test_ttm_momentum_regresses_differences_wider_than_its_bounded_inputs():
    # With n=2 the fit reads its last difference. At row 2 the close is -1,
    # the extrema midpoint is 1 and the close mean is 0, so the delta is -1.5.
    close = np.array([1., 1., -1., 1., -1., 1., 1., -1.])
    data = dict(high=np.ones_like(close), low=np.ones_like(close), close=close)
    directive = 'ttm_squeeze:2'
    ordinary = _run(data, directive)
    assert ordinary[2] == -1.5
    scaled = {name: np.ldexp(row, 400) for name, row in data.items()}
    expected = np.ldexp(ordinary, 400)
    assert_exact(_run(scaled, directive), expected)
    _assert_paths_match(directive, scaled, expected, 3)


@pytest.mark.parametrize('cycle', [[2e-153, 1.0], [2e-153, 2e-153, 1.0]], ids=['nonzero-anchor', 'zero-anchor'])
def test_beta_recovers_an_overflowing_centred_product_with_finite_sums(cycle):
    # Individual squared deviations and their sum are finite, but the product
    # used to centre the sum can overflow. Identical returns have unit slope.
    prices = np.resize(cycle, 120)
    data = {'close': prices, 'other': prices}
    directive = 'beta:100@close,other'
    expected = np.ones(len(prices))
    expected[:100] = np.nan
    actual = _run(data, directive)
    assert_exact(actual, expected)
    _assert_paths_match(directive, data, actual, 108)


def test_tsi_percent_factor_does_not_overflow_before_division():
    normal = {'close': np.array([.125, 1.75, .125, 1.5, .125])}
    _assert_magnitude_matches('tsi:1,1', normal, (1023, 0), (0, 0), prefix=2)


def test_money_flow_reads_the_ratio_when_only_the_combined_sum_overflows():
    close = np.array([1.75, 1.5, 1.25, 1.375, 1.25])
    normal = {name: close for name in PRICE}
    normal['volume'] = np.array([.5, .625, .8475, .004, .5])
    _assert_magnitude_matches('mfi:3', normal, (0, 1023), (0, 0), prefix=4)


@pytest.mark.parametrize('directive,degree', [('atr:2', 1), ('natr:2', 0), ('kcw:2,2,2', 0)])
def test_atr_keeps_an_overflowing_range_until_the_result_can_be_read(directive, degree):
    normal = dict(high=np.array([1.75, 1.75, 1.75, 1., 1., 1.]),
                  low=np.array([-1.75, -1.75, -1.75, .75, .75, .75]),
                  close=np.array([.875, .875, .875, .875, .875, .875]))
    _assert_magnitude_matches(directive, normal, (1023, 0), (degree, 0), prefix=3)


def test_period_one_atr_keeps_subnormal_true_range_after_a_wide_bar():
    large = dict(high=np.array([1e308, 1e308, 1e-320, 1e-320]),
                 low=np.array([-1e308, -1e308, 0., 0.]), close=np.zeros(4))
    expected = np.array([np.nan, np.inf, 1e-320, 1e-320])
    actual = _run(large, 'atr:1')
    assert_exact(actual, expected)
    _assert_paths_match('atr:1', large, actual, 2)


def test_force_index_can_seed_from_forces_beyond_float_range():
    normal = dict(close=np.array([0., 1., 0., 0., 0., 1., 0., 0.]),
                  volume=np.array([1., 1., 1., 1., 1., 1., .5, 1.]))
    _assert_magnitude_matches('efi:3', normal, (664, 664), (1, 1), prefix=3)


def test_ease_of_movement_averages_opposite_out_of_range_terms():
    high = np.array([1.625, .625, 1.625, .625, 1.625])
    normal = dict(high=high, low=high - 1., volume=np.full(len(high), 1e8))
    _assert_magnitude_matches('emv:2', normal, (1023, 996), (2, -1), prefix=2)


def test_acceleration_band_can_average_an_out_of_range_edge():
    normal = dict(high=np.array([.5, .5, 1.5, .5, .5]), low=np.array([0., 0., -.5, 0., 0.]))
    _assert_magnitude_matches('accbands.lower:2', normal, (1023, 0), (1, 0), prefix=2)


@pytest.mark.parametrize('directive', ['asi', 'wad'])
def test_cumulative_price_change_can_cancel_an_out_of_range_increment(directive):
    close = np.array([0., 1.25, -1.25, 0., .5])
    normal = {name: close for name in PRICE}
    if directive == 'wad':
        normal.update(high=np.full(len(close), 1.5), low=np.full(len(close), -1.5))
    _assert_magnitude_matches(directive, normal, (1023, 0), (1, 0), prefix=2)


def test_extended_sar_recovers_after_an_out_of_range_reversal_offset():
    normal = dict(high=np.array([1.5, 1.75, 1.25, 1.25, 1.25, 1.25, 1.25]),
                  low=np.array([-.75, -.875, -.875, -.875, -.875, -.875, -.875]))
    _assert_magnitude_matches('sarext:0,0.5,0.1,0.1,0.1,0.1,0.1,0.1', normal, (1023, 0), (1, 0), prefix=2)


@pytest.mark.parametrize('directive', ['sar:0,0', 'sarext:0,0,0,0,0,0,0,0'])
def test_zero_sar_acceleration_leaves_an_opposite_sign_stop_defined(directive):
    normal = dict(high=np.full(5, 1.5), low=np.array([-.75, -1., -.875, -.75, -.5]))
    _assert_magnitude_matches(directive, normal, (1023, 0), (1, 0), prefix=2)


def test_keltner_width_retains_subnormal_multiplier_precision():
    big = np.ldexp(1.5, 1023)
    data = dict(high=np.full(4, big), low=np.full(4, -big),
                close=np.full(4, np.ldexp(1.75, -960)))
    directive = 'kcw:1,1,5e-324'
    # ATR is 1.5·2^1024, so multiplying by 2·2^-1074 and dividing by
    # 1.75·2^-960 must carry the exponent without rounding the multiplier.
    expected = np.array([np.nan, *([np.ldexp(1.5 / 1.75, 911)] * 3)])
    actual = _run(data, directive)
    assert_exact(actual, expected)
    _assert_paths_match(directive, data, actual, 2)


def test_zero_volume_can_clear_an_oversized_force_index():
    directive = 'efi:2'
    normal = dict(close=np.array([-1., 1., 1., -1., -1.]),
                  volume=np.array([1., 2., 0., 0., 0.]))
    data = _scale_bars(normal, (1023, 0))
    with np.errstate(over='ignore'):
        expected = np.ldexp(_run(normal, directive), 1023)
    assert np.isposinf(expected[2]) and 0 < expected[3] < expected[2]
    actual = _run(data, directive)
    assert_exact(actual, expected)
    _assert_paths_match(directive, data, actual, 3)


def test_ease_of_movement_divides_an_oversized_midpoint_change():
    directive = 'emv:1'
    normal = dict(high=np.array([-1.5, 1.5, 1.5]),
                  low=np.array([-1.5, np.nextafter(1.5, 0.), np.nextafter(1.5, 0.)]),
                  volume=np.ones(3))
    data = _scale_bars(normal, (1023, 1023))
    expected = np.ldexp(_run(normal, directive), 1023)
    assert np.isfinite(expected[1]) and expected[1] > 0
    actual = _run(data, directive)
    assert_exact(actual, expected)
    _assert_paths_match(directive, data, actual, 1)


def test_ease_of_movement_keeps_a_volume_that_enters_the_subnormal_range():
    directive = 'emv:1'
    # Distance = 2^-701, range = 2^-700, volume = 2^-1022.
    data = dict(high=np.array([0., np.ldexp(1., -700), np.ldexp(1., -700)]),
                low=np.zeros(3), volume=np.full(3, np.finfo(float).tiny))
    actual = _run(data, directive)
    assert_exact(actual, np.array([np.nan, np.ldexp(1e8, -379), 0.]))
    _assert_paths_match(directive, data, actual, 1)


@pytest.mark.parametrize('directive', ['rsi:2', 'cmo:2', 'tsi:2,2'])
def test_oscillator_seed_scales_overflowing_price_differences(directive):
    close = np.array([-1., 1., -1., 1., 0., 0., 1.])
    data = dict(close=np.ldexp(close, 1023))
    expected = _run(dict(close=close), directive)
    assert np.isfinite(expected[3])
    actual = _run(data, directive)
    assert_exact(actual, expected)
    _assert_paths_match(directive, data, actual, 2)


def test_morning_star_accepts_large_penetration_with_bounded_prices():
    tiny = np.ldexp(1., -450)
    op = np.array([0.] * 10 + [tiny, -tiny, 0., 2.])
    close = np.array([tiny / 4] * 10 + [0., -tiny, 2., 2.])
    data = dict(open=op, high=np.maximum(op, close), low=np.minimum(op, close), close=close)
    # The first body has length 2^-450. Penetration asks the final
    # candle to close more than one unit above the first close of zero.
    directive = f'style.morningstar:{np.ldexp(1., 450):.17g}'
    actual = _run(data, directive)
    assert_exact(actual, np.array([np.nan] * 12 + [100., 0.]))
    _assert_paths_match(directive, data, actual, 12)


@pytest.mark.parametrize('wide_atr', [False, True], ids=['finite-result', 'signed-overflow'])
def test_keltner_width_defers_overflow_of_twice_a_finite_multiplier(wide_atr):
    mult = np.ldexp(1., 1023)
    if wide_atr:
        big = np.ldexp(1.5, 1023)
        data = dict(high=np.full(4, big), low=np.full(4, -big),
                    close=np.full(4, -np.ldexp(1.75, -960)))
        value = -np.inf
    else:
        data = dict(high=np.ones(4), low=np.full(4, .75), close=np.ones(4))
        value = mult / 2
    directive = f'kcw:1,1,{mult:.17g}'
    actual = _run(data, directive)
    assert_exact(actual, np.array([np.nan, value, value, value]))
    _assert_paths_match(directive, data, actual, 2)


@pytest.mark.parametrize('price,volume', [
    (1., np.nextafter(0., 1.)),
    (np.ldexp(1., 1023), 1e8),
], ids=['underflowing-volume', 'overflowing-distance'])
def test_ease_of_movement_keeps_zero_flow_for_a_flat_bar_with_positive_volume(price, volume):
    data = dict(high=np.array([-price, price, price]), low=np.array([-price, price, price]),
                volume=np.full(3, volume))
    actual = _run(data, 'emv:1')
    assert_exact(actual, np.array([np.nan, 0., 0.]))
    _assert_paths_match('emv:1', data, actual, 1)
