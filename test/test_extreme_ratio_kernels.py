import pickle
from decimal import Decimal, localcontext
from fractions import Fraction
from math import degrees, pi

import numpy as np
import pytest
from volas import DataFrame

from .exact import assert_exact, exact_mask, same_exact
from .test_pickle_copy import state_of

UNIT = np.nextafter(0.0, 1.0)
MAX = np.finfo(float).max


def assert_last(directive, columns, expected, *, append=False):
    full = DataFrame(columns)
    actual = full[directive].to_numpy()[-1]
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
    if append:
        head = DataFrame({name: values[:-1] for name, values in columns.items()})
        head[directive]
        head.append({name: values[-1] for name, values in columns.items()})
        assert head[directive].to_numpy()[-1] == actual


@pytest.mark.parametrize('numerator,denominator', [(UNIT, 1e-300), (1e-300, UNIT)])
def test_vr_preserves_a_one_sided_underflowed_mean(numerator, denominator):
    assert_last('vr:2', {'close': [1., 2., 1.], 'volume': [1., numerator, denominator]},
                (numerator / denominator) * 100, append=True)


@pytest.mark.parametrize('line,sign', [('plus', 1.), ('minus', -1.)])
def test_vortex_preserves_a_one_sided_underflowed_mean(line, sign):
    h, l = [0., sign * UNIT, 0.], [0., 0., -sign * 1e-300]
    if sign < 0:
        h, l = l, h
    assert_last(f'vortex.{line}:2', {'high': h, 'low': l, 'close': [0.] * 3},
                UNIT / (1e-300 + UNIT), append=True)


@pytest.mark.parametrize('numerator,denominator', [(UNIT, 1e-300), (1e-300, UNIT)])
@pytest.mark.parametrize('line', ['ar', 'br'])
def test_brar_preserves_a_one_sided_underflowed_mean(line, numerator, denominator):
    h, l = [numerator, 0.], [0., -denominator]
    if line == 'br':
        h, l = [0., *h], [0., *l]
    zeros = [0.] * len(h)
    assert_last(f'brar.{line}:2', {'high': h, 'low': l, 'open': zeros, 'close': zeros},
                (numerator / denominator) * 100, append=True)


@pytest.mark.parametrize('invert', [False, True])
def test_relative_vigor_preserves_a_one_sided_underflowed_weighted_term(invert):
    tiny, normal = [0., 0., 0., UNIT], [1e-300] * 4
    close, high = (normal, tiny) if invert else (tiny, normal)
    expected = 1e-300 / UNIT * 6 if invert else UNIT / 1e-300 / 6
    assert_last('relative_vigor:1', {'open': [0.] * 4, 'high': high, 'low': [0.] * 4,
                                    'close': close}, expected, append=True)


def _assert_recovered_window(command, columns, row, value):
    full = DataFrame(columns)
    result = full.exec(command, dtype='float64')
    assert result[row] == value
    assert_exact(full[command], result)
    for cut in range(1, len(result)):
        prefix = DataFrame({name: values[:cut] for name, values in columns.items()})
        assert_exact(prefix[command], result[:cut])
        assert_exact(prefix.exec(command, dtype='float64'), result[:cut])
        rows = [{name: values[i] for name, values in columns.items()} for i in range(cut, len(result))]
        restored = pickle.loads(pickle.dumps(prefix))
        restored.append(DataFrame({name: values[cut:] for name, values in columns.items()},
                                  index=list(range(cut, len(result)))))
        assert_exact(restored[command], result)
        for end, bar in enumerate(rows, cut + 1):
            prefix.append(bar)
            assert_exact(prefix[command], result[:end])


@pytest.mark.parametrize('small', [1., 1e-310])
@pytest.mark.parametrize('signal', [False, True])
def test_relative_vigor_preserves_a_remainder_after_opposite_overflows(small, signal):
    close = [1e308, small, small, -1e308, 2., 3., 4., 5.]
    open_ = [-1e308, 0., 0., 1e308, 0., 0., 0., 0.]
    columns = dict(open=open_, close=close, high=close, low=open_)
    command = 'relative_vigor.signal:1' if signal else 'relative_vigor:1'
    _assert_recovered_window(command, columns, 6 if signal else 3, 1.)


@pytest.mark.parametrize('close,expected', [(2., 1.), (3., 2.)])
def test_cmf_preserves_a_subnormal_remainder_after_opposite_overflows(close, expected):
    volume = [1e308, 1e308, 1e-310, -1e308, -1e308, 2., 3.]
    columns = dict(high=[2.] * 7, low=[0.] * 7, close=[close] * 7, volume=volume)
    _assert_recovered_window('cmf:5', columns, 4, expected)


def test_sum_preserves_a_subnormal_remainder_after_opposite_overflows():
    values = [1e308, 1e308, 1e-310, -1e308, -1e308, 1.]
    _assert_recovered_window('sum:5', {'close': values}, 4, values[2])


def test_sum_keeps_a_subnormal_tie_breaker_after_opposite_overflows():
    high = 2.**1000
    values = [1e308, 1e308, -1e308, -1e308, high, 2.**947, UNIT]
    _assert_recovered_window('sum:7', {'close': values}, 6, np.nextafter(high, np.inf))


def test_swma_preserves_a_small_remainder_after_weighted_terms_overflow():
    _assert_recovered_window('swma', {'close': [3 * UNIT, -1e308, 1e308, 3 * UNIT, 2.]}, 3, UNIT)


@pytest.mark.parametrize('command', ['wma:3', 'ma:3,2', 'mavp:3,3,2@close,p'])
@pytest.mark.parametrize('small', [2.**-600, -(2.**-600), UNIT, -UNIT])
@pytest.mark.parametrize('path', ['exec', 'cache', 'warmup', 'seeded', 'compact'])
def test_wma_keeps_the_exact_remainder_after_opposite_product_overflows(command, small, path):
    big = 2.**1023
    sign = float(np.sign(small))
    tail = [6 * small, -1.5 * sign * big, sign * big]
    expected = float(sum(Fraction(value) * weight for weight, value in enumerate(tail, 1)) / 6)
    prefix = [2.] * (270 if path in ('seeded', 'compact') else 0)
    close = prefix + tail
    data = {'close': close, 'p': [3.] * len(close)}

    if path in ('exec', 'cache'):
        frame = DataFrame(data)
        result = frame.exec(command, dtype='float64') if path == 'exec' else frame[command]
    else:
        kwargs = {'window': 2, 'max_lookback': [command]} if path == 'compact' else {}
        frame = DataFrame({name: values[:-1] for name, values in data.items()}, **kwargs)
        frame[command]
        frame = pickle.loads(pickle.dumps(frame))
        frame.append({name: values[-1] for name, values in data.items()})
        if path == 'compact':
            assert len(frame) == 2
        result = frame[command]

    assert_exact(result.to_numpy()[-1:] if path != 'exec' else result[-1:], [expected])
    batch = DataFrame(data).exec(command, dtype='float64')
    assert_exact(result, batch[-len(result):])


def test_mavp_new_period_after_compaction_keeps_the_wma_remainder():
    command = 'mavp:2,3,2@close,p'
    big, small = 2.**1023, -UNIT
    tail = [6 * small, 1.5 * big, -big]
    expected = float(sum(Fraction(value) * weight for weight, value in enumerate(tail, 1)) / 6)
    close = [2.] * 270 + tail
    periods = [2.] * (len(close) - 1) + [3.]
    frame = DataFrame({'close': close[:-1], 'p': periods[:-1]}, window=2, max_lookback=[command])
    frame[command]
    frame = pickle.loads(pickle.dumps(frame))
    frame.append({'close': close[-1], 'p': periods[-1]})
    assert len(frame) == 2
    batch = DataFrame({'close': close, 'p': periods}).exec(command, dtype='float64')
    assert_exact(batch[-1:], [expected])
    assert_exact(frame[command], batch[-len(frame):])


@pytest.mark.parametrize('window', ['rolling', 'expanding'])
def test_window_mean_keeps_a_tie_breaker_after_sum_overflow(window):
    big = 2.**1023
    close = [big, big, float(np.nextafter(big, np.inf)), 2.**-600]
    expected = float(sum(map(Fraction, close)) / len(close))
    series = DataFrame({'close': close})['close']
    reader = series.rolling(len(close)) if window == 'rolling' else series.expanding()
    assert_exact(reader.mean().to_numpy()[-1:], [expected])


@pytest.mark.parametrize('command', ['boll.upper:3,0', 'boll.lower:3,0'])
def test_fused_bollinger_mean_preserves_a_small_remainder(command):
    close = [2.**1023, -(2.**1023), 3 * 2.**-600]
    expected = float(sum(map(Fraction, close)) / 3)
    _assert_recovered_window(command, {'close': close}, 2, expected)


@pytest.mark.parametrize('line', ['linearreg', 'linearreg_intercept', 'linearreg_slope', 'linearreg_angle', 'tsf'])
def test_linear_regression_keeps_the_small_term_of_an_overflowing_fit(line):
    big, small = 2.**1023, 2.**-600
    close = {
        'linearreg': [big, big / 2, 6 * small],
        'linearreg_intercept': [6 * small, big / 2, big],
        'linearreg_slope': [big, 10 * small, 0., big],
        'linearreg_angle': [big, 10 * small, 0., big],
        'tsf': [big / 2, big, 3 * small],
    }[line]
    n = len(close)
    center = Fraction(n - 1, 2)
    sales = list(map(Fraction, close))
    slope = sum((j - center) * value for j, value in enumerate(sales)) / sum((j - center)**2 for j in range(n))
    if line == 'linearreg_slope':
        expected = float(slope)
    elif line == 'linearreg_angle':
        expected = degrees(float(slope))
    else:
        x = {'linearreg': n - 1, 'linearreg_intercept': 0, 'tsf': n}[line]
        expected = float(sum(sales) / n + slope * (x - center))
    _assert_recovered_window(f'{line}:{n}', {'close': close}, n - 1, expected)


def test_linear_regression_angle_keeps_a_slope_smaller_than_float64():
    big = 2.**1023
    close = [big, UNIT, 0., big]
    slope = -Fraction(float(UNIT)) / 10
    expected = float(slope * Fraction(180. / pi))
    _assert_recovered_window('linearreg_angle:4', {'close': close}, 3, expected)


def test_correl_keeps_small_terms_whose_combined_contribution_is_subnormal():
    big, small = 2.**1023, 2.**-53
    x = [big, -big] + [small] * 10 + [-small] * 10
    y = [0., 0.] + [1.] * 10 + [-1.] * 10
    xx = sum(Fraction(a)**2 for a in x)
    xy = sum(Fraction(a) * Fraction(b) for a, b in zip(x, y))
    with localcontext() as context:
        context.prec = 100
        expected = float(_decimal(xy) / (_decimal(xx) * 20).sqrt())
    _assert_recovered_window('correl:22@x,y', {'x': x, 'y': y}, 21, expected)


def test_beta_keeps_the_small_cross_term_after_overflow():
    small = 2.**-1023
    x = [1., 1., 1., 1., 2., 0.]
    y = [small, 1., small, -1., -1., -1. - 2.**-52]
    rx, ry = [[Fraction((right - left) / left) for left, right in zip(column, column[1:])]
              for column in (x, y)]
    expected = float(sum(a * b for a, b in zip(rx, ry)) / sum(a * a for a in rx))
    _assert_recovered_window('beta:5@x,y', {'x': x, 'y': y}, 5, expected)


def _decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _opposite_overflow_case(command):
    big = 2.**1023
    if command == 'correl:4@x,y':
        x = [4.4942328371557893e307, 1.348269851146737e308, 1.6853373139334212e307,
             -137438953472., -140737488355328., 5.617791046444737e306]
        y = [-1.52270531428125e287, -4.213343284833553e306, 6.090821257125e287,
             -8.988465674311588e307, 8.98846567431158e307, -1.5729814930045248e308]
        left, right = (list(map(Fraction, v[-4:])) for v in (x, y))
        xx, xy, yy = (_centered_cross(a, b) for a, b in ((left, left), (left, right), (right, right)))
        with localcontext() as context:
            context.prec = 100
            return {'x': x, 'y': y}, float(_decimal(xy) / _decimal(xx * yy).sqrt())
    if command == 'beta:2@x,y':
        x = [1048576., -128., -2.43632850285e288, -0.0625]
        y = [2.247116418577895e307, -7.864907465022634e307, 7.98336123813888e292, -1.487016908477783e284]
        left, right = ([Fraction((b - a) / a) for a, b in zip(v[1:], v[2:])] for v in (x, y))
        return {'x': x, 'y': y}, float(_centered_cross(left, right) / _centered_cross(left, left))
    if command == 'tsf:3':
        close = [-2.**967, -1.5 * big, 1.5 * 2.**1021 + 2.**969]
        weights, divisor = [-2, 1, 4], 3
    elif command == 'boll.upper:5,0':
        close = [2.**969, -big, -big, big, big + 2.**972]
        weights, divisor = [1] * 5, 5
    else:
        close = [2.**969, -1.5 * big, big + 2.**972]
        weights, divisor = [1, 2, 3], 6
    expected = float(sum(w * Fraction(x) for w, x in zip(weights, close)) / divisor)
    columns = {'close': close}
    if command.startswith('mavp'):
        columns['p'] = [3.] * 3
    return columns, expected


def _centered_cross(left, right):
    return len(left) * sum(a * b for a, b in zip(left, right)) - sum(left) * sum(right)


@pytest.mark.parametrize('command', [
    'wma:3', 'ma:3,2', 'mavp:2,3,2@close,p', 'boll.upper:5,0', 'tsf:3', 'correl:4@x,y', 'beta:2@x,y',
])
@pytest.mark.parametrize('path', ['batch', 'cache', 'append', 'pickle-append'])
def test_quotient_finishes_with_the_exact_remainder_after_cancellation(command, path):
    columns, expected = _opposite_overflow_case(command)
    if path == 'batch':
        result = DataFrame(columns).exec(command, dtype='float64')
    elif path == 'cache':
        result = DataFrame(columns)[command].to_numpy()
    else:
        frame = DataFrame({name: rows[:-1] for name, rows in columns.items()})
        frame[command]
        if path == 'pickle-append':
            frame = pickle.loads(pickle.dumps(frame))
        frame.append({name: rows[-1] for name, rows in columns.items()})
        result = frame[command].to_numpy()
    assert_exact(result[-1:], [expected])


@pytest.mark.parametrize('command,degree', [
    ('linearreg:14', 1), ('linearreg:5', 1), ('linearreg_slope:14', 1), ('linearreg_intercept:14', 1),
    ('tsf:14', 1), ('tsf:3', 1), ('correl:10@close,open', 0),
])
def test_statistic_recovery_matches_the_ordinary_result_under_exact_scaling(command, degree):
    mismatches = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        close = 50 + np.cumsum(rng.normal(0, 1, 120))
        columns = {'close': close, 'open': close + rng.normal(0, 0.5, 120)}
        ordinary = DataFrame(columns).exec(command, dtype='float64')
        for power in (1015, 1016, 1017):
            scaled = {name: np.ldexp(rows, power) for name, rows in columns.items()}
            recovered = DataFrame(scaled).exec(command, dtype='float64')
            expected = np.ldexp(ordinary, power * degree)
            mismatches += np.count_nonzero(~exact_mask(recovered, expected))
    assert mismatches == 0, f'{command}: {mismatches} rows differ from the scaled ordinary result'


def test_linear_regression_angle_restores_the_slope_scale_before_projection():
    close = np.array([0.25, 0.5, 1.])
    slope = DataFrame({'close': close}).exec('linearreg_slope:3', dtype='float64')[-1]
    scaled = DataFrame({'close': np.ldexp(close, 1023)})
    expected = degrees(np.arctan(np.ldexp(slope, 1023)))
    assert_exact(scaled.exec('linearreg_angle:3', dtype='float64')[-1:], [expected])


def test_window_skew_keeps_a_subnormal_asymmetry_after_overflow():
    big, small = 2.**1023, 2.**-53
    close = [big, -big] + [small] * 10
    n = len(close)
    mean = sum(map(Fraction, close)) / n
    centered = [Fraction(x) - mean for x in close]
    m2 = sum(x**2 for x in centered) / n
    m3 = sum(x**3 for x in centered) / n
    with localcontext() as context:
        context.prec = 100
        expected = float(Decimal(n * (n - 1)).sqrt() / (n - 2) * _decimal(m3) / (_decimal(m2) * _decimal(m2).sqrt()))
    actual = DataFrame({'close': close})['close'].rolling(n).skew().to_numpy()
    assert_exact(actual[-1:], [expected])


def test_dkx_preserves_a_small_remainder_after_weighted_terms_overflow():
    big = 2.**1023
    columns = dict(close=[big] * 21, open=[-1.5 * big] * 21,
                   low=[-1.5 * big] * 21, high=[6 * UNIT] * 21)
    _assert_recovered_window('dkx', columns, 19, UNIT)


def test_brar_ar_preserves_a_tiny_remainder_after_opposite_overflows():
    tiny = np.finfo(float).tiny
    columns = {"open": [-1e308, 1e308, 0.0, 0.0],
               "high": [1e308, -1e308, tiny, tiny],
               "low": [-1e308, 1e308, -tiny, -tiny]}
    command = "brar.ar:3"
    full = DataFrame(columns).exec(command)
    assert full[2] == 100.0
    for cut in range(1, len(full)):
        prefix = DataFrame({name: values[:cut] for name, values in columns.items()})
        assert same_exact(prefix[command], full[:cut])
        resumed = pickle.loads(pickle.dumps(prefix))
        resumed.append(DataFrame({name: values[cut:] for name, values in columns.items()},
                                 index=list(range(cut, len(full)))))
        assert same_exact(resumed[command], full)


def test_bop_resolves_a_subnormal_bar_range():
    assert_last('bop', {'open': [UNIT], 'high': [2 * UNIT], 'low': [UNIT], 'close': [2 * UNIT]}, 1.)


def test_cached_bop_matches_exec_and_append_across_price_scales():
    data = {'open': [1., -MAX, UNIT, np.nan, 1.],
            'high': [3., MAX, 2 * UNIT, 3., 3.],
            'low': [1., -MAX, UNIT, 1., 1.],
            'close': [2., MAX, 2 * UNIT, 2., 2.]}
    frame = DataFrame(data)
    np.testing.assert_array_equal(frame['bop'].to_numpy(), [0.5, 1., 1., np.nan, 0.5])
    np.testing.assert_array_equal(frame['bop'].to_numpy(), frame.exec('bop'))
    frame.append({'open': UNIT, 'high': 2 * UNIT, 'low': UNIT, 'close': 2 * UNIT})
    assert frame['bop'].to_numpy()[-1] == 1.


@pytest.mark.parametrize('period,high,close', [
    (4, [UNIT, 2 * UNIT, 2 * UNIT, 2 * UNIT, 2 * UNIT], UNIT),
    (2, [UNIT, 3 * UNIT, 3 * UNIT], 2 * UNIT),
])
def test_chop_preserves_subnormal_true_ranges(period, high, close):
    assert_last(f'chop:{period}', {'high': high, 'low': [UNIT] * len(high),
                                  'close': [close] * len(high)}, 100.)


@pytest.mark.parametrize('line', ['weakr', 'midr', 'strongr', 'weaks', 'mids', 'strongs'])
def test_mike_keeps_subnormal_prices(line):
    assert_last(f'mike.{line}:1', {name: [2 * UNIT] for name in ('high', 'low', 'close')},
                2 * UNIT)


def test_bbi_keeps_subnormal_means():
    assert_last('bbi:1,2,3,4', {'close': [2 * UNIT] * 5}, 2 * UNIT, append=True)


@pytest.mark.parametrize('line,sign', [('lower', 1.), ('upper', -1.)])
def test_bollinger_band_recovers_cancellation_after_width_overflow(line, sign):
    price = sign * 1.7e308
    assert_last(f'boll.{line}:5,2', {'close': [price] * 4 + [-price]}, -price, append=True)


@pytest.mark.parametrize('line,sign', [('lower', 1.), ('upper', -1.)])
def test_first_cached_bollinger_band_uses_the_same_overflow_recovery(line, sign):
    price = sign * 1.7e308
    frame = DataFrame({'close': [price] * 14 + [-price]})
    directive = f'boll.{line}:5,2'
    expected = frame.exec(directive)[-1]
    np.testing.assert_allclose(expected, -price, rtol=2e-14, atol=0)
    assert frame[directive].to_numpy()[-1] == expected


def test_ultimate_oscillator_recovers_opposite_pressure_overflows():
    assert_last('ultosc:2,2,2', {'high': [0., -MAX, MAX], 'low': [0., -MAX, MAX - 1e307],
                                'close': [-MAX, MAX, -MAX]}, 100., append=True)


@pytest.mark.parametrize('period,offset,sigma', [(3, 0.5, 25.75), (2, 0.0, 8.0)])
def test_alma_of_constant_maximum_price_stays_finite(period, offset, sigma):
    frame = DataFrame({'close': [MAX] * period})
    assert frame[f'alma:{period},{offset},{sigma}'].to_numpy()[-1] == MAX


@pytest.mark.parametrize('close,multiplier,expected', [
    ([1e-200, -1e-200], 1.7e308, 1.7e108),
    ([1e200, 1.5e200], UNIT, 2.5e199 * UNIT),
    ([MAX, -MAX], 0.5, MAX * 0.5),
])
def test_stddev_scales_before_rounding_the_multiplied_result(close, multiplier, expected):
    assert_last(f'stddev:2,{multiplier}', {'close': close}, expected, append=True)


def test_relative_vigor_short_cache_still_uses_warmup_continuation():
    frame = DataFrame({'open': [1.] * 4, 'high': [3.] * 4,
                       'low': [1.] * 4, 'close': [2.] * 4})
    assert frame['relative_vigor:1'].to_numpy()[-1] == 0.5
    [column] = state_of(frame)['computed']
    assert column['state_before_last']['binding']['covered'] == (0, 3)
    assert column['state_before_last']['binding']['phase'] == 'closed'
    frame.append({'open': 1., 'high': 3., 'low': 1., 'close': 2.})
    assert frame['relative_vigor:1'].to_numpy()[-1] == 0.5


@pytest.mark.parametrize("poison", [False, True], ids=["missing", "nan"])
def test_sma_warmup_keeps_the_recursive_chain_checkpoint(poison):
    from test.harness.continuation import raw_checkpoint_for

    values = np.array([np.nan if poison else 0.] * 520 + [4.] * 650)
    if not poison:
        values = np.ma.array(values, mask=np.arange(len(values)) < 520)
    frame = DataFrame({'close': values})
    directive = 'ema:600@(ma:5)'
    frame[directive]
    tail = frame.iloc[530:]
    restore, (state,) = tail.__reduce__()
    [column] = state['computed']
    assert column['checkpoint']['kind'] == 'state'
    assert column['checkpoint']['binding']['covered'] == (0, 530)
    full_state = state_of(frame)
    dtype, payload, mask = full_state['columns'][0]
    raw = raw_checkpoint_for(state, column, 530, [
        ('close', (dtype, payload[:530], None if mask is None else mask[:530])),
    ])
    raw_tail = restore({
        **state,
        'source_history': full_state['source_history'],
        'computed': [{**column, 'checkpoint': raw}],
    })
    assert state_of(raw_tail)['computed'][0]['checkpoint']['binding']['covered'] == (0, 530)
    tail.append({'close': 9.})
    raw_tail.append({'close': 9.})
    frame.append({'close': 9.})
    expected_values = frame.exec(directive)[530:]
    if poison:
        assert np.isnan(expected_values).all()
    else:
        assert np.isfinite(expected_values[-1])
    expected = expected_values.view(np.uint64)
    for resumed in (tail, raw_tail):
        np.testing.assert_array_equal(resumed[directive].to_numpy().view(np.uint64), expected)


def test_sliced_chain_can_resume_with_a_ring_longer_than_its_visible_rows():
    close = 100.0 + np.arange(1032, dtype=np.float64) / 256
    frame = DataFrame({'close': close[:-1]})
    directive = 'ma:7@(ema:768)'
    frame[directive]
    tail = frame.iloc[1030:]
    tail.append({'close': close[-1]})
    frame.append({'close': close[-1]})
    np.testing.assert_array_equal(tail[directive].to_numpy().view(np.uint64),
                                  frame.exec(directive)[1030:].view(np.uint64))
