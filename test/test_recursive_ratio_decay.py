import pickle
import time
from fractions import Fraction

import numpy as np
import pytest

import volas as vl


def impulse(rows):
    return [1.0] + [0.0] * (rows - 1)


def fraction_ema(data, period):
    k = Fraction(2, period + 1)
    value = sum(data[:period]) / period
    result = [value]
    for current in data[period:]:
        value += (current - value) * k
        result.append(value)
    return result


def exact_cascade(period, levels, rows):
    line = [Fraction(1)] + [Fraction(0)] * (rows - 1)
    stages = []
    for _ in range(levels):
        line = fraction_ema(line, period)
        stages.append(line)
    return stages


def width_reference(ema, atr, row):
    basis = Fraction(1, ema) * Fraction(ema - 1, ema + 1) ** (row - ema + 1)
    span = Fraction(2, atr) * Fraction(atr - 1, atr) ** (row - atr)
    value = span / basis
    return float(value) if value <= Fraction(np.finfo(float).max) else float('inf')


def ppo_reference(fast, slow, kind, rows):
    v = Fraction(7, 10)
    factors = {
        1: [1],
        3: [2, -1],
        4: [3, -3, 1],
        8: [0, 0, (1 + v) ** 3, -3 * v * (1 + v) ** 2, 3 * v**2 * (1 + v), -v**3],
    }[kind]

    def average(p):
        return sum(weight * stage[-1]
                   for weight, stage in zip(factors, exact_cascade(p, len(factors), rows), strict=True))

    a, b = average(fast), average(slow)
    return float(100 * (a - b) / b)


def assert_ratio(data, directive, references):
    end = len(next(iter(data.values())))

    def frame(start, stop):
        return vl.DataFrame({name: values[start:stop] for name, values in data.items()})

    expected = frame(0, end).exec(directive)
    for row, reference in references.items():
        assert expected[row] == pytest.approx(reference, rel=3e-12, abs=0), (directive, row)
    np.testing.assert_array_equal(frame(0, end)[directive].to_numpy().view('uint64'), expected.view('uint64'))
    for split, scalar in ((end - 1024, False), (end - 5, True)):
        split = max(split, min(32, end - 5))
        live = frame(0, split)
        live[directive]
        restored = pickle.loads(pickle.dumps(live))
        live.append(frame(split, end))
        if scalar:
            for row in range(split, end):
                restored.append(frame(row, row + 1))
                restored.fulfill()
        else:
            restored.append(frame(split, end))
        for continued in (live, restored):
            np.testing.assert_array_equal(continued[directive].to_numpy().view('uint64'), expected.view('uint64'))


@pytest.mark.parametrize('period,signal', [(2, ''), (2, '.signal'), (3, ''), (3, '.signal')])
def test_stochastic_momentum_keeps_its_impulse_ratio(period, signal):
    rows = 1200
    p = impulse(rows)
    directive = f'stoch_momentum{signal}:1,{period}' + (',2' if signal else '')
    assert_ratio({'high': p, 'low': [0.0] * rows, 'close': p}, directive, {rows - 1: 100.0})


@pytest.mark.parametrize('period', [2, 3])
def test_tsi_keeps_its_signed_to_absolute_momentum_ratio(period):
    close = [0.0] + [1.0] * 1499 if period == 2 else [0.0, 10.0] + [1.0] * 1198
    expected = float(Fraction(100, 1 if period == 2 else 19))
    assert_ratio({'close': close}, f'tsi:{period},{period}', {len(close) - 1: expected})


@pytest.mark.parametrize('period', [2, 3])
def test_trix_keeps_the_relative_rate_of_a_decaying_cascade(period):
    rows = 1500
    line = exact_cascade(period, 3, rows)[-1]
    expected = float(100 * (line[-1] / line[-2] - 1))
    assert_ratio({'close': impulse(rows)}, f'trix:{period}', {rows - 1: expected})


@pytest.mark.parametrize('period', [2, 25])
def test_mass_index_keeps_the_decaying_ema_ratio(period):
    rows = 3601
    a, b = exact_cascade(9, 2, rows)
    expected = float(sum(x / y for x, y in zip(a[-period:], b[-period:], strict=True)))
    assert_ratio({'high': impulse(rows), 'low': [0.0] * rows}, f'mass_index:{period}', {rows - 1: expected})


@pytest.mark.parametrize('ema,atr', [(3, 2), (5, 3), (9, 5), (2, 2)])
def test_keltner_width_keeps_the_ratio_of_independent_decays(ema, atr):
    rows = 3500
    p = impulse(rows)
    assert_ratio({'high': [2 * v for v in p], 'low': [0.0] * rows, 'close': p},
                 f'kcw:{ema},{atr},1', {rows - 1: width_reference(ema, atr, rows - 1)})


@pytest.mark.parametrize('fast,slow,kind', [(1, 2, 1), (3, 4, 1), (3, 5, 1), (3, 9, 1), (5, 9, 1),
                                           (2, 3, 3), (2, 3, 4), (2, 3, 8)])
def test_recursive_ppo_keeps_the_slow_average_through_decay(fast, slow, kind):
    rows = 3500
    expected = ppo_reference(fast, slow, kind, rows)
    assert_ratio({'close': impulse(rows)}, f'ppo:{fast},{slow},{kind}', {rows - 1: expected})


def test_natr_keeps_a_representable_normalized_tiny_range():
    scale = 2.0**-1000
    data = {'high': [scale, 2 * scale] + [scale] * 118,
            'low': [scale, 0.0] + [scale] * 118, 'close': [scale] * 120}
    assert_ratio(data, 'natr:2', {80: float(Fraction(100, 2**78)), 119: float(Fraction(100, 2**117))})


def test_trix_retains_the_previous_denominator_when_a_new_impulse_resets_the_scale():
    rows = 1600
    close = impulse(rows)
    close[-1] = 1.0
    assert_ratio({'close': close}, 'trix:2', {rows - 1: float('inf')})


def test_smi_can_rebase_an_old_decay_to_a_tiny_new_price_then_to_ordinary_prices():
    rows = 2400
    high = impulse(rows)
    high[-2:] = [3 * np.nextafter(0.0, 1.0), 1.0]
    assert_ratio({'high': high, 'low': [0.0] * rows, 'close': high},
                 'stoch_momentum:1,2', {rows - 3: 100.0, rows - 2: 100.0, rows - 1: 100.0})


def test_mass_index_preserves_the_ratio_at_its_subnormal_seed():
    tiny = 5e-323
    data = {'high': [0.0] * 17 + [tiny] * 3, 'low': [0.0] * 20}
    assert_ratio(data, 'mass_index:2', {
        18: float(5 + Fraction(45, 13)),
        19: float(Fraction(45, 13) + Fraction(305, 113)),
    })


@pytest.mark.parametrize('prior', [1.0, 3 * np.nextafter(0.0, 1.0)])
def test_smi_period_one_crosses_a_wide_range_between_finite_windows(prior):
    largest = np.finfo(np.float64).max
    high = [prior] * 15 + [largest] + [1.0] * 4
    low = [0.0] * 15 + [-largest] + [0.0] * 4
    close = [prior] * 15 + [0.0] + [1.0] * 4
    assert_ratio({'high': high, 'low': low, 'close': close},
                 'stoch_momentum:1,1', {14: 100.0, 15: 0.0, 16: 100.0})


def test_smi_keeps_decayed_averages_through_a_flat_bar_at_an_ordinary_price():
    rows = 2400
    high = impulse(rows)
    high[-1] = 1.0
    low = [0.0] * (rows - 1) + [1.0]
    assert_ratio({'high': high, 'low': low, 'close': high},
                 'stoch_momentum:1,2', {rows - 2: 100.0, rows - 1: 100.0})


def test_tsi_keeps_a_faster_signed_decay_while_the_absolute_cascade_is_normal():
    rows = 800
    close = [0.0, 1.0, 2.0, 3.0] + [2.0] * (rows - 4)
    changes = [Fraction(b) - Fraction(a) for a, b in zip(close, close[1:], strict=False)]
    signed = fraction_ema(fraction_ema(changes, 3), 2)[-1]
    absolute = fraction_ema(fraction_ema([abs(x) for x in changes], 3), 2)[-1]
    assert_ratio({'close': close}, 'tsi:3,2', {rows - 1: float(100 * signed / absolute)})


def _flat_run_bars(flat_rows):
    seed_close = [100.0, 102.0, 99.0, 101.0]
    seed_high = [101.0, 103.0, 100.0, 102.0]
    seed_low = [99.0, 101.0, 98.0, 100.0]
    flat = [100.0] * flat_rows
    return {
        'high': seed_high + flat,
        'low': seed_low + flat,
        'close': seed_close + flat,
    }


@pytest.mark.parametrize('directive', ['natr:2', 'kcw:2,2,1'])
def test_long_flat_run_natr_and_kcw_match_across_batch_and_resume(directive):
    """A 4000-bar zero-range run pushes ATR's DecayScale past 3584 bits; batch and resume stay bit-exact."""
    data = _flat_run_bars(4000)
    assert_ratio(data, directive, {4003: 0.0})


@pytest.mark.parametrize('directive', ['natr:2', 'kcw:2,2,1'])
def test_long_flat_run_natr_and_kcw_work_scales_linearly(directive):
    """Flat-run NATR/KCW must scale linearly with row count rather than quadratically in DecayScale."""
    small = vl.DataFrame(_flat_run_bars(100_000))
    large = vl.DataFrame(_flat_run_bars(400_000))

    t0 = time.process_time()
    out_small = small.exec(directive)
    cpu_small = time.process_time() - t0

    t1 = time.process_time()
    out_large = large.exec(directive)
    cpu_large = time.process_time() - t1

    assert out_small[-1] == 0.0 and out_large[-1] == 0.0
    # 4x rows: linear work is ~4x; quadratic shift work is ~12-16x (0.16s vs 0.012s on base).
    assert cpu_large < cpu_small * 8.0, (
        f'{directive}: 4x flat rows took {cpu_large:.4f}s vs {cpu_small:.4f}s ({cpu_large / max(cpu_small, 1e-9):.1f}x)'
    )


def test_large_scale_ratios_stay_finite_past_single_float_range():
    """Scales > 2099 bits remain essential: self-ratios and paired-scale ratios stay finite and exact."""
    rows = 4001
    p = impulse(rows)
    trix_line = exact_cascade(2, 3, rows)[-1]
    assert_ratio({'close': p}, 'trix:2', {rows - 1: float(100 * (trix_line[-1] / trix_line[-2] - 1))})
    assert_ratio({'high': [2 * v for v in p], 'low': [0.0] * rows, 'close': p},
                 'kcw:3,2,1', {rows - 1: 3.0})
    assert_ratio({'close': p}, 'ppo:3,4,1', {rows - 1: -100.0})
