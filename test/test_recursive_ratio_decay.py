import math
import pickle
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


def assert_all_paths(data, directive, references, *, splits, exact_bits=False):
    end = len(next(iter(data.values())))

    def frame(start, stop):
        return vl.DataFrame({name: values[start:stop] for name, values in data.items()})

    expected = frame(0, end).exec(directive)
    for row, reference in references.items():
        if exact_bits:
            assert np.float64(expected[row]).view('uint64') == np.float64(reference).view('uint64'), (
                directive, row, expected[row], reference,
            )
        else:
            assert expected[row] == pytest.approx(reference, rel=1e-12, abs=0), (
                directive, row, expected[row], reference,
            )

    full = frame(0, end)
    np.testing.assert_array_equal(full[directive].to_numpy().view('uint64'), expected.view('uint64'))

    for split in splits:
        batch_live = frame(0, split)
        batch_live[directive]
        pickled_batch = pickle.loads(pickle.dumps(batch_live))
        pickled_step = pickle.loads(pickle.dumps(batch_live))
        step_live = frame(0, split)
        step_live[directive]
        sliced_batch = full.iloc[:split]
        sliced_step = full.iloc[:split]

        for target in (batch_live, pickled_batch, sliced_batch):
            target.append(frame(split, end))
            np.testing.assert_array_equal(target[directive].to_numpy().view('uint64'), expected.view('uint64'))

        for target in (step_live, pickled_step, sliced_step):
            for row in range(split, end):
                target.append(frame(row, row + 1))
                target.fulfill()
            np.testing.assert_array_equal(target[directive].to_numpy().view('uint64'), expected.view('uint64'))

    w_step = vl.DataFrame(frame(0, 1), window=1, max_lookback=[directive])
    assert w_step[directive].to_numpy().view('uint64')[-1] == expected.view('uint64')[0]
    for row in range(1, end):
        w_step.append(frame(row, row + 1))
        w_step.fulfill()
        assert w_step[directive].to_numpy().view('uint64')[-1] == expected.view('uint64')[row]

    w_batch = vl.DataFrame(frame(0, splits[0]), window=1, max_lookback=[directive])
    w_batch[directive]
    w_batch.append(frame(splits[0], end))
    assert w_batch[directive].to_numpy().view('uint64')[-1] == expected.view('uint64')[-1]


def _exact_kcw(high, low, close, ep, ap, mult):
    hq = [Fraction.from_float(v) for v in high]
    lq = [Fraction.from_float(v) for v in low]
    cq = [Fraction.from_float(v) for v in close]
    ema_vals = [None] * (ep - 1) + fraction_ema(cq, ep)
    trs = [None] + [max(hq[i] - lq[i], abs(hq[i] - cq[i - 1]), abs(lq[i] - cq[i - 1])) for i in range(1, len(cq))]
    atr_vals = [None] * len(cq)
    atr = sum(trs[1 : ap + 1]) / ap
    atr_vals[ap] = atr
    for i in range(ap + 1, len(cq)):
        atr = (atr * (ap - 1) + trs[i]) / ap
        atr_vals[i] = atr
    out = {}
    for i in range(max(ep - 1, ap), len(cq)):
        val = 2 * Fraction(mult) * atr_vals[i] / ema_vals[i]
        out[i] = math.copysign(0.0, -1.0 if ema_vals[i] < 0 else 1.0) if val == 0 else float(val)
    return out


def _exact_trix3(close):
    a = b = c = Fraction.from_float(close[0])
    out = {}
    for i, value in enumerate(close[7:], start=7):
        prior = c
        a += (Fraction.from_float(value) - a) / 2
        b += (a - b) / 2
        c += (b - c) / 2
        out[i] = 0.0 if prior == 0 else float(100 * (c / prior - 1))
    return out


def test_kcw_signed_ema_and_cross_scale_paths():
    # F79-L1-1: negative EMA state must pass |ema| to DecayScale selection.
    neg = [-2.0**600] * 3 + [2.0**-1000, 1.0]
    neg_data = {'high': neg, 'low': neg, 'close': neg}
    assert_all_paths(neg_data, 'kcw:3,1,2', _exact_kcw(neg, neg, neg, 3, 1, 2), splits=(3, 4), exact_bits=True)

    pos = [-v for v in neg]
    pos_data = {'high': pos, 'low': pos, 'close': pos}
    assert_all_paths(pos_data, 'kcw:3,1,2', _exact_kcw(pos, pos, pos, 3, 1, 2), splits=(3, 4), exact_bits=True)

    cross = [-2.0**-998] * 3 + [2.0**-1000, -2.0**600, 2.0**-1000, 1.0]
    cross_data = {'high': cross, 'low': cross, 'close': cross}
    assert_all_paths(cross_data, 'kcw:3,2,2', _exact_kcw(cross, cross, cross, 3, 2, 2), splits=(3, 5))


def test_trix_scale_change_preserves_prior_denominator_at_all_boundaries():
    # F79-L1-2: non-zero subnormal prior, prior rounding up to MIN_POSITIVE,
    # prior flushing to zero (finite ratio), and genuinely zero prior.
    subnormal_prior = [2.0**-1022] * 7 + [0.0] * 60 + [2.0**-600]
    subnormal_ref = _exact_trix3(subnormal_prior)
    assert_all_paths({'close': subnormal_prior}, 'trix:3', {67: subnormal_ref[67]}, splits=(66, 67))
    scaled_sub = vl.DataFrame({'close': [math.ldexp(v, 512) for v in subnormal_prior]}).exec('trix:3')
    assert vl.DataFrame({'close': subnormal_prior}).exec('trix:3').view('uint64')[-1] == scaled_sub.view('uint64')[-1]

    min_normal_prior = [2.0**-1022] * 7 + [2.0**-1022 - 4 * 2.0**-1074, 2.0**-600]
    scaled_min = vl.DataFrame({'close': [math.ldexp(v, 512) for v in min_normal_prior]}).exec('trix:3')
    assert_all_paths({'close': min_normal_prior}, 'trix:3', {8: float(scaled_min[-1])}, splits=(7, 8), exact_bits=True)

    flushed_prior = [2.0**-1022] * 7 + [0.0] * 80 + [2.0**-600]
    flushed_ref = _exact_trix3(flushed_prior)
    assert_all_paths({'close': flushed_prior}, 'trix:3', {87: flushed_ref[87]}, splits=(86, 87))

    zero_prior = [0.0] * 7 + [2.0**-1000, 2.0**-1000]
    zero_ref = _exact_trix3(zero_prior)
    assert_all_paths({'close': zero_prior}, 'trix:3', {7: zero_ref[7], 8: zero_ref[8]}, splits=(7,), exact_bits=True)


def test_ppo_scale_mismatch_preserves_subnormal_base_rounding_to_min_positive():
    # Same root cause as F79-L1-2: slow EMA at scale 512 rounds up to MIN_POSITIVE if converted down.
    close = [2.0**-1022] * 3 + [2.0**-1022 - 2.0**-1074]
    cq = [Fraction.from_float(v) for v in close]
    slow = fraction_ema(cq, 3)[-1]
    exact = float(100 * (cq[-1] - slow) / slow)
    assert_all_paths({'close': close}, 'ppo:1,3,1', {3: exact}, splits=(3,))


def test_smi_d_one_after_overflow_preserves_subnormal_midpoint():
    # Pass-87 F2: d == 1 scale-down exit must select scale from input magnitude, not hard-code PLAIN.
    pos = {'high': [1e308, 5e-324, 5e-324], 'low': [-1e308, 0.0, 0.0], 'close': [0.0, 5e-324, 5e-324]}
    assert_all_paths(pos, 'stoch_momentum:1,1', {0: 0.0, 1: 100.0, 2: 100.0}, splits=(1, 2), exact_bits=True)

    neg = {'high': [1e308, 5e-324, 5e-324], 'low': [-1e308, 0.0, 0.0], 'close': [0.0, 0.0, 5e-324]}
    assert_all_paths(neg, 'stoch_momentum:1,1', {0: 0.0, 1: -100.0, 2: 100.0}, splits=(1, 2), exact_bits=True)

    sig = {
        'high': [0.0, 1e308, 5e-324, 5e-324, 5e-324],
        'low': [0.0, -1e308, 0.0, 0.0, 0.0],
        'close': [0.0, 0.0, 5e-324, 0.0, 5e-324],
    }
    assert_all_paths(sig, 'stoch_momentum:1,1', {1: 0.0, 2: 100.0, 3: -100.0, 4: 100.0}, splits=(2, 3), exact_bits=True)
    assert_all_paths(sig, 'stoch_momentum.signal:1,1,2', {2: 50.0, 3: -50.0, 4: 50.0}, splits=(2, 3), exact_bits=True)
    assert_all_paths(sig, 'stoch_momentum:2,1', {1: 0.0, 2: 0.0, 3: -100.0, 4: 100.0}, splits=(2, 3), exact_bits=True)


def test_large_scale_ratios_stay_finite_past_single_float_range():
    """Scales > 2099 bits remain essential: self-ratios and paired-scale ratios stay finite and exact."""
    rows = 4001
    p = impulse(rows)
    trix_line = exact_cascade(2, 3, rows)[-1]
    assert_ratio({'close': p}, 'trix:2', {rows - 1: float(100 * (trix_line[-1] / trix_line[-2] - 1))})
    assert_ratio({'high': [2 * v for v in p], 'low': [0.0] * rows, 'close': p},
                 'kcw:3,2,1', {rows - 1: 3.0})
    assert_ratio({'close': p}, 'ppo:3,4,1', {rows - 1: -100.0})


def _exact_kama(data, period):
    fast = Fraction(2, 3)
    slow = Fraction(2, 31)
    diff = fast - slow
    k = data[period - 1]
    out = [None] * period
    for t in range(period, len(data)):
        roc = abs(data[t] - data[t - period])
        vol = sum(abs(data[j] - data[j - 1]) for j in range(t - period + 1, t + 1))
        er = Fraction(1) if vol <= roc else roc / vol
        sc = (er * diff + slow) ** 2
        k += sc * (data[t] - k)
        out.append(k)
    return out


def test_adaptive_kama_ppo_keeps_its_decaying_ratio():
    # On [1, 2, 2, 0, 0, ...], both KAMA(2) and KAMA(3) decay by 5/9 per zero bar
    # once the volatility window is all zeros, keeping a constant analytic tail ratio.
    prefix = [Fraction(1), Fraction(2), Fraction(2)] + [Fraction(0)] * 10
    k2, k3 = _exact_kama(prefix, 2)[-1], _exact_kama(prefix, 3)[-1]
    expected = float(100 * (k2 - k3) / k3)
    rows = 1500
    close = [1.0, 2.0, 2.0] + [0.0] * (rows - 3)
    assert_ratio({'close': close}, 'ppo:2,3,6', {16: expected, rows - 1: expected})
    assert_ratio({'close': close}, 'ppo:1,3,6', {16: -100.0, rows - 1: -100.0})

    # Re-entering ordinary prices after long decay rebases both KAMA stages cleanly.
    rebound = [1.0, 2.0, 2.0] + [0.0] * (rows - 4) + [1.0]
    assert_ratio({'close': rebound}, 'ppo:2,3,6', {rows - 2: expected, rows - 1: 0.0})

    # Starting directly in the near-decay range preserves the same scale-free ratio.
    scale = 2.0**-1000
    tiny = [scale, 2 * scale, 2 * scale] + [0.0] * 100
    assert_ratio({'close': tiny}, 'ppo:2,3,6', {16: expected, len(tiny) - 1: expected})

    # Mid-decay missing rows are skipped without disturbing the carried scale or ratio.
    with_gap = [1.0, 2.0, 2.0] + [0.0] * 1200 + [float('nan')] + [0.0] * 296
    assert_ratio({'close': with_gap}, 'ppo:2,3,6', {len(with_gap) - 1: expected})

    # A long-period KAMA decays while an ordinary price still sits in its volatility window;
    # isolating KAMA's average scale from its window keeps ppo:2,1500,6 at 0 instead of -100.
    long_window = [1.0] * 1502 + [0.0] * 1400
    assert_ratio({'close': long_window}, 'ppo:2,1500,6', {1520: 0.0, len(long_window) - 1: 0.0})


def test_adaptive_mama_ppo_keeps_the_slow_average_through_decay():
    # MAMA seeds after 32 bars, then halves on each zero bar while Hilbert core
    # (0.8^t) and FAMA (0.75^t) decay more slowly; ppo:1,5,7 stays -100 past 3500 bars.
    rows = 3540
    close = [1.0] * 40 + [0.0] * (rows - 40)
    assert_ratio({'close': close}, 'ppo:1,5,7', {64: -100.0, rows - 1: -100.0})

    # Returning to an ordinary price or a tiny price after deep decay rebases cleanly.
    rebound = [1.0] * 40 + [0.0] * 1500 + [1.0]
    assert_ratio({'close': rebound}, 'ppo:1,5,7', {len(rebound) - 2: -100.0, len(rebound) - 1: 100.0})

    tiny_rebound = [1.0] * 40 + [0.0] * 2000 + [2.0**-1050]
    assert_ratio({'close': tiny_rebound}, 'ppo:1,5,7', {len(tiny_rebound) - 2: -100.0, len(tiny_rebound) - 1: 100.0})

    # Seeding directly on subnormal prices keeps MAMA out of subnormal rounding.
    subnormal = [2.0**-1050] * 40 + [0.0] * 200
    assert_ratio({'close': subnormal}, 'ppo:1,5,7', {40: -100.0, len(subnormal) - 1: -100.0})

    # Mid-decay missing rows are skipped without disturbing the carried MAMA scale.
    with_gap = [1.0] * 40 + [0.0] * 1200 + [float('nan')] + [0.0] * 200
    assert_ratio({'close': with_gap}, 'ppo:1,5,7', {len(with_gap) - 1: -100.0})
