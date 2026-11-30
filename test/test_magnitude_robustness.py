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

from test.test_infinity_missing import DIRECTIVES
from test.test_missing_rows import BASE
from volas import DataFrame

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
