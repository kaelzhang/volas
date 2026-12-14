"""First-value positions and retained lookback margins for directive outputs.

Probe argument domains through the inventory and include periods outside their
usual order. Most lines have a predictable warm-up on complete data. Event
outputs can appear later, and partial windows can produce earlier values.
"""

from __future__ import annotations

import zlib

import numpy as np
import pytest

import volas
from test.harness.inventory import executable_lines, fixture_periods, sample_value

N = 400


def _frame() -> volas.DataFrame:
    rng = np.random.default_rng(20261012)
    c = 100 + np.cumsum(rng.standard_normal(N))
    o = c + 0.4 * rng.standard_normal(N)
    return volas.DataFrame({'open': o, 'high': np.maximum(o, c) + rng.uniform(0.1, 1.5, N),
                            'low': np.minimum(o, c) - rng.uniform(0.1, 1.5, N), 'close': c,
                            'volume': rng.uniform(1, 100, N), 'periods': fixture_periods(N)})


FRAME = _frame()


def _tuples(line, count=8):
    """Deterministic argument tuples for ``line``: small integer periods (1 included,
    in every order), every choice, in-domain floats."""
    rng = np.random.default_rng(zlib.crc32(line.head.encode()))
    out = []
    for k in range(count):
        vals = []
        for a in line.args:
            if a.kind == 'int':
                lo, hi = int(a.lo), int(min(a.hi, a.lo + 24))
                vals.append(str(lo if k == 0 else int(rng.integers(lo, hi + 1))))
            else:
                vals.append(sample_value(a, k))
        out.append(f"{line.head}:{','.join(vals)}" if vals else line.head)
    return list(dict.fromkeys(out))


# Lines whose first value is not their warm-up, by documented design:
# * a pivot is an event — its first value is the first confirmed pivot, at or after
#   the lookback (the earliest row one can be confirmed);
# * KDJ smooths an RSV taken over the bars available so far (the 通达信 convention), so
#   it publishes from bar 0 and retains a separate smoothing margin;
# * `increase` / `repeat` are Kleene ANDs over their window: one False step already
#   decides a False before the window is complete, so a value may come before the lookback.
EVENT = {'pivothigh', 'pivotlow'}
EARLY = {'kdj.k', 'kdj.d', 'kdj.j', 'increase', 'repeat'}
CASES = [pytest.param(line, form, id=form) for line in executable_lines()
         if line.args for form in _tuples(line)]


@pytest.mark.parametrize('line,form', CASES)
def test_first_value_position_respects_the_directive_lookback(line, form):
    directive = form + line.series_suffix
    try:
        values = FRAME.exec(directive, dtype='float64')  # NA -> NaN, booleans -> 0 / 1
    except volas.DirectiveError:
        pytest.skip(f'{directive}: not executable with these arguments')
    missing = np.isnan(values)
    first = int(np.argmin(missing)) if not missing.all() else N
    lookback = volas.directive_lookback(directive)
    if line.head in EVENT:
        assert first >= lookback, f'{directive}: lookback {lookback}, a pivot at row {first}'
    elif line.head in EARLY:
        assert first <= lookback, f'{directive}: lookback {lookback}, first value at row {first}'
    else:
        assert first == min(lookback, N), f'{directive}: lookback {lookback}, first value at row {first}'


@pytest.mark.parametrize("directive", ["kdj.k", "kdj.d", "kdj.j"])
def test_kdj_publishes_on_the_first_bar_with_a_separate_retention_margin(directive):
    close = 100.0 - np.arange(420) / 10.0
    data = {"high": close + 1.0, "low": close - 1.0, "close": close}
    frame = volas.DataFrame(data)
    values = frame.exec(directive, dtype="float64")
    assert np.flatnonzero(~np.isnan(values)).tolist() == list(range(420))
    assert values[0] == 50.0

    assert volas.directive_lookback(directive) == 27
    short = volas.DataFrame({name: column[:1] for name, column in data.items()},
                            window=5, max_lookback=[directive])
    assert short.ready
    assert short[directive].to_list() == [50.0]

    bounded = volas.DataFrame(data, window=5, max_lookback=[directive])
    assert bounded.ready
    assert bounded._physical_height == 32
    assert bounded.index.tolist() == [415, 416, 417, 418, 419]
    assert bounded[directive].isna().to_list() == [False] * 5
