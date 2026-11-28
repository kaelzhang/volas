"""A period no frame can meet — up to and past everything `usize` holds — is refused
where the directive is bound, or is a column of missing values: never a wrapped lookback,
a panic, a value before the warm-up, or memory sized by the period instead of the rows."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import volas

ROOT = Path(__file__).resolve().parents[1]
# The longest lookback a directive may have: the rows a float64 column can hold.
MAX_LOOKBACK = (2**63 - 1) // 8
U64_MAX = 2**64 - 1


def _frame(n: int = 10) -> volas.DataFrame:
    rng = np.random.default_rng(3)
    c = 100 + np.cumsum(rng.standard_normal(n))
    o = c + 0.4 * rng.standard_normal(n)
    return volas.DataFrame({'open': o, 'high': np.maximum(o, c) + 1.0, 'low': np.minimum(o, c) - 1.0,
                            'close': c, 'volume': rng.uniform(1, 100, n)})


# --- a lookback past what a frame can hold is refused at binding -------------------

@pytest.mark.parametrize('directive', [
    'dema:9223372036854775809',              # 2 * (period - 1) wrapped to 0
    'tema:6148914691236517207',              # 3 * (period - 1)
    't3:9223372036854775809',                # 6 * (period - 1)
    'adx:9223372036854775809',               # 2 * period - 1 wrapped to 1
    'adxr:6148914691236517206',              # 3 * period - 2
    'kdj.k:6148914691236517206',             # period * 3
    'trix:9223372036854775809',
    f'ma:{U64_MAX}',
    f'ma:{U64_MAX}@(ma:3)',                  # the sum down the operands wrapped to 0
    f'ma:{MAX_LOOKBACK}@(ma:{MAX_LOOKBACK})',
    f'pivothigh:{U64_MAX},1',                # left + right
    'pivothigh:9223372036854775808,9223372036854775808',
    f'macd.signal:12,26,{U64_MAX}',
    f'stoch_momentum:5,{2**63}',
    f'ma:{MAX_LOOKBACK + 2}',
    f'close >< ma:{MAX_LOOKBACK + 1}',       # the cross reads one row more
])
def test_a_lookback_no_frame_can_hold_is_refused_at_binding(directive):
    df = _frame()
    for use in (lambda: volas.directive_lookback(directive), lambda: df.exec(directive), lambda: df[directive]):
        with pytest.raises(volas.DirectiveValueError, match='more rows before its first value than a frame can hold'):
            use()
    assert df.columns == ['open', 'high', 'low', 'close', 'volume']


def test_the_longest_lookback_a_frame_can_hold_binds():
    assert volas.directive_lookback(f'ma:{MAX_LOOKBACK + 1}') == MAX_LOOKBACK
    assert volas.directive_lookback(f'dema:{MAX_LOOKBACK // 2 + 1}') == MAX_LOOKBACK - MAX_LOOKBACK % 2
    assert volas.directive_lookback(f'ma:{MAX_LOOKBACK}@(ma:2)') == MAX_LOOKBACK
    with pytest.raises(volas.DirectiveValueError):
        volas.directive_lookback(f'ma:{MAX_LOOKBACK + 1}@(ma:2)')
    # an argument the line does not read rows by is any integer its slot admits
    assert volas.directive_lookback(f'ichimoku.chikou:{U64_MAX},{U64_MAX},{U64_MAX}') == 0
    assert np.array_equal(_frame().exec(f'ichimoku.chikou:{U64_MAX},{U64_MAX},{U64_MAX}'), _frame()['close'].to_numpy())


# --- a period the frame does not meet is a column of missing values ---------------

@pytest.mark.parametrize('directive', [
    'dema:{p}', 'tema:{p}', 't3:{p}', 'trix:{p}', 'kama:{p}', 'adx:{p}', 'adxr:{p}', 'mfi:{p}', 'beta:{p}@close,open',
    'crsi:3,2,{p}', 'pivothigh:{p},1', 'pivotlow:1,{p}', 'trima:{p}', 'hma:{p}', 'apo:{p},5,1', 'ppo:5,{p},8',
    'macdext.signal:5,1,{p},1,5,1', 'stoch.d:5,{p},1,5,1', 'stochf.d:5,{p},5', 'stochrsi.d:5,5,{p},1',
    'stoch_momentum:5,{p}', 'stoch_momentum.signal:5,3,{p}', 'dkx.ma:{p}', 'dma.ama:5,5,{p}', 'mass_index:{p}',
    'linearreg:{p}', 'tsf:{p}', 'cog:{p}', 'ma:{p},5', 'ma:{p},8',
])
@pytest.mark.parametrize('period', [10**8, 2**31 - 1, 2**32 + 1, 2**42 + 7, 2**57])
def test_an_unmet_period_is_missing_on_every_path(directive, period):
    d = directive.format(p=period)
    df = _frame()
    assert volas.directive_lookback(d) >= len(df)
    assert np.isnan(df.exec(d)).all(), d
    assert np.isnan(df[d].to_numpy()).all(), d
    df.append({'open': 101.0, 'high': 103.0, 'low': 99.0, 'close': 102.0, 'volume': 5.0})
    assert np.isnan(df[d].to_numpy()).all(), d
    assert np.isnan(df.exec(d)).all(), d


# --- what a frame carries is bounded by its rows, whatever the periods -------------

_SWEEP = textwrap.dedent('''
    import json, resource, sys, time
    import numpy as np
    import volas
    sys.path.insert(0, {root!r})
    from test.harness import inventory

    resource.setrlimit(resource.RLIMIT_CPU, (240, 240))

    def frame(n=10):
        rng = np.random.default_rng(3)
        c = 100 + np.cumsum(rng.standard_normal(n))
        o = c + 0.4 * rng.standard_normal(n)
        return volas.DataFrame({{'open': o, 'high': np.maximum(o, c) + 1.0, 'low': np.minimum(o, c) - 1.0,
                                'close': c, 'volume': rng.uniform(1, 100, n)}})

    def directives():
        for line in inventory.executable_lines():
            matypes = [i for i, a in enumerate(line.args) if a.kind == 'int' and (a.lo, a.hi) == (0, 8)]
            # an open-ended integer slot (the inventory reads `>= lo` as `[lo, lo + 30]`)
            periods = [i for i, a in enumerate(line.args) if a.kind == 'int' and a.hi == a.lo + 30]
            for matype in (range(9) if matypes else [None]):
                for slot in periods:
                    for huge in {periods!r}:
                        values = [inventory.sample_value(a, 5) for a in line.args]
                        for i in matypes:
                            values[i] = str(matype)
                        values[slot] = str(huge)
                        yield f"{{line.head}}:{{','.join(values)}}{{line.series_suffix}}"
        for matype in range(9):
            for lo, hi in ((1, 2000), (1, 100000), (99999, 100000)):
                yield f'mavp:{{lo}},{{hi}},{{matype}}@close,volume'

    worst, cases = ('', 0.0, 0.0), 0
    for d in directives():
        try:
            volas.directive_lookback(d)
        except ValueError:
            continue
        cases += 1
        df = frame()
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        t = time.process_time()
        df[d]
        df.append({{'open': 101.0, 'high': 103.0, 'low': 99.0, 'close': 102.0, 'volume': 5.0}})
        df[d]
        cpu = time.process_time() - t
        grew = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
        if (grew, cpu) > worst[1:]:
            worst = (d, grew, cpu)
        if cpu > 2.0:
            worst = (d, grew, cpu)
            break
    print(json.dumps({{'cases': cases, 'worst': worst}}))
''')


def test_caching_any_line_at_any_period_costs_the_rows_not_the_period():
    """Every output line, each of its periods at 10^8 / 2^31-1 / 2^57 (and `mavp` over its
    widest limits), cached on a 10-row frame and refreshed after an append — in a child
    process, whose peak memory may not grow by the periods."""
    code = _SWEEP.format(root=str(ROOT), periods=[10**8, 2**31 - 1, 2**57])
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-600:])
    report = json.loads(done.stdout.strip().splitlines()[-1])
    directive, grew, cpu = report['worst']
    assert report['cases'] > 800, report
    # ru_maxrss is bytes on macOS and kilobytes on Linux: 64 MB either way is far past
    # anything a 10-row frame carries, and far below one period-sized state
    limit = 64 * 2**20 if sys.platform == 'darwin' else 64 * 2**10
    assert grew < limit and cpu < 2.0, f'{directive}: peak memory grew {grew}, {cpu:.2f}s CPU'


def test_mavp_carries_one_stage_per_period_and_the_series_once():
    """`mavp` past its warm-up carries every period's average (a later row may read any
    of them) with the series' own rows held once: the same values as an uncached run,
    at a state linear in the maximum period."""
    rng = np.random.default_rng(1)
    n, extra = 800, 30  # past the widest warm-up (T3 over 120 bars: 714 rows)
    close = 100 + np.cumsum(rng.standard_normal(n + extra))
    periods = rng.integers(1, 121, n + extra).astype(float)
    for matype in range(9):
        d = f'mavp:1,120,{matype}@close,p'
        df = volas.DataFrame({'close': close[:n], 'p': periods[:n]})
        df[d]
        for i in range(n, n + extra):
            df.append({'close': close[i], 'p': periods[i]})
            df[d]
        want = volas.DataFrame({'close': close, 'p': periods}).exec(d)
        assert np.array_equal(df[d].to_numpy(), want, equal_nan=True), d
        assert not np.isnan(want[-extra:]).all(), d
