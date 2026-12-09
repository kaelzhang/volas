"""A declared continuation keeps the entire directive across bounded history events."""
import pickle

import numpy as np
import pytest
from volas import DataFrame


LINES = [f'{outer}@({operand})' for outer in ['ema:2', 'rsi:2']
         for operand in ['maxindex:2', 'minindex:3']]
LINES += ['ema:5@(ema:3)', 'close>ema:5', 'close-ma:5+obv', 'ema:3-ema:5']

CATCHUP_COMMANDS = [
    'ma', 'wma', 'trima', 'vwma', 'boll', 'boll.upper', 'boll.lower', 'bbw', 'bias',
    'accbands', 'accbands.upper', 'accbands.lower', 'linearreg', 'linearreg_angle',
    'linearreg_intercept', 'linearreg_slope', 'tsf', 'cog', 'dpo', 'emv', 'hv', 'mfi',
    'relative_vigor', 'stoch.k', 'stoch.slowk', 'stochf.d', 'stochf.fastd', 'vr', 'wvad',
]


def equal(got, want):
    a, b = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert ((a.view(np.uint64) == b.view(np.uint64)) | (np.isnan(a) & np.isnan(b))).all(), (a, b)


@pytest.mark.parametrize('d', ['ema:2@(maxindex:2)', 'ema:2@(minindex:2)', 'rsi:2@(maxindex:2)'])
def test_position_operand_visible_write(d):
    x = np.arange(1., 31.)
    w = DataFrame({'close': x}, window=3, max_lookback=[d])
    w.iat[1, 0] = 0.
    x[-2] = 0.
    equal(w[d], DataFrame({'close': x}).exec(d)[-3:])


@pytest.mark.parametrize('d', LINES)
@pytest.mark.parametrize('tf', [None, '1m'])
@pytest.mark.parametrize('gaps', ['complete', 'periodic', 'long'])
def test_declared_chain_events(d, tf, gaps):
    x = 100 + np.sin(np.arange(130.) * .7) * 10
    if gaps == 'periodic':
        x[::7] = np.nan
    elif gaps == 'long':
        x[45:85] = np.nan
    volume = np.arange(130, dtype=np.int64) + 10
    def frame(a, b):
        return DataFrame({'close': x[a:b], 'volume': volume[a:b]},
                         index=np.datetime64('2024-01-01', 'ns') + np.arange(a, b) * np.timedelta64(1, 'm'))
    kw = {} if tf is None else {'time_frame': tf}
    w = DataFrame(frame(0, 30), window=3, max_lookback=[d], **kw)
    u = DataFrame(frame(0, 30), **kw)
    for i in range(30, 130):
        w.append(frame(i, i+1)); u.append(frame(i, i+1))
        equal(w[d], u.exec(d, dtype='float64')[-3:])
        if i % 7 == 0:
            x[i] += 3.
            w.append(frame(i, i+1)); u.append(frame(i, i+1))
            equal(w[d], u.exec(d, dtype='float64')[-3:])
        if i % 11 == 0:
            w.iat[1, 0] = 0.; u.iat[len(u)-2, 0] = 0.
            equal(w[d], u.exec(d, dtype='float64')[-3:])
    assert w._physical_height < 2 * (3 + __import__('volas').directive_lookback(d))


@pytest.mark.parametrize('command', CATCHUP_COMMANDS)
@pytest.mark.parametrize('window_term', ['hhv:12', 'llv:16', 'rsv:20'])
@pytest.mark.parametrize('recursive_term', ['ema:3', 'obv', 'kama:4'])
@pytest.mark.parametrize('window', [1, 4, 30, 200])
def test_declared_window_chain_keeps_exact_history_across_large_appends(
    command, window_term, recursive_term, window,
):
    rng = np.random.default_rng(12)
    close = 100 + rng.normal(size=1070).cumsum()
    open_ = close + rng.uniform(-1, 1, size=len(close))
    data = {
        'open': open_, 'high': np.maximum(open_, close) + 1,
        'low': np.minimum(open_, close) - 1, 'close': close,
        'volume': rng.integers(1, 10, size=len(close)),
    }
    d = f'{command}:3@({window_term}-{recursive_term})'

    def frame(start, end):
        return DataFrame({name: values[start:end] for name, values in data.items()})

    def assert_matches_full_history(end):
        actual = np.asarray(w[d], dtype=np.float64)
        full = frame(0, end)
        expected = np.asarray(full.exec(d, dtype='float64'))
        np.testing.assert_array_equal(actual.view(np.uint64), expected[-window:].view(np.uint64))
        assert w.ready == full[d].iloc[:end - window + 1].notna().any()

    w = DataFrame(frame(0, 300), window=window, max_lookback=[d])
    w.append(frame(300, 550))
    assert_matches_full_history(550)
    w.append(frame(550, 800))
    w.append(frame(800, len(close)))
    w.fulfill()
    assert_matches_full_history(len(close))


def test_window_is_not_ready_when_a_declared_history_cannot_be_recovered():
    d = 'ema:2@v'
    w = DataFrame({'v': [1, 2, 3, 4]}, window=2, max_lookback=[d])
    assert w.ready
    for k in range(20):
        w.append(DataFrame({'v': [2**60 if k == 3 else k]}))
    with pytest.raises((ValueError, OverflowError), match=r'2\^53'):
        w[d]
    assert not w.ready


@pytest.mark.parametrize('d', ['mom:3@(hhv:12-ema:3)', 'ma:3@(hhv:12-ema:3)'])
def test_slice_replay_keeps_the_raw_rows_for_the_first_visible_operand(d):
    close = 100 + np.random.default_rng(12).normal(size=1000).cumsum()
    full = DataFrame({'close': close, 'high': close + 1})
    expected = full[d][512:520]
    tail = full.iloc[512:520]
    # A write at the checkpoint boundary requires replay from the retained lead.
    tail.iat[0, 1] = close[512] + 1
    equal(tail[d], expected)


@pytest.mark.parametrize('matype', [0, 2, 5])
@pytest.mark.parametrize('path', ['window', 'slice', 'pickle'])
def test_clean_windowed_finite_mavp_restarts_dormant_stages_after_compaction(matype, path):
    rng = np.random.default_rng(2026)
    close = 100.0 + rng.normal(0, 1.5, size=100).cumsum()
    data = {
        'high': close + rng.uniform(0.1, 2.0, size=100),
        'low': close - rng.uniform(0.1, 2.0, size=100),
        'close': close,
        'p': rng.choice([2.0, 3.0, 4.0, 5.0], size=100),
    }
    d = f'mavp:2,5,{matype}@(hhv:10 - ema:3),p'
    want = DataFrame(data).exec(d, dtype='float64')

    def frame(start, end):
        return DataFrame({name: values[start:end] for name, values in data.items()})

    if path != 'window':
        w = DataFrame(frame(0, 40), window=3, max_lookback=[d])
        equal(w[d], want[37:40])
        w = w.iloc[1:]
        if path == 'pickle':
            w = pickle.loads(pickle.dumps(w, protocol=5))
        w.append(frame(40, 41))
        equal(w[d], want[41 - len(w):41])
        return

    w = DataFrame(frame(0, 15), window=3, max_lookback=[d])
    equal(w[d], want[12:15])
    pos = 15
    for step in [1, 2, 7, 15, 25]:
        end = pos + step
        w.append(frame(pos, end))
        equal(w[d], want[end - 3:end])
        pos = end
    assert w.ready
    assert w.__reduce__()[1][0]['origin'] > 0
