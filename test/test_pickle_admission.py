"""Admission of the state a pickled frame carries back into Rust.

A pickle is data from outside the process: every structure its continuation carries —
each cached column's state words, its checkpoint, the rows before the frame (the
lead), the time-frame state — is checked against the directive and the frame it
belongs to before anything is sized or indexed by it. A state that is not the frame's
own is a ``ValueError`` naming the field, raised by ``_unpickle``; a frame's own state
reads back bit for bit.
"""

import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import volas_rs
from volas import DataFrame

N = 240
CLOSE = 100 + np.cumsum(np.random.default_rng(3).standard_normal(N))
STAMPS = (np.arange(N) * 60_000_000_000 + 1_700_000_000_000_000_000).astype('datetime64[ns]')
# a recursive (KAMA) variable-period average: its state words name its stages' periods
MAVP = 'mavp:2,10,6@close,p'
NOT_OWN = "continuation is not its own"
ROOT = Path(__file__).resolve().parents[1]


def state_of(value):
    return dict(value.__reduce__()[1][0])


def with_column(frame_state, /, **changes):
    """`frame_state` with its first cached column's entries replaced by `changes`."""
    computed = [dict(c) for c in frame_state['computed']]
    computed[0].update(changes)
    return {**frame_state, 'computed': computed}


def mavp_frame(periods=3.0):
    df = DataFrame({'close': CLOSE, 'p': np.full(N, periods)})
    df[MAVP]
    return df


def mavp_words(state):
    """The state words of the MAVP column and where its first stage's period is: after
    the frame header (6 words) the kernel's rows seen, tail length and tail."""
    at, words = state['computed'][0]['state']
    words = np.array(words)
    return at, words, 6 + 2 + int(words[6 + 1])


# --- the review's abort: a period word the directive does not declare ------------

TAMPERED_PERIOD = r'''
import numpy as np, volas_rs
from volas import DataFrame
from test.test_pickle_admission import MAVP, N, mavp_frame, mavp_words, state_of, with_column
state = state_of(mavp_frame())
at, words, first = mavp_words(state)
words[first] = {period!r}
try:
    back = volas_rs._unpickle(with_column(state, state=(at, words), state_before_last=None))
except ValueError as refused:
    print('refused:', refused)
else:
    back.append(DataFrame({{'close': [101.0, 102.0], 'p': [7.0, 9.0]}}, index=[N, N + 1]))
    print('read:', back[MAVP].to_numpy()[-2:])
'''


@pytest.mark.parametrize('period', [1e15, 1e300])
def test_a_mavp_period_word_far_past_its_limits_is_refused_not_allocated(period):
    # On an unchecked reader the stage sized by this period requests petabytes and
    # aborts the process: isolate it.
    done = subprocess.run([sys.executable, '-c', TAMPERED_PERIOD.format(period=period)],
                          capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-400:])
    assert done.stdout.startswith('refused:') and NOT_OWN in done.stdout, done.stdout
    assert '"state" of the cached column "mavp:2,10,6@,p"' in done.stdout   # its canonical name


@pytest.mark.parametrize('period', [np.nan, -0.0, 1.0, 11.0, 2.5, 3.0 + 2.0**-40])
def test_a_mavp_period_word_outside_its_declared_stages_is_refused(period):
    state = state_of(mavp_frame())
    at, words, first = mavp_words(state)
    words[first] = period
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(with_column(state, state=(at, words), state_before_last=None))


def test_mavp_stages_out_of_order_or_twice_are_refused():
    df = DataFrame({'close': CLOSE, 'p': np.where(np.arange(N) % 2 == 0, 3.0, 5.0)})
    df[MAVP]
    state = state_of(df)
    at, words, first = mavp_words(state)
    # the kernel is words[6:6 + words[0]]: its stage entries, one stride each, end it
    stride = (6 + int(words[0]) - first) // 2
    periods = [first, first + stride]
    assert [abs(words[i]) for i in periods] == [3.0, 5.0]
    for a, b in [(3.0, 3.0), (5.0, 3.0)]:
        bad = words.copy()
        bad[periods[0]], bad[periods[1]] = a, b
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
            volas_rs._unpickle(with_column(state, state=(at, bad), state_before_last=None))


# --- every field of a real pickle -----------------------------------------------

SERIES = 100 + np.cumsum(np.random.default_rng(5).standard_normal(400))


def windowed():
    """A recursion whose history left the frame: its checkpoint and both states."""
    df = DataFrame(DataFrame({'close': SERIES[:100]}), window=10, max_lookback=['ema:5'])
    df.append(DataFrame({'close': SERIES[100:]}, index=list(range(100, 400))))
    df.fulfill()
    return df


def test_each_state_word_field_names_itself():
    state = state_of(windowed())
    column = state['computed'][0]
    assert column['checkpoint'] is not None and column['state_before_last'] is not None
    at, words = column['state']
    for field, change in [
        ('state', {'state': (at, np.concatenate([[1e300], words[1:]]))}),
        ('state', {'state': (at, words[:-1]), 'state_before_last': None}),
        ('state_before_last', {'state_before_last': np.concatenate([words[:2], [np.nan], words[3:]])}),
        ('checkpoint.state', {'checkpoint': {**column['checkpoint'],
                                             'state': np.concatenate([[-1.0], column['checkpoint']['state'][1:]])}}),
    ]:
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "{field}" of the cached column "ema:5"'):
            volas_rs._unpickle(with_column(state, **change))


def test_a_checkpoint_outside_the_history_and_the_rows_is_refused():
    state = state_of(windowed())
    column = state['computed'][0]
    end = state['origin'] + len(state['columns'][0][1])   # one past the frame's last row
    # a history 20 rows before the frame's: its first present value in it too
    shifted = dict(column, since=state['origin'] - 20, first_present=state['origin'] - 20)
    for changed, at in [(column, 2**64 - 1), (column, end), (shifted, state['origin'] - 21)]:
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.at" of the cached column "ema:5"'):
            volas_rs._unpickle({**state, 'computed': [dict(changed, checkpoint={**column['checkpoint'], 'at': at})]})
    # the frame's last row and the history's first are its bounds, both admitted
    for at in (end - 1, state['origin'] - 20):
        assert volas_rs._unpickle({**state, 'computed': [dict(shifted, checkpoint={**column['checkpoint'], 'at': at})]}).is_computed('ema:5')


def test_raw_checkpoint_rows_are_admitted_only_as_the_history_up_to_the_checkpoint():
    state = state_of(windowed())
    column = state['computed'][0]
    at, since = column['checkpoint']['at'], column['since']
    rows = lambda n: ('float64', SERIES[at + 1 - n:at + 1].copy(), None)   # noqa: E731
    raw = lambda *columns: {**column['checkpoint'], 'state': None, 'raw_rows': len(columns[0][1][1]) if columns else 0, 'raw': list(columns)}   # noqa: E731
    # the history's own rows up to the checkpoint: a checkpoint that replays from them
    whole = volas_rs._unpickle(with_column(state, checkpoint=raw(('close', rows(at + 1 - since)))))
    assert whole.is_computed('ema:5')
    for bad in (raw(('close', ('float64', np.zeros(at + 2 - since), None))),
                raw(('close', rows(5)), ('open', rows(4)))):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:5"'):
            volas_rs._unpickle(with_column(state, checkpoint=bad))


def test_lead_rows_of_a_dtype_the_column_cannot_follow_are_refused():
    part = DataFrame({'close': CLOSE})
    part['ema:5']
    state = state_of(part.iloc[100:])
    assert state['lead']
    lead = [(name, ('str', [str(i) for i in range(len(values))], None))
            for name, (_, values, _) in state['lead']]
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "lead" rows of "close"'):
        volas_rs._unpickle({**state, 'lead': lead})
    # an integer lead before a float column reads in their common dtype: its own
    lead = [(name, ('int64', np.round(values).astype(np.int64), None)) for name, (_, values, _) in state['lead']]
    assert volas_rs._unpickle({**state, 'lead': lead}).is_computed('ema:5')


def test_a_chain_state_names_its_field():
    # two recursions under one expression continue as a chain of their states
    df = DataFrame({'close': CLOSE})
    df['ema:3 - ema:5']
    state = state_of(df)
    at, words = state['computed'][0]['state']
    for bad in (np.concatenate([[1e300], words[1:]]), np.concatenate([[words[0] + 1], words[1:]]),
                np.concatenate([words, [0.0]])):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column "ema:3-ema:5"'):
            volas_rs._unpickle(with_column(state, state=(at, bad), state_before_last=None))
    assert volas_rs._unpickle(state).equals(df)


# --- the time-frame state against its frame --------------------------------------

def tf_frame(rows=4):
    return DataFrame({'close': np.arange(1, rows + 1, dtype=np.int64)}, index=STAMPS[:rows]).cumulate('5m')


def test_an_open_period_on_a_frame_without_rows_is_refused():
    state = state_of(tf_frame().iloc[0:0])
    state['time_frame'] = state_of(tf_frame())['time_frame']
    with pytest.raises(ValueError, match='time_frame state is not the frame\'s own: "open"'):
        volas_rs._unpickle(state)


def test_a_frame_with_rows_and_no_open_period_is_refused():
    state = state_of(tf_frame())
    state['time_frame'] = {**state['time_frame'], 'open': None}
    with pytest.raises(ValueError, match='time_frame state is not the frame\'s own: "open"'):
        volas_rs._unpickle(state)


def test_open_bars_of_other_columns_dtypes_or_periods_are_refused():
    state = state_of(tf_frame())
    open_ = state['time_frame']['open']
    (dtype, values, valid), = open_['columns']
    later = {**open_['index'], 'labels': open_['index']['labels'] + 3_600_000_000_000}
    unlabelled = {'kind': 'range', 'name': None, 'start': 0, 'len': len(values)}
    for bars in ({**open_, 'names': ['volume']},
                 {**open_, 'columns': [('float64', values.astype(np.float64), None)]},
                 {**open_, 'index': later},
                 {**open_, 'index': unlabelled}):
        with pytest.raises(ValueError, match='time_frame state is not the frame\'s own: "open"'):
            volas_rs._unpickle({**state, 'time_frame': {**state['time_frame'], 'open': bars}})


def test_a_time_frame_on_a_frame_without_a_datetime_index_is_refused():
    state = state_of(DataFrame({'close': np.arange(4, dtype=np.int64)}))
    state['time_frame'] = state_of(tf_frame())['time_frame']
    with pytest.raises(ValueError, match='time_frame state is not the frame\'s own: .*DatetimeIndex'):
        volas_rs._unpickle(state)


# --- a frame's own state reads back bit for bit ----------------------------------

def mavp_windowed():
    periods = np.where(np.arange(N) < 150, 3.0, 8.0)
    df = DataFrame(DataFrame({'close': CLOSE[:100], 'p': periods[:100]}), window=20, max_lookback=[MAVP, 'macd'])
    df.append(DataFrame({'close': CLOSE[100:], 'p': periods[100:]}, index=list(range(100, N))))
    df.fulfill()
    return df


def words_of(state):
    out = []
    for column in state['computed']:
        checkpoint = column['checkpoint'] or {}
        for words in (column['state'] and column['state'][1], column['state_before_last'],
                      checkpoint.get('state')):
            out.append(None if words is None else np.asarray(words).tobytes())
    return out


@pytest.mark.parametrize('make', [mavp_frame, mavp_windowed, windowed, tf_frame])
def test_a_frames_own_state_reads_back_bit_for_bit(make):
    df = make()
    state = state_of(df)
    back = pickle.loads(pickle.dumps(df))
    again = state_of(back)
    assert words_of(again) == words_of(state)
    assert again['origin'] == state['origin'] and again['lead_rows'] == state['lead_rows'] and len(again['lead']) == len(state['lead'])
    assert back.equals(df)


# --- the residues: every field a pickle carries is admitted where it is decoded ----

def boundary_mavp():
    """A windowed recursive MAVP whose history checkpoint is a boundary before the
    warm-up: few complete rows (two of every three closes missing) when the head drops."""
    n = 30
    close = 100 + np.cumsum(np.random.default_rng(1).standard_normal(n))
    close[1:20:3] = close[2:20:3] = np.nan
    return DataFrame(DataFrame({'close': close, 'p': np.full(n, 5.0)}), window=2,
                     max_lookback=['mavp:2,10,1@close,p'])


@pytest.mark.parametrize('word', [np.nan, np.inf, -np.inf])
def test_a_boundary_mavp_tail_holding_a_non_finite_input_is_refused(word):
    state = state_of(boundary_mavp())
    column = state['computed'][0]
    words = np.array(column['checkpoint']['state'])
    seen, tail = int(words[6]), int(words[7])
    assert 0 < seen <= 9   # before the warm-up of its widest average (EMA 10)
    words[8 + tail - seen] = word   # the oldest complete input the tail holds
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.state" of the cached column "mavp:2,10,1@,p"'):
        volas_rs._unpickle(with_column(state, checkpoint={**column['checkpoint'], 'state': words}))


def test_a_cached_column_of_another_dtype_than_its_directive_computes_is_refused():
    df = DataFrame({'close': CLOSE[:10]})
    df['ema:5']
    df['close > 100']
    state = state_of(df)
    for name, stored in [('ema:5', ('bool', np.zeros(10, bool), None)),
                         ('ema:5', ('int64', np.zeros(10, np.int64), None)),
                         ('close>100', ('float64', np.zeros(10), None))]:
        columns = list(state['columns'])
        columns[state['names'].index(name)] = stored
        with pytest.raises(ValueError, match=f'the cached column "{re.escape(name)}" holds {stored[0]} values'):
            volas_rs._unpickle({**state, 'columns': columns})
    assert volas_rs._unpickle(state).equals(df)


def test_positions_past_what_a_state_word_carries_are_refused():
    df = DataFrame({'close': CLOSE[:10]})
    df['ema:20']
    state = state_of(df)
    for origin in (2**64 - 11, 2**53 - 9):
        column = dict(state['computed'][0], since=origin, valid_rows=5, state=None,
                      state_before_last=None, first_present=None)
        with pytest.raises(ValueError, match=f'{NOT_OWN}: 10 rows at position {origin}'):
            volas_rs._unpickle({**state, 'origin': origin, 'computed': [column]})


def test_a_first_present_value_outside_the_history_and_rows_is_refused():
    df = DataFrame({'close': CLOSE[:30]})
    df['ema:5']
    state = state_of(df)
    for first in (30, 10**6):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "first_present" of the cached column "ema:5"'):
            volas_rs._unpickle(with_column(state, first_present=first))


def test_a_window_that_does_not_keep_its_cached_columns_is_refused():
    df = DataFrame({'close': CLOSE[:40]})
    df['ema:5@(ma:20)']
    state = state_of(df)
    window = {'window': 2, 'max_lookback': 1, 'declared': ['ema:5@(ma:20)']}
    with pytest.raises(ValueError, match="the window state is not the frame's own: .*'ema:5@\\(ma:20\\)'"):
        volas_rs._unpickle({**state, 'window': window})
    # declared columns are cached ones, and the rows held stay below the drop bound
    own = state_of(windowed())
    for change in ({'declared': ['ma:3']}, {'window': 1, 'max_lookback': 5}):
        with pytest.raises(ValueError, match="the window state is not the frame's own"):
            volas_rs._unpickle({**own, 'window': {**own['window'], **change}})


def test_open_bars_in_another_zone_than_the_frames_are_refused():
    df = DataFrame({'close': np.arange(1, 5, dtype=np.int64)}, index=STAMPS[:4]).tz_localize('UTC').cumulate('5m')
    state = state_of(df)
    held = state['time_frame']
    for tz in (None, 'Asia/Shanghai'):
        bars = {**held['open'], 'index': {**held['open']['index'], 'tz': tz}}
        with pytest.raises(ValueError, match='time_frame state is not the frame\'s own: "open"'):
            volas_rs._unpickle({**state, 'time_frame': {**held, 'open': bars}})


def test_a_trend_mode_run_at_the_longest_count_continues():
    # days since the last crossing at the largest count the run holds: no wrap, no panic
    close = 100 + np.cumsum(np.random.default_rng(4).standard_normal(201))
    df = DataFrame({'close': close[:200]})
    df['ht_trendmode']
    state = state_of(df)
    at, words = state['computed'][0]['state']
    words = np.array(words)
    words[6 + int(words[0]) - 4] = 2**31 - 1   # the run's last four kernel words: days first
    back = volas_rs._unpickle(with_column(state, state=(at, words), state_before_last=None))
    back.append(DataFrame({'close': close[200:]}, index=[200]))
    back.fulfill()
    assert back['ht_trendmode'].to_numpy()[-1] in (0.0, 1.0)


def test_lead_rows_of_a_column_given_twice_are_refused():
    part = DataFrame({'close': CLOSE, 'open': CLOSE})
    part['ema:5']
    state = state_of(part.iloc[100:])
    with pytest.raises(ValueError, match=f'{NOT_OWN}: rows of "close" before row 0'):
        volas_rs._unpickle({**state, 'lead': state['lead'] + state['lead'][:1]})


def test_raw_checkpoint_rows_of_other_columns_are_refused():
    state = state_of(windowed())
    column = state['computed'][0]
    at, since = column['checkpoint']['at'], column['since']
    rows = ('float64', SERIES[since:at + 1].copy(), None)
    for raw in ([('close', rows), ('close', rows)], [('ema:5', rows)], [('absent', rows)],
                [('close', ('str', [str(x) for x in rows[1]], None))]):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:5"'):
            volas_rs._unpickle(with_column(state, checkpoint={**column['checkpoint'], 'state': None, 'raw_rows': at + 1 - since, 'raw': raw}))


# --- round 14j: strict producer-matching admission and O(C+D) validation --------

def _grow_kernel(words, extra=1):
    """Add `extra` words to a single-node state's kernel while keeping header totals consistent."""
    arr = np.array(words, dtype=float)
    k = int(arr[0])
    hdr = arr[:6].copy()
    hdr[0] = k + extra
    return np.concatenate([hdr, arr[6:6 + k], np.zeros(extra), arr[6 + k:]])


def test_an_extra_kernel_word_is_refused_across_all_state_fields():
    # Smallest hand-built series past warm-up for ema:3 (1 kernel word), ma:2 (4), mom:2 (0).
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    for directive in ('ema:3', 'ma:2', 'mom:2'):
        f = df.copy()
        f[directive]
        st = state_of(f)
        at, words = st['computed'][0]['state']
        wider = _grow_kernel(words, 1)
        for field, changes in [
            ('state', {'state': (at, wider), 'state_before_last': None, 'checkpoint': None}),
            ('state_before_last', {'state_before_last': wider, 'checkpoint': None}),
            ('checkpoint.state', {'checkpoint': {'at': at, 'state': wider, 'raw_rows': 0, 'raw': []}}),
        ]:
            with pytest.raises(ValueError, match=f'{NOT_OWN}: "{field}" of the cached column "{directive}"'):
                volas_rs._unpickle(with_column(st, **changes))


def test_a_chain_node_with_an_oversized_kernel_is_refused():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:2 - ema:3']
    st = state_of(df)
    at, words = st['computed'][0]['state']
    arr = np.array(words, dtype=float)
    node0_len = int(arr[1])
    wider_node0 = _grow_kernel(arr[2:2 + node0_len], 1)
    bad = np.concatenate([[arr[0], float(len(wider_node0))], wider_node0, arr[2 + node0_len:]])
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column "ema:2-ema:3"'):
        volas_rs._unpickle(with_column(st, state=(at, bad), state_before_last=None, checkpoint=None))


def test_checkpoint_raw_with_an_unread_or_missing_column_is_refused():
    df = DataFrame({
        'high': [2., 3., 4., 5., 6., 7.],
        'low': [0., 1., 2., 3., 4., 5.],
        'close': [1., 2., 3., 4., 5., 6.],
        'x': [10., 20., 30., 40., 50., 60.],
    })
    rows = ('float64', np.array([1., 2., 3.]), None)

    f_ema = df.copy()
    f_ema['ema:3']
    st_ema = state_of(f_ema)
    for raw in ([('close', rows), ('x', rows)], [('x', rows)], []):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:3"'):
            volas_rs._unpickle(with_column(st_ema, checkpoint={'at': 2, 'state': None, 'raw_rows': 3, 'raw': raw}))

    f_atr = df.copy()
    f_atr['atr:3']
    st_atr = state_of(f_atr)
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "atr:3"'):
        volas_rs._unpickle(with_column(
            st_atr, checkpoint={'at': 2, 'state': None, 'raw_rows': 3, 'raw': [('high', rows), ('low', rows)]},
        ))

    # A stateless directive (Continuation::None) never carries a checkpoint.
    f_plain = df.copy()
    f_plain['close + 1']
    st_plain = state_of(f_plain)
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "close\\+1"'):
        volas_rs._unpickle(with_column(
            st_plain, checkpoint={'at': 2, 'state': None, 'raw_rows': 3, 'raw': [('close', rows)]},
        ))


def test_checkpoint_raw_alongside_state_is_refused():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.], 'x': [0., 0., 0., 0., 0., 0.]})
    df['ema:3']
    st = state_of(df)
    at, words = st['computed'][0]['state']
    zero = ('float64', np.zeros(0), None)
    for raw in ([('close', zero)], [('x', zero)]):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:3"'):
            volas_rs._unpickle(with_column(st, checkpoint={'at': at, 'state': words, 'raw_rows': 0, 'raw': raw}))


def test_memo_shared_raw_across_many_cached_columns_refuses_in_bounded_work():
    d, c = 80, 80
    names = [f'c{i}' for i in range(d)]
    base = DataFrame({'c0': [1., 2., 3.]})
    base['ema:2@c0']
    st = state_of(base)
    c0 = dict(st['computed'][0])
    col = st['columns'][0]
    zero = ('float64', np.zeros(0), None)

    # 1. Real memo-shared pickle payload is refused.
    shared_raw = [(n, zero) for n in names]
    comp = [
        dict(c0, name=f'ema:{k}@c0', state=None, state_before_last=None,
             checkpoint={'at': 0, 'state': None, 'raw_rows': 1, 'raw': shared_raw},
             valid_rows=0, since=0, first_present=None)
        for k in range(2, c + 2)
    ]
    payload = {**st, 'names': names + [x['name'] for x in comp], 'columns': [col] * (d + c), 'computed': comp}
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:2@c0"'):
        volas_rs._unpickle(pickle.loads(pickle.dumps(payload)))

    # 2. Instrument reads and conversions: refusal happens on the first unread column with 0 conversions.
    conversions = 0

    class CountingCol:
        def __iter__(self):
            nonlocal conversions
            conversions += 1
            return iter(zero)

    class CountingSeq:
        def __init__(self, items):
            self._items = items
            self.reads = 0

        def __len__(self):
            return len(self._items)

        def __getitem__(self, idx):
            if idx >= len(self._items):
                raise IndexError(idx)
            self.reads += 1
            return self._items[idx]

    counted_raw = CountingSeq([(n, CountingCol()) for n in names])
    for item in comp:
        item['checkpoint'] = {'at': 0, 'state': None, 'raw_rows': 1, 'raw': counted_raw}
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:2@c0"'):
        volas_rs._unpickle(payload)
    # Reads only c0 (admitted) and c1 (unread -> refused), converting zero columns.
    assert counted_raw.reads == 2
    assert conversions == 0

    # 3. Non-empty raw alongside state stops on the very first item with 0 conversions.
    at, words = c0['state']
    counted_with_state = CountingSeq([('c0', CountingCol()), ('c1', CountingCol())])
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:2@c0"'):
        volas_rs._unpickle(with_column(st, checkpoint={'at': at, 'state': words, 'raw_rows': 0, 'raw': counted_with_state}))
    assert counted_with_state.reads == 1
    assert conversions == 0


@pytest.mark.parametrize(('directive', 'slot', 'bad_value'), [
    ('atr:2', 0, -1.0),                 # invalid negative Atr word
    ('rsi:2', 2, 2.0),                  # invalid GainLoss scale tag
    ('obv', 1, 2.0),                    # invalid Total scale tag
    ('mass_index:2', 6, np.nan),        # invalid Slide<1> bad-count inside mass_index
    ('stoch_momentum:2,2', 0, 99.0),    # invalid EMA seen count inside stoch_momentum
    ('ma:2', 2, -1.0),                  # invalid Slide<1> count
    ('efi:2', 1, 5.0),                  # invalid Wide exponent
    ('asi:3', 1, 5.0),                  # invalid Wide exponent
    ('mavp:2,5,0@close,p', 5, -1.0),    # invalid finite MaStage Slide<1> count inside mavp
    ('mavp:2,5,1@close,p', 7, 99.0),    # invalid recursive EMA seen > seed_len inside mavp
])
def test_malformed_kernel_decoders_are_refused(directive, slot, bad_value):
    n = 30
    close = np.arange(1., n + 1.)
    df = DataFrame({
        'open': close - 0.5,
        'high': close + 1.0,
        'low': close - 1.0,
        'close': close,
        'volume': np.full(n, 100.0),
        'p': np.full(n, 3.0),
    })
    df[directive]
    st = state_of(df)
    at, words = st['computed'][0]['state']
    bad = np.array(words, dtype=float)
    bad[6 + slot] = bad_value
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(with_column(st, state=(at, bad), state_before_last=None, checkpoint=None))


def test_sweep_other_pickle_admission_entries():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:3']
    st = state_of(df)

    # 1. Unknown lost error kind is refused instead of silently turning into Value.
    with pytest.raises(ValueError, match='error kind "bogus"'):
        volas_rs._unpickle(with_column(st, lost=('bogus', 'nope')))

    # 2. checkpoint and lost are mutually exclusive.
    at, words = st['computed'][0]['state']
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "lost" of the cached column "ema:3"'):
        volas_rs._unpickle(with_column(
            st, checkpoint={'at': at, 'state': words, 'raw_rows': 0, 'raw': []}, lost=('overflow', 'boom'),
        ))

    # 3. Duplicate declared entries in window state are refused.
    w = DataFrame(DataFrame({'close': [1., 2., 3., 4., 5., 6.]}), window=3, max_lookback=['ema:2'])
    wst = state_of(w)
    with pytest.raises(ValueError, match="the window state is not the frame's own"):
        volas_rs._unpickle({**wst, 'window': {**wst['window'], 'declared': ['ema:2', 'ema:2']}})

    # 4. Duplicate cumulator assignments in time_frame state are refused.
    tf_st = state_of(tf_frame())
    with pytest.raises(ValueError, match="the time_frame state is not the frame's own"):
        volas_rs._unpickle({
            **tf_st,
            'time_frame': {**tf_st['time_frame'], 'cumulators': [('close', 'last'), ('close', 'last')]},
        })

    # 5. Excess columns past names are refused without converting trailing items.
    conversions = 0

    class CountingCol:
        def __iter__(self):
            nonlocal conversions
            conversions += 1
            return iter(('float64', np.array([1., 2., 3., 4., 5., 6.]), None))

    extra_cols = [st['columns'][0], st['columns'][1], CountingCol(), CountingCol(), CountingCol()]
    with pytest.raises(ValueError, match='names.*columns|length'):
        volas_rs._unpickle({**st, 'columns': extra_cols})
    assert conversions == 0

    # 6. Duplicate cached column in computed and unknown cached column are refused before rebind/raw.
    with pytest.raises(ValueError, match=f'{NOT_OWN}: the cached column "ema:3"'):
        volas_rs._unpickle({**st, 'computed': [st['computed'][0], dict(st['computed'][0])]})
    with pytest.raises(ValueError, match=f'{NOT_OWN}: the cached column "ema:9"'):
        volas_rs._unpickle({**st, 'computed': [dict(st['computed'][0], name='ema:9')]})


class _FakeUnpickle:
    def __init__(self, state):
        self._state = state

    def __reduce__(self):
        return (volas_rs._unpickle, (self._state,))


@pytest.mark.parametrize(('names', 'canonical'), [
    (['ma:2', 'ma: 2'], 'ma:2'),
    (['ema:2', 'EMA:02'], 'ema:2'),
    (['macd', 'MACD'], 'macd'),
])
def test_row_unpickle_refuses_conflicting_directive_identity_names(names, canonical):
    df = DataFrame({'ma:2': [1.0, 2.0], 'close': [3.0, 4.0]})
    df_state = state_of(df)
    row_state = state_of(df.iloc[0])

    with pytest.raises(ValueError) as df_err:
        volas_rs._unpickle({**df_state, 'names': names})
    with pytest.raises(ValueError) as row_err:
        pickle.loads(pickle.dumps(_FakeUnpickle({**row_state, 'names': names})))

    assert str(row_err.value) == str(df_err.value)
    assert f"both own directive identity '{canonical}'" in str(row_err.value)

    # A legal Row carrying a single directive-shaped column name still round-trips.
    legal = pickle.loads(pickle.dumps(df.iloc[0]))
    assert legal.to_dict() == {'ma:2': 1.0, 'close': 3.0}
    assert legal['MA:2'] == 1.0


def test_columns_and_computed_require_real_sequences():
    empty_state = state_of(DataFrame({}))
    one_col_state = state_of(DataFrame({'close': [1.0, 2.0]}))
    empty_row_state = state_of(DataFrame({}, index=[0]).iloc[0])

    for bad in ('', {}, set(), iter([])):
        with pytest.raises(TypeError):
            volas_rs._unpickle({**empty_state, 'columns': bad})
        with pytest.raises(TypeError):
            volas_rs._unpickle({**empty_state, 'computed': bad})
        with pytest.raises(TypeError):
            volas_rs._unpickle({**empty_row_state, 'columns': bad})

    for bad in ('', {}, set()):
        with pytest.raises(TypeError):
            pickle.loads(pickle.dumps(_FakeUnpickle({**one_col_state, 'computed': bad})))

    # time_frame.cumulators and window.declared also go through shared sequence admission.
    tf_st = state_of(tf_frame())
    with pytest.raises(TypeError):
        volas_rs._unpickle({**tf_st, 'time_frame': {**tf_st['time_frame'], 'cumulators': ''}})
    win_st = state_of(windowed())
    with pytest.raises(TypeError):
        volas_rs._unpickle({**win_st, 'window': {**win_st['window'], 'declared': ''}})


def test_computed_stage_one_bounds_to_frame_columns_without_draining():
    st = state_of(DataFrame({'close': [1.0, 2.0]}))

    class CountingSeq:
        def __init__(self, items):
            self._items = items
            self.reads = 0

        def __getitem__(self, idx):
            self.reads += 1
            return self._items[idx]

    bogus = CountingSeq([{'name': f'bogus_{i}'} for i in range(500)])
    with pytest.raises(ValueError, match=f'{NOT_OWN}: the cached column "bogus_0"'):
        volas_rs._unpickle({**st, 'computed': bogus})
    assert bogus.reads == 1

    # Cross-version frames also stop on the first bogus entry rather than draining.
    bogus_cross = CountingSeq([{'name': f'bogus_{i}'} for i in range(500)])
    with pytest.raises(ValueError, match=f'{NOT_OWN}: the cached column "bogus_0"'):
        volas_rs._unpickle({**st, 'volas': '0.0.1', 'computed': bogus_cross})
    assert bogus_cross.reads == 1

    # Duplicate real column stops on the second item.
    dups = CountingSeq([{'name': 'close'}, {'name': 'close'}, {'name': 'bogus_2'}])
    with pytest.raises(ValueError, match=f'{NOT_OWN}: the cached column "close"'):
        volas_rs._unpickle({**st, 'computed': dups})
    assert dups.reads == 2


@pytest.mark.parametrize(('lead_dtype', 'lead_fill', 'raw_dtype', 'raw_fill'), [
    ('int64', 2**53 + 1, 'float64', 1.0),
    ('float64', 1.0, 'int64', 2**53 + 1),
    ('float32', 1.0, 'int64', 2**53 + 1),
])
def test_lead_and_raw_checkpoint_inexact_int64_float_conflict_is_refused_without_panic(
    lead_dtype, lead_fill, raw_dtype, raw_fill,
):
    df = DataFrame({'close': np.arange(1180, dtype=np.int64)})
    df['ema:3+wma:600+hhv:600@close']
    df['ma:20@close']
    payload = state_of(df.iloc[550:])
    lname, (_, ldata, lvalid) = payload['lead'][0]
    np_lead = {'int64': np.int64, 'float64': np.float64, 'float32': np.float32}[lead_dtype]
    np_raw = {'int64': np.int64, 'float64': np.float64}[raw_dtype]
    payload['lead'] = [(lname, (lead_dtype, np.full(len(ldata), lead_fill, dtype=np_lead), lvalid))]
    computed = []
    for col in payload['computed']:
        col = dict(col)
        cp = col.get('checkpoint')
        if cp and cp['raw']:
            rname, (_, rdata, rvalid) = cp['raw'][0]
            col['checkpoint'] = {
                **cp,
                'raw': [(rname, (raw_dtype, np.full(len(rdata), raw_fill, dtype=np_raw), rvalid))],
            }
        computed.append(col)
    payload['computed'] = computed
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column'):
        volas_rs._unpickle(payload)


def test_checkpoint_raw_rows_admission_rejects_invalid_and_mismatched_extents():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:3']
    st = state_of(df)
    at, words = st['computed'][0]['state']
    rows = ('float64', np.array([1., 2., 3.]), None)

    # State checkpoint with non-zero raw_rows is refused.
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:3"'):
        volas_rs._unpickle(with_column(st, checkpoint={'at': at, 'state': words, 'raw_rows': 1, 'raw': []}))

    # Raw checkpoint with zero, oversized, or mismatched raw_rows is refused.
    for bad_cp in (
        {'at': 2, 'state': None, 'raw_rows': 0, 'raw': [('close', ('float64', np.zeros(0), None))]},
        {'at': 2, 'state': None, 'raw_rows': 4, 'raw': [('close', ('float64', np.zeros(4), None))]},
        {'at': 2, 'state': None, 'raw_rows': 2, 'raw': [('close', rows)]},
    ):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:3"'):
            volas_rs._unpickle(with_column(st, checkpoint=bad_cp))

    # Missing raw_rows key is refused as malformed format.
    with pytest.raises(ValueError, match='no "raw_rows" entry'):
        volas_rs._unpickle(with_column(st, checkpoint={'at': at, 'state': words, 'raw': []}))


def test_lead_rows_admission_rejects_invalid_and_mismatched_extents():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:3']
    st = state_of(df.iloc[4:])
    assert st['origin'] == 4 and st['lead_rows'] == 4 and len(st['lead']) == 1

    # Zero-column lead with positive lead_rows <= origin is admitted and round-trips its extent.
    zero_cols = volas_rs._unpickle({**st, 'lead_rows': 3, 'lead': []})
    assert state_of(zero_cols)['lead_rows'] == 3 and state_of(zero_cols)['lead'] == []

    # Oversized lead_rows with empty lead is refused against origin.
    with pytest.raises(ValueError, match=f'{NOT_OWN}: 5 rows before row 0, at position 4'):
        volas_rs._unpickle({**st, 'lead_rows': 5, 'lead': []})

    # Zero lead_rows with non-empty lead is refused on the first entry without converting payloads.
    with pytest.raises(ValueError, match=f'{NOT_OWN}: rows of "close" before row 0'):
        volas_rs._unpickle({**st, 'lead_rows': 0})

    # Lead column length disagreeing with lead_rows is refused.
    with pytest.raises(ValueError, match=f'{NOT_OWN}: rows of "close" before row 0'):
        volas_rs._unpickle({**st, 'lead_rows': 3})

    # Missing lead_rows key is refused as malformed format.
    without_lead_rows = {k: v for k, v in st.items() if k != 'lead_rows'}
    with pytest.raises(ValueError, match='no "lead_rows" entry'):
        volas_rs._unpickle(without_lead_rows)





@pytest.mark.parametrize('keep', [1, 5, 12])
def test_raw_checkpoint_must_cover_the_entire_history_from_since(keep):
    frame = DataFrame({'close': np.arange(40, dtype=float)}, window=5, max_lookback=['ema:5'])
    frame.fulfill()
    loader, (snapshot,) = frame.__reduce__()
    computed = snapshot['computed'][0]
    at = computed['checkpoint']['at']
    assert keep < at + 1
    computed['state'] = computed['state_before_last'] = None
    computed['checkpoint'] = {
        'at': at, 'state': None, 'raw_rows': keep,
        'raw': [('close', ('float64', np.arange(at - keep + 1, at + 1, dtype=float), None))],
    }
    with pytest.raises(ValueError, match=r'checkpoint.raw.*ema:5'):
        loader(snapshot)


# --- a state lookup that runs Python while the index labels are viewed ----------------

COLLIDING_TZ_KEY = r'''
import numpy as np, pandas as pd, volas_rs
from volas import DataFrame
rows = 100_000
frame = DataFrame.from_pandas(pd.DataFrame(
    {{'close': np.zeros(rows)}}, index=pd.date_range('2024-01-01', periods=rows, freq='s')))
state = dict(frame.__reduce__()[1][0])
labels = np.array(state['index']['labels'], copy=True)     # owns its buffer
compared = []

class Colliding:
    """A key hashing like "tz": looking "tz" up compares it, running `__eq__`."""
    def __hash__(self):
        return hash('tz')
    def __eq__(self, other):
        compared.append(other)
        if len(compared) == {fire_at}:
            labels.resize({new_rows}, refcheck=False)    # frees the buffer the labels were in
        return False

index = {{Colliding(): 0}}
index.update((key, labels if key == 'labels' else value) for key, value in state['index'].items())
try:
    back = volas_rs._unpickle({{**state, 'index': index}})
except ValueError as refused:
    print('refused:', refused)
else:
    print('read:', len(back), 'rows')
'''


SHRUNK = 'refused: column "close" has length 100000 but frame height is 1'
# grown by NumPy's resize: the new labels are zeros (1970-01-01) after the 2024 instants
GROWN = ('refused: a DatetimeIndex must be strictly increasing (monotonic, time-sorted); '
         'sort the rows by time first')


@pytest.mark.parametrize(('fire_at', 'new_rows', 'outcome'), [(1, 1, SHRUNK), (2, 1, SHRUNK), (2, 4_000_000, GROWN)])
def test_a_state_lookup_that_reallocates_the_index_labels_never_reads_the_freed_buffer(fire_at, new_rows, outcome):
    # The datetime index labels must not be viewed while the "tz" entry is looked up: the
    # colliding key's `__eq__` shrinks or grows them, moving their buffer. Viewed across
    # that lookup the process reads the freed buffer or aborts on NumPy's borrow table.
    probe = COLLIDING_TZ_KEY.format(fire_at=fire_at, new_rows=new_rows)
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-400:])
    assert done.stdout.strip() == outcome
