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
from test.harness.continuation import (
    KAMA_ACTIVITY, MASS_CASCADE, MAVP_LANE_INDEX_WORDS, WINDOW_SUMMARY, endpoint_with_words, kernel_words, mavp_body,
)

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
    """The first period is the low word of the typed binding's minimum period."""
    endpoint = state['computed'][0]['state']
    words = endpoint['words'].copy()
    mavp_body(words)
    assert words[7:9].tolist() == [2.0, 0.0]
    return endpoint, words, 7


# A state word cannot name a period outside the directive's bounds.

TAMPERED_PERIOD = r'''
import numpy as np, volas_rs
from volas import DataFrame
from test.test_pickle_admission import MAVP, N, endpoint_with_words, mavp_frame, mavp_words, state_of, with_column
state = state_of(mavp_frame())
endpoint, words, first = mavp_words(state)
words[first] = {period!r}
try:
    back = volas_rs._unpickle(with_column(state, state=endpoint_with_words(endpoint, words), state_before_last=None))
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
    endpoint, words, first = mavp_words(state)
    words[first] = period
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(with_column(state, state=endpoint_with_words(endpoint, words), state_before_last=None))


def test_mavp_stages_out_of_order_or_twice_are_refused():
    df = DataFrame({'close': CLOSE, 'p': np.where(np.arange(N) % 2 == 0, 3.0, 5.0)})
    df[MAVP]
    state = state_of(df)
    endpoint, words, _ = mavp_words(state)
    observed, body = mavp_body(words)
    assert len(observed) == 0  # This frame still holds all of its raw input rows.
    # Only selected periods have lanes. Each lane starts with its index relative
    # to the minimum period, followed by the KAMA activity for that period.
    stages = {}
    start = 0
    for period in (3, 5):
        reach = period + 1
        assert body[start:start + MAVP_LANE_INDEX_WORDS].tolist() == [period - 2, 0.0]
        assert body[start + MAVP_LANE_INDEX_WORDS] == reach
        width = MAVP_LANE_INDEX_WORDS + WINDOW_SUMMARY + KAMA_ACTIVITY + 2 * reach + 1
        stages[period] = body[start:start + width]
        start += width
    assert start == len(body)
    prefix = words[:len(words) - len(body)]
    for a, b in [(3, 3), (5, 3)]:
        bad = np.concatenate([prefix, stages[a], stages[b]])
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
            volas_rs._unpickle(with_column(state, state=endpoint_with_words(endpoint, bad), state_before_last=None))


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
    current, previous = column['state'], column['state_before_last']
    words = current['words']
    prev_words = previous['words']
    for field, change in [
        ('state', {'state': dict(current, words=np.concatenate([[1e300], words[1:]]))}),
        ('state', {'state': dict(current, words=words[:-1]), 'state_before_last': None}),
        ('state_before_last', {'state_before_last': dict(previous, words=np.concatenate([prev_words[:2], [np.nan], prev_words[3:]]))}),
        ('checkpoint.state', {'checkpoint': {**column['checkpoint'],
                                             'state': np.concatenate([[-1.0], column['checkpoint']['state'][1:]])}}),
    ]:
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "{field}" of the cached column "ema:5"'):
            volas_rs._unpickle(with_column(state, **change))


def test_a_checkpoint_outside_the_history_and_the_rows_is_refused():
    df = DataFrame({'close': SERIES})
    df['ema:5']
    state = state_of(df.iloc[40:43])
    column = state['computed'][0]
    end = state['origin'] + len(state['columns'][0][1])
    since = state['origin'] - 1
    shifted = dict(column, since=since, first_present=since, state=None, state_before_last=None)
    # A raw record lets the binding interval be tested independently of the
    # kernel cursor. Take the source generation and key from the real writer.
    base = state_of(df)['computed'][0]['state']['binding']

    def checkpoint(at, start):
        stop = at + 1
        binding = dict(base, history_start=start, covered=(start, stop),
                       phase='forming' if stop == end else 'closed')
        return dict(kind='raw', binding=binding,
                    columns=[('close', ('float64', SERIES[start:min(stop, end)].copy(), None))])

    with pytest.raises(ValueError, match='invalid volas pickle: covered out of range'):
        volas_rs._unpickle(with_column(state, checkpoint=checkpoint(2**64 - 1, 0)))
    with pytest.raises(ValueError, match='invalid volas pickle: origin out of range'):
        volas_rs._unpickle({**state, 'origin': -1})
    with pytest.raises(ValueError, match='invalid volas pickle: valid_rows out of range'):
        volas_rs._unpickle(with_column(state, valid_rows=2**64))
    for changed, start, at in [(column, 0, 2**64 - 2), (column, 0, end), (shifted, since, since - 1)]:
        with pytest.raises(ValueError, match=rf'{NOT_OWN}: "checkpoint\.binding" of the cached column "ema:5"'):
            volas_rs._unpickle({**state, 'computed': [dict(changed, checkpoint=checkpoint(at, start))]})
    for at in (end - 1, since):
        assert volas_rs._unpickle(
            {**state, 'computed': [dict(shifted, checkpoint=checkpoint(at, since))]},
        ).is_computed('ema:5')


def test_tampered_range_and_integer_range_index_out_of_range_raise_value_error():
    range_state = state_of(DataFrame({'x': [1.0, 2.0]}))
    assert range_state['index']['kind'] == 'range'
    for field, bad_val in (('start', 2**64), ('len', 2**64)):
        bad_index = {**range_state['index'], field: bad_val}
        with pytest.raises(ValueError, match=f'invalid volas pickle: {field} out of range') as ei:
            volas_rs._unpickle({**range_state, 'index': bad_index})
        assert not isinstance(ei.value, OverflowError)

    int_range_state = state_of(DataFrame({'x': [1.0, 2.0, 3.0, 4.0]}).iloc[::2])
    assert int_range_state['index']['kind'] == 'integer_range'
    for field, bad_val in (('start', 2**64), ('step', 2**130), ('len', -1)):
        bad_index = {**int_range_state['index'], field: bad_val}
        with pytest.raises(ValueError, match=f'invalid volas pickle: {field} out of range') as ei:
            volas_rs._unpickle({**int_range_state, 'index': bad_index})
        assert not isinstance(ei.value, OverflowError)


def test_raw_checkpoint_rows_are_admitted_only_as_the_history_up_to_the_checkpoint():
    df = DataFrame({'close': SERIES})
    df['ema:5']
    state = state_of(df.iloc[4:])
    since, end = 0, 4
    binding = dict(state['computed'][0]['state']['binding'], covered=(since, end), phase='closed')

    def rows(n):
        return ('float64', SERIES[end - n:end].copy(), None)

    def raw(*columns):
        return dict(binding=binding, kind='raw', columns=list(columns))

    # the history's own rows up to the checkpoint: a checkpoint that replays from them
    whole = volas_rs._unpickle(with_column(state, checkpoint=raw(('close', rows(end - since)))))
    assert whole.is_computed('ema:5')
    for bad in (raw(('close', ('float64', np.zeros(end + 1 - since), None))),
                raw(('close', rows(end - since)), ('open', rows(end - since)))):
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
    endpoint = state['computed'][0]['state']
    words = endpoint['words']
    for bad in (np.concatenate([[1e300], words[1:]]), np.concatenate([[words[0] + 1], words[1:]]),
                np.concatenate([words, [0.0]])):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column "ema:3-ema:5"'):
            volas_rs._unpickle(with_column(state, state=dict(endpoint, words=bad), state_before_last=None))
    assert volas_rs._unpickle(state).equals(df)


# --- the time-frame state against its frame --------------------------------------

def tf_frame(rows=4):
    return DataFrame({'close': np.arange(1, rows + 1, dtype=np.int64)}, index=STAMPS[:rows]).cumulate('5m')


def test_an_open_period_on_a_frame_without_rows_is_refused():
    state = state_of(tf_frame().iloc[0:0])
    state['time_frame']['open'] = state_of(tf_frame())['time_frame']['open']
    with pytest.raises(ValueError, match='restored period state does not match its frame: open-period bars'):
        volas_rs._unpickle(state)


def test_a_frame_with_rows_and_no_open_period_is_refused():
    state = state_of(tf_frame())
    state['time_frame'] = {**state['time_frame'], 'open': None}
    with pytest.raises(ValueError, match='restored period state does not match its frame: open-period bars'):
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
        with pytest.raises(ValueError, match='restored period state does not match its frame: open-period bars'):
            volas_rs._unpickle({**state, 'time_frame': {**state['time_frame'], 'open': bars}})


def test_a_time_frame_on_a_frame_without_a_datetime_index_is_refused():
    state = state_of(DataFrame({'close': np.arange(4, dtype=np.int64)}))
    state['time_frame'] = state_of(tf_frame())['time_frame']
    with pytest.raises(ValueError, match='restored period state does not match its frame: .*DatetimeIndex'):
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
        for words in ((column['state'] or {}).get('words'), (column['state_before_last'] or {}).get('words'),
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
    mask = np.zeros(n, dtype=bool)
    mask[1:20:3] = mask[2:20:3] = True
    close = np.ma.array(close, mask=mask)
    return DataFrame(DataFrame({'close': close, 'p': np.full(n, 5.0)}), window=2,
                     max_lookback=['mavp:2,10,1@close,p'])


@pytest.mark.parametrize('word', [np.nan, np.inf, -np.inf])
def test_a_boundary_mavp_tail_holding_a_non_finite_input_is_refused(word):
    df = boundary_mavp()
    state = state_of(df)
    column = state['computed'][0]
    checkpoint = column['checkpoint']
    words = checkpoint['state'].copy()
    observed, lanes = mavp_body(words)
    assert 0 < len(observed) <= 9 and len(lanes) == 0  # still before the EMA(10) warm-up ends
    observed[0, 2] = word
    # IEEE values may participate even during warm-up. Their serialized bits and
    # the rest of the state survive a round trip.
    back = volas_rs._unpickle(with_column(state, checkpoint={**checkpoint, 'state': words}))
    actual = state_of(back)['computed'][0]['checkpoint']['state']
    np.testing.assert_array_equal(actual.view(np.uint64), words.view(np.uint64))
    # The corresponding warm-up row must still belong to the bound source span.
    bad = words.copy()
    bad_observed, _ = mavp_body(bad)
    bad_observed[0, :2] = [checkpoint['binding']['covered'][1], 0.0]
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.state" of the cached column "mavp:2,10,1@,p"'):
        volas_rs._unpickle(with_column(state, checkpoint={**checkpoint, 'state': bad}))


def test_compaction_seals_a_carried_mavp_checkpoint_to_the_new_head():
    state = state_of(mavp_frame())
    endpoint = state['computed'][0]['state_before_last']
    checkpoint = {'kind': 'state', 'binding': endpoint['binding'], 'state': endpoint['words']}
    observed, _ = mavp_body(checkpoint['state'])
    assert len(observed) == 0
    source = volas_rs._unpickle(with_column(state, checkpoint=checkpoint))

    bounded = DataFrame(source, window=20, max_lookback=[MAVP])
    compacted = state_of(bounded)
    head = compacted['origin']
    retained = compacted['computed'][0]['checkpoint']
    assert retained['binding']['covered'] == (0, N - 1)
    assert 0 < head < N - 1
    observed, _ = mavp_body(retained['state'])
    assert len(observed) == head
    np.testing.assert_array_equal(observed[:, 0], np.arange(head))
    np.testing.assert_array_equal(observed[:, 1], np.zeros(head))
    np.testing.assert_array_equal(observed[:, 2].view('u8'), CLOSE[:head].view('u8'))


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
        with pytest.raises(ValueError, match='restored period state does not match its frame: open-period bars'):
            volas_rs._unpickle({**state, 'time_frame': {**held, 'open': bars}})


def test_a_trend_mode_run_at_the_longest_count_continues():
    # days since the last crossing at the largest count the run holds: no wrap, no panic
    close = 100 + np.cumsum(np.random.default_rng(4).standard_normal(201))
    df = DataFrame({'close': close[:200]})
    df['ht_trendmode']
    state = state_of(df)
    endpoint = state['computed'][0]['state']
    words = endpoint['words'].copy()
    kernel_words(words)[-4] = 2**31 - 1   # the run's last four kernel words: days first
    back = volas_rs._unpickle(with_column(state, state=endpoint_with_words(endpoint, words), state_before_last=None))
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
    binding = column['checkpoint']['binding']
    since, end = binding['covered']
    rows = ('float64', SERIES[since:end].copy(), None)
    for raw in ([('close', rows), ('close', rows)], [('ema:5', rows)], [('absent', rows)],
                [('close', ('str', [str(x) for x in rows[1]], None))]):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:5"'):
            volas_rs._unpickle(with_column(state, checkpoint=dict(binding=binding, kind='raw', columns=raw)))


# --- strict producer-matching admission and O(C+D) validation -----------------

def _grow_kernel(words, extra=1):
    """Extend only the math payload of a typed node."""
    kernel_words(words)
    return np.append(words, np.zeros(extra))


def test_an_extra_kernel_word_is_refused_across_all_state_fields():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    for expr in ('ema:3', 'ma:2', 'mom:2'):
        cached = df.copy()
        cached[expr]
        st = state_of(cached)
        entry = st['computed'][0]
        current, previous = entry['state'], entry['state_before_last']
        for field, changes in [
            ('state', {'state': endpoint_with_words(current, _grow_kernel(current['words']))}),
            ('state_before_last', {'state_before_last': endpoint_with_words(previous, _grow_kernel(previous['words']))}),
            ('checkpoint.state', {'checkpoint': dict(binding=previous['binding'], kind='state',
                                                     state=_grow_kernel(previous['words']))}),
        ]:
            with pytest.raises(ValueError, match=f'{NOT_OWN}: "{field}" of the cached column "{expr}"'):
                volas_rs._unpickle(with_column(st, **changes))


def test_a_chain_node_with_an_oversized_kernel_is_refused():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:2 - ema:3']
    st = state_of(df)
    endpoint = st['computed'][0]['state']
    arr = endpoint['words']
    node0_len = int(arr[1])
    start = 3  # span, node width, and node ring count precede the math record
    stop = start + node0_len
    wider_node0 = _grow_kernel(arr[start:stop])
    bad = np.concatenate([[arr[0], float(len(wider_node0)), arr[2]], wider_node0, arr[stop:]])
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column "ema:2-ema:3"'):
        volas_rs._unpickle(with_column(st, state=endpoint_with_words(endpoint, bad), state_before_last=None,
                                       checkpoint=None))


def raw_checkpoint(column, rows, end=3):
    return {'kind': 'raw', 'binding': dict(column['binding'], covered=(0, end), phase='closed'),
            'columns': rows}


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
    endpoint = st_ema['computed'][0]['state']
    for raw in ([('close', rows), ('x', rows)], [('x', rows)], []):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:3"'):
            volas_rs._unpickle(with_column(st_ema, checkpoint=raw_checkpoint(endpoint, raw)))

    f_atr = df.copy()
    f_atr['atr:3']
    st_atr = state_of(f_atr)
    endpoint = st_atr['computed'][0]['state']
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "atr:3"'):
        volas_rs._unpickle(with_column(st_atr, checkpoint=raw_checkpoint(endpoint, [('high', rows), ('low', rows)])))

    f_plain = df.copy()
    f_plain['close + 1']
    st_plain = state_of(f_plain)
    plain = st_plain['computed'][0]
    endpoint = {'binding': dict(endpoint['binding'], key=plain['binding_key'], options=plain['options'])}
    with pytest.raises(ValueError, match=rf'{NOT_OWN}: "checkpoint.raw" of the cached column "close\+1"'):
        volas_rs._unpickle(with_column(st_plain, checkpoint=raw_checkpoint(endpoint, [('close', rows)])))


def test_checkpoint_raw_alongside_state_is_refused():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.], 'x': [0., 0., 0., 0., 0., 0.]})
    df['ema:3']
    st = state_of(df)
    endpoint = st['computed'][0]['state']
    zero = ('float64', np.zeros(0), None)
    for raw in ([('close', zero)], [('x', zero)]):
        with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint" of the cached column "ema:3"'):
            volas_rs._unpickle(with_column(st, checkpoint=dict(
                binding=endpoint['binding'], kind='state', state=endpoint['words'], columns=raw,
            )))


def test_memo_shared_raw_across_many_cached_columns_refuses_in_bounded_work():
    d, c = 80, 80
    names = [f'c{i}' for i in range(d)]
    base = DataFrame(dict.fromkeys(names, [1., 2., 3.]))
    for k in range(2, c + 2):
        base[f'ema:{k}@c0']
    st = state_of(base)
    comp = st['computed']
    zero = ('float64', np.zeros(0), None)
    shared_raw = [(n, zero) for n in names]
    payload = {**st, 'computed': [
        dict(item, checkpoint=raw_checkpoint(item['state'], shared_raw, end=1)) for item in comp
    ]}
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column "ema:2@c0"'):
        volas_rs._unpickle(pickle.loads(pickle.dumps(payload)))

    conversions = 0

    class CountingCol:
        def __iter__(self):
            nonlocal conversions
            conversions += 1
            return iter(zero)

    class CountingSeq(list):
        reads = 0

        def __getitem__(self, idx):
            self.reads += 1
            return super().__getitem__(idx)

        def __iter__(self):
            for index in range(len(self)):
                yield self[index]

    counted_raw = CountingSeq((n, CountingCol()) for n in names)
    payload['computed'] = [
        dict(item, checkpoint=raw_checkpoint(item['state'], counted_raw, end=1)) for item in comp
    ]
    # The current format requires an exact list. An executable sequence is rejected before its
    # first read, and the real list above is rejected on arity before conversions.
    with pytest.raises(TypeError, match='list'):
        volas_rs._unpickle(payload)
    assert counted_raw.reads == 0
    assert conversions == 0

    counted_with_state = CountingSeq([('c0', CountingCol()), ('c1', CountingCol())])
    endpoint = comp[0]['state']
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint" of the cached column "ema:2@c0"'):
        volas_rs._unpickle(with_column(st, checkpoint=dict(
            binding=endpoint['binding'], kind='state', state=endpoint['words'], columns=counted_with_state,
        )))
    assert counted_with_state.reads == 0
    assert conversions == 0


@pytest.mark.parametrize(('directive', 'slot', 'bad_value'), [
    ('atr:2', 3, -1.0),                 # invalid negative Atr word
    ('rsi:2', 6, 2.0),                  # invalid GainLoss scale high limb
    ('obv', 1, 2.0),                    # invalid Total scale low limb
    ('mass_index:2', MASS_CASCADE + 3 + 6, np.nan),  # invalid NaN count in the ratio window
    ('stoch_momentum:2,2', 59, 99.0),   # invalid EMA warm-up count inside stoch_momentum
    ('ma:2', 2, -1.0),                  # invalid window seen count
    ('efi:2', 8, 5.0),                  # invalid smoothing scale high limb
    ('asi:3', 1, 5.0),                  # invalid Wide exponent
    ('mavp:2,5,0@close,p', 0, -1.0),    # invalid window length in the selected finite stage
    ('mavp:2,5,1@close,p', 4, 99.0),    # invalid first recursive stage warm-up count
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
    endpoint = st['computed'][0]['state']
    assert endpoint is not None, f"{directive} did not publish typed continuation words"
    bad = endpoint['words'].copy()
    if directive.startswith('mavp:'):
        _, lanes = mavp_body(bad)
        assert lanes[:MAVP_LANE_INDEX_WORDS].tolist() == [1.0, 0.0]  # selected period 3
        body = lanes[MAVP_LANE_INDEX_WORDS:]
    else:
        body = kernel_words(bad)
    if directive in ('stoch_momentum:2,2', 'mavp:2,5,1@close,p'):
        # Switch to the warm-up activity so that the payload is read as a count.
        body[slot - 4] = 0.0
    body[slot] = bad_value
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "state" of the cached column'):
        volas_rs._unpickle(with_column(st, state=endpoint_with_words(endpoint, bad),
                                       state_before_last=None, checkpoint=None))


def test_sweep_other_pickle_admission_entries():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:3']
    st = state_of(df)

    # 1. Unknown lost error kind is refused instead of silently turning into Value.
    with pytest.raises(ValueError, match='error kind "bogus"'):
        volas_rs._unpickle(with_column(st, lost=('bogus', 'nope')))

    # 2. checkpoint and lost are mutually exclusive.
    endpoint = st['computed'][0]['state']
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "lost" of the cached column "ema:3"'):
        volas_rs._unpickle(with_column(
            st, checkpoint=dict(binding=endpoint['binding'], kind='state', state=endpoint['words']),
            lost=('overflow', 'boom'),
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
            'time_frame': {**tf_st['time_frame'], 'by_name': [('close', 'last'), ('close', 'last')]},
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

    # time_frame.by_name and window.declared also go through shared sequence admission.
    tf_st = state_of(tf_frame())
    with pytest.raises(TypeError):
        volas_rs._unpickle({**tf_st, 'time_frame': {**tf_st['time_frame'], 'by_name': ''}})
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

    # An obsolete schema fails integrity admission before reading computed entries.
    bogus_cross = CountingSeq([{'name': f'bogus_{i}'} for i in range(500)])
    with pytest.raises(ValueError, match='format or schema version does not match'):
        volas_rs._unpickle({**st, 'version': st['version'] - 1, 'computed': bogus_cross})
    assert bogus_cross.reads == 0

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
    lead = np.arange(1180, dtype=lead_dtype)
    df = DataFrame({'close': lead})
    df['ema:3+wma:600+hhv:600@close']
    df['ma:20@close']
    payload = state_of(df.iloc[550:])
    lname, (_, ldata, valid) = payload['lead'][0]
    assert lname == 'close' and ldata.dtype == lead.dtype
    payload['lead'] = [(lname, (lead_dtype, np.full_like(ldata, lead_fill), valid))]
    column = payload['computed'][0]
    binding = column['checkpoint']['binding']
    start, end = binding['covered']
    checkpoint = dict(binding=binding, kind='raw', columns=[
        ('close', (raw_dtype, np.full(end - start, raw_fill, dtype=raw_dtype), None)),
    ])
    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint.raw" of the cached column'):
        volas_rs._unpickle(with_column(payload, checkpoint=checkpoint))


def test_checkpoint_raw_rows_admission_rejects_invalid_and_mismatched_extents():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:3']
    st = state_of(df)
    endpoint = st['computed'][0]['state']
    rows = ('float64', np.array([1., 2., 3.]), None)
    state_cp = dict(kind='state', binding=endpoint['binding'], state=endpoint['words'])

    with pytest.raises(ValueError, match=f'{NOT_OWN}: "checkpoint" of the cached column "ema:3"'):
        volas_rs._unpickle(with_column(st, checkpoint=dict(state_cp, raw_rows=1)))

    # The binding is the single extent field. Empty coverage fails before the
    # raw columns, while oversized or short payloads fail the extent comparison.
    empty = raw_checkpoint(endpoint, [('close', ('float64', np.zeros(0), None))], end=0)
    with pytest.raises(ValueError, match=rf'{NOT_OWN}: "checkpoint\.binding" of the cached column "ema:3"'):
        volas_rs._unpickle(with_column(st, checkpoint=empty))
    for point in (
        raw_checkpoint(endpoint, [('close', ('float64', np.zeros(4), None))]),
        raw_checkpoint(endpoint, [('close', rows)], end=2),
    ):
        with pytest.raises(ValueError, match=rf'{NOT_OWN}: "checkpoint\.raw" of the cached column "ema:3"'):
            volas_rs._unpickle(with_column(st, checkpoint=point))

    binding = {key: value for key, value in endpoint['binding'].items() if key != 'covered'}
    with pytest.raises(ValueError, match='invalid checkpoint binding record'):
        volas_rs._unpickle(with_column(st, checkpoint=dict(state_cp, binding=binding)))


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

    # Leaving out the key fails the record layout check. An equally sized
    # record with a misspelled key also reaches the named field diagnostic.
    without_lead_rows = {k: v for k, v in st.items() if k != 'lead_rows'}
    with pytest.raises(ValueError, match='invalid object record fields'):
        volas_rs._unpickle(without_lead_rows)
    with pytest.raises(ValueError, match='no "lead_rows" entry'):
        volas_rs._unpickle({**without_lead_rows, 'lead_row_count': 4})





@pytest.mark.parametrize('keep', [1, 5, 12])
def test_raw_checkpoint_must_cover_the_entire_history_from_since(keep):
    frame = DataFrame({'close': np.arange(40, dtype=float)}, window=5, max_lookback=['ema:5'])
    frame.fulfill()
    loader, (snapshot,) = frame.__reduce__()
    computed = snapshot['computed'][0]
    binding = computed['checkpoint']['binding']
    since, end = binding['covered']
    assert keep < end - since
    computed['state'] = computed['state_before_last'] = None
    computed['checkpoint'] = {
        'binding': binding, 'kind': 'raw',
        'columns': [('close', ('float64', np.arange(end - keep, end, dtype=float), None))],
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

def test_pickle_moves_resident_bytes_once_without_raising_the_host_ceiling(host_cap_library):
    import os
    from test.host_cap import run_capped

    result = run_capped("""
        import numpy as np
        import volas_rs
        from volas import DataFrame

        values = np.arange(8_000, dtype=np.float64)
        assert values.nbytes == 64_000 and cap == 98_304 < 2 * values.nbytes
        raw = DataFrame({"close": values})
        _, (saved,) = raw.__reduce__()
        decoded = volas_rs._unpickle(saved)
        assert decoded.shape == (8_000, 1)
        assert decoded.iat[0, 0] == 0.0 and decoded.iat[-1, 0] == 7_999.0

        # The fixture reuses the current pickle layout and replaces only the
        # two extents, so the serialized numeric buffer alone exceeds the cap.
        oversized = np.zeros(12_289, dtype=np.float64)
        assert oversized.nbytes == 98_312
        large = dict(saved, index=dict(saved["index"], len=len(oversized)),
                     columns=[("float64", oversized, None)])
        try:
            volas_rs._unpickle(large)
        except MemoryError as error:
            assert str(cap) in str(error)
        else:
            raise AssertionError("restore raised the host ceiling")
    """, host_cap_library, pages=98_304 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]
