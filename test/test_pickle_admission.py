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
MALFORMED_CONT = "invalid volas pickle: malformed live continuation record"
UNSUPPORTED_CONT = "invalid volas pickle: unsupported live continuation format"
MISMATCHED_CONT = 'invalid volas pickle: live continuation does not match the data for column ""'
ROOT = Path(__file__).resolve().parents[1]


def expected_tamper_msg(mode):
    return UNSUPPORTED_CONT if mode == 'bad_magic' else MALFORMED_CONT


def state_of(value):
    state = dict(value.__reduce__()[1][0])
    assert state['version'] == 9
    if state['type'] == 'DataFrame':
        assert isinstance(state['continuation'], bytes)
        assert state['continuation'].startswith(b'VOLASCT1')
    return state


def tamper_continuation(state, mode='flip', offset=16):
    raw = bytearray(state['continuation'])
    if mode == 'flip':
        pos = min(max(8, offset), len(raw) - 1)
        raw[pos] ^= 0x5A
        return {**state, 'continuation': bytes(raw)}
    if mode == 'truncate':
        return {**state, 'continuation': bytes(raw[:-4])}
    if mode == 'trailing':
        return {**state, 'continuation': bytes(raw) + b'\x00'}
    return {**state, 'continuation': b'VOLASCT0' + bytes(raw[8:])}


def with_column(frame_state, /, **changes):
    """`frame_state` with its first cached column's entries replaced by `changes`."""
    computed = [dict(c) for c in frame_state['computed']]
    computed[0].update(changes)
    return {**frame_state, 'computed': computed}


def mavp_frame(periods=3.0):
    df = DataFrame({'close': CLOSE, 'p': np.full(N, periods)})
    df[MAVP]
    return df


# A tampered continuation payload is refused before allocation.

TAMPERED_PERIOD = r'''
import volas_rs
from test.test_pickle_admission import MAVP, N, mavp_frame, state_of, tamper_continuation
from volas import DataFrame
state = state_of(mavp_frame())
bad = tamper_continuation(state, mode={mode!r})
try:
    back = volas_rs._unpickle(bad)
except ValueError as refused:
    print('refused:', refused)
else:
    back.append(DataFrame({{'close': [101.0, 102.0], 'p': [7.0, 9.0]}}, index=[N, N + 1]))
    print('read:', back[MAVP].to_numpy()[-2:])
'''


@pytest.mark.parametrize('mode', ['flip', 'truncate'])
def test_a_mavp_period_word_far_past_its_limits_is_refused_not_allocated(mode):
    done = subprocess.run([sys.executable, '-c', TAMPERED_PERIOD.format(mode=mode)],
                          capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-400:])
    assert done.stdout.strip() == f'refused: {MALFORMED_CONT}', done.stdout


@pytest.mark.parametrize('mode', ['flip', 'truncate', 'trailing', 'bad_magic'])
def test_a_mavp_period_word_outside_its_declared_stages_is_refused(mode):
    state = state_of(mavp_frame())
    assert volas_rs._unpickle(state).equals(mavp_frame())
    with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
        volas_rs._unpickle(tamper_continuation(state, mode=mode))


def test_mavp_stages_out_of_order_or_twice_are_refused():
    df = DataFrame({'close': CLOSE, 'p': np.where(np.arange(N) % 2 == 0, 3.0, 5.0)})
    df[MAVP]
    state = state_of(df)
    assert volas_rs._unpickle(state).equals(df)
    for offset in (12, len(state['continuation']) // 2, len(state['continuation']) - 1):
        with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
            volas_rs._unpickle(tamper_continuation(state, mode='flip', offset=offset))


# --- every field of a real pickle -----------------------------------------------

SERIES = 100 + np.cumsum(np.random.default_rng(5).standard_normal(400))


def windowed():
    """A recursion whose history left the frame: its checkpoint and both states."""
    df = DataFrame(DataFrame({'close': SERIES[:100]}), window=10, max_lookback=['ema:5'])
    df.append(DataFrame({'close': SERIES[100:]}, index=list(range(100, 400))))
    df.fulfill()
    return df


def test_each_state_word_field_names_itself():
    df = windowed()
    state = state_of(df)
    assert volas_rs._unpickle(state).equals(df)
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(state, mode=mode))


def test_a_checkpoint_outside_the_history_and_the_rows_is_refused():
    df = DataFrame({'close': SERIES})
    df['ema:5']
    sliced = df.iloc[40:43]
    state = state_of(sliced)
    assert volas_rs._unpickle(state).is_computed('ema:5')
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(state, mode=mode))
    with pytest.raises(ValueError, match='format or schema version'):
        volas_rs._unpickle({**state, 'version': 8})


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
    whole = volas_rs._unpickle(state)
    assert whole.is_computed('ema:5')
    for mode in ('flip', 'truncate', 'trailing'):
        with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
            volas_rs._unpickle(tamper_continuation(state, mode=mode))


def test_lead_rows_of_a_dtype_the_column_cannot_follow_are_refused():
    part = DataFrame({'close': CLOSE})
    part['ema:5']
    sliced = part.iloc[100:]
    state = state_of(sliced)
    str_cols = [('close', ('str', [str(i) for i in range(len(sliced))], None)), state['columns'][1]]
    with pytest.raises(ValueError, match='live continuation does not match the data'):
        volas_rs._unpickle({**state, 'columns': str_cols})
    assert volas_rs._unpickle(state).is_computed('ema:5')


def test_a_chain_state_names_its_field():
    # two recursions under one expression continue as a chain of their states
    df = DataFrame({'close': CLOSE})
    df['ema:3 - ema:5']
    state = state_of(df)
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(state, mode=mode))
    assert volas_rs._unpickle(state).equals(df)


# --- the time-frame state against its frame --------------------------------------

def tf_frame(rows=4):
    return DataFrame({'close': np.arange(1, rows + 1, dtype=np.int64)}, index=STAMPS[:rows]).cumulate('5m')


def test_an_open_period_on_a_frame_without_rows_is_refused():
    empty_state = state_of(tf_frame().iloc[0:0])
    non_empty_state = state_of(tf_frame())
    with pytest.raises(ValueError, match=re.escape(MISMATCHED_CONT)):
        volas_rs._unpickle({**empty_state, 'continuation': non_empty_state['continuation']})


def test_a_frame_with_rows_and_no_open_period_is_refused():
    non_empty_state = state_of(tf_frame())
    empty_state = state_of(tf_frame().iloc[0:0])
    with pytest.raises(ValueError, match=re.escape(MISMATCHED_CONT)):
        volas_rs._unpickle({**non_empty_state, 'continuation': empty_state['continuation']})


def test_open_bars_of_other_columns_dtypes_or_periods_are_refused():
    state = state_of(tf_frame())
    _, (dtype, values, valid) = state['columns'][0]
    later = {**state['index'], 'labels': state['index']['labels'] + 3_600_000_000_000}
    unlabelled = {'kind': 'range', 'name': None, 'start': 0, 'len': len(values)}
    for bad, expected in (
        (
            {**state, 'columns': [('volume', (dtype, values, valid))]},
            'invalid volas pickle: live continuation does not match the data for column "volume"',
        ),
        (
            {**state, 'columns': [('close', ('float64', values.astype(np.float64), None))]},
            'invalid volas pickle: live continuation does not match the data for column "close"',
        ),
        (
            {**state, 'index': later},
            'restored period state does not match its frame: fine rows do not match the last display period',
        ),
        (
            {**state, 'index': unlabelled},
            MISMATCHED_CONT,
        ),
    ):
        with pytest.raises(ValueError, match=re.escape(expected)):
            volas_rs._unpickle(bad)


def test_a_time_frame_on_a_frame_without_a_datetime_index_is_refused():
    state = state_of(DataFrame({'close': np.arange(4, dtype=np.int64)}))
    tf_state = state_of(tf_frame())
    with pytest.raises(ValueError, match=re.escape(MISMATCHED_CONT)):
        volas_rs._unpickle({**state, 'continuation': tf_state['continuation']})


# --- a frame's own state reads back bit for bit ----------------------------------

def mavp_windowed():
    periods = np.where(np.arange(N) < 150, 3.0, 8.0)
    df = DataFrame(DataFrame({'close': CLOSE[:100], 'p': periods[:100]}), window=20, max_lookback=[MAVP, 'macd'])
    df.append(DataFrame({'close': CLOSE[100:], 'p': periods[100:]}, index=list(range(100, N))))
    df.fulfill()
    return df


@pytest.mark.parametrize('make', [mavp_frame, mavp_windowed, windowed, tf_frame])
def test_a_frames_own_state_reads_back_bit_for_bit(make):
    df = make()
    state = state_of(df)
    back = pickle.loads(pickle.dumps(df))
    again = state_of(back)
    assert again['continuation'] == state['continuation']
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


@pytest.mark.parametrize('mode', ['flip', 'truncate', 'bad_magic'])
def test_a_boundary_mavp_tail_holding_a_non_finite_input_is_refused(mode):
    df = boundary_mavp()
    state = state_of(df)
    back = volas_rs._unpickle(state)
    assert back.equals(df)
    assert state_of(back)['continuation'] == state['continuation']
    with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
        volas_rs._unpickle(tamper_continuation(state, mode=mode))


def test_compaction_seals_a_carried_mavp_checkpoint_to_the_new_head():
    source = pickle.loads(pickle.dumps(mavp_frame()))
    bounded = DataFrame(source, window=20, max_lookback=[MAVP])
    assert bounded._physical_height < N
    compacted = state_of(bounded)
    restored = volas_rs._unpickle(compacted)
    assert restored.equals(bounded)
    restored.append(DataFrame({'close': [101.0], 'p': [3.0]}, index=[N]))
    full = DataFrame({'close': np.append(CLOSE, 101.0), 'p': np.full(N + 1, 3.0)})
    np.testing.assert_array_equal(restored[MAVP].to_numpy(), full.exec(MAVP, dtype='float64')[-20:])


def test_a_cached_column_of_another_dtype_than_its_directive_computes_is_refused():
    df = DataFrame({'close': CLOSE[:10]})
    df['ema:5']
    df['close > 100']
    state = state_of(df)
    for name, stored in [('ema:5', ('bool', np.zeros(10, bool), None)),
                         ('ema:5', ('int64', np.zeros(10, np.int64), None)),
                         ('close>100', ('float64', np.zeros(10), None))]:
        columns = [(col_name, stored if col_name == name else col_val) for col_name, col_val in state['columns']]
        with pytest.raises(ValueError, match='live continuation does not match the data'):
            volas_rs._unpickle({**state, 'columns': columns})
    assert volas_rs._unpickle(state).equals(df)


def test_positions_past_what_a_state_word_carries_are_refused():
    df = DataFrame({'close': CLOSE[:10]})
    df['ema:20']
    state = state_of(df)
    for mode in ('flip', 'truncate', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(state, mode=mode))


def test_a_first_present_value_outside_the_history_and_rows_is_refused():
    df = DataFrame({'close': CLOSE[:30]})
    df['ema:5']
    state = state_of(df)
    for mode in ('flip', 'truncate'):
        with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
            volas_rs._unpickle(tamper_continuation(state, mode=mode))


def test_a_window_that_does_not_keep_its_cached_columns_is_refused():
    df = DataFrame({'close': CLOSE[:40]})
    df['ema:5@(ma:20)']
    own = state_of(windowed())
    state = state_of(df)
    with pytest.raises(ValueError, match=re.escape(MISMATCHED_CONT)):
        volas_rs._unpickle({**state, 'continuation': own['continuation']})
    for mode in ('flip', 'truncate'):
        with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
            volas_rs._unpickle(tamper_continuation(own, mode=mode))


def test_open_bars_in_another_zone_than_the_frames_are_refused():
    df = DataFrame({'close': np.arange(1, 5, dtype=np.int64)}, index=STAMPS[:4]).tz_localize('UTC').cumulate('5m')
    state = state_of(df)
    for tz in (None, 'Asia/Shanghai'):
        with pytest.raises(ValueError, match=re.escape(MISMATCHED_CONT)):
            volas_rs._unpickle({**state, 'index': {**state['index'], 'tz': tz}})


def test_ht_trendmode_pickle_roundtrip_continues_and_refuses_tampered_shell():
    # Synthetic 2^31-1 run-count continuation check is pinned in crates/volas-compute/tests/continuation_decode_kernels.rs.
    close = 100 + np.cumsum(np.random.default_rng(4).standard_normal(201))
    df = DataFrame({'close': close[:200]})
    df['ht_trendmode']
    state = state_of(df)
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(state, mode=mode))
    with pytest.raises(ValueError, match='format or schema version'):
        volas_rs._unpickle({**state, 'version': 8})
    back = volas_rs._unpickle(state)
    back.append(DataFrame({'close': close[200:]}, index=[200]))
    back.fulfill()
    got = back['ht_trendmode'].to_numpy()
    assert got[-1] in (0.0, 1.0)
    expected = DataFrame({'close': close})['ht_trendmode'].to_numpy()
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


def test_lead_rows_of_a_column_given_twice_are_refused():
    part = DataFrame({'close': CLOSE, 'open': CLOSE})
    part['ema:5']
    state = state_of(part.iloc[100:])
    with pytest.raises(ValueError, match='duplicate column name'):
        volas_rs._unpickle({**state, 'columns': state['columns'] + state['columns'][:1]})


def test_raw_checkpoint_rows_of_other_columns_are_refused():
    state = state_of(windowed())
    for mode in ('flip', 'truncate', 'trailing'):
        with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
            volas_rs._unpickle(tamper_continuation(state, mode=mode))


# --- strict producer-matching admission and O(C+D) validation -----------------

def test_an_extra_kernel_word_is_refused_across_all_state_fields():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    for expr in ('ema:3', 'ma:2', 'mom:2'):
        cached = df.copy()
        cached[expr]
        st = state_of(cached)
        assert volas_rs._unpickle(st).equals(cached)
        for mode in ('trailing', 'truncate', 'flip'):
            with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
                volas_rs._unpickle(tamper_continuation(st, mode=mode))


def test_a_chain_node_with_an_oversized_kernel_is_refused():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:2 - ema:3']
    st = state_of(df)
    for mode in ('trailing', 'truncate', 'flip'):
        with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
            volas_rs._unpickle(tamper_continuation(st, mode=mode))


def test_checkpoint_raw_with_an_unread_or_missing_column_is_refused():
    df = DataFrame({
        'high': [2., 3., 4., 5., 6., 7.],
        'low': [0., 1., 2., 3., 4., 5.],
        'close': [1., 2., 3., 4., 5., 6.],
        'x': [10., 20., 30., 40., 50., 60.],
    })
    for expr in ('ema:3', 'atr:3', 'close + 1'):
        frame = df.copy()
        frame[expr]
        st = state_of(frame)
        assert volas_rs._unpickle(st).equals(frame)
        with pytest.raises(ValueError, match='live continuation does not match the data'):
            volas_rs._unpickle({**st, 'columns': [c for c in st['columns'] if c[0] != 'close']})
        with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
            volas_rs._unpickle(tamper_continuation(st, mode='flip'))


def test_checkpoint_raw_alongside_state_is_refused():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.], 'x': [0., 0., 0., 0., 0., 0.]})
    df['ema:3']
    st = state_of(df)
    for mode in ('trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(st, mode=mode))


def test_memo_shared_raw_across_many_cached_columns_refuses_in_bounded_work():
    d, c = 80, 80
    names = [f'c{i}' for i in range(d)]
    base = DataFrame(dict.fromkeys(names, [1., 2., 3.]))
    for k in range(2, c + 2):
        base[f'ema:{k}@c0']
    st = state_of(base)
    assert volas_rs._unpickle(st).equals(base)
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(pickle.loads(pickle.dumps(tamper_continuation(st, mode='flip'))))

    class CountingSeq(list):
        reads = 0

        def __getitem__(self, idx):
            self.reads += 1
            return super().__getitem__(idx)

    counted_cols = CountingSeq(st['columns'])
    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: columns must be a list')):
        volas_rs._unpickle({**st, 'columns': counted_cols})
    assert counted_cols.reads == 0


@pytest.mark.parametrize('directive', [
    'atr:2',
    'rsi:2',
    'obv',
    'mass_index:2',
    'stoch_momentum:2,2',
    'ma:2',
    'efi:2',
    'asi:3',
    'mavp:2,5,0@close,p',
    'mavp:2,5,1@close,p',
])
def test_malformed_kernel_decoders_are_refused(directive):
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
    assert volas_rs._unpickle(st).equals(df)
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(tamper_continuation(st, mode='flip'))


def test_sweep_other_pickle_admission_entries():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:3']
    st = state_of(df)

    # 1. Corrupt continuation bytes and wrong version are refused.
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(tamper_continuation(st, mode='flip'))
    with pytest.raises(ValueError, match='format or schema version'):
        volas_rs._unpickle({**st, 'version': 8})

    # 2. Extra or missing record fields are refused.
    with pytest.raises(ValueError, match='invalid record fields'):
        volas_rs._unpickle({**st, 'extra': 1})

    # 3. Excess columns past names on Row are refused without converting trailing items.
    row_st = state_of(df.iloc[0])
    conversions = 0

    class CountingCol:
        def __iter__(self):
            nonlocal conversions
            conversions += 1
            return iter(('float64', np.array([1.]), None))

    extra_cols = [row_st['columns'][0], row_st['columns'][1], CountingCol(), CountingCol(), CountingCol()]
    with pytest.raises(ValueError, match='column names and values have different lengths'):
        volas_rs._unpickle({**row_st, 'columns': extra_cols})
    assert conversions == 0

    # 4. Duplicate column name in DataFrame columns is refused.
    with pytest.raises(ValueError, match='duplicate column name'):
        volas_rs._unpickle({**st, 'columns': [st['columns'][0], st['columns'][0]]})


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

    df_cols = [(names[i], col) for i, (_, col) in enumerate(df_state['columns'])]
    with pytest.raises(ValueError, match='live continuation does not match the data'):
        volas_rs._unpickle({**df_state, 'columns': df_cols})
    with pytest.raises(ValueError) as row_err:
        pickle.loads(pickle.dumps(_FakeUnpickle({**row_state, 'names': names})))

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
        with pytest.raises(TypeError, match=re.escape('invalid volas pickle: continuation must be bytes')):
            volas_rs._unpickle({**empty_state, 'continuation': bad})
        with pytest.raises(TypeError):
            volas_rs._unpickle({**empty_row_state, 'columns': bad})

    for bad in ('', {}, set()):
        with pytest.raises(TypeError, match=re.escape('invalid volas pickle: continuation must be bytes')):
            pickle.loads(pickle.dumps(_FakeUnpickle({**one_col_state, 'continuation': bad})))


def test_computed_stage_one_bounds_to_frame_columns_without_draining():
    st = state_of(DataFrame({'close': [1.0, 2.0]}))

    class CountingSeq:
        def __init__(self, items):
            self._items = items
            self.reads = 0

        def __getitem__(self, idx):
            self.reads += 1
            return self._items[idx]

    bogus = CountingSeq([('bogus', ('float64', np.array([1.0, 2.0]), None))])
    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: columns must be a list')):
        volas_rs._unpickle({**st, 'columns': bogus})
    assert bogus.reads == 0

    # An obsolete schema fails integrity admission before reading columns.
    bogus_cross = CountingSeq([('bogus', ('float64', np.array([1.0, 2.0]), None))])
    with pytest.raises(ValueError, match='format or schema version does not match'):
        volas_rs._unpickle({**st, 'version': st['version'] - 1, 'columns': bogus_cross})
    assert bogus_cross.reads == 0


@pytest.mark.parametrize('mode', ['flip', 'truncate', 'trailing'])
def test_lead_and_raw_checkpoint_inexact_int64_float_conflict_is_refused_without_panic(mode):
    lead = np.arange(1180, dtype='int64')
    df = DataFrame({'close': lead})
    df['ema:3+wma:600+hhv:600@close']
    df['ma:20@close']
    payload = state_of(df.iloc[550:])
    assert volas_rs._unpickle(payload).equals(df.iloc[550:])
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        volas_rs._unpickle(tamper_continuation(payload, mode=mode))


def test_checkpoint_raw_rows_admission_rejects_invalid_and_mismatched_extents():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:3']
    st = state_of(df)
    for mode in ('flip', 'truncate', 'trailing', 'bad_magic'):
        with pytest.raises(ValueError, match=re.escape(expected_tamper_msg(mode))):
            volas_rs._unpickle(tamper_continuation(st, mode=mode))


def test_lead_rows_admission_rejects_invalid_and_mismatched_extents():
    df = DataFrame({'close': [1., 2., 3., 4., 5., 6.]})
    df['ema:3']
    st = state_of(df.iloc[4:])
    assert volas_rs._unpickle(st).equals(df.iloc[4:])
    # Leaving out continuation fails the record layout check; misspelling reaches the named field diagnostic.
    without_cont = {k: v for k, v in st.items() if k != 'continuation'}
    with pytest.raises(ValueError, match='invalid record fields'):
        volas_rs._unpickle(without_cont)
    with pytest.raises(ValueError, match='no "continuation" entry'):
        volas_rs._unpickle({**without_cont, 'cont_bytes': st['continuation']})


@pytest.mark.parametrize('mode', ['flip', 'truncate', 'trailing'])
def test_raw_checkpoint_must_cover_the_entire_history_from_since(mode):
    frame = DataFrame({'close': np.arange(40, dtype=float)}, window=5, max_lookback=['ema:5'])
    frame.fulfill()
    loader, (snapshot,) = frame.__reduce__()
    assert snapshot['version'] == 9 and isinstance(snapshot['continuation'], bytes)
    assert loader(snapshot).equals(frame)
    with pytest.raises(ValueError, match=re.escape(MALFORMED_CONT)):
        loader(tamper_continuation(snapshot, mode=mode))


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

class {key_cls}({key_base}):
    """A key hashing like "tz": looking "tz" up compares it, running `__eq__`."""
    def __hash__(self):
        return hash('tz')
    def __eq__(self, other):
        compared.append(other)
        if len(compared) == {fire_at}:
            labels.resize({new_rows}, refcheck=False)    # frees the buffer the labels were in
        return False

index = {{{key_expr}: 0}}
index.update((key, labels if key == 'labels' else value) for key, value in state['index'].items())
try:
    back = volas_rs._unpickle({{**state, 'index': index}})
except ValueError as refused:
    print('refused:', type(refused).__name__, refused)
else:
    print('read:', len(back), 'rows')
'''


@pytest.mark.parametrize(
    ('key_cls', 'key_base', 'key_expr'),
    [
        ('Colliding', 'object', 'Colliding()'),
        ('CollidingStr', 'str', "CollidingStr('other')"),
    ],
    ids=['non_str', 'str_subclass'],
)
@pytest.mark.parametrize(('fire_at', 'new_rows'), [(1, 1), (2, 1), (2, 4_000_000)])
def test_a_state_lookup_that_reallocates_the_index_labels_never_reads_the_freed_buffer(
    key_cls, key_base, key_expr, fire_at, new_rows,
):
    # Non-exact-str keys (both non-str objects and str subclasses) in a pickle
    # index dict are rejected with ValueError before any `__eq__` callback can
    # run and reallocate the labels buffer.
    probe = COLLIDING_TZ_KEY.format(
        key_cls=key_cls, key_base=key_base, key_expr=key_expr,
        fire_at=fire_at, new_rows=new_rows,
    )
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert done.returncode == 0, (done.returncode, done.stderr[-400:])
    assert done.stdout.strip() == 'refused: ValueError invalid volas pickle: invalid record fields'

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
                     columns=[("close", ("float64", oversized, None))])
        try:
            volas_rs._unpickle(large)
        except MemoryError as error:
            assert str(cap) in str(error)
        else:
            raise AssertionError("restore raised the host ceiling")
    """, host_cap_library, pages=98_304 // os.sysconf("SC_PAGE_SIZE"))
    assert result[0] == 0 and not result[-1], result[2]
