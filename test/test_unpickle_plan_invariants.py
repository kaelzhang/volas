"""Purpose-built regressions for ``_unpickle`` budget/validation invariants and unordered-index allocation.

Covers:
1. Cumulative budget accounting and deferred allocation for ``computed.lost``, and
   zero-copy pre-materialization validation for non-regular NumPy arrays (carried
   state words, datetime index labels, and resized buffers during materialization).
2. Eliminating the validation-to-materialization TOCTOU window on ``time_frame``
   restoration by validating the materialized frame and open period at the owner.
3. Host-memory admission and progressive fallible reservation for unordered index
   uniqueness tables in both direct construction and ``_unpickle``.
"""

import collections.abc
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import volas
import volas_rs

ROOT = Path(__file__).resolve().parents[1]
HOUR_NS = 3_600_000_000_000
DAY_NS = 86_400_000_000_000


def _rss_mib(pid: int) -> float:
    out = subprocess.run(
        ['ps', '-o', 'rss=', '-p', str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    text = out.stdout.strip()
    return int(text) / 1024.0 if text.isdigit() else 0.0


def _run_under_rss_cap(code: str, cap_mib: int = 220) -> tuple[int, str, str, float, bool]:
    """Run ``code`` in a fresh Python child, terminating it if live RSS exceeds ``cap_mib``."""
    proc = subprocess.Popen(
        [sys.executable, '-B', '-c', code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=ROOT,
    )
    peak_live = 0.0
    killed = False
    deadline = time.monotonic() + 60.0
    while proc.poll() is None and time.monotonic() < deadline:
        rss = _rss_mib(proc.pid)
        if rss > peak_live:
            peak_live = rss
        if rss > cap_mib:
            killed = True
            proc.kill()
            break
        time.sleep(0.015)
    stdout, stderr = proc.communicate(timeout=60)
    peak = peak_live
    for line in stdout.splitlines():
        if line.startswith('PEAK_MIB='):
            peak = max(peak, float(line.split('=', 1)[1]))
    return proc.returncode, stdout, stderr, peak, killed


CHILD_PRELUDE = """
import os, pickle, resource, sys
import numpy as np
import volas, volas_rs

def peak_mib():
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / (1024.0 * 1024.0) if sys.platform == 'darwin' else ru / 1024.0

def host_bytes():
    return os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGESIZE')

def dataframe_state(columns=None):
    return volas.DataFrame({} if columns is None else columns).__reduce__()[1][0]

class ResizingColumns:
    def __init__(self, target, column, rows, after_resize):
        self.target = target
        self.column = column
        self.rows = rows
        self.after_resize = after_resize

    def __getitem__(self, i):
        if i == 0:
            return self.column
        if i == 1:
            self.target.resize(self.rows, refcheck=False)
            self.after_resize[0] = peak_mib()
            return ('str', ['a', 'b'], None)
        raise IndexError(i)

def lost_state(n_cols, message):
    empty = np.array([], dtype=np.float64)
    st = dataframe_state({'close': empty})
    names = [f'ema:{i}' for i in range(2, 2 + n_cols)]
    st['names'] = ['close', *names]
    st['columns'] = [('float64', empty, None)] * len(st['names'])
    for name in names:
        df = volas.DataFrame({'close': [1.0, 2.0, 3.0]})
        df[name]
        template = df.__reduce__()[1][0]['computed'][0]
        st['computed'].append(dict(
            template, valid_rows=0, since=0, first_present=None,
            state=None, state_before_last=None, checkpoint=None, lost=('value', message),
        ))
    return st

def run_expect(payload, expected_exc, needle, roundtrip=False):
    state = pickle.loads(pickle.dumps(payload, protocol=5)) if roundtrip else payload
    before = peak_mib()
    try:
        volas_rs._unpickle(state)
    except expected_exc as exc:
        msg = str(exc)
        assert needle in msg, f'unexpected message: {msg!r}'
        after = peak_mib()
        print(f'EXC={type(exc).__name__}: {msg}')
        print(f'BEFORE_MIB={before:.1f}')
        print(f'PEAK_MIB={after:.1f}')
        print(f'DELTA_MIB={after - before:.1f}')
    else:
        raise AssertionError(f'expected {expected_exc.__name__}, but _unpickle succeeded')
"""


# --- 1. computed.lost budget and deferred allocation -------------------------


def test_computed_lost_memo_sharing_over_host_memory_refuses_before_allocating():
    script = """
big = 'X' * (8 * 1024 * 1024)
n_cols = host_bytes() // len(big) + 2
st = lost_state(n_cols, big)
run_expect(st, MemoryError, 'physical memory', roundtrip=True)
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=220)
    assert not killed, f'killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'MemoryError' in stdout, stdout
    assert peak < 220.0, f'peak RSS {peak:.1f} MiB exceeded guard'


def test_computed_lost_invalid_payload_refuses_before_copying():
    script = """
big = 'X' * (8 * 1024 * 1024)
n_cols = 40
st = lost_state(n_cols, big)
st['computed'][-1]['valid_rows'] = 1  # exceeds height 0 on the final column
run_expect(st, ValueError, f'the cached column "ema:{1 + n_cols}"', roundtrip=True)
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=140)
    assert not killed, f'killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'ValueError' in stdout, stdout
    assert peak < 140.0, f'peak RSS {peak:.1f} MiB exceeded guard'


# --- 2. Non-regular arrays validated before materialization ------------------


@pytest.mark.parametrize('field', ['state', 'state_before_last', 'checkpoint_state'])
def test_strided_state_words_rejected_without_materializing(field):
    script = f"""
field = {field!r}
close = [1.0, 2.0, 3.0] if field == 'state' else [1.0, 2.0, 3.0, 4.0]
df = volas.DataFrame({{'close': close}})
df['ema:2']
st = dict(df.__reduce__()[1][0])
z_f = np.broadcast_to(np.array([1.0], dtype=np.float64), (25_000_000,))
computed = st['computed'][0]
if field == 'checkpoint_state':
    computed['checkpoint'] = dict(binding=computed['state_before_last']['binding'], kind='state', state=z_f)
    field = 'checkpoint.state'
else:
    computed[field] = dict(computed[field], words=z_f)
run_expect(st, ValueError, f'"{{field}}" of the cached column "ema:2"')
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=140)
    assert not killed, f'{field}: killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{field}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'ValueError' in stdout, stdout
    assert peak < 140.0, f'{field}: peak RSS {peak:.1f} MiB exceeded guard'


@pytest.mark.parametrize(('case', 'val', 'needle'), [
    ('duplicate', '1', 'duplicate labels'),
    ('nat', 'np.iinfo(np.int64).min', 'without NaT'),
])
def test_strided_datetime_index_rejected_without_materializing(case, val, needle):
    script = f"""
z_i = np.broadcast_to(np.array([{val}], dtype=np.int64), (25_000_000,))
st = dataframe_state()
st['index'] = {{'kind': 'datetime', 'name': None, 'labels': z_i, 'tz': None}}
run_expect(st, ValueError, {needle!r})
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=140)
    assert not killed, f'{case}: killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{case}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'ValueError' in stdout, stdout
    assert peak < 140.0, f'{case}: peak RSS {peak:.1f} MiB exceeded guard'


@pytest.mark.parametrize('kind', ['swapped_float64', 'bool_values', 'bool_validity'])
def test_resized_array_refused_before_allocating_on_materialize(kind):
    script = f"""
st = dataframe_state({{'x': [1, 2], 's': ['a', 'b']}})
after_resize = [0.0]
kind = {kind!r}
if kind == 'swapped_float64':
    arr = np.array([1.0, 2.0], dtype='>f8')
    column, rows = ('float64', arr, None), 25_000_000
elif kind == 'bool_values':
    arr = np.array([True, False], dtype=bool)
    column, rows = ('bool', arr, None), 200_000_000
else:
    arr = np.array([True, True], dtype=bool)
    column, rows = ('int64', np.array([1, 2], dtype=np.int64), arr), 200_000_000
st['columns'] = ResizingColumns(arr, column, rows, after_resize)
try:
    volas_rs._unpickle(st)
except ValueError as exc:
    assert 'state mutated while unpickling' in str(exc), str(exc)
    assert arr.size == rows
    after = peak_mib()
    print(f'EXC=ValueError: {{exc}}')
    print(f'AFTER_RESIZE_MIB={{after_resize[0]:.1f}}')
    print(f'PEAK_MIB={{after:.1f}}')
    print(f'POST_RESIZE_DELTA_MIB={{after - after_resize[0]:.1f}}')
else:
    raise AssertionError('expected ValueError')
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=320)
    assert not killed, f'{kind}: killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{kind}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'ValueError' in stdout, stdout
    delta_line = [ln for ln in stdout.splitlines() if ln.startswith('POST_RESIZE_DELTA_MIB=')]
    assert delta_line, stdout
    delta = float(delta_line[0].split('=', 1)[1])
    assert delta < 25.0, f'{kind}: post-resize Rust allocation {delta:.1f} MiB >= 25.0 MiB'


# --- 3. TimeFrame restoration TOCTOU eliminated at single owner --------------


def _hourly_time_frame_state():
    frame = volas.DataFrame({'close': [10.]}, index=[volas.Timestamp(0, tz='UTC')], time_frame='1h')
    return frame.__reduce__()[1][0]['time_frame']


class _MutatingStrSeq(collections.abc.Sequence):
    def __init__(self, items, trigger_pass, callback):
        self._items = items
        self._trigger_pass = trigger_pass
        self._callback = callback
        self._pass = 0

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        if idx == 0:
            self._pass += 1
            if self._pass == self._trigger_pass:
                self._callback()
        return self._items[idx]


class _MutatingColumns(collections.abc.Sequence):
    def __init__(self, columns, callback):
        self._columns = columns
        self._callback = callback

    def __len__(self):
        return len(self._columns)

    def __getitem__(self, idx):
        if idx == 1:
            self._callback()
        return self._columns[idx]


def _hourly_string_frame_state(main_ts, open_ts):
    df = volas.DataFrame(
        {'s': ['a', 'b'], 'close': [10.0, 20.0]},
        index=[volas.Timestamp(int(ts), tz='UTC') for ts in main_ts],
        time_frame='1h',
    )
    state = df.__reduce__()[1][0]
    state['index']['labels'] = main_ts
    state['time_frame']['open'] = {
        'names': ['s', 'close'],
        'index': {'kind': 'datetime', 'name': None, 'labels': open_ts, 'tz': 'UTC'},
        'columns': [('str', ['b', 'b'], None), ('float64', np.array([20.0, 21.0]), None)],
    }
    return state


def test_unpickle_rejects_open_bar_timestamp_mutation_during_declared_window_callback():
    main_ts = np.array([0, HOUR_NS], dtype=np.int64)
    open_ts = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)

    def mutate_open():
        open_ts[0] = 0
        open_ts[1] = DAY_NS

    state = _hourly_string_frame_state(main_ts, open_ts)
    # The open bar has been admitted when the reader inspects window declarations.
    # String column buffers are exact lists and cannot run callbacks as they copy.
    state['window'] = {'window': 2, 'max_lookback': 0, 'declared': _MutatingStrSeq([], 1, mutate_open)}
    with pytest.raises(ValueError, match='open-period bars do not match the forming period'):
        volas_rs._unpickle(state)


@pytest.mark.parametrize('mutate_open', [False, True])
def test_time_frame_toctou_window_declared_mutation_rejected(mutate_open):
    main_ts = np.array([0, HOUR_NS], dtype=np.int64)
    open_ts = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)

    def mutate_both():
        main_ts[0] = 123
        if mutate_open:
            main_ts[1] = 456
            open_ts[0] = 999 * DAY_NS
            open_ts[1] = 999 * DAY_NS + 1

    df = volas.DataFrame(
        {'close': [10.0, 20.0]},
        index=[volas.Timestamp(0, tz='UTC'), volas.Timestamp(HOUR_NS, tz='UTC')],
        window=2,
        max_lookback=['ema:2'],
    )
    df['ema:2']
    base_st = dict(df.__reduce__()[1][0])
    state = {
        **base_st,
        'index': {'kind': 'datetime', 'name': None, 'labels': main_ts, 'tz': 'UTC'},
        'time_frame': {
            **_hourly_time_frame_state(),
            'open': {
                'names': ['close'],
                'index': {'kind': 'datetime', 'name': None, 'labels': open_ts, 'tz': 'UTC'},
                'columns': [('float64', np.array([20.0, 21.0]), None)],
            },
        },
        'window': {
            **base_st['window'],
            'declared': _MutatingStrSeq(['ema:2'], 1, mutate_both),
        },
    }
    error = 'open-period bars do not match the forming period' if mutate_open else 'not a period start'
    with pytest.raises(ValueError, match=error):
        volas_rs._unpickle(state)


def test_time_frame_toctou_open_str_column_mutation_rejected():
    # Phase-1 mutation after the open string column is scanned precedes timestamp validation.
    main_ts = np.array([0, HOUR_NS], dtype=np.int64)
    open_ts = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)

    def mutate_open():
        open_ts[0] = 2 * DAY_NS
        open_ts[1] = 2 * DAY_NS + 1

    state = _hourly_string_frame_state(main_ts, open_ts)
    opened = state['time_frame']['open']
    columns = opened['columns']
    opened['columns'] = _MutatingColumns(columns, mutate_open)
    with pytest.raises(ValueError, match='open-period bars do not match the forming period'):
        volas_rs._unpickle(state)

    # The current string record rejects callbacks in its payload. The restored
    # index also retains the validated timestamps when the input is later mutated.
    open_ts2 = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)

    def mutate_open2():
        open_ts2[0] = 2 * DAY_NS
        open_ts2[1] = 2 * DAY_NS + 1

    state2 = _hourly_string_frame_state(main_ts, open_ts2)
    opened2 = state2['time_frame']['open']
    opened2['columns'] = [('str', _MutatingStrSeq(['b', 'b'], 2, mutate_open2), None), columns[1]]
    with pytest.raises(TypeError, match='list'):
        volas_rs._unpickle(state2)
    assert open_ts2.tolist() == [HOUR_NS, HOUR_NS + 1]
    opened2['columns'] = columns
    restored = volas_rs._unpickle(state2)
    mutate_open2()
    _, (st_after,) = restored.__reduce__()
    assert st_after['time_frame']['open']['index']['labels'].tolist() == [HOUR_NS, HOUR_NS + 1]

    # Resizing after the open string scan is caught before open timestamps are read.
    open_ts3 = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)
    state3 = _hourly_string_frame_state(main_ts, open_ts3)
    opened3 = state3['time_frame']['open']
    opened3['columns'] = _MutatingColumns(columns, lambda: open_ts3.resize(1, refcheck=False))
    with pytest.raises(ValueError, match='state mutated while unpickling'):
        volas_rs._unpickle(state3)


# --- 4. Unordered index memory admission and progressive reservation ---------


@pytest.mark.parametrize(('entry', 'max_delta_mib'), [
    ('dataframe_constructor', 165.0),
    ('unpickle_int64_index', 30.0),
    ('unpickle_strided_int64_index', 30.0),
])
def test_unordered_index_early_duplicate_avoids_full_hashset_preallocation(entry, max_delta_mib):
    scripts = {
        'dataframe_constructor': """
arr = np.ones(15_000_000, dtype=np.int64)
arr[0] = 2
before = peak_mib()
try:
    volas.DataFrame({}, index=arr)
except ValueError as exc:
    assert 'duplicate labels' in str(exc), str(exc)
    after = peak_mib()
    print(f'EXC=ValueError: {exc}')
    print(f'PEAK_MIB={after:.1f}')
    print(f'DELTA_MIB={after - before:.1f}')
else:
    raise AssertionError('expected duplicate labels ValueError')
""",
        'unpickle_int64_index': """
arr = np.ones(15_000_000, dtype=np.int64)
arr[0] = 2
st = dataframe_state()
st['index'] = {'kind': 'int64', 'name': None, 'labels': arr}
run_expect(st, ValueError, 'duplicate labels')
""",
        'unpickle_strided_int64_index': """
arr = np.broadcast_to(np.array([1], dtype=np.int64), (25_000_000,))
st = dataframe_state()
st['index'] = {'kind': 'int64', 'name': None, 'labels': arr}
run_expect(st, ValueError, 'duplicate labels')
""",
    }
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + scripts[entry], cap_mib=340)
    assert not killed, f'{entry}: killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{entry}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    delta_line = [ln for ln in stdout.splitlines() if ln.startswith('DELTA_MIB=')]
    assert delta_line, stdout
    delta = float(delta_line[0].split('=', 1)[1])
    assert delta < max_delta_mib, f'{entry}: RSS delta {delta:.1f} MiB >= {max_delta_mib} MiB'


def test_unpickle_unordered_str_index_hashset_budget_refused_before_allocating():
    script = """
import collections.abc

chunk = 128 * 1024
tokens = ('B' * chunk, 'A' * chunk, 'C' * chunk)
item_bytes = 8 + chunk
# Choose n so the string buffer alone fits in host RAM, while string buffer + HashSet<&str> exceeds it.
max_n = (host_bytes() - 8) // item_bytes
n = max_n - 10
assert n > 100

class RepeatingStrSeq(collections.abc.Sequence):
    def __len__(self): return n
    def __getitem__(self, i):
        if i < 0 or i >= n:
            raise IndexError(i)
        return tokens[i % 3]

st = dataframe_state()
st['index'] = {'kind': 'str', 'name': None, 'labels': RepeatingStrSeq()}
run_expect(st, MemoryError, 'physical memory')
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=220)
    assert not killed, f'killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'MemoryError' in stdout, stdout
    assert peak < 220.0, f'peak RSS {peak:.1f} MiB exceeded guard'


# --- 5. Valid round-trips for all affected paths -----------------------------


def test_valid_lost_empty_tf_and_non_regular_indexes_round_trip():
    # Legal empty time_frame DataFrame round-trips cleanly.
    empty_tf = volas.DataFrame(
        {'close': np.array([], dtype=np.float64)},
        index=np.array([], dtype='datetime64[ns]'),
        time_frame='1h',
    )
    restored_empty = pickle.loads(pickle.dumps(empty_tf))
    assert restored_empty.equals(empty_tf)

    # Legal computed.lost round-trips cleanly across every error kind, and unknown kinds are refused.
    df = volas.DataFrame({'close': [1.0, 2.0, 3.0]})
    df['ema:2']
    st = dict(df.__reduce__()[1][0])
    kinds = ('column', 'dtype', 'shape', 'index', 'key', 'value', 'overflow', 'memory', 'parse')
    errors = [(kind, f'lost-{kind}') for kind in kinds]
    for error in errors:
        c0 = dict(st['computed'][0], checkpoint=None, lost=error)
        restored_lost = volas_rs._unpickle({**st, 'computed': [c0]})
        assert restored_lost.equals(df)
        _, (st2,) = restored_lost.__reduce__()
        assert st2['computed'][0]['lost'] == error

    bad_lost = dict(st['computed'][0], checkpoint=None, lost=('bogus', 'nope'))
    with pytest.raises(ValueError, match='error kind'):
        volas_rs._unpickle({**st, 'computed': [bad_lost]})
    for bad_msg in ('', 'extra'):
        bad_lost = dict(st['computed'][0], checkpoint=None, lost=('safe_rescale_not_applicable', bad_msg))
        with pytest.raises(ValueError) as exc_info:
            volas_rs._unpickle({**st, 'computed': [bad_lost]})
        assert type(exc_info.value) is ValueError
        assert str(exc_info.value) == 'invalid volas pickle: error kind "safe_rescale_not_applicable"'

    # Empty int64 index round-trips cleanly via zero-copy scan_order.
    empty_i64 = volas.DataFrame({'x': np.array([], dtype=np.float64)}, index=np.array([], dtype=np.int64))
    assert pickle.loads(pickle.dumps(empty_i64)).equals(empty_i64)

    # Legal byte-swapped chain state words and non-regular ordered/unordered int64 + str indexes.
    df_chain = volas.DataFrame({'close': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    df_chain['ema:2 - ema:3']
    st_chain = dict(df_chain.__reduce__()[1][0])
    cc = dict(st_chain['computed'][0])
    for field in ('state', 'state_before_last'):
        endpoint = cc[field]
        cc[field] = dict(endpoint, words=endpoint['words'].astype('>f8'))
    assert volas_rs._unpickle({**st_chain, 'computed': [cc]}).equals(df_chain)

    for idx_labels in ([1, 2, 3], [3, 2, 1], [2, 0, 1]):
        df_i = volas.DataFrame({'x': [10.0, 20.0, 30.0]}, index=idx_labels)
        st_i = dict(df_i.__reduce__()[1][0])
        st_i['index'] = {'kind': 'int64', 'name': None, 'labels': np.array(idx_labels, dtype='>i8')}
        assert volas_rs._unpickle(st_i).equals(df_i)

    for str_labels in (['a', 'b', 'c'], ['c', 'b', 'a'], ['b', 'a', 'c']):
        df_s = volas.DataFrame({'x': [10.0, 20.0, 30.0]}, index=str_labels)
        assert pickle.loads(pickle.dumps(df_s)).equals(df_s)

    # Duplicate adjacent str index labels rejected cleanly.
    st_dup_str = dict(volas.DataFrame({'x': [1.0, 2.0]}, index=['a', 'b']).__reduce__()[1][0])
    st_dup_str['index'] = {'kind': 'str', 'name': None, 'labels': ['a', 'a']}
    with pytest.raises(ValueError, match='duplicate labels'):
        volas_rs._unpickle(st_dup_str)

    # Byte-swapped descending datetime index is rejected cleanly.
    ts_bad = np.array([2, 1], dtype='>i8')
    st_bad_dt = dict(volas.DataFrame({'x': [1.0, 2.0]}).__reduce__()[1][0])
    st_bad_dt['index'] = {'kind': 'datetime', 'name': None, 'labels': ts_bad, 'tz': None}
    with pytest.raises(ValueError, match='strictly increasing'):
        volas_rs._unpickle(st_bad_dt)
