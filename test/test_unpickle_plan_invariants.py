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
import re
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

def str_cols_state(n_cols, payload):
    st = dataframe_state({'c0': ['x']})
    st['columns'] = [(f'c{i}', ('str', [payload], None)) for i in range(n_cols)]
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


# --- 1. Memo-shared string column budget and deferred allocation --------------


def test_str_column_memo_sharing_over_host_memory_refuses_before_allocating():
    # Forged computed.lost memo-sharing restore check is pinned in crates/volas-directive/tests/restore_invariants_identity_window.rs.
    script = """
big = 'X' * (8 * 1024 * 1024)
n_cols = host_bytes() // len(big) + 2
st = str_cols_state(n_cols, big)
run_expect(st, MemoryError, 'physical memory', roundtrip=True)
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=220)
    assert not killed, f'killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'MemoryError' in stdout, stdout
    assert peak < 220.0, f'peak RSS {peak:.1f} MiB exceeded guard'


def test_str_columns_invalid_final_column_refuses_before_copying():
    # Forged computed.lost invalid-payload restore check is pinned in crates/volas-directive/tests/restore_invariants_identity_window.rs.
    script = """
big = 'X' * (8 * 1024 * 1024)
n_cols = 40
st = str_cols_state(n_cols, big)
st['columns'][-1] = (f'c{n_cols - 1}', ('str', [big, big], None))
run_expect(st, ValueError, 'has length 2', roundtrip=True)
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=140)
    assert not killed, f'killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'ValueError' in stdout, stdout
    assert peak < 140.0, f'peak RSS {peak:.1f} MiB exceeded guard'


# --- 2. Non-regular arrays validated before materialization ------------------


@pytest.mark.parametrize('kind', ['float64_column', 'int64_column', 'bool_mask'])
def test_strided_column_and_mask_arrays_rejected_without_materializing(kind):
    # Independent validation of state, state_before_last, and checkpoint.state words is pinned in crates/volas-directive/tests/restore_invariants_cache_checkpoints.rs.
    script = f"""
kind = {kind!r}
st = dataframe_state({{'close': [1.0, 2.0, 3.0]}})
if kind == 'float64_column':
    z = np.broadcast_to(np.array([1.0], dtype=np.float64), (25_000_000,))
    st['columns'] = [('close', ('float64', z, None))]
    needle = 'has length 25000000'
elif kind == 'int64_column':
    z = np.broadcast_to(np.array([1], dtype=np.int64), (25_000_000,))
    st['columns'] = [('close', ('int64', z, None))]
    needle = 'has length 25000000'
else:
    z = np.broadcast_to(np.array([True], dtype=bool), (25_000_000,))
    st['columns'] = [('close', ('float64', np.array([1.0, 2.0, 3.0]), z))]
    needle = 'NA bitmap'
run_expect(st, ValueError, needle)
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=140)
    assert not killed, f'{kind}: killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{kind}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'ValueError' in stdout, stdout
    assert peak < 140.0, f'{kind}: peak RSS {peak:.1f} MiB exceeded guard'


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
    column, rows = ('x', ('float64', arr, None)), 25_000_000
elif kind == 'bool_values':
    arr = np.array([True, False], dtype=bool)
    column, rows = ('x', ('bool', arr, None)), 200_000_000
else:
    arr = np.array([True, True], dtype=bool)
    column, rows = ('x', ('int64', np.array([1, 2], dtype=np.int64), arr)), 200_000_000
st['columns'] = ResizingColumns(arr, column, rows, after_resize)
try:
    volas_rs._unpickle(st)
except TypeError as exc:
    assert str(exc) == 'invalid volas pickle: columns must be a list', str(exc)
    assert arr.size == 2
    after = peak_mib()
    print(f'EXC=TypeError: {{exc}}')
    print(f'PEAK_MIB={{after:.1f}}')
else:
    raise AssertionError('expected TypeError')
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=140)
    assert not killed, f'{kind}: killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{kind}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'TypeError' in stdout, stdout
    assert peak < 140.0, f'{kind}: peak RSS {peak:.1f} MiB exceeded guard'


# --- 3. TimeFrame restoration TOCTOU on mutable v9 shell inputs --------------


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


def _hourly_string_frame_state(main_ts):
    df = volas.DataFrame(
        {'s': ['a', 'b'], 'close': [10.0, 20.0]},
        index=[volas.Timestamp(int(ts), tz='UTC') for ts in main_ts],
        time_frame='1h',
    )
    state = dict(df.__reduce__()[1][0])
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    state['index'] = {**state['index'], 'labels': main_ts}
    return state


@pytest.mark.parametrize('mutate_case', ['off_grid', 'wrong_length'])
def test_time_frame_toctou_index_labels_mutation_and_callback_rejection(mutate_case):
    # Open-period timestamp and window-declared restore invariants are pinned in crates/volas-time/tests/forming_bar_restore_invariants.rs.
    main_ts = np.array([0, HOUR_NS], dtype=np.int64)
    df = volas.DataFrame(
        {'close': [10.0, 20.0]},
        index=[volas.Timestamp(0, tz='UTC'), volas.Timestamp(HOUR_NS, tz='UTC')],
        time_frame='1h',
        window=2,
        max_lookback=['ema:2'],
    )
    df['ema:2']
    state = dict(df.__reduce__()[1][0])
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)

    # Exact-list admission blocks a mutating sequence from modifying index labels during unpickle.
    mutated = False

    def mutate_labels():
        nonlocal mutated
        mutated = True
        main_ts[0] = 123

    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: columns must be a list')):
        volas_rs._unpickle({
            **state,
            'index': {**state['index'], 'labels': main_ts},
            'columns': _MutatingColumns(state['columns'], mutate_labels),
        })
    assert not mutated and main_ts.tolist() == [0, HOUR_NS]

    # Mutating the index labels array directly before unpickling is refused.
    bad_ts = main_ts.copy()
    if mutate_case == 'off_grid':
        bad_ts[0] = 123
        pattern = 'not a period start'
    else:
        bad_ts = bad_ts[:1]
        pattern = 'has length 2'
    with pytest.raises(ValueError, match=pattern):
        volas_rs._unpickle({**state, 'index': {**state['index'], 'labels': bad_ts}})

    # Post-unpickle mutation of the caller's index labels array does not affect the restored frame.
    live_ts = main_ts.copy()
    restored = volas_rs._unpickle({**state, 'index': {**state['index'], 'labels': live_ts}})
    live_ts[0] = 123
    live_ts[1] = 456
    _, (st_after,) = restored.__reduce__()
    assert st_after['index']['labels'].tolist() == [0, HOUR_NS]


def test_time_frame_toctou_columns_and_str_list_mutation_rejected():
    # Open-period string-column restore invariants are pinned in crates/volas-time/tests/forming_bar_restore_invariants.rs.
    main_ts = np.array([0, HOUR_NS], dtype=np.int64)
    state = _hourly_string_frame_state(main_ts)
    columns = state['columns']
    mutated = False

    def mutate_ts():
        nonlocal mutated
        mutated = True
        main_ts[0] = 2 * DAY_NS
        main_ts[1] = 2 * DAY_NS + 1

    # Non-list columns sequence is rejected before any callback can mutate index labels.
    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: columns must be a list')):
        volas_rs._unpickle({**state, 'columns': _MutatingColumns(columns, mutate_ts)})
    assert not mutated and main_ts.tolist() == [0, HOUR_NS]

    # Non-list string column payload is rejected before any callback can run.
    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: str column values must be a list')):
        volas_rs._unpickle({
            **state,
            'columns': [('s', ('str', _MutatingStrSeq(['a', 'b'], 1, mutate_ts), None)), columns[1]],
        })
    assert not mutated and main_ts.tolist() == [0, HOUR_NS]

    # Post-unpickle mutation of caller's mutable arrays (index labels and float64 column) is isolated.
    close_arr = columns[1][1][1].copy()
    live_ts = main_ts.copy()
    restored = volas_rs._unpickle({
        **state,
        'index': {**state['index'], 'labels': live_ts},
        'columns': [columns[0], ('close', ('float64', close_arr, None))],
    })
    live_ts[0] = 2 * DAY_NS
    close_arr[0] = 999.0
    _, (st_after,) = restored.__reduce__()
    assert st_after['index']['labels'].tolist() == [0, HOUR_NS]
    assert restored['close'].to_list() == [10.0, 20.0]

    # Corrupting continuation bytes is refused.
    with pytest.raises(ValueError, match='invalid volas pickle: malformed live continuation record'):
        volas_rs._unpickle({**state, 'continuation': state['continuation'][:-1]})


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
chunk = 128 * 1024
tokens = ('B' * chunk, 'A' * chunk, 'C' * chunk)
item_bytes = 8 + chunk
# Choose n so the string buffer alone fits in host RAM, while string buffer + HashSet<&str> exceeds it.
max_n = (host_bytes() - 8) // item_bytes
n = max_n - 10
assert n > 100

st = dataframe_state()
st['index'] = {'kind': 'str', 'name': None, 'labels': [tokens[i % 3] for i in range(n)]}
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

    # Legal lost history round-trips cleanly, and corrupted continuation bytes are refused.
    lost_df = volas.DataFrame({'v': [1, 2, 3, 4]}, window=2, max_lookback=['ema:2@v'])
    for k in range(20):
        lost_df.append(volas.DataFrame({'v': [2**60 if k == 3 else k]}))
    with pytest.raises(volas.errors.PrecisionLossError, match=r'2\^53'):
        lost_df['ema:2@v']
    restored_lost = pickle.loads(pickle.dumps(lost_df))
    with pytest.raises(volas.errors.PrecisionLossError, match=r'2\^53'):
        restored_lost['ema:2@v']
    assert not restored_lost.ready
    st = dict(lost_df.__reduce__()[1][0])
    assert st['version'] == 9 and isinstance(st['continuation'], bytes)
    with pytest.raises(ValueError, match=re.escape('invalid volas pickle: malformed live continuation record')):
        volas_rs._unpickle({**st, 'continuation': st['continuation'][:-1]})

    # Empty int64 index round-trips cleanly via zero-copy scan_order.
    empty_i64 = volas.DataFrame({'x': np.array([], dtype=np.float64)}, index=np.array([], dtype=np.int64))
    assert pickle.loads(pickle.dumps(empty_i64)).equals(empty_i64)

    # Legal chain state and non-regular ordered/unordered int64 + str indexes.
    df_chain = volas.DataFrame({'close': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    df_chain['ema:2 - ema:3']
    assert pickle.loads(pickle.dumps(df_chain)).equals(df_chain)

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
