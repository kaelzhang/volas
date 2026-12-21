"""Pickle admission covers every payload buffer on a shared memory budget."""

import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import volas_rs
from volas import DataFrame

ROOT = Path(__file__).resolve().parents[1]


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

def run_expect(payload, expected_exc, needle, roundtrip=True):
    state = pickle.loads(pickle.dumps(payload)) if roundtrip else payload
    try:
        volas_rs._unpickle(state)
    except expected_exc as exc:
        msg = str(exc)
        assert needle in msg, f'unexpected message: {msg!r}'
        print(f'EXC={type(exc).__name__}: {msg}')
        print(f'PEAK_MIB={peak_mib():.1f}')
    else:
        raise AssertionError(f'expected {expected_exc.__name__}, but _unpickle succeeded')
"""


# --- 1. Invalid memo-shared payloads refused before any payload copy ----------
# Forged computed/checkpoint/lead/time_frame.open memo-shared checks are pinned in
# crates/volas-directive/tests/restore_invariants_cache_checkpoints.rs,
# crates/volas-directive/tests/restore_invariants_coordinates.rs, and
# crates/volas-time/tests/forming_bar_restore_invariants.rs.

INVALID_MEMO_CASES = [
    (
        'continuation_corrupt_with_memo_columns',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
df['ema:3']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
st['columns'] = [(f'c{i}', ('float64', bad, None)) for i in range(160)]
cont = st['continuation']
st['continuation'] = cont[:-1] + bytes([cont[-1] ^ 0x01])
run_expect(st, ValueError, 'invalid volas pickle: malformed live continuation record')
""",
        'invalid volas pickle: malformed live continuation record',
    ),
    (
        'continuation_truncated_with_memo_columns',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
df['ema:3']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
st['columns'] = [(f'c{i}', ('float64', bad, None)) for i in range(160)]
st['continuation'] = st['continuation'][:-1]
run_expect(st, ValueError, 'invalid volas pickle: malformed live continuation record')
""",
        'invalid volas pickle: malformed live continuation record',
    ),
    (
        'continuation_bad_magic_with_memo_columns',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
df['ema:3']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
st['columns'] = [(f'c{i}', ('float64', bad, None)) for i in range(160)]
st['continuation'] = b'VOLASCT0' + st['continuation'][8:]
run_expect(st, ValueError, 'invalid volas pickle: unsupported live continuation format')
""",
        'invalid volas pickle: unsupported live continuation format',
    ),
    (
        'wrong_version_with_memo_columns',
        """
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
st['columns'] = [(f'c{i}', ('float64', bad, None)) for i in range(160)]
st['version'] = 8
run_expect(st, ValueError, 'format or schema version')
""",
        'format or schema version',
    ),
    (
        'unknown_dtype_with_memo_columns',
        """
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
cols = [(f'c{i}', ('float64', bad, None)) for i in range(159)]
cols.append(('c159', ('unknown', bad, None)))
st['columns'] = cols
run_expect(st, ValueError, 'unknown column dtype')
""",
        'unknown column dtype',
    ),
    (
        'duplicate_column_name_with_memo_columns',
        """
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
cols = [(f'c{i}', ('float64', bad, None)) for i in range(159)]
cols.append(('c0', ('float64', bad, None)))
st['columns'] = cols
run_expect(st, ValueError, 'duplicate column name')
""",
        'duplicate column name',
    ),
    (
        'dense_na_mask_with_memo_columns',
        """
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
mask = np.zeros(500_000, dtype=bool)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
cols = [(f'c{i}', ('float64', bad, None)) for i in range(159)]
cols.append(('c159', ('float64', bad, mask)))
st['columns'] = cols
run_expect(st, ValueError, 'a dense column must omit its NA bitmap')
""",
        'a dense column must omit its NA bitmap',
    ),
    (
        'frame_columns_height_mismatch',
        """
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['columns'] = [(f'c{i}', ('float64', bad, None)) for i in range(160)]
run_expect(st, ValueError, 'has length 500000')
""",
        'has length 500000',
    ),
    (
        'row_height_mismatch',
        """
st = dict(volas.DataFrame({'c0': [1.0]}).iloc[0].__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['names'] = [f'c{i}' for i in range(160)]
st['columns'] = [('float64', bad, None)] * 160
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': 500_000}
run_expect(st, ValueError, 'a Row of other than one row')
""",
        'a Row of other than one row',
    ),
    (
        'na_mask_length_mismatch_with_memo_columns',
        """
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
cols = [(f'c{i}', ('float64', bad, None)) for i in range(159)]
cols.append(('c159', ('float64', bad, np.ones(10, dtype=bool))))
st['columns'] = cols
run_expect(st, ValueError, 'NA bitmap')
""",
        'NA bitmap',
    ),
    (
        'time_frame_range_index_with_memo_columns',
        """
ts = np.array(['2024-01-01'], dtype='datetime64[ns]')
st = dict(volas.DataFrame({'c0': [1.0]}, index=ts).cumulate('5m').__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(bad)}
st['columns'] = [(f'c{i}', ('float64', bad, None)) for i in range(160)]
run_expect(st, ValueError, 'live continuation does not match the data')
""",
        'live continuation does not match the data',
    ),
    (
        'time_frame_continuation_mismatch_with_memo_columns',
        """
ts = np.array(['2024-01-01'], dtype='datetime64[ns]')
st = dict(volas.DataFrame({'c0': [1.0]}, index=ts).cumulate('5m').__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['columns'] = [(f'c{i}', ('float64', bad, None)) for i in range(160)]
run_expect(st, ValueError, 'has length 500000')
""",
        'has length 500000',
    ),
]


@pytest.mark.parametrize(
    ('case', 'script', 'needle'),
    INVALID_MEMO_CASES,
    ids=[c[0] for c in INVALID_MEMO_CASES],
)
def test_invalid_memo_shared_payload_refuses_before_allocating(case, script, needle):
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=220)
    assert not killed, f'{case}: killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{case}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert needle in stdout, stdout
    assert peak < 220.0, f'{case}: peak RSS {peak:.1f} MiB exceeded guard'


# --- 2. Valid memo-shared payloads exceeding physical memory refused ----------
# Forged lead/checkpoint_raw/time_frame_open/state_words budget checks are pinned in
# crates/volas-directive/tests/restore_invariants_cache_checkpoints.rs,
# crates/volas-directive/tests/restore_invariants_coordinates.rs, and
# crates/volas-time/tests/forming_bar_restore_invariants.rs.

@pytest.mark.parametrize('channel', [
    'dataframe_columns',
    'series_str_column',
    'series_str_index',
    'row_str_columns',
    'dataframe_str_columns',
    'dataframe_f32_columns',
    'dataframe_bool_masks',
    'cross_channel_columns_plus_index',
    'strided_column_broadcast',
])
def test_valid_memo_shared_payload_over_host_memory_refuses_before_allocating(channel):
    scripts = {
        'dataframe_columns': """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n = host_bytes() // arr.nbytes + 2
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
st['columns'] = [(f'c{i}', ('float64', arr, None)) for i in range(n)]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(arr)}
run_expect(st, MemoryError, 'physical memory')
""",
        'series_str_column': """
big = 'a' * 4_000_000  # 4 MB string shared across list slots
n = host_bytes() // len(big) + 2
st = dict(volas.DataFrame({'s': ['x']})['s'].__reduce__()[1][0])
st['column'] = ('str', [big] * n, None)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': n}
run_expect(st, MemoryError, 'physical memory')
""",
        'series_str_index': """
big = 'a' * 4_000_000  # 4 MB string shared across str index labels
n = host_bytes() // len(big) + 2
st = dict(volas.DataFrame({'x': [1.0]})['x'].__reduce__()[1][0])
st['column'] = ('float64', np.zeros(n, dtype=np.float64), None)
st['index'] = {'kind': 'str', 'name': None, 'labels': [big] * n}
run_expect(st, MemoryError, 'physical memory')
""",
        'row_str_columns': """
big = 'a' * 4_000_000
n = host_bytes() // len(big) + 2
st = dict(volas.DataFrame({'c0': ['x']}).iloc[0].__reduce__()[1][0])
st['names'] = [f'c{i}' for i in range(n)]
st['columns'] = [('str', [big], None)] * n
run_expect(st, MemoryError, 'physical memory')
""",
        'dataframe_str_columns': """
big = 'a' * 4_000_000
n = host_bytes() // len(big) + 2
st = dict(volas.DataFrame({'c0': ['x']}).__reduce__()[1][0])
st['columns'] = [(f'c{i}', ('str', [big], None)) for i in range(n)]
run_expect(st, MemoryError, 'physical memory')
""",
        'dataframe_f32_columns': """
arr = np.zeros(4_000_000, dtype=np.float32)  # 16 MB
n = host_bytes() // arr.nbytes + 2
st = dict(volas.DataFrame({'c0': np.array([1.0], dtype=np.float32)}).__reduce__()[1][0])
st['columns'] = [(f'c{i}', ('float32', arr, None)) for i in range(n)]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(arr)}
run_expect(st, MemoryError, 'physical memory')
""",
        'dataframe_bool_masks': """
arr = np.zeros(4_000_000, dtype=np.int64)  # 32 MB
mask = np.ones(4_000_000, dtype=bool)      # 4 MB
n = host_bytes() // (arr.nbytes + mask.nbytes) + 2
st = dict(volas.DataFrame({'c0': [1]}).__reduce__()[1][0])
st['columns'] = [(f'c{i}', ('int64', arr, mask)) for i in range(n)]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(arr)}
run_expect(st, MemoryError, 'physical memory')
""",
        'cross_channel_columns_plus_index': """
from numpy.lib.stride_tricks import as_strided
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n = (host_bytes() * 3) // (5 * arr.nbytes) + 2
idx_n = (host_bytes() * 3) // (5 * 8) + 2
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
st['columns'] = [(f'c{i}', ('float64', arr, None)) for i in range(n)]
st['index'] = {'kind': 'int64', 'name': None, 'labels': as_strided(np.zeros(1, dtype=np.int64), (idx_n,), (0,))}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
        'strided_column_broadcast': """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n = (host_bytes() * 3) // (5 * arr.nbytes) + 2
st = dict(volas.DataFrame({'close': [10.0 + i for i in range(10)]}).__reduce__()[1][0])
huge = np.broadcast_to(np.array([1.0], dtype=np.float64), ((host_bytes() * 3) // (5 * 8) + 2,))
st['columns'] = [(f'c{i}', ('float64', arr, None)) for i in range(n)] + [('huge', ('float64', huge, None))]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(huge)}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    }
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + scripts[channel], cap_mib=320)
    assert not killed, f'{channel}: killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{channel}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'MemoryError' in stdout, stdout
    assert peak < 320.0, f'{channel}: peak RSS {peak:.1f} MiB exceeded guard'


def test_legal_non_regular_layouts_and_str_validity_round_trip():
    """Byte-swapped and strided legal payloads still unpickle cleanly."""
    df = DataFrame({
        'f64': [1.5, float('nan'), 3.5],
        'f32': np.array([1.0, 2.0, 3.0], dtype='float32'),
        'i64': [10, None, 30],
        'i32': DataFrame({'x': np.array([1, 2, 3], dtype='int32')})['x'].where(
            DataFrame({'m': [True, False, True]})['m'],
        ),
        'flag': [True, None, False],
        'text': ['alpha', None, 'gamma'],
    }, index=['r0', 'r1', 'r2'])
    st = dict(df.__reduce__()[1][0])
    # Swap byte order on numeric columns and stride the bool validity / bool values.
    cols = []
    for name, (dtype, values, valid) in st['columns']:
        if isinstance(values, np.ndarray) and values.dtype.kind in ('f', 'i'):
            values = values.astype(values.dtype.newbyteorder('>'))
        elif isinstance(values, np.ndarray) and values.dtype == bool:
            padded = np.empty(len(values) * 2, dtype=bool)
            padded[::2] = values
            values = padded[::2]
        if valid is not None:
            padded = np.empty(len(valid) * 2, dtype=bool)
            padded[::2] = valid
            valid = padded[::2]
        cols.append((name, (dtype, values, valid)))
    restored = volas_rs._unpickle({**st, 'columns': cols})
    assert restored.equals(df)

    # Cached directive round-trips through the v9 continuation shell.
    df_ema = DataFrame({'close': [1.0, 2.0, 3.0, 4.0, 5.0]})
    df_ema['ema:3']
    st_ema = dict(df_ema.__reduce__()[1][0])
    assert st_ema['version'] == 9 and isinstance(st_ema['continuation'], bytes)
    restored_ema = volas_rs._unpickle(st_ema)
    assert restored_ema.equals(df_ema)
    assert restored_ema.is_computed('ema:3')

    # Integer-range index and byte-swapped datetime index round-trip.
    ts = np.array(['2024-01-01', '2024-01-02', '2024-01-03'], dtype='datetime64[ns]')
    ir_df = DataFrame({'x': [1.0, 2.0, 3.0]}).iloc[::2]
    assert pickle.loads(pickle.dumps(ir_df)).equals(ir_df)
    tf_df = DataFrame({'close': [1.0, 2.0]}, index=ts[:2]).cumulate('5m')
    tf_st = dict(tf_df.__reduce__()[1][0])
    tf_st['index'] = {**tf_st['index'], 'labels': tf_st['index']['labels'].astype('>i8')}
    assert volas_rs._unpickle(tf_st).equals(tf_df)
    explicit = DataFrame({"close": [1.0, 2.0]}, index=ts[:2]).cumulate("5m", cumulators={"close": "last"})
    restored_explicit = pickle.loads(pickle.dumps(explicit))
    assert restored_explicit["close"].to_list() == [1.0, 2.0]
    restored_explicit.append(DataFrame({"close": [9.0]}, index=np.array(['2024-01-02T00:01'], dtype='datetime64[ns]')))
    assert restored_explicit["close"].to_list() == [1.0, 9.0]


def test_unpickle_malformed_and_mutated_edge_cases():
    """Purpose-built edge cases for column, index, continuation and open-bar admission."""
    df = DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})
    st = dict(df.__reduce__()[1][0])
    s_st = dict(df['a'].__reduce__()[1][0])

    # Column validity rules and array type checks.
    for dtype, bad_val in [
        ('float64', [1.0, 2.0]),
        ('float32', [1.0, 2.0]),
        ('datetime64[ns]', [1, 2]),
        ('int64', [1, 2]),
        ('int32', [1, 2]),
    ]:
        with pytest.raises(ValueError, match='one-dimensional array'):
            volas_rs._unpickle({**s_st, 'column': (dtype, bad_val, None)})
    with pytest.raises(ValueError, match='bool values are not a 1-D bool array'):
        volas_rs._unpickle({**s_st, 'column': ('bool', [True, False], None)})
    with pytest.raises(ValueError, match='a dense column must omit its NA bitmap'):
        volas_rs._unpickle({**s_st, 'column': ('float64', np.array([1.0, 2.0]), np.array([False, False]))})
    masked_float = volas_rs._unpickle({**s_st, 'column': ('float64', np.array([1.0, 2.0]), np.array([True, True]))})
    assert masked_float.isna().to_list() == [True, True]
    with pytest.raises(ValueError, match='NA bitmap is not a 1-D bool array'):
        volas_rs._unpickle({**s_st, 'column': ('int64', np.array([1, 2]), [True, True])})
    with pytest.raises(ValueError, match='NA bitmap of 1 cells for 2 values'):
        volas_rs._unpickle({**s_st, 'column': ('int64', np.array([1, 2]), np.array([True]))})

    # Series height mismatch and str column over/under-length.
    with pytest.raises(ValueError, match='index length 2 != series length 1'):
        volas_rs._unpickle({**s_st, 'column': ('float64', np.array([1.0]), None)})
    with pytest.raises(ValueError, match='index length 2 != series length 3'):
        volas_rs._unpickle({**s_st, 'column': ('str', ['a', 'b', 'c'], None)})
    with pytest.raises(ValueError, match='index length 2 != series length 1'):
        volas_rs._unpickle({**s_st, 'column': ('str', ['a'], None)})

    # Fewer columns than names on Row.
    row_st = dict(df.iloc[0].__reduce__()[1][0])
    with pytest.raises(ValueError, match='column names and values have different lengths'):
        volas_rs._unpickle({**row_st, 'columns': [row_st['columns'][0]]})

    # Malformed int64 and datetime indexes (non-array, NaT, non-increasing).
    with pytest.raises(
        ValueError,
        match=re.escape('invalid volas pickle: pickle index labels must be a one-dimensional array of the declared dtype'),
    ):
        volas_rs._unpickle({**s_st, 'index': {'kind': 'int64', 'name': None, 'labels': [1, 2]}})
    with pytest.raises(
        ValueError,
        match=re.escape('invalid volas pickle: pickle datetime labels must be a one-dimensional array of the declared dtype'),
    ):
        volas_rs._unpickle({**s_st, 'index': {'kind': 'datetime', 'name': None, 'labels': [1, 2], 'tz': None}})
    nat = np.iinfo(np.int64).min
    for bad_ts in ([nat, 1], [1, nat], [2, 1]):
        with pytest.raises(ValueError):
            volas_rs._unpickle({
                **s_st,
                'index': {'kind': 'datetime', 'name': None, 'labels': np.array(bad_ts, dtype=np.int64), 'tz': None},
            })

    # Malformed or mismatched v9 continuation bytes are refused.
    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: continuation must be bytes')):
        volas_rs._unpickle({**st, 'continuation': 'not-bytes'})
    for bad_cont, expected_msg in (
        (b'', 'invalid volas pickle: unsupported live continuation format'),
        (b'BADMAGIC' + st['continuation'][8:], 'invalid volas pickle: unsupported live continuation format'),
        (st['continuation'][:-1], 'invalid volas pickle: malformed live continuation record'),
    ):
        with pytest.raises(ValueError, match=re.escape(expected_msg)):
            volas_rs._unpickle({**st, 'continuation': bad_cont})
    ts = np.array(['2024-01-01'], dtype='datetime64[ns]')
    tf_st = dict(DataFrame({'close': [1.0]}, index=ts).cumulate('5m').__reduce__()[1][0])
    int_df_st = dict(DataFrame({'close': [1.0]}, index=[10]).__reduce__()[1][0])
    with pytest.raises(ValueError, match='live continuation does not match the data'):
        volas_rs._unpickle({**int_df_st, 'continuation': tf_st['continuation']})

    # Non-list columns sequences (mutating, resizing, or custom) are refused before reading any element.
    class MutatingColumns:
        def __init__(self, second):
            self.values = ['a', 'b']
            self.second = second

        def __getitem__(self, idx):
            raise AssertionError('should not be indexed')

    for second in (['toolong', 'b'], ['a']):
        with pytest.raises(TypeError, match=re.escape('invalid volas pickle: columns must be a list')):
            volas_rs._unpickle({**st, 'columns': MutatingColumns(second)})

    class CustomColumns:
        def __getitem__(self, idx):
            raise AssertionError('should not be indexed')

    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: columns must be a list')):
        volas_rs._unpickle({**st, 'columns': CustomColumns()})

    # Self-check: the RSS cap helper actively kills a child that exceeds its cap.
    _, _, _, _, killed = _run_under_rss_cap(
        'import time; buf = bytearray(40 * 1024 * 1024); time.sleep(0.5); print(len(buf))',
        cap_mib=10,
    )
    assert killed


# --- 3. Declared-length memory admission runs before shape consistency -------

MEMORY_BEFORE_SHAPE_CASES = [
    (
        'series_float64_height_mismatch',
        """
st = dict(volas.DataFrame({'a': [1.0, 2.0]})['a'].__reduce__()[1][0])
st['column'] = ('float64', F, None)
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'series_valid_mask_over_host',
        """
st = dict(volas.DataFrame({'a': [1, 2]})['a'].__reduce__()[1][0])
st['column'] = ('int64', np.array([1], dtype=np.int64), M)
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR} bytes requested', roundtrip=False)
""",
    ),
    (
        'series_str_column_lying',
        """
st = dict(volas.DataFrame({'a': ['x', 'y']})['a'].__reduce__()[1][0])
st['column'] = ('str', Lying('a'), None)
run_expect(st, MemoryError, f'cannot reserve pickle strings: {N_SEQ * np.dtype(np.intp).itemsize} bytes requested', roundtrip=False)
text = 'a' * 4_000_000
n = host_bytes() // len(text) + 2
st['column'] = ('str', [text] * n, None)
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'series_int64_index_over_host',
        """
st = dict(volas.DataFrame({'a': [1.0, 2.0]}, index=[10, 20])['a'].__reduce__()[1][0])
st['index'] = dict(st['index'], labels=B)
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'series_datetime_index_over_host',
        """
ts = np.array(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]')
st = dict(volas.DataFrame({'a': [1.0, 2.0]}, index=ts)['a'].__reduce__()[1][0])
st['index'] = dict(st['index'], labels=B, tz='Not/A_Zone')
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'row_height_mismatch_and_over_host_column',
        """
st = dict(volas.DataFrame({'a': [1.0]}).iloc[0].__reduce__()[1][0])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': 2}
st['columns'] = [('float64', F, None)]
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'frame_second_column_over_host_before_first_height',
        """
st = dict(volas.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]}).__reduce__()[1][0])
st['columns'] = [('a', ('float64', np.array([1.0]), None)), ('b', ('float64', F, None))]
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'frame_duplicate_names_and_over_host_column',
        """
st = dict(volas.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]}).__reduce__()[1][0])
st['columns'] = [('a', ('float64', F, None)), ('a', ('float64', F, None))]
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'frame_bool_column_over_host',
        """
st = dict(volas.DataFrame({'a': [True, False]}).__reduce__()[1][0])
st['columns'] = [('a', ('bool', M, None))]
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR} bytes requested', roundtrip=False)
""",
    ),
    # Forged lead/checkpoint_raw/state_words/time_frame.open/window.declared budget checks are pinned in
    # crates/volas-directive/tests/restore_invariants_cache_checkpoints.rs,
    # crates/volas-directive/tests/restore_invariants_coordinates.rs, and
    # crates/volas-time/tests/forming_bar_restore_invariants.rs.
    (
        'frame_f64_over_host_before_corrupt_continuation',
        """
st = dict(volas.DataFrame({'a': [1.0, 2.0]}).__reduce__()[1][0])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': N_ARR}
st['columns'] = [('a', ('float64', F, None))]
st['continuation'] = st['continuation'][:-1]
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'frame_f32_over_host_before_corrupt_continuation',
        """
f32 = as_strided(np.zeros(1, dtype=np.float32), (N_ARR,), (0,))
st = dict(volas.DataFrame({'a': np.array([1.0, 2.0], dtype=np.float32)}).__reduce__()[1][0])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': N_ARR}
st['columns'] = [('a', ('float32', f32, None))]
st['continuation'] = st['continuation'][:-1]
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 4} bytes requested', roundtrip=False)
""",
    ),
    (
        'frame_i64_over_host_before_corrupt_continuation',
        """
st = dict(volas.DataFrame({'a': [1, 2]}).__reduce__()[1][0])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': N_ARR}
st['columns'] = [('a', ('int64', B, None))]
st['continuation'] = st['continuation'][:-1]
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'time_frame_over_host_column_with_wrong_name',
        """
ts = np.array(['2024-01-01'], dtype='datetime64[ns]')
st = dict(volas.DataFrame({'close': [1.0]}, index=ts).cumulate('5m').__reduce__()[1][0])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': N_ARR}
st['columns'] = [('other', ('float64', F, None))]
run_expect(st, MemoryError, f'cannot reserve NumPy values: {N_ARR * 8} bytes requested', roundtrip=False)
""",
    ),
    (
        'cross_channel_column_plus_int64_index_over_shared_budget',
        """
n = (host_bytes() * 3) // (5 * 8) + 2
col = as_strided(np.zeros(1, dtype=np.float64), (n,), (0,))
idx = as_strided(np.zeros(1, dtype=np.int64), (n,), (0,))
st = dict(volas.DataFrame({'close': [1.0, 2.0]}).__reduce__()[1][0])
st['columns'] = [('close', ('float64', col, None))]
st['index'] = {'kind': 'int64', 'name': None, 'labels': idx}
run_expect(st, MemoryError, f'cannot reserve NumPy values: {n * 8} bytes requested', roundtrip=False)
""",
    ),
]

MEMORY_BEFORE_SHAPE_PRELUDE = CHILD_PRELUDE + """
from numpy.lib.stride_tricks import as_strided
N_SEQ = 2**50
N_ARR = 2**45
F = as_strided(np.zeros(1, dtype=np.float64), (N_ARR,), (0,))
B = as_strided(np.zeros(1, dtype=np.int64), (N_ARR,), (0,))
M = as_strided(np.zeros(1, dtype=bool), (N_ARR,), (0,))
class Lying:
    def __init__(self, *items, length=N_SEQ):
        self.items, self.length = items, length
    def __len__(self):
        return self.length
    def __getitem__(self, i):
        return self.items[i]
"""


@pytest.mark.parametrize(
    ('case', 'script'),
    MEMORY_BEFORE_SHAPE_CASES,
    ids=[c[0] for c in MEMORY_BEFORE_SHAPE_CASES],
)
def test_declared_length_over_budget_refuses_before_shape_checks(case, script):
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(
        MEMORY_BEFORE_SHAPE_PRELUDE + script, cap_mib=220,
    )
    assert not killed, f'{case}: killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{case}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'MemoryError' in stdout, stdout
    assert peak < 220.0, f'{case}: peak RSS {peak:.1f} MiB exceeded guard'


def test_empty_strings_round_trip_and_lengthless_payloads_are_refused():
    empty_df = DataFrame({'s': ['a']}, index=['x']).iloc[0:0]
    assert pickle.loads(pickle.dumps(empty_df)).equals(empty_df)

    df = DataFrame({'s': ['alpha', 'beta']})
    st = dict(df.__reduce__()[1][0])

    class Lengthless:
        def __init__(self, items):
            self._items = items

        def __getitem__(self, idx):
            return self._items[idx]

    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: str column values must be a list')):
        volas_rs._unpickle({**st, 'columns': [('s', ('str', Lengthless(('alpha', 'beta')), None))]})
    with pytest.raises(TypeError, match=re.escape('invalid volas pickle: columns must be a list')):
        volas_rs._unpickle({**st, 'columns': Lengthless([('s', ('str', ['alpha', 'beta'], None))])})
    restored = volas_rs._unpickle({**st, 'columns': [('s', ('str', ['alpha', 'beta'], None))]})
    assert restored.equals(df)


# --- 4. Unbacked RangeIndex and strided shell budgets ------------------------
# Zero-column raw warm-up checkpoint budget checks are pinned in
# crates/volas-directive/tests/restore_invariants_cache_checkpoints.rs and
# crates/volas-directive/tests/restore_invariants_coordinates.rs.

UNBACKED_AND_STRIDED_PRELUDE = CHILD_PRELUDE + """
import pandas as pd
from numpy.lib.stride_tricks import as_strided
"""

UNBACKED_AND_STRIDED_CASES = [
    (
        'unbacked_range_ema_over_host',
        """
n = host_bytes() // 8 + 1
df = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(n)))
try:
    df['ema:5@(1)']
except MemoryError as exc:
    assert 'physical memory' in str(exc), str(exc)
    print(f'EXC=MemoryError: {exc}')
    print(f'PEAK_MIB={peak_mib():.1f}')
else:
    raise AssertionError('expected MemoryError')
""",
    ),
    (
        'unbacked_range_working_set_over_host',
        """
n = host_bytes() // 16 + 1
df = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(n)))
try:
    df.exec('ema:5@(1)')
except MemoryError as exc:
    assert 'physical memory' in str(exc), str(exc)
    print(f'EXC=MemoryError: {exc}')
    print(f'PEAK_MIB={peak_mib():.1f}')
else:
    raise AssertionError('expected MemoryError')
""",
    ),
    (
        'unbacked_range_mavp_over_host',
        """
n = host_bytes() // 16 + 1
df = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(n)))
try:
    df['ma:5@(mavp:2,3,1@(1),(2))']
except MemoryError as exc:
    assert 'physical memory' in str(exc), str(exc)
    print(f'EXC=MemoryError: {exc}')
    print(f'PEAK_MIB={peak_mib():.1f}')
else:
    raise AssertionError('expected MemoryError')
""",
    ),
    (
        'strided_f64_two_columns_cumulative',
        """
n = (host_bytes() * 3) // (5 * 8) + 2
arr = as_strided(np.array([1.0], dtype=np.float64), (n,), (0,))
st = dict(volas.DataFrame({'a': [1.0], 'b': [2.0]}).__reduce__()[1][0])
st['columns'] = [('a', ('float64', arr, None)), ('b', ('float64', arr, None))]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': n}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'cross_channel_columns_plus_strided_f64',
        """
arr = np.zeros(4_000_000, dtype=np.float64)
n_cols = (host_bytes() * 3) // (5 * arr.nbytes) + 2
big_n = (host_bytes() * 3) // (5 * 8) + 2
big = as_strided(np.array([1.0], dtype=np.float64), (big_n,), (0,))
st = dict(volas.DataFrame({'close': [1.0]}).__reduce__()[1][0])
st['columns'] = [(f'c{i}', ('float64', arr, None)) for i in range(n_cols)] + [('big', ('float64', big, None))]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': big_n}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'strided_f32_over_host',
        """
raw_n = host_bytes() // 4 + 2
raw_arr = as_strided(np.array([1.0], dtype=np.float32), (raw_n,), (0,))
st = dict(volas.DataFrame({'x': np.array([1.0], dtype=np.float32)}).__reduce__()[1][0])
st['columns'] = [('x', ('float32', raw_arr, None))]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': raw_n}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
]


@pytest.mark.parametrize(
    ('case', 'script'),
    UNBACKED_AND_STRIDED_CASES,
    ids=[c[0] for c in UNBACKED_AND_STRIDED_CASES],
)
def test_unbacked_and_strided_shell_budget_refused_before_allocating(case, script):
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(UNBACKED_AND_STRIDED_PRELUDE + script, cap_mib=320)
    assert not killed, f'{case}: killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{case}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'MemoryError' in stdout, stdout
    assert peak < 320.0, f'{case}: peak RSS {peak:.1f} MiB exceeded guard'


def test_legal_zero_column_raw_warmup_checkpoint_round_trips_and_refreshes():
    df = DataFrame({'unused': [1.0, 2.0, 3.0, 4.0, 5.0]})
    df['ema:5@(1)']
    restored = pickle.loads(pickle.dumps(df.iloc[4:]))
    restored.append(DataFrame({'unused': [6.0, 7.0]}))
    batch = DataFrame({'unused': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]})['ema:5@(1)'].to_numpy()[4:]
    for update in (False, True):
        if update:  # Invalidate the first visible row and replay the warm-up again.
            restored.loc[restored.index[0], 'unused'] = 5.0
        series = restored['ema:5@(1)']
        result = series.to_numpy()
        assert result.dtype == batch.dtype == np.dtype('float64') and series.isna().to_list() == [False] * 3
        np.testing.assert_array_equal(result.view(np.uint64), [0x3FF0000000000000] * 3)
        np.testing.assert_array_equal(result.view(np.uint64), batch.view(np.uint64))

def test_unbacked_range_index_directive_refuses_over_working_set_budget():
    """A zero-column RangeIndex frame refuses directives whose working set exceeds host RAM."""
    script = CHILD_PRELUDE + """
import pandas as pd
n = host_bytes() // 16 + 1
df = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(n)))
for op, role in (
    (lambda: df['ema:5@(1)'], 'directive output'),
    (lambda: df.exec('ema:5@(1)'), 'literal values'),
):
    try:
        op()
    except MemoryError as exc:
        assert role in str(exc) and 'physical memory' in str(exc), str(exc)
    else:
        raise AssertionError('expected MemoryError')
print(f'PEAK_MIB={peak_mib():.1f}')
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(script, cap_mib=220)
    assert not killed, f'killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert peak < 220.0, f'peak RSS {peak:.1f} MiB exceeded guard'
