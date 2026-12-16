"""Pickle admission covers every payload buffer on a shared memory budget."""

from inspect import getsource
import pickle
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


def cover_source(state):
    first, _, generation = state['source_history'][0]
    start = min(first, state['origin'] - state['lead_rows'])
    height = len(state['columns'][0][1]) if state['columns'] else state['index']['len']
    state['source_history'] = [(start, state['origin'] + height, generation)]
    return state


def binding_at(state, computed, end):
    return {
        'key': computed['binding_key'], 'options': computed['options'],
        'source': state['source_history'][0][2], 'history_start': computed['since'],
        'covered': (computed['since'], end),
        'phase': 'forming' if end == state['source_history'][-1][1] else 'closed',
    }


def raw_checkpoint(state, computed, end, columns):
    return {'binding': binding_at(state, computed, end), 'kind': 'raw', 'columns': columns}


CHILD_PRELUDE = getsource(cover_source) + getsource(binding_at) + getsource(raw_checkpoint) + """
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

INVALID_MEMO_CASES = [
    (
        'state',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
for p in range(2, 182):
    _ = df[f'ema:{p}']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['computed'] = [dict(c, state={'binding': binding_at(st, c, 10), 'words': bad}, state_before_last=None)
                  for c in st['computed']]
# A non-array sentinel in column 19 must never be reached before column 0 rejects.
st['computed'][19]['state']['words'] = 'not-an-array'
run_expect(st, ValueError, 'invalid directive continuation state')
""",
        'invalid directive continuation state',
    ),
    (
        'state_before_last',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
for p in range(2, 182):
    _ = df[f'ema:{p}']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['computed'] = [dict(c, state_before_last={'binding': binding_at(st, c, 9), 'words': bad})
                  for c in st['computed']]
run_expect(st, ValueError, 'invalid directive continuation state')
""",
        'invalid directive continuation state',
    ),
    (
        'checkpoint_state',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
for p in range(2, 182):
    _ = df[f'ema:{p}']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['computed'] = [
    dict(c, checkpoint={'binding': binding_at(st, c, 6), 'kind': 'state', 'state': bad})
    for c in st['computed']
]
run_expect(st, ValueError, 'invalid directive continuation state')
""",
        'invalid directive continuation state',
    ),
    (
        'checkpoint_raw_with_lost',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
for p in range(2, 162):
    _ = df[f'ema:{p}']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
raw_col = ('float64', bad, None)
st['computed'] = [
    dict(c, checkpoint=raw_checkpoint(st, c, 6, [('close', raw_col)]),
         lost=('value', 'mutually exclusive'))
    for c in st['computed']
]
run_expect(st, ValueError, '"lost" of the cached column "ema:2"')
""",
        '"lost" of the cached column "ema:2"',
    ),
    (
        'checkpoint_raw_bad_at',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
for p in range(2, 162):
    _ = df[f'ema:{p}']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
raw_col = ('float64', bad, None)
st['computed'] = [
    dict(c, checkpoint=raw_checkpoint(st, c, 100, [('close', raw_col)]))
    for c in st['computed']
]
run_expect(st, ValueError, '"checkpoint.binding" of the cached column "ema:2"')
""",
        '"checkpoint.binding" of the cached column "ema:2"',
    ),
    (
        'checkpoint_raw_overtall',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
for p in range(2, 162):
    _ = df[f'ema:{p}']
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
raw_col = ('float64', bad, None)
st['computed'] = [
    dict(c, checkpoint=raw_checkpoint(st, c, 6, [('close', raw_col)]))
    for c in st['computed']
]
run_expect(st, ValueError, '"checkpoint.raw" of the cached column "ema:2"')
""",
        '"checkpoint.raw" of the cached column "ema:2"',
    ),
    (
        'checkpoint_raw_bad_dtype',
        """
df = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
for p in range(2, 162):
    _ = df[f'ema:{p}']
st = dict(df.__reduce__()[1][0])
bad_dt = np.arange(500_000, dtype=np.int64)
raw_col = ('datetime64[ns]', bad_dt, None)
st['origin'] = 500_000
cover_source(st)
st['computed'] = [
    dict(c, since=0, valid_rows=10, first_present=None, state=None, state_before_last=None,
         checkpoint=raw_checkpoint(st, c, 500_000, [('close', raw_col)]))
    for c in st['computed']
]
run_expect(st, ValueError, '"checkpoint.raw" of the cached column "ema:2"')
""",
        '"checkpoint.raw" of the cached column "ema:2"',
    ),
    (
        'frame_columns_height_mismatch',
        """
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['names'] = [f'c{i}' for i in range(160)]
st['columns'] = [('float64', bad, None)] * 160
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
        'lead_origin_zero',
        """
st = dict(volas.DataFrame({f'c{i}': [1.0] for i in range(160)}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
st['lead_rows'] = 500_000
st['lead'] = [(f'c{i}', ('float64', bad, None)) for i in range(160)]
run_expect(st, ValueError, 'the lead starts before the source history')
""",
        'the lead starts before the source history',
    ),
    (
        'time_frame_open_on_range_index',
        """
ts = np.array(['2024-01-01'], dtype='datetime64[ns]')
tf_st = dict(volas.DataFrame({'c0': [1.0]}, index=ts).cumulate('5m').__reduce__()[1][0])['time_frame']
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
open_bad = {
    'names': [f'c{i}' for i in range(160)],
    'columns': [('float64', bad, None)] * 160,
    'index': {'kind': 'range', 'name': None, 'start': 0, 'len': 500_000},
}
st['time_frame'] = {**tf_st, 'open': open_bad}
run_expect(st, ValueError, 'DatetimeIndex')
""",
        'DatetimeIndex',
    ),
    (
        'time_frame_open_wrong_period',
        """
ts = np.array(['2024-01-01'], dtype='datetime64[ns]')
df = volas.DataFrame({f'c{i}': [1.0] for i in range(160)}, index=ts).cumulate('5m')
st = dict(df.__reduce__()[1][0])
bad = np.ones(500_000, dtype=np.float64)
later = (np.arange(500_000, dtype=np.int64) + 1_704_153_600_000_000_000)
open_bad = {
    'names': [f'c{i}' for i in range(160)],
    'columns': [('float64', bad, None)] * 160,
    'index': {'kind': 'datetime', 'name': None, 'labels': later, 'tz': None},
}
st['time_frame'] = {**st['time_frame'], 'open': open_bad}
run_expect(st, ValueError, 'open-period bars do not match the forming period')
""",
        'open-period bars do not match the forming period',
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

@pytest.mark.parametrize('channel', [
    'dataframe_columns',
    'series_str_column',
    'series_str_index',
    'row_str_columns',
    'lead_columns',
    'checkpoint_raw',
    'time_frame_open',
    'cross_channel_columns_plus_lead',
    'strided_state_broadcast',
])
def test_valid_memo_shared_payload_over_host_memory_refuses_before_allocating(channel):
    scripts = {
        'dataframe_columns': """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n = host_bytes() // arr.nbytes + 2
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
st['names'] = [f'c{i}' for i in range(n)]
st['columns'] = [('float64', arr, None)] * n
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
        'lead_columns': """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n = host_bytes() // arr.nbytes + 2
one = np.array([1.0], dtype=np.float64)
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
st['names'] = [f'c{i}' for i in range(n)]
st['columns'] = [('float64', one, None)] * n
st['origin'] = len(arr)
st['lead_rows'] = len(arr)
st['lead'] = [(f'c{i}', ('float64', arr, None)) for i in range(n)]
run_expect(cover_source(st), MemoryError, 'physical memory')
""",
        'checkpoint_raw': """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB; each atr:k reads 3 cols (96 MB)
n_cached = host_bytes() // (3 * arr.nbytes) + 2
base = volas.DataFrame({'high': [2.0], 'low': [0.5], 'close': [1.0]})
cached_names = [f'atr:{len(arr) + k}' for k in range(1, 1 + n_cached)]
for name in cached_names:
    base[name]
st = dict(base.__reduce__()[1][0])
one = np.array([1.0], dtype=np.float64)
raw = [('high', ('float64', arr, None)), ('low', ('float64', arr, None)), ('close', ('float64', arr, None))]
st['names'] = ['high', 'low', 'close'] + cached_names
st['columns'] = [('float64', one, None)] * len(st['names'])
st['origin'] = len(arr)
cover_source(st)
st['computed'] = [
    dict(c, valid_rows=1, since=0, first_present=None, state=None, state_before_last=None,
         checkpoint=raw_checkpoint(st, c, len(arr), raw), lost=None)
    for c in st['computed']
]
run_expect(st, MemoryError, 'physical memory')
""",
        'time_frame_open': """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n = host_bytes() // arr.nbytes + 2
base_ns = np.array(['2024-01-01'], dtype='datetime64[ns]')
tf_st = dict(volas.DataFrame({'c0': [1.0]}, index=base_ns).cumulate('1D').__reduce__()[1][0])
one = np.array([1.0], dtype=np.float64)
open_ts = int(base_ns[0].astype('int64')) + np.arange(len(arr), dtype=np.int64)
tf_st['names'] = [f'c{i}' for i in range(n)]
tf_st['columns'] = [('float64', one, None)] * n
tf_st['time_frame'] = {
    **tf_st['time_frame'],
    'open': {
        'names': tf_st['names'],
        'columns': [('float64', arr, None)] * n,
        'index': {'kind': 'datetime', 'name': None, 'labels': open_ts, 'tz': None},
    },
}
run_expect(tf_st, MemoryError, 'physical memory')
""",
        'cross_channel_columns_plus_lead': """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
# Each channel alone is ~60% of host RAM (fits); combined is ~120% (must refuse).
n = (host_bytes() * 3) // (5 * arr.nbytes) + 2
st = dict(volas.DataFrame({'c0': [1.0]}).__reduce__()[1][0])
st['names'] = [f'c{i}' for i in range(n)]
st['columns'] = [('float64', arr, None)] * n
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(arr)}
st['origin'] = len(arr)
st['lead_rows'] = len(arr)
st['lead'] = [(f'c{i}', ('float64', arr, None)) for i in range(n)]
run_expect(cover_source(st), MemoryError, 'physical memory')
""",
        'strided_state_broadcast': """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
# Columns alone (~60% of host RAM) and a strided state (~60% of host RAM) each fit alone,
# but together exceed host physical memory; refused before either materializes.
n = (host_bytes() * 3) // (5 * arr.nbytes) + 2
base = volas.DataFrame({'close': [10.0 + i for i in range(10)]})
base['ema:3']
st = dict(base.__reduce__()[1][0])
data_names = [f'c{i}' for i in range(n - 1)]
st['names'] = ['close'] + data_names + ['ema:3']
st['columns'] = [('float64', arr, None)] * len(st['names'])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(arr)}
huge = np.broadcast_to(np.array([1.0], dtype=np.float64), ((host_bytes() * 3) // (5 * 8) + 2,))
cover_source(st)
c = st['computed'][0]
st['computed'] = [dict(c, valid_rows=len(arr), state={'binding': binding_at(st, c, len(arr)), 'words': huge},
                       state_before_last=None)]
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
    for dtype, values, valid in st['columns']:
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
        cols.append((dtype, values, valid))
    restored = volas_rs._unpickle({**st, 'columns': cols})
    assert restored.equals(df)

    # Byte-swapped state words on a cached directive also round-trip.
    df_ema = DataFrame({'close': [1.0, 2.0, 3.0, 4.0, 5.0]})
    df_ema['ema:3']
    st_ema = dict(df_ema.__reduce__()[1][0])
    c0 = dict(st_ema['computed'][0])
    for name in ('state', 'state_before_last'):
        c0[name] = {**c0[name], 'words': c0[name]['words'].astype('>f8')}
    restored_ema = volas_rs._unpickle({**st_ema, 'computed': [c0]})
    assert restored_ema.equals(df_ema)
    assert restored_ema.is_computed('ema:3')

    # Integer-range index and byte-swapped datetime index (incl. open bars) round-trip.
    ts = np.array(['2024-01-01', '2024-01-02', '2024-01-03'], dtype='datetime64[ns]')
    ir_df = DataFrame({'x': [1.0, 2.0, 3.0]}).iloc[::2]
    assert pickle.loads(pickle.dumps(ir_df)).equals(ir_df)
    tf_df = DataFrame({'close': [1.0, 2.0]}, index=ts[:2]).cumulate('5m')
    tf_st = dict(tf_df.__reduce__()[1][0])
    tf_st['index'] = {**tf_st['index'], 'labels': tf_st['index']['labels'].astype('>i8')}
    tf_st['time_frame'] = {
        **tf_st['time_frame'],
        'open': {
            **tf_st['time_frame']['open'],
            'index': {
                **tf_st['time_frame']['open']['index'],
                'labels': tf_st['time_frame']['open']['index']['labels'].astype('>i8'),
            },
        },
    }
    assert volas_rs._unpickle(tf_st).equals(tf_df)
    explicit = DataFrame({"close": [1.0, 2.0]}, index=ts[:2]).cumulate("5m", cumulators={"close": "last"})
    assert tf_df.__reduce__()[1][0]["time_frame"]["by_name"] == []
    assert explicit.__reduce__()[1][0]["time_frame"]["by_name"] == [("close", "last")]
    restored_explicit = pickle.loads(pickle.dumps(explicit))
    assert restored_explicit.__reduce__()[1][0]["time_frame"]["by_name"] == [("close", "last")]
    assert restored_explicit["close"].to_list() == [1.0, 2.0]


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
        ('bool', [True, False]),
    ]:
        with pytest.raises(ValueError, match='not a 1-D'):
            volas_rs._unpickle({**s_st, 'column': (dtype, bad_val, None)})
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

    # Fewer columns than names.
    with pytest.raises(ValueError, match='2 names but 1 columns'):
        volas_rs._unpickle({**st, 'columns': [st['columns'][0]]})

    # Malformed int64 and datetime indexes (non-array, NaT, non-increasing).
    with pytest.raises(ValueError, match='not a 1-D int64 array'):
        volas_rs._unpickle({**s_st, 'index': {'kind': 'int64', 'name': None, 'labels': [1, 2]}})
    with pytest.raises(ValueError, match='not a 1-D int64 array'):
        volas_rs._unpickle({**s_st, 'index': {'kind': 'datetime', 'name': None, 'labels': [1, 2], 'tz': None}})
    nat = np.iinfo(np.int64).min
    for bad_ts in ([nat, 1], [1, nat], [2, 1]):
        with pytest.raises(ValueError):
            volas_rs._unpickle({
                **s_st,
                'index': {'kind': 'datetime', 'name': None, 'labels': np.array(bad_ts, dtype=np.int64), 'tz': None},
            })

    # Open bars with an int64 index, and time_frame on an int64-indexed frame.
    ts = np.array(['2024-01-01'], dtype='datetime64[ns]')
    tf_st = dict(DataFrame({'close': [1.0]}, index=ts).cumulate('5m').__reduce__()[1][0])
    open_int_idx = {
        **tf_st['time_frame']['open'],
        'index': {'kind': 'int64', 'name': None, 'labels': np.array([0], dtype=np.int64)},
    }
    with pytest.raises(ValueError, match='open-period bars require a DatetimeIndex'):
        volas_rs._unpickle({**tf_st, 'time_frame': {**tf_st['time_frame'], 'open': open_int_idx}})
    int_df_st = dict(DataFrame({'close': [1.0]}, index=[10]).__reduce__()[1][0])
    with pytest.raises(ValueError, match='DatetimeIndex'):
        volas_rs._unpickle({**int_df_st, 'time_frame': tf_st['time_frame']})

    # Non-regular invalid state words, non-array state words, invalid cursor / carried state.
    df_ema = DataFrame({'close': [1.0, 2.0, 3.0, 4.0, 5.0]})
    df_ema['ema:3']
    st_ema = dict(df_ema.__reduce__()[1][0])
    c0 = dict(st_ema['computed'][0])
    endpoint = c0['state']
    with pytest.raises(ValueError, match='not a 1-D float64 array'):
        volas_rs._unpickle({**st_ema, 'computed': [dict(c0, state={**endpoint, 'words': [1.0, 2.0]})]})
    with pytest.raises(ValueError, match='invalid directive continuation state'):
        bad = {**endpoint, 'words': np.array([1e300, 0.0], dtype='>f8')}
        volas_rs._unpickle({**st_ema, 'computed': [dict(c0, state=bad, state_before_last=None)]})
    with pytest.raises(ValueError, match='the cached column "ema:3"'):
        volas_rs._unpickle({**st_ema, 'computed': [dict(c0, valid_rows=99)]})
    with pytest.raises(ValueError, match='"state" of the cached column "ema:3"'):
        bad = {**endpoint, 'binding': binding_at(st_ema, c0, 1)}
        volas_rs._unpickle({**st_ema, 'computed': [dict(c0, state=bad)]})

    # Lead with unknown column name and unequal column lengths.
    df_ab = DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
    st_ab = dict(df_ab.__reduce__()[1][0])
    st_ab['origin'] = 2
    cover_source(st_ab)
    with pytest.raises(ValueError, match='rows of "bogus" before row 0'):
        volas_rs._unpickle({**st_ab, 'lead_rows': 1, 'lead': [('bogus', ('float64', np.array([1.0]), None))]})
    with pytest.raises(ValueError, match='rows of "b" before row 0'):
        volas_rs._unpickle({
            **st_ab,
            'lead_rows': 2,
            'lead': [
                ('a', ('float64', np.array([1.0, 2.0]), None)),
                ('b', ('float64', np.array([3.0]), None)),
            ],
        })
    # Equal-length two-column lead is admitted cleanly.
    ok_lead = volas_rs._unpickle({
        **st_ab,
        'lead_rows': 2,
        'lead': [
            ('a', ('float64', np.array([1.0, 2.0]), None)),
            ('b', ('float64', np.array([3.0, 4.0]), None)),
        ],
    })
    assert ok_lead.equals(df_ab)

    # A later column callback can mutate an earlier exact list after its scan.
    class MutatingColumns:
        def __init__(self, second):
            self.values = ['a', 'b']
            self.second = second

        def __getitem__(self, idx):
            if idx == 0:
                return ('str', self.values, None)
            if idx == 1:
                self.values[:] = self.second
                return st['columns'][1]
            raise IndexError(idx)

    for second in (['toolong', 'b'], ['a']):
        with pytest.raises(ValueError, match='state mutated while unpickling'):
            volas_rs._unpickle({**st, 'columns': MutatingColumns(second)})

    # Resizing a NumPy array via a sequence callback between inspect and materialize is refused.
    arr = np.array([1.0, 2.0], dtype=np.float64)

    class ResizingCols:
        def __getitem__(self, idx):
            if idx == 0:
                return ('float64', arr, None)
            if idx == 1:
                arr.resize(1, refcheck=False)
                return ('float64', np.array([3.0, 4.0], dtype=np.float64), None)
            raise IndexError(idx)

    with pytest.raises(ValueError, match='state mutated while unpickling'):
        volas_rs._unpickle({**st, 'columns': ResizingCols()})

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
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'series_valid_mask_over_host',
        """
st = dict(volas.DataFrame({'a': [1, 2]})['a'].__reduce__()[1][0])
st['column'] = ('int64', np.array([1], dtype=np.int64), M)
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'series_str_column_lying',
        """
st = dict(volas.DataFrame({'a': ['x', 'y']})['a'].__reduce__()[1][0])
st['column'] = ('str', Lying('a'), None)
run_expect(st, TypeError, "object is not an instance of 'list'", roundtrip=False)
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
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'series_datetime_index_over_host',
        """
ts = np.array(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]')
st = dict(volas.DataFrame({'a': [1.0, 2.0]}, index=ts)['a'].__reduce__()[1][0])
st['index'] = dict(st['index'], labels=B, tz='Not/A_Zone')
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'row_height_mismatch_and_over_host_column',
        """
st = dict(volas.DataFrame({'a': [1.0]}).iloc[0].__reduce__()[1][0])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': 2}
st['columns'] = [('float64', F, None)]
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'frame_second_column_over_host_before_first_height',
        """
st = dict(volas.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]}).__reduce__()[1][0])
st['columns'] = [('float64', np.array([1.0]), None), ('float64', F, None)]
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'frame_duplicate_names_and_over_host_column',
        """
st = dict(volas.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]}).__reduce__()[1][0])
st['names'] = ['a', 'a']
st['columns'] = [('float64', F, None), ('float64', F, None)]
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'frame_bool_column_over_host',
        """
st = dict(volas.DataFrame({'a': [True, False]}).__reduce__()[1][0])
st['columns'] = [('bool', M, None)]
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'lead_second_column_over_host_before_origin_check',
        """
st = dict(volas.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]}).__reduce__()[1][0])
st['lead_rows'] = 1
st['lead'] = [('a', ('float64', np.array([1.0]), None)), ('b', ('float64', F, None))]
run_expect(st, ValueError, 'the lead starts before the source history', roundtrip=False)
st['origin'] = 1
run_expect(cover_source(st), MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'checkpoint_raw_second_column_over_host_before_overtall',
        """
df = volas.DataFrame({'high': [2.0, 3.0], 'low': [0.5, 1.0], 'close': [1.0, 2.0]})
df['atr:2']
st = dict(df.__reduce__()[1][0])
c0 = dict(st['computed'][0])
raw = [
    ('high', ('float64', np.zeros(5), None)),
    ('low', ('float64', F, None)),
    ('close', ('float64', np.zeros(1), None)),
]
st['computed'] = [dict(c0, checkpoint=raw_checkpoint(st, c0, 1, raw))]
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'state_words_over_host_uses_numpy_values_label',
        """
df = volas.DataFrame({'close': [1.0, 2.0, 3.0]})
df['ema:2']
st = dict(df.__reduce__()[1][0])
c0 = dict(st['computed'][0])
st['computed'] = [dict(c0, state={'binding': binding_at(st, c0, 3), 'words': F}, state_before_last=None)]
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'time_frame_open_wrong_name_and_over_host_column',
        """
ts = np.array(['2024-01-01'], dtype='datetime64[ns]')
st = dict(volas.DataFrame({'close': [1.0]}, index=ts).cumulate('5m').__reduce__()[1][0])
open_bad = {
    'names': ['other'],
    'columns': [('float64', F, None)],
    'index': st['time_frame']['open']['index'],
}
st['time_frame'] = {**st['time_frame'], 'open': open_bad}
run_expect(st, MemoryError, f'cannot reserve {N_ARR} NumPy values', roundtrip=False)
""",
    ),
    (
        'cross_channel_window_declared_lying_over_shared_budget',
        """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n_cols = (host_bytes() * 3) // (5 * arr.nbytes) + 2
df = volas.DataFrame(volas.DataFrame({'close': [1.0, 2.0]}), window=2, max_lookback=['ema:2'])
st = dict(df.__reduce__()[1][0])
st['names'] = [f'c{i}' for i in range(n_cols)]
st['columns'] = [('float64', arr, None)] * n_cols
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(arr)}
st['computed'] = []
cover_source(st)
half_strings = (host_bytes() * 3) // (5 * 24) + 2
st['window'] = {**st['window'], 'declared': Lying('ema:2', length=half_strings)}
run_expect(st, MemoryError, f'cannot reserve {half_strings} lookback directives', roundtrip=False)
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

    with pytest.raises(TypeError, match="object is not an instance of 'list'"):
        volas_rs._unpickle({**st, 'columns': [('str', Lengthless(('alpha', 'beta')), None)]})
    restored = volas_rs._unpickle({
        **st,
        'names': Lengthless(('s',)),
        'columns': [('str', ['alpha', 'beta'], None)],
    })
    assert restored.equals(df)


# --- 4. Zero-column raw warm-up checkpoints and unbacked working-set budgets --

RAW_WARMUP_PRELUDE = CHILD_PRELUDE + """
def zero_ema(raw_n, offset=1): return f'ema:{raw_n + offset}@(1)'

def raw_cp_state(exprs, raw_n, raw=()):
    df = volas.DataFrame({'close': [1.0]})
    for expr in exprs:
        df[expr]
    st = dict(df.__reduce__()[1][0])
    st['origin'] = raw_n
    cover_source(st)
    st['computed'] = [
        dict(c, since=0, valid_rows=1, first_present=None, state=None, state_before_last=None, lost=None,
             checkpoint=raw_checkpoint(st, c, raw_n, list(raw)))
        for c in st['computed']
    ]
    return st
"""

ZERO_COL_RAW_CASES = [
    ('zero_col_raw_over_host_bytes', "n = host_bytes() // 8 + 1; run_expect(raw_cp_state([zero_ema(n)], n), MemoryError, 'checkpoint raw rows')"),
    # raw_rows * 8 is ~50% of host RAM, while the literal EMA needs 3 * 8 * raw_rows (~150% > RAM).
    ('zero_col_raw_working_set_over_host', "n = host_bytes() // 16 + 1; run_expect(raw_cp_state([zero_ema(n)], n), MemoryError, 'checkpoint raw rows')"),
    ('zero_col_raw_deferred_prefix_mavp', "n = host_bytes() // 16 + 1; run_expect(raw_cp_state([f'ma:{n + 1}@(mavp:2,3,1@(1),(2))'], n), MemoryError, 'checkpoint raw rows')"),
    # Each zero-column checkpoint alone is ~60% working-set RAM; together ~120% > RAM.
    ('multi_zero_col_raw_cumulative', "n = (host_bytes() * 3) // (5 * 24) + 2; run_expect(raw_cp_state([zero_ema(n), zero_ema(n, 2)], n), MemoryError, 'checkpoint raw rows')"),
    (
        'cross_channel_columns_plus_zero_col_raw',
        """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n_cols = (host_bytes() * 3) // (5 * arr.nbytes) + 2  # ~60% RAM
raw_n = host_bytes() // (2 * 24) + 2                 # ~50% RAM working set for the literal EMA
st = raw_cp_state([zero_ema(raw_n)], raw_n)
st['names'] = ['close'] + [f'c{i}' for i in range(n_cols - 1)] + [zero_ema(raw_n)]
st['columns'] = [('float64', arr, None)] * len(st['names'])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(arr)}
st['computed'][0]['valid_rows'] = len(arr)
run_expect(cover_source(st), MemoryError, 'checkpoint raw rows')
""",
    ),
    (
        'backed_f32_raw_working_set_over_host',
        """
from numpy.lib.stride_tricks import as_strided
df = volas.DataFrame({'x': np.array([1.0], dtype=np.float32)})
raw_n = host_bytes() // 16 + 1
df[f'ema:{raw_n + 1}@x']
st = dict(df.__reduce__()[1][0])
# 4 B/row raw column is ~25% RAM (fits), while 16 B/row working set brings total to ~125% > RAM.
raw_arr = as_strided(np.array([1.0], dtype=np.float32), (raw_n,), (0,))
st['origin'] = raw_n
cover_source(st)
st['computed'] = [dict(
    st['computed'][0], since=0, valid_rows=1, first_present=None,
    state=None, state_before_last=None, lost=None,
    checkpoint=raw_checkpoint(st, st['computed'][0], raw_n, [('x', ('float32', raw_arr, None))]),
)]
run_expect(st, MemoryError, 'checkpoint raw rows', roundtrip=False)
""",
    ),
]


@pytest.mark.parametrize(
    ('case', 'script'),
    ZERO_COL_RAW_CASES,
    ids=[c[0] for c in ZERO_COL_RAW_CASES],
)
def test_zero_column_raw_warmup_checkpoint_admitted_against_budget(case, script):
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(RAW_WARMUP_PRELUDE + script, cap_mib=320)
    assert not killed, f'{case}: killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{case}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'MemoryError' in stdout, stdout
    assert peak < 320.0, f'{case}: peak RSS {peak:.1f} MiB exceeded guard'


def test_legal_zero_column_raw_warmup_checkpoint_round_trips_and_refreshes():
    df = DataFrame({'unused': [1.0, 2.0, 3.0, 4.0, 5.0]})
    df['ema:5@(1)']
    st = dict(df.__reduce__()[1][0])
    # Retain only row 4 with a 4-row zero-column raw warm-up checkpoint covering rows 0..4.
    st['columns'] = [('float64', np.array([5.0]), None), ('float64', np.array([df['ema:5@(1)'].iloc[4]]), None)]
    st['index'] = {'kind': 'range', 'name': None, 'start': 4, 'len': 1}
    st['origin'] = 4
    st['computed'] = [dict(
        st['computed'][0], since=0, valid_rows=1, first_present=None,
        state=None, state_before_last=None, lost=None,
        checkpoint=raw_checkpoint(st, st['computed'][0], 4, []),
    )]
    restored = pickle.loads(pickle.dumps(volas_rs._unpickle(st)))
    restored.append(DataFrame({'unused': [6.0, 7.0]}))
    batch = DataFrame({'unused': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]})['ema:5@(1)'].to_numpy()[4:]
    for update in (False, True):
        if update:  # Invalidate the first visible row and replay the raw warm-up again.
            restored.loc[restored.index[0], 'unused'] = 5.0
        series = restored['ema:5@(1)']
        result = series.to_numpy()
        assert result.dtype == batch.dtype == np.dtype('float64') and series.isna().to_list() == [False] * 3
        np.testing.assert_array_equal(result.view(np.uint64), [0x3FF0000000000000] * 3)
        np.testing.assert_array_equal(result.view(np.uint64), batch.view(np.uint64))

def test_unbacked_range_index_directive_refuses_over_working_set_budget():
    """A zero-column RangeIndex frame refuses directives whose working set exceeds host RAM."""
    script = CHILD_PRELUDE + """
n = host_bytes() // 16 + 1
st = dict(volas.DataFrame({'x': [1.0]}).__reduce__()[1][0])
st['names'] = []
st['columns'] = []
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': n}
df = volas_rs._unpickle(cover_source(st))
for op in (lambda: df['ema:5@(1)'], lambda: df.exec('ema:5@(1)')):
    try:
        op()
    except MemoryError as exc:
        assert 'directive working values' in str(exc), str(exc)
    else:
        raise AssertionError('expected MemoryError')
print(f'PEAK_MIB={peak_mib():.1f}')
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(script, cap_mib=220)
    assert not killed, f'killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert peak < 220.0, f'peak RSS {peak:.1f} MiB exceeded guard'
