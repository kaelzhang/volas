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
empty_f = np.array([], dtype=np.float64)
names = ['close'] + [f'ema:{i}' for i in range(2, 2 + n_cols)]
cols = [('float64', empty_f, None)] * len(names)
computed = [
    {
        'name': f'ema:{i}', 'valid_rows': 0, 'since': 0, 'first_present': None,
        'state': None, 'state_before_last': None, 'checkpoint': None,
        'lost': ('value', big),
    }
    for i in range(2, 2 + n_cols)
]
st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
    'names': names,
    'index': {'kind': 'range', 'name': None, 'start': 0, 'len': 0},
    'columns': cols, 'origin': 0, 'stale_by_write': False,
    'lead_rows': 0, 'lead': [], 'computed': computed, 'time_frame': None, 'window': None,
}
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
empty_f = np.array([], dtype=np.float64)
n_cols = 40
names = ['close'] + [f'ema:{i}' for i in range(2, 2 + n_cols)]
cols = [('float64', empty_f, None)] * len(names)
computed = [
    {
        'name': f'ema:{i}', 'valid_rows': 0, 'since': 0, 'first_present': None,
        'state': None, 'state_before_last': None, 'checkpoint': None,
        'lost': ('value', big),
    }
    for i in range(2, 2 + n_cols)
]
computed[-1]['valid_rows'] = 1  # exceeds height 0 on the final column
st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
    'names': names,
    'index': {'kind': 'range', 'name': None, 'start': 0, 'len': 0},
    'columns': cols, 'origin': 0, 'stale_by_write': False,
    'lead_rows': 0, 'lead': [], 'computed': computed, 'time_frame': None, 'window': None,
}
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
    scripts = {
        'state': """
z_f = np.broadcast_to(np.array([1.0], dtype=np.float64), (25_000_000,))
data_f = np.array([1.0, 2.0, 3.0], dtype=np.float64)
st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
    'names': ['close', 'ema:2'],
    'index': {'kind': 'range', 'name': None, 'start': 0, 'len': 3},
    'columns': [('float64', data_f, None), ('float64', data_f, None)],
    'origin': 0, 'stale_by_write': False, 'lead_rows': 0, 'lead': [],
    'computed': [{
        'name': 'ema:2', 'valid_rows': 3, 'since': 0, 'first_present': 1,
        'state': (2, z_f), 'state_before_last': None, 'checkpoint': None, 'lost': None,
    }],
    'time_frame': None, 'window': None,
}
run_expect(st, ValueError, '"state" of the cached column "ema:2"')
""",
        'state_before_last': """
df = volas.DataFrame({'close': [1.0, 2.0, 3.0, 4.0]})
df['ema:2']
st = dict(df.__reduce__()[1][0])
z_f = np.broadcast_to(np.array([1.0], dtype=np.float64), (25_000_000,))
st['computed'] = [dict(st['computed'][0], state_before_last=z_f)]
run_expect(st, ValueError, '"state_before_last" of the cached column "ema:2"')
""",
        'checkpoint_state': """
df = volas.DataFrame({'close': [1.0, 2.0, 3.0, 4.0]})
df['ema:2']
st = dict(df.__reduce__()[1][0])
z_f = np.broadcast_to(np.array([1.0], dtype=np.float64), (25_000_000,))
st['computed'] = [
    dict(st['computed'][0], checkpoint={'at': 2, 'state': z_f, 'raw_rows': 0, 'raw': []})
]
run_expect(st, ValueError, '"checkpoint.state" of the cached column "ema:2"')
""",
    }
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + scripts[field], cap_mib=140)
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
st = {{
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
    'names': [],
    'index': {{'kind': 'datetime', 'name': None, 'labels': z_i, 'tz': None}},
    'columns': [], 'origin': 0, 'stale_by_write': False,
    'lead_rows': 0, 'lead': [], 'computed': [], 'time_frame': None, 'window': None,
}}
run_expect(st, ValueError, {needle!r})
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=140)
    assert not killed, f'{case}: killed over RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{case}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'ValueError' in stdout, stdout
    assert peak < 140.0, f'{case}: peak RSS {peak:.1f} MiB exceeded guard'


@pytest.mark.parametrize('kind', ['swapped_float64', 'bool_values', 'bool_validity'])
def test_resized_array_refused_before_allocating_on_materialize(kind):
    scripts = {
        'swapped_float64': """
import collections.abc
arr = np.array([1.0, 2.0], dtype='>f8')
after_resize = [0.0]

class MutatingStrSeq(collections.abc.Sequence):
    def __init__(self):
        self._pass = 0
    def __len__(self): return 2
    def __getitem__(self, i):
        if i == 0:
            self._pass += 1
            if self._pass == 2:
                arr.resize(25_000_000, refcheck=False)
                after_resize[0] = peak_mib()
        return ('a', 'b')[i]

st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
    'names': ['s', 'x'],
    'index': {'kind': 'range', 'name': None, 'start': 0, 'len': 2},
    'columns': [('str', MutatingStrSeq(), None), ('float64', arr, None)],
    'origin': 0, 'stale_by_write': False, 'lead_rows': 0, 'lead': [], 'computed': [],
    'time_frame': None, 'window': None,
}
try:
    volas_rs._unpickle(st)
except ValueError as exc:
    assert 'state mutated while unpickling' in str(exc), str(exc)
    after = peak_mib()
    print(f'EXC=ValueError: {exc}')
    print(f'AFTER_RESIZE_MIB={after_resize[0]:.1f}')
    print(f'PEAK_MIB={after:.1f}')
    print(f'POST_RESIZE_DELTA_MIB={after - after_resize[0]:.1f}')
else:
    raise AssertionError('expected ValueError')
""",
        'bool_values': """
import collections.abc
arr = np.array([True, False], dtype=bool)
after_resize = [0.0]

class MutatingStrSeq(collections.abc.Sequence):
    def __init__(self):
        self._pass = 0
    def __len__(self): return 2
    def __getitem__(self, i):
        if i == 0:
            self._pass += 1
            if self._pass == 2:
                arr.resize(200_000_000, refcheck=False)
                after_resize[0] = peak_mib()
        return ('a', 'b')[i]

st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
    'names': ['s', 'b'],
    'index': {'kind': 'range', 'name': None, 'start': 0, 'len': 2},
    'columns': [('str', MutatingStrSeq(), None), ('bool', arr, None)],
    'origin': 0, 'stale_by_write': False, 'lead_rows': 0, 'lead': [], 'computed': [],
    'time_frame': None, 'window': None,
}
try:
    volas_rs._unpickle(st)
except ValueError as exc:
    assert 'state mutated while unpickling' in str(exc), str(exc)
    after = peak_mib()
    print(f'EXC=ValueError: {exc}')
    print(f'AFTER_RESIZE_MIB={after_resize[0]:.1f}')
    print(f'PEAK_MIB={after:.1f}')
    print(f'POST_RESIZE_DELTA_MIB={after - after_resize[0]:.1f}')
else:
    raise AssertionError('expected ValueError')
""",
        'bool_validity': """
import collections.abc
mask = np.array([True, True], dtype=bool)
after_resize = [0.0]

class MutatingStrSeq(collections.abc.Sequence):
    def __init__(self):
        self._pass = 0
    def __len__(self): return 2
    def __getitem__(self, i):
        if i == 0:
            self._pass += 1
            if self._pass == 2:
                mask.resize(200_000_000, refcheck=False)
                after_resize[0] = peak_mib()
        return ('a', 'b')[i]

st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
    'names': ['s', 'x'],
    'index': {'kind': 'range', 'name': None, 'start': 0, 'len': 2},
    'columns': [
        ('str', MutatingStrSeq(), None),
        ('int64', np.array([1, 2], dtype=np.int64), mask),
    ],
    'origin': 0, 'stale_by_write': False, 'lead_rows': 0, 'lead': [], 'computed': [],
    'time_frame': None, 'window': None,
}
try:
    volas_rs._unpickle(st)
except ValueError as exc:
    assert 'state mutated while unpickling' in str(exc), str(exc)
    after = peak_mib()
    print(f'EXC=ValueError: {exc}')
    print(f'AFTER_RESIZE_MIB={after_resize[0]:.1f}')
    print(f'PEAK_MIB={after:.1f}')
    print(f'POST_RESIZE_DELTA_MIB={after - after_resize[0]:.1f}')
else:
    raise AssertionError('expected ValueError')
""",
    }
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + scripts[kind], cap_mib=320)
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


def test_time_frame_toctou_str_column_pass2_mutation_rejected():
    main_ts = np.array([0, HOUR_NS], dtype=np.int64)
    open_ts = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)

    def mutate_open():
        open_ts[0] = 0
        open_ts[1] = DAY_NS

    state = {
        'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
        'names': ['s', 'close'],
        'index': {'kind': 'datetime', 'name': None, 'labels': main_ts, 'tz': 'UTC'},
        'columns': [
            ('str', _MutatingStrSeq(['a', 'b'], 2, mutate_open), None),
            ('float64', np.array([10.0, 20.0]), None),
        ],
        'origin': 0, 'stale_by_write': False, 'lead_rows': 0, 'lead': [], 'computed': [],
        'time_frame': {
            **_hourly_time_frame_state(),
            'open': {
                'names': ['s', 'close'],
                'index': {'kind': 'datetime', 'name': None, 'labels': open_ts, 'tz': 'UTC'},
                'columns': [('str', ['b', 'b'], None), ('float64', np.array([20.0, 21.0]), None)],
            },
        },
        'window': None,
    }
    with pytest.raises(ValueError, match='"open" holds other bars than the forming period'):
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
    error = '"open" holds other bars than the forming period' if mutate_open else 'not a period start'
    with pytest.raises(ValueError, match=error):
        volas_rs._unpickle(state)


def test_time_frame_toctou_open_str_column_mutation_rejected():
    # Phase-1 mutation during open's str-column scan changes open_ts before admit_open_timestamps.
    main_ts = np.array([0, HOUR_NS], dtype=np.int64)
    open_ts = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)

    def mutate_open():
        open_ts[0] = 2 * DAY_NS
        open_ts[1] = 2 * DAY_NS + 1

    state = {
        'format': 5, 'volas': volas.__version__, 'type': 'DataFrame',
        'names': ['s', 'close'],
        'index': {'kind': 'datetime', 'name': None, 'labels': main_ts, 'tz': 'UTC'},
        'columns': [
            ('str', ['a', 'b'], None),
            ('float64', np.array([10.0, 20.0]), None),
        ],
        'origin': 0, 'stale_by_write': False, 'lead_rows': 0, 'lead': [], 'computed': [],
        'time_frame': {
            **_hourly_time_frame_state(),
            'open': {
                'names': ['s', 'close'],
                'index': {'kind': 'datetime', 'name': None, 'labels': open_ts, 'tz': 'UTC'},
                'columns': [
                    ('str', _MutatingStrSeq(['b', 'b'], 1, mutate_open), None),
                    ('float64', np.array([20.0, 21.0]), None),
                ],
            },
        },
        'window': None,
    }
    with pytest.raises(ValueError, match='"open" holds other bars than the forming period'):
        volas_rs._unpickle(state)

    # A pass-2 mutation on open's str column runs after open.index is already materialized,
    # so the restored frame retains the validated forming-period timestamps.
    open_ts2 = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)

    def mutate_open2():
        open_ts2[0] = 2 * DAY_NS
        open_ts2[1] = 2 * DAY_NS + 1

    state2 = {
        **state,
        'time_frame': {
            **state['time_frame'],
            'open': {
                **state['time_frame']['open'],
                'index': {'kind': 'datetime', 'name': None, 'labels': open_ts2, 'tz': 'UTC'},
                'columns': [
                    ('str', _MutatingStrSeq(['b', 'b'], 2, mutate_open2), None),
                    ('float64', np.array([20.0, 21.0]), None),
                ],
            },
        },
    }
    restored = volas_rs._unpickle(state2)
    _, (st_after,) = restored.__reduce__()
    assert st_after['time_frame']['open']['index']['labels'].tolist() == [HOUR_NS, HOUR_NS + 1]

    # Resizing open_ts during open's Phase-1 column scan is caught by admit_open_timestamps.
    open_ts3 = np.array([HOUR_NS, HOUR_NS + 1], dtype=np.int64)
    state3 = {
        **state,
        'time_frame': {
            **state['time_frame'],
            'open': {
                **state['time_frame']['open'],
                'index': {'kind': 'datetime', 'name': None, 'labels': open_ts3, 'tz': 'UTC'},
                'columns': [
                    ('str', _MutatingStrSeq(['b', 'b'], 1, lambda: open_ts3.resize(1, refcheck=False)), None),
                    ('float64', np.array([20.0, 21.0]), None),
                ],
            },
        },
    }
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
st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame', 'names': [],
    'index': {'kind': 'int64', 'name': None, 'labels': arr},
    'columns': [], 'origin': 0, 'stale_by_write': False,
    'lead_rows': 0, 'lead': [], 'computed': [], 'time_frame': None, 'window': None,
}
run_expect(st, ValueError, 'duplicate labels')
""",
        'unpickle_strided_int64_index': """
arr = np.broadcast_to(np.array([1], dtype=np.int64), (25_000_000,))
st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame', 'names': [],
    'index': {'kind': 'int64', 'name': None, 'labels': arr},
    'columns': [], 'origin': 0, 'stale_by_write': False,
    'lead_rows': 0, 'lead': [], 'computed': [], 'time_frame': None, 'window': None,
}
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

st = {
    'format': 5, 'volas': volas.__version__, 'type': 'DataFrame', 'names': [],
    'index': {'kind': 'str', 'name': None, 'labels': RepeatingStrSeq()},
    'columns': [], 'origin': 0, 'stale_by_write': False,
    'lead_rows': 0, 'lead': [], 'computed': [], 'time_frame': None, 'window': None,
}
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
    for kind in ('column', 'dtype', 'shape', 'index', 'key', 'value', 'overflow', 'memory', 'parse'):
        c0 = dict(st['computed'][0], checkpoint=None, lost=(kind, f'lost-{kind}'))
        restored_lost = volas_rs._unpickle({**st, 'computed': [c0]})
        assert restored_lost.equals(df)
        _, (st2,) = restored_lost.__reduce__()
        assert st2['computed'][0]['lost'] == (kind, f'lost-{kind}')

    bad_lost = dict(st['computed'][0], checkpoint=None, lost=('bogus', 'nope'))
    with pytest.raises(ValueError, match='error kind'):
        volas_rs._unpickle({**st, 'computed': [bad_lost]})

    # Empty int64 index round-trips cleanly via zero-copy scan_order.
    empty_i64 = volas.DataFrame({'x': np.array([], dtype=np.float64)}, index=np.array([], dtype=np.int64))
    assert pickle.loads(pickle.dumps(empty_i64)).equals(empty_i64)

    # Legal byte-swapped chain state words and non-regular ordered/unordered int64 + str indexes.
    df_chain = volas.DataFrame({'close': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    df_chain['ema:2 - ema:3']
    st_chain = dict(df_chain.__reduce__()[1][0])
    cc = dict(st_chain['computed'][0])
    at, words = cc['state']
    cc['state'] = (at, words.astype('>f8'))
    cc['state_before_last'] = cc['state_before_last'].astype('>f8')
    assert volas_rs._unpickle({**st_chain, 'computed': [cc]}).equals(df_chain)

    for idx_labels in ([1, 2, 3], [3, 2, 1], [2, 0, 1]):
        df_i = volas.DataFrame({'x': [10.0, 20.0, 30.0]}, index=idx_labels)
        st_i = dict(df_i.__reduce__()[1][0])
        st_i['index'] = {**st_i['index'], 'labels': st_i['index']['labels'].astype('>i8')}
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
