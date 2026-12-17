"""Host-memory admission for declared shell extents during unpickling."""

import pytest

from test.test_pickle_budget import CHILD_PRELUDE, _run_under_rss_cap

# Unheld continuation lead_rows budget checks are pinned in crates/volas-directive/tests/restore_invariants_coordinates.rs.
DECLARED_SHELL_BUDGET_CASES = [
    (
        'huge_f64_column',
        """
from numpy.lib.stride_tricks import as_strided
df = volas.DataFrame({'close': [1.0]})
df['ema:5']
st = dict(df.__reduce__()[1][0])
huge = (1 << 53) - 10
st['columns'] = [('close', ('float64', as_strided(np.zeros(1, dtype=np.float64), (huge,), (0,)), None))]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': huge}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'huge_str_column',
        """
df = volas.DataFrame({'s': ['x']})
df['ema:5@(1)']
st = dict(df.__reduce__()[1][0])
big = 'x' * 4_000_000
n = host_bytes() // len(big) + 2
st['columns'] = [('s', ('str', [big] * n, None))]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': n}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'f64_column_over_host',
        """
from numpy.lib.stride_tricks import as_strided
df = volas.DataFrame({'close': [1.0]})
df['ema:5']
st = dict(df.__reduce__()[1][0])
over = host_bytes() // 8 + 2
st['columns'] = [('close', ('float64', as_strided(np.zeros(1, dtype=np.float64), (over,), (0,)), None))]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': over}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'zero_data_column_int64_index_over_host',
        """
from numpy.lib.stride_tricks import as_strided
df = volas.DataFrame({}, index=[0])
df['ema:5@(1)']
st = dict(df.__reduce__()[1][0])
over = host_bytes() // 8 + 2
st['columns'] = []
st['index'] = {'kind': 'int64', 'name': None, 'labels': as_strided(np.zeros(1, dtype=np.int64), (over,), (0,))}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'cross_channel_columns_plus_int64_index',
        """
from numpy.lib.stride_tricks import as_strided
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n = (host_bytes() * 3) // (5 * arr.nbytes) + 2
idx_n = (host_bytes() * 3) // (5 * 8) + 2
df = volas.DataFrame({'c0': [1.0]})
df['ema:5@(1)']
st = dict(df.__reduce__()[1][0])
st['columns'] = [(f'c{i}', ('float64', arr, None)) for i in range(n)]
st['index'] = {'kind': 'int64', 'name': None, 'labels': as_strided(np.zeros(1, dtype=np.int64), (idx_n,), (0,))}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'bool_column_over_host_without_computed',
        """
from numpy.lib.stride_tricks import as_strided
df = volas.DataFrame({'close': [True]})
st = dict(df.__reduce__()[1][0])
over = host_bytes() + 2
st['columns'] = [('close', ('bool', as_strided(np.zeros(1, dtype=bool), (over,), (0,)), None))]
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': over}
run_expect(st, MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'declared_rows_past_max_rows',
        """
df = volas.DataFrame({'close': [1.0]})
st = dict(df.__reduce__()[1][0])
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': 1 << 60}
run_expect(st, ValueError, 'a frame holds at most')
""",
    ),
]


@pytest.mark.parametrize(
    ('case', 'script'),
    DECLARED_SHELL_BUDGET_CASES,
    ids=[c[0] for c in DECLARED_SHELL_BUDGET_CASES],
)
def test_declared_shell_rows_over_budget_refuses_at_unpickle(case, script):
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=220)
    assert not killed, f'{case}: killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{case}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'EXC=' in stdout, stdout
    assert peak < 220.0, f'{case}: peak RSS {peak:.1f} MiB exceeded guard'
