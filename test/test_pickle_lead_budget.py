"""Host-memory admission for unheld continuation lead rows during unpickling."""

import pytest

from test.test_pickle_budget import CHILD_PRELUDE, _run_under_rss_cap

UNHELD_LEAD_CASES = [
    (
        'unheld_f64_lead_huge',
        """
df = volas.DataFrame({'close': [1.0]})
df['ema:5']
st = dict(df.__reduce__()[1][0])
huge = (1 << 53) - 10
st['origin'] = huge
st['lead_rows'] = huge
st['lead'] = []
st['computed'] = [dict(
    st['computed'][0], valid_rows=0, since=0, first_present=None,
    state=None, state_before_last=None, checkpoint=None, lost=None,
)]
run_expect(cover_source(st), MemoryError, 'physical memory')
""",
    ),
    (
        'unheld_str_lead_huge',
        """
df = volas.DataFrame({'s': ['x']})
df['ema:5@(1)']
st = dict(df.__reduce__()[1][0])
huge = (1 << 53) - 10
st['origin'] = huge
st['lead_rows'] = huge
st['lead'] = []
st['computed'] = [dict(
    st['computed'][0], valid_rows=1, since=0, first_present=None,
    state=None, state_before_last=None, checkpoint=None, lost=None,
)]
run_expect(cover_source(st), MemoryError, 'physical memory')
""",
    ),
    (
        'unheld_f64_lead_over_host',
        """
df = volas.DataFrame({'close': [1.0]})
df['ema:5']
st = dict(df.__reduce__()[1][0])
over = host_bytes() // 8 + 2
st['origin'] = over
st['lead_rows'] = over
st['lead'] = []
st['computed'] = [dict(
    st['computed'][0], valid_rows=0, since=0, first_present=None,
    state=None, state_before_last=None, checkpoint=None, lost=None,
)]
run_expect(cover_source(st), MemoryError, 'physical memory')
""",
    ),
    (
        'zero_data_column_lead_over_host',
        """
df = volas.DataFrame({}, index=[0])
df['ema:5@(1)']
st = dict(df.__reduce__()[1][0])
over = host_bytes() // 8 + 2
st['origin'] = over
st['lead_rows'] = over
st['lead'] = []
st['computed'] = [dict(
    st['computed'][0], valid_rows=0, since=0, first_present=None,
    state=None, state_before_last=None, checkpoint=None, lost=None,
)]
run_expect(cover_source(st), MemoryError, 'physical memory')
""",
    ),
    (
        'cross_channel_columns_plus_unheld_lead',
        """
arr = np.zeros(4_000_000, dtype=np.float64)  # 32 MB
n = (host_bytes() * 3) // (5 * arr.nbytes) + 2
df = volas.DataFrame({'c0': [1.0]})
df['ema:5@(1)']
st = dict(df.__reduce__()[1][0])
st['names'] = [f'c{i}' for i in range(n)] + ['ema:5@(1)']
st['columns'] = [('float64', arr, None)] * (n + 1)
st['index'] = {'kind': 'range', 'name': None, 'start': 0, 'len': len(arr)}
st['origin'] = len(arr)
st['lead_rows'] = len(arr)
st['lead'] = []
st['computed'] = [dict(
    st['computed'][0], valid_rows=0, since=0, first_present=None,
    state=None, state_before_last=None, checkpoint=None, lost=None,
)]
run_expect(cover_source(st), MemoryError, 'physical memory', roundtrip=False)
""",
    ),
    (
        'unheld_lead_without_computed_over_host',
        """
df = volas.DataFrame({'close': [1.0]})
st = dict(df.__reduce__()[1][0])
over = 1 << 60
st['origin'] = over
st['lead_rows'] = over
st['lead'] = []
run_expect(cover_source(st), MemoryError, 'physical memory')
""",
    ),
    (
        'held_lead_rows_past_max_rows',
        """
df = volas.DataFrame({'close': [1.0]})
st = dict(df.__reduce__()[1][0])
over = 1 << 60
st['origin'] = over
st['lead_rows'] = over
st['lead'] = [('close', ('float64', np.array([1.0]), None))]
run_expect(cover_source(st), ValueError, 'a frame holds at most')
""",
    ),
]


@pytest.mark.parametrize(
    ('case', 'script'),
    UNHELD_LEAD_CASES,
    ids=[c[0] for c in UNHELD_LEAD_CASES],
)
def test_unheld_lead_rows_over_budget_refuses_at_unpickle(case, script):
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(CHILD_PRELUDE + script, cap_mib=220)
    assert not killed, f'{case}: killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'{case}: rc={rc}, stdout={stdout!r}, stderr={stderr[-400:]!r}'
    assert 'EXC=' in stdout, stdout
    assert peak < 220.0, f'{case}: peak RSS {peak:.1f} MiB exceeded guard'
