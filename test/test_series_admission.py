"""Series operations and 1-D Series exports admit their output before allocating it.

Each case builds one float64 Series of ``HOST_BYTES // 8 + 1`` rows that borrows
an anonymous read-only mapping (no page is ever touched), so every row-sized
output of the operation is eight bytes past the host's physical memory. An
operation that prices its output refuses it with ``MemoryError`` before
allocating; one that does not starts allocating and is killed by the RSS guard.
"""

import sys

import pytest

from test.test_string_materialization_admission import RSS_LIMIT_BYTES, _run_guarded

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs an anonymous read-only mmap")

PAST_HOST_SERIES = """
    import mmap
    import signal
    import pyarrow as pa

    rows = HOST_BYTES // 8 + 1
    mapping = mmap.mmap(-1, rows * 8, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
    values = pa.Array.from_buffers(pa.float64(), rows, [None, pa.py_buffer(mapping)])
    s = volas.Series.from_arrow(values, copy=False)
    df = volas.DataFrame({"close": s})
"""

REFUSED = [
    "s * 2",
    "s / 2",
    "s // 2",
    "2 - s",
    "s + s",
    "s - s",
    "s / s",
    "s // s",
    "-s",
    "s.abs()",
    "s.round()",
    "s.clip(0, 1)",
    "s.shift(1)",
    "s.diff()",
    "s.cumsum()",
    "s.cummax()",
    "s.cummin()",
    "s.cumprod()",
    "s.rank()",
    "s.rolling(3).mean()",
    "s.rolling(3, center=True).mean()",
    "s.expanding().sum()",
    "s.ewm(span=3).mean()",
    "df['close'] * 2",
    "s.to_numpy()",
    "np.asarray(s)",
    "df['close'].to_numpy()",
    "s.__dlpack__()",
    "s.__dlpack__(max_version=(1, 0), copy=True)",
    "s.to_list()",
    "s.items()",
    "s.to_dict()",
    "s.astype('int64')",
    "volas.to_datetime(s)",
    "volas.to_datetime(s, unit='s')",
    "df.astype({'close': 'int64'})",
    "volas.DataFrame({'close': s}, dtype='int64')",
]


@pytest.mark.parametrize("operation", REFUSED)
def test_series_operation_past_host_memory_is_refused_before_allocating(operation):
    rc, stdout, stderr, peak, killed = _run_guarded(PAST_HOST_SERIES + f"""
    signal.setitimer(signal.ITIMER_VIRTUAL, 0.5)
    try:
        {operation}
    except MemoryError as error:
        assert "physical memory" in str(error), str(error)
    else:
        raise AssertionError("expected host admission")
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
""")
    assert not killed and rc == 0, (operation, rc, stdout, stderr, peak)
    assert peak < RSS_LIMIT_BYTES


def test_float_astype_datetime_refuses_the_source_dtype_before_allocating():
    rc, stdout, stderr, peak, killed = _run_guarded(PAST_HOST_SERIES + """
    signal.setitimer(signal.ITIMER_VIRTUAL, 0.5)
    try:
        s.astype('datetime64[ns]')
    except TypeError as error:
        assert 'epoch timestamp (need int64)' in str(error), str(error)
    else:
        raise AssertionError('expected the float source dtype to be refused')
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
""")
    assert not killed and rc == 0, (rc, stdout, stderr, peak)
    assert peak < RSS_LIMIT_BYTES


@pytest.mark.parametrize(
    "operation",
    ["s.__dlpack__(max_version=(1, 0))", "np.from_dlpack(s)", "s.copy()"],
)
def test_borrowing_series_exports_past_host_memory_stay_zero_copy(operation):
    rc, stdout, stderr, peak, killed = _run_guarded(PAST_HOST_SERIES + f"""
    signal.setitimer(signal.ITIMER_VIRTUAL, 0.5)
    try:
        out = {operation}
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
    assert out is not None
""")
    assert not killed and rc == 0, (operation, rc, stdout, stderr, peak)
    assert peak < RSS_LIMIT_BYTES
