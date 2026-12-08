"""A request that cannot hold its output refuses before reading borrowed values."""

import pytest

from test.host_cap import run_capped


@pytest.mark.parametrize("operation", [
    "s.rolling(3).mean()", "s.rolling(4, center=True).mean()",
    "s.rolling(3).cov(s)", "s.expanding().sum()", "s.astype('int64')",
])
def test_borrowed_values_are_unread_when_output_cannot_fit(operation, host_cap_library):
    dtype = "pa.timestamp('ns')" if "astype" in operation else "pa.float64()"
    code, stdout, stderr, _, killed = run_capped(f"""
        import ctypes
        import mmap
        import resource

        import pyarrow as pa

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        rows = cap // 8 + 1
        memory = mmap.mmap(-1, rows * 8)
        address = ctypes.addressof(ctypes.c_char.from_buffer(memory))
        values = pa.Array.from_buffers({dtype}, rows, [None, pa.py_buffer(memory)])
        s = volas.Series.from_arrow(values, copy=False)
        protect = ctypes.CDLL(None, use_errno=True).mprotect
        protect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        assert protect(address, rows * 8, 0) == 0, ctypes.get_errno()
        try:
            {operation}
        except MemoryError as error:
            assert "physical memory" in str(error), error
            print("refused before reading")
        finally:
            assert protect(address, rows * 8, 3) == 0, ctypes.get_errno()
    """, host_cap_library, pages=8)
    assert code == 0 and not killed, (code, stdout, stderr)
    assert stdout.splitlines()[0] == "refused before reading"
