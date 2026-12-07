"""An admitted Series operation or export plans what it really holds.

For each case the plan is read from the operation's own refusal on a past-host
float64 Series (``HOST_BYTES // 8 + 1`` rows borrowing a read-only anonymous
mapping), divided by its rows, and scaled to ``ROWS``. The same operation on a
``ROWS``-row Series then runs in a fresh process, and the most memory it holds at
once is compared with the plan: within 10% either way. The peak is the process's
lifetime maximum physical footprint on macOS (the kernel's own memory-pressure
count, which includes compressed pages) and its maximum resident set elsewhere.
"""

import re
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs an anonymous read-only mmap")

ROWS = 2_000_000

PEAK = """
import ctypes, os, resource, sys

class _Usage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(36)]

def footprint():
    # (current, lifetime maximum) physical footprint, or the resident maximum twice.
    if sys.platform == "darwin":
        usage = _Usage()
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        assert lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)) == 0
        return usage.f7, usage.f28  # ri_phys_footprint, ri_lifetime_max_phys_footprint
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return peak, peak
"""

# The arrow type of each input and the statements that build its ROWS values in
# place (no temporary array raises the peak before the measured operation).
INPUTS = {
    "float": ("pa.float64()", "vals = np.arange(N, dtype=np.float64); vals *= 0.5"),
    "int": ("pa.int64()", "vals = np.arange(N, dtype=np.int64)"),
    "big int": ("pa.int64()", "vals = np.arange(N, dtype=np.int64); vals += 1 << 61"),
    "datetime": ("pa.timestamp('ns')", "vals = np.arange(N, dtype=np.int64); vals *= 1_000_000_007"),
}

# (input kind, operation) — the row-sized Series operations and 1-D exports the
# host admission covers whose plan does not scan the values (a past-host scan
# would take minutes) and whose output passes the host at 8 bytes a row; the
# value-priced object exports are checked below. Narrower outputs (masks,
# float32) are checked against their plan in the volas-core admission tests.
CASES = [
    ("float", "s * 2"),
    ("float", "2 - s"),
    ("float", "s + s"),
    ("float", "s // 2"),
    ("float", "s / s"),
    ("float", "-s"),
    ("float", "s.abs()"),
    ("float", "s.round()"),
    ("float", "s.clip(0, 1)"),
    ("float", "s.shift(1)"),
    ("float", "s.diff()"),
    ("float", "s.cumsum()"),
    ("float", "s.cummax()"),
    ("float", "s.rank()"),
    ("float", "s.rolling(3).mean()"),
    ("float", "s.rolling(3, center=True).mean()"),
    ("float", "s.rolling(4, center=True).count()"),
    ("float", "s.rolling(3, center=True).nunique()"),
    ("float", "s.rolling(3).cov(s)"),
    ("float", "s.rolling(3, center=True).corr(s)"),
    ("float", "s.expanding().sum()"),
    ("float", "s.ewm(span=3).mean()"),
    ("float", "s.interpolate()"),
    ("float", "s.astype('int64')"),
    ("float", "s.astype('datetime64[ns]')"),
    ("int", "s.astype('float64')"),
    ("int", "s // 3"),
    ("datetime", "s.astype('int64')"),
    ("float", "s.to_numpy()"),
    ("float", "np.asarray(s)"),
    ("float", "s.__dlpack__()"),
    ("float", "s.to_list()"),
    ("float", "s.items()"),
]


def _run(code: str) -> str:
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def _planned_bytes_per_row(kind: str, operation: str) -> float:
    arrow_type, _ = INPUTS[kind]
    out = _run(textwrap.dedent(f"""
        import mmap, os, numpy as np, pyarrow as pa, volas
        host = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        rows = host // 8 + 1
        mapping = mmap.mmap(-1, rows * 8, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
        s = volas.Series.from_arrow(pa.Array.from_buffers({arrow_type}, rows, [None, pa.py_buffer(mapping)]), copy=False)
        try:
            {operation}
        except MemoryError as error:
            print(rows, error)
        else:
            raise AssertionError("expected host admission")
    """))
    rows, message = out.split(" ", 1)
    planned = re.search(r": (\d+) bytes exceed the host's physical memory", message)
    assert planned, message
    return int(planned.group(1)) / int(rows)


def _peak_bytes(kind: str, operation: str) -> int:
    arrow_type, values = INPUTS[kind]
    out = _run(PEAK + textwrap.dedent(f"""
        import gc, numpy as np, pyarrow as pa, volas
        N = {ROWS}
        {values}
        s = volas.Series.from_arrow(pa.Array.from_buffers({arrow_type}, N, [None, pa.py_buffer(vals)]), copy=False)
        s.iloc[0:2].to_list()
        gc.collect()
        gc.disable()
        base, _ = footprint()
        out = {operation}
        print(footprint()[1] - base)
    """))
    return int(out)


@pytest.mark.parametrize(("kind", "operation"), CASES)
def test_an_admitted_series_operation_plans_its_peak(kind, operation):
    plan = _planned_bytes_per_row(kind, operation) * ROWS
    peak = _peak_bytes(kind, operation)
    assert peak <= plan * 1.10 and plan <= peak * 1.10, (operation, plan, peak, peak / plan)


def _dict_table(log2: int, entry: int) -> int:
    """CPython's dict table: a 32-byte header, an index per slot, an entry per usable slot."""
    index = 1 if log2 < 8 else 2 if log2 < 16 else 4 if log2 < 32 else 8
    return 32 + (1 << log2) * index + entry * ((2 << log2) // 3)


def _dict_plan(rows: int, objects: int, entry: int = 24) -> int:
    """Every object, the final table and every replaced one (see ``dict_peak``)."""
    log2, replaced = 3, 0
    while rows > (2 << log2) // 3:
        replaced += _dict_table(log2, entry)
        log2 = ((((2 << log2) // 3 * 3) | 8) - 1 | 7).bit_length()
    return objects + _dict_table(log2, entry) + replaced


def test_to_dict_plans_its_table_growth():
    # A float cell and an int label are 32-byte objects each (the cached small
    # ints aside): the refusal on the past-host Series is that layout exactly,
    # and the same layout at ROWS is the peak of a real export.
    rows_past = int(_run(textwrap.dedent("""
        import os
        print((os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) // 8 + 1)
    """)))
    labels = lambda rows: 32 * max(rows - 257, 0)
    planned_past = _planned_bytes_per_row("float", "s.to_dict()") * rows_past
    assert planned_past == pytest.approx(_dict_plan(rows_past, 32 * rows_past + labels(rows_past)), rel=1e-9)
    plan = _dict_plan(ROWS, 32 * ROWS + labels(ROWS))
    peak = _peak_bytes("float", "s.to_dict()")
    assert peak <= plan * 1.10 and plan <= peak * 1.10, (plan, peak, peak / plan)


def test_object_exports_price_each_value_by_its_size_class():
    # An int of three 30-bit digits (from 2**60) is a 48-byte object; a
    # Timestamp is its type's basic size and GC header in a 16-byte class.
    big = _peak_bytes("big int", "s.to_list()")
    assert big <= ROWS * 56 * 1.10 and ROWS * 56 <= big * 1.10, big / ROWS
    timestamp = int(_run(textwrap.dedent("""
        import numpy as np, pyarrow as pa, volas
        t = type(volas.Series.from_arrow(pa.array(np.array([0], dtype="datetime64[ns]"))).to_list()[0])
        gc = 16 if t.__flags__ & (1 << 14) else 0
        print(-(-(t.__basicsize__ + gc) // 16) * 16)
    """)))
    stamps = _peak_bytes("datetime", "s.to_list()")
    plan = ROWS * (timestamp + 8)
    assert stamps <= plan * 1.10 and plan <= stamps * 1.10, (stamps / ROWS, timestamp)
