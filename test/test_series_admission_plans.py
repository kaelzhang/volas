"""An admitted Series operation or export plans what it really holds.

For each case the plan is read from the operation's own refusal on a past-host
float64 Series (``HOST_BYTES // 8 + 1`` rows borrowing a read-only anonymous
mapping), divided by its rows, and scaled to ``ROWS``. The same operation on a
``ROWS``-row Series then runs in a fresh process, and the most memory it holds at
once is compared with the plan (``within_plan``): never more than 1% past it,
and the plan never more than 10% past the peak. The peak is the process's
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
# place (no temporary array raises the peak before the measured operation). The
# "nan float" input has every seventh value missing; its plan is read from the
# same past-host mapping as the "float" one. (An Arrow validity bitmap cannot be
# past the host without reading it: its plan is checked in the volas-core
# admission tests, on both masked and unmasked fixtures.)
INPUTS = {
    "float": ("pa.float64()", "vals = np.arange(N, dtype=np.float64); vals *= 0.5"),
    "nan float": ("pa.float64()", "vals = np.arange(N, dtype=np.float64); vals *= 0.5; vals[3::7] = np.nan"),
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
    # an input with missing values
    ("nan float", "s // 3"),
    ("nan float", "s * 2"),
    ("nan float", "s + s"),
    ("nan float", "s.astype('datetime64[ns]')"),
    ("nan float", "volas.to_datetime(s, unit='s')"),
    ("nan float", "s.to_list()"),
]


def within_plan(peak: float, plan: float) -> bool:
    """The coordinator's plan precision: peak <= plan * 1.01 and plan <= peak * 1.10."""
    return peak <= plan * 1.01 and plan <= peak * 1.10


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


def _input_setup(kind: str) -> str:
    """One line building the ROWS-row Series of an ``INPUTS`` kind in place."""
    arrow_type, values = INPUTS[kind]
    return (
        f"N = {ROWS}; {values}; "
        f"s = volas.Series.from_arrow(pa.Array.from_buffers({arrow_type}, N, [None, pa.py_buffer(vals)]), copy=False)"
    )


def _peak_bytes(kind: str, operation: str) -> int:
    out = _run(PEAK + textwrap.dedent(f"""
        import gc, numpy as np, pyarrow as pa, volas
        {_input_setup(kind)}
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
    assert within_plan(peak, plan), (operation, plan, peak, peak / plan)


# The object exports and the statement each runs. Their plan is the one each
# admits (``Series._export_plan``); their peak is measured on a real export, so
# the plan is checked against what the running allocator really takes, never
# against a second model of it.
OBJECT_EXPORTS = {
    "to_list": "s.to_list()",
    "items": "s.items()",
    "to_dict": "s.to_dict()",
    "to_numpy": "s.to_numpy()",
}


def _dict_within_plan(peak: float, plan: float) -> bool:
    """A dict export's plan holds every table it replaced, which the allocator
    may or may not keep resident (macOS returns a freed medium block to the
    system only now and then): only the upper bound applies, a documented
    over-pricing."""
    return peak <= plan * 1.01


def _export_plan_and_peak(setup: str, export: str) -> tuple[int, int]:
    """The plan ``export`` admits and the most it holds at once, on the Series
    ``setup`` (one line) builds."""
    out = _run(PEAK + textwrap.dedent(f"""
        import gc, numpy as np, pyarrow as pa, volas
        {setup}
        plan = s._export_plan({export!r})
        s.iloc[0:2].to_list()
        gc.collect()
        gc.disable()
        base, _ = footprint()
        out = {OBJECT_EXPORTS[export]}
        print(plan, footprint()[1] - base)
    """))
    plan, peak = out.split()
    return int(plan), int(peak)


@pytest.fixture(scope="module")
def arrow_column(tmp_path_factory):
    """``make(name, rows, cell)``: one line borrowing a column of ``rows`` cells
    (``cell`` is an expression of the row ``i``) from an Arrow IPC file written
    by another process, so building the values never raises the measured peak."""
    files = {}

    def make(name: str, rows: int, cell: str) -> str:
        if name not in files:
            path = tmp_path_factory.mktemp("columns") / f"{len(files)}.arrow"
            _run(textwrap.dedent(f"""
                import pyarrow as pa
                table = pa.table({{"x": pa.array([{cell} for i in range({rows})])}})
                with pa.OSFile({str(path)!r}, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)
            """))
            files[name] = path
        return (
            f"s = volas.Series.from_arrow(pa.ipc.open_file(pa.memory_map({str(files[name])!r}))"
            ".read_all().column('x').combine_chunks(), copy=False)"
        )

    return make


# Text lengths across the allocator's regimes: pymalloc's classes (to its 512-byte
# threshold), the system allocator's fine quantum past it, its coarse one from
# about 1 KiB (where a 1041-byte object takes a 1536-byte block) and large blocks.
STR_LENGTHS = [40, 450, 500, 600, 1000, 1100, 1250, 1500, 2000, 5000, 20000]


@pytest.mark.parametrize("export", OBJECT_EXPORTS)
@pytest.mark.parametrize("length", STR_LENGTHS)
def test_a_text_export_plans_the_allocators_blocks(arrow_column, length, export):
    rows = min(200_000, 60_000_000 // length)
    setup = arrow_column(f"text {length}", rows, f"'%0{length}d' % i")
    plan, peak = _export_plan_and_peak(setup, export)
    assert _dict_within_plan(peak, plan) if export == "to_dict" else within_plan(peak, plan), (
        length, export, plan, peak, peak / plan,
    )


# Columns of mixed boxed values (the source of a list), repeated to ROWS cells:
# text of every width (shared singletons included), ints of one to three digits
# beside cached small ones, and floats.
MIXED = {
    "text": repr(["ab", "x" * 23, "abcdefg", "\xe9a", "\u4e2d\u6587", "\U0001f600\U0001f600", "a", "", "\xe9", "z" * 600]),
    "int": repr([257, -6, 2**30 - 1, 2**30, 2**60 - 1, 2**60, -(2**63), 2**63 - 1, 0, -5]),
    "float": "[0.5, -1e300, float('inf')]",
}


@pytest.mark.parametrize("export", ["to_list", "items"])
@pytest.mark.parametrize("column", MIXED)
def test_a_mixed_object_export_plans_its_peak(arrow_column, column, export):
    values = MIXED[column]
    setup = arrow_column(f"mixed {column}", ROWS, f"{values}[i % len({values})]")
    plan, peak = _export_plan_and_peak(setup, export)
    assert within_plan(peak, plan), (column, export, plan, peak, peak / plan)


@pytest.mark.parametrize("kind", ["big int", "datetime"])
def test_an_object_export_plans_each_boxed_value(kind):
    # An int of three 30-bit digits (from 2**60) and a Timestamp beside a list pointer.
    plan, peak = _export_plan_and_peak(_input_setup(kind), "to_list")
    assert within_plan(peak, plan), (kind, plan, peak, peak / plan)


def test_to_dict_plans_its_table_growth():
    # A float cell and an int label per entry, in a table grown by doubling: the
    # past-host export is refused, and a real one never passes its plan.
    assert _planned_bytes_per_row("float", "s.to_dict()") > 0
    plan, peak = _export_plan_and_peak(_input_setup("float"), "to_dict")
    assert _dict_within_plan(peak, plan), (plan, peak, peak / plan)
