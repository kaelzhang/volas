"""An admitted Series operation or export plans what it really holds.

For each case the plan is read from the operation's own refusal on a past-host
float64 Series (``HOST_BYTES // 8 + 1`` rows borrowing a read-only anonymous
mapping), divided by its rows, and scaled to ``ROWS``. The same operation on a
``ROWS``-row Series then runs in a fresh process, and the most memory it holds at
once is compared with the plan (``within_plan``): never more than 1% past it,
and the plan never more than 10% past the peak. The peak is the rise of the
process's interval peak above its baseline (``test.export_peak_measurement``):
on macOS the kernel's interval maximum of the physical footprint (its own
memory-pressure count, which includes compressed pages), on Linux ``VmHWM``
after its reset. Every input lives in anonymous memory the child owns.
"""

import json
import re
import sys
import textwrap

import pytest

from .export_peak_measurement import required_interval_peak, run_child, run_measuring_child
from .test_string_materialization_admission import _run_guarded

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs an anonymous read-only mmap")

ROWS = 2_000_000

# The arrow type of each input and the statements that build its ROWS values in
# place (no temporary array raises the peak before the measured operation). The
# "nan float" input has every seventh value missing; its plan is read from the
# same past-host mapping as the "float" one. (An Arrow validity bitmap cannot be
# past the host without reading it: its plan is checked in the volas-core
# admission tests, on both masked and unmasked fixtures.)
INPUTS = {
    "float": ("pa.float64()", "vals = np.arange(N, dtype=np.float64); vals *= 0.5"),
    "whole float": ("pa.float64()", "vals = np.arange(N, dtype=np.float64)"),
    "nan float": ("pa.float64()", "vals = np.arange(N, dtype=np.float64); vals *= 0.5; vals[3::7] = np.nan"),
    "int": ("pa.int64()", "vals = np.arange(N, dtype=np.int64)"),
    "two-digit int": ("pa.int64()", "vals = np.arange(N, dtype=np.int64); vals += 1 << 30"),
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
    ("whole float", "s.astype('int64')"),
    ("float", "volas.to_datetime(s, unit='ns')"),
    ("int", "s.astype('float64')"),
    ("int", "s // 3"),
    ("float", "s.to_numpy()"),
    ("float", "np.asarray(s)"),
    ("float", "s.__dlpack__()"),
    ("float", "s.to_list()"),
    ("float", "s.items()"),
    # an input with missing values
    ("nan float", "s // 3"),
    ("nan float", "s * 2"),
    ("nan float", "s + s"),
    ("nan float", "volas.to_datetime(s, unit='ns', errors='coerce')"),
    ("nan float", "volas.to_datetime(s, unit='s', errors='coerce')"),
    ("nan float", "s.to_list()"),
]


def within_plan(peak: float, plan: float) -> bool:
    """The coordinator's plan precision: peak <= plan * 1.01 and plan <= peak * 1.10."""
    return peak <= plan * 1.01 and plan <= peak * 1.10


def _planned_bytes_per_row(kind: str, operation: str) -> float:
    arrow_type, _ = INPUTS[kind]
    body = textwrap.dedent(f"""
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
    """)
    code, stdout, stderr, peak, killed = _run_guarded(body)
    assert code == 0 and not killed, (kind, operation, code, stdout, stderr, peak)
    out = stdout.splitlines()[0]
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
    out = run_measuring_child(textwrap.dedent(f"""
        import gc, json, numpy as np, pyarrow as pa, volas
        {_input_setup(kind)}
        s.iloc[0:2].to_list()
        gc.collect()
        gc.disable()
        with measure_interval() as measurement:
            out = {operation}
        print(json.dumps(measurement))
    """))
    return required_interval_peak(json.loads(out.splitlines()[-1]))


@pytest.mark.parametrize(("kind", "operation"), CASES)
def test_an_admitted_series_operation_plans_its_peak(kind, operation):
    plan = _planned_bytes_per_row(kind, operation) * ROWS
    peak = _peak_bytes(kind, operation)
    assert within_plan(peak, plan), (operation, plan, peak, peak / plan)


def test_datetime_cast_to_i64_checks_width_before_sharing_arrow_storage(host_cap_library):
    from test.host_cap import run_capped

    code, stdout, stderr, peak, killed = run_capped("""
        import mmap
        import pyarrow as pa

        oversized_rows = cap // 8 + 1
        mapping = mmap.mmap(-1, oversized_rows * 8, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
        buffer = pa.py_buffer(mapping)
        dates = pa.Array.from_buffers(pa.timestamp('ns'), oversized_rows, [None, buffer])
        try:
            volas.Series.from_arrow(dates, copy=False).astype('int64')
        except MemoryError as exc:
            assert 'physical memory' in str(exc), str(exc)
        else:
            raise AssertionError('expected an over-budget I64 cast to be refused')

        rows = cap // 8
        dates = dates.slice(0, rows)
        cast = volas.Series.from_arrow(dates, copy=False).astype('int64').to_arrow()
        assert len(cast) == rows and cast.type == pa.int64()
        assert cast.buffers()[1].address == buffer.address
    """, host_cap_library, pages=8192)
    assert code == 0 and not killed, (code, stdout, stderr, peak)


# The object exports: the object that runs each (the Series ``s`` or the frame
# ``df``), the name its ``_export_plan`` gives the plan, and the statement. Their
# plan is the one each admits; their peak is measured on a real export, so the
# plan is checked against what the running allocator really takes, never against
# a second model of it.
OBJECT_EXPORTS = {
    "to_list": ("s", "to_list", "s.to_list()"),
    "items": ("s", "items", "s.items()"),
    "to_dict": ("s", "to_dict", "s.to_dict()"),
    "to_numpy": ("s", "to_numpy", "s.to_numpy()"),
    "to_numpy_object": ("s", "to_numpy_object", "s.to_numpy(dtype='object')"),
    "frame to_numpy": ("df", "to_numpy", "df.to_numpy()"),
    "frame to_numpy_object": ("df", "to_numpy_object", "df.to_numpy(dtype='object')"),
}


def _dict_within_plan(peak: float, plan: float) -> bool:
    """A dict export's plan holds every table it replaced, which the allocator
    may or may not keep resident (macOS returns a freed medium block to the
    system only now and then): only the upper bound applies, a documented
    over-pricing."""
    return peak <= plan * 1.01


def _export_plan_and_peak(
    setup: str, export: str, flags: tuple[str, ...] = (), env: dict[str, str] | None = None,
) -> tuple[int, int]:
    """The plan ``export`` admits and the most it holds at once, on the Series
    or frame ``setup`` (one line) builds, in an interpreter started with
    ``flags`` and ``env``."""
    owner, name, statement = OBJECT_EXPORTS[export]
    out = run_measuring_child(textwrap.dedent(f"""
        import gc, json, numpy as np, pyarrow as pa, volas
        {setup}
        plan = {owner}._export_plan({name!r})
        s.iloc[0:2].to_list()
        gc.collect()
        gc.disable()
        with measure_interval() as measurement:
            out = {statement}
        print(json.dumps({{"plan": plan, **measurement}}))
    """), flags, env)
    result = json.loads(out.splitlines()[-1])
    return result["plan"], required_interval_peak(result)


@pytest.fixture(scope="module")
def arrow_column(tmp_path_factory):
    """``make(name, rows, cell)``: one line copying a column of ``rows`` cells
    (``cell`` is an expression of the row ``i``) from an Arrow IPC file written
    by another process into memory the child owns, the mapped file released, so
    building the values never raises the measured peak."""
    files = {}

    def make(name: str, rows: int, cell: str) -> str:
        if name not in files:
            path = tmp_path_factory.mktemp("columns") / f"{len(files)}.arrow"
            run_child(textwrap.dedent(f"""
                import pyarrow as pa
                table = pa.table({{"x": pa.array([{cell} for i in range({rows})])}})
                with pa.OSFile({str(path)!r}, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)
            """))
            files[name] = path
        return (
            f"s = volas.Series.from_arrow(pa.ipc.open_file(pa.memory_map({str(files[name])!r}))"
            ".read_all().column('x').combine_chunks(), copy=True)"
        )

    return make


# Text lengths across the allocator's regimes: pymalloc's classes (to its 512-byte
# threshold), the system allocator's fine quantum past it, its coarse one from
# about 1 KiB (where a 1041-byte object takes a 1536-byte block) and large blocks.
STR_LENGTHS = [40, 450, 500, 600, 1000, 1100, 1250, 1500, 2000, 5000, 20000]


@pytest.mark.parametrize("export", ["to_list", "items", "to_dict", "to_numpy", "to_numpy_object"])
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


@pytest.mark.parametrize("kind", ["float", "int", "big int", "datetime"])
def test_an_object_numpy_export_plans_each_boxed_value(kind):
    # An object array holds a pointer to each boxed value: the values are priced
    # beside the pointers (a 1000-character text column is checked with the text
    # lengths above).
    plan, peak = _export_plan_and_peak(_input_setup(kind), "to_numpy_object")
    assert within_plan(peak, plan), (kind, plan, peak, peak / plan)


@pytest.mark.parametrize("export", ["frame to_numpy", "frame to_numpy_object"])
def test_a_mixed_frame_object_export_plans_its_peak(arrow_column, export):
    # A float, an int and a text column: the default export of a mixed frame and
    # its explicit object export box every cell.
    setup = "; ".join([
        arrow_column("frame text", ROWS, "'%040d' % i"), "t = s",
        _input_setup("int"), "i = s",
        _input_setup("float"),
        "df = volas.DataFrame({'f': s, 'i': i, 't': t})",
    ])
    plan, peak = _export_plan_and_peak(setup, export)
    assert within_plan(peak, plan), (export, plan, peak, peak / plan)


# The interpreter's debug memory hooks (``-X dev``, ``PYTHONMALLOC=debug`` and
# ``PYTHONMALLOC=malloc_debug``) wrap every request of pymalloc or the system
# allocator in their own header and trailer: an export under them is priced as
# that allocator serves the wrapped request.
DEBUG_HOOKS = {
    "-X dev": (("-X", "dev"), {}),
    "PYTHONMALLOC=debug": ((), {"PYTHONMALLOC": "debug"}),
    "PYTHONMALLOC=malloc_debug": ((), {"PYTHONMALLOC": "malloc_debug"}),
}


@pytest.mark.parametrize("export", ["to_list", "items", "to_numpy", "to_numpy_object"])
@pytest.mark.parametrize("hooks", DEBUG_HOOKS)
def test_an_object_export_plans_the_debug_hooks(arrow_column, hooks, export):
    flags, env = DEBUG_HOOKS[hooks]
    setup = arrow_column("text 40", 200_000, "'%040d' % i")
    plan, peak = _export_plan_and_peak(setup, export, flags, env)
    assert within_plan(peak, plan), (hooks, export, plan, peak, peak / plan)


@pytest.mark.parametrize("hooks", DEBUG_HOOKS)
def test_a_float_export_plans_the_debug_hooks(hooks):
    flags, env = DEBUG_HOOKS[hooks]
    plan, peak = _export_plan_and_peak(_input_setup("float"), "to_list", flags, env)
    assert within_plan(peak, plan), (hooks, plan, peak, peak / plan)


def _dict_table_bytes(entries: int) -> tuple[int, int]:
    """The least and the most bytes CPython's dict keys table for ``entries`` int
    keys takes: the doubling slot count whose two thirds hold the entries, an
    index of 1 to 8 bytes per slot (by the slot count) and a hash, key and value
    pointer per usable slot; at most a 64-byte header and a page of allocator
    rounding more."""
    slots = 8
    while 2 * slots // 3 < entries:
        slots *= 2
    index = 1 if slots <= 1 << 7 else 2 if slots <= 1 << 15 else 4 if slots <= 1 << 31 else 8
    least = slots * index + 3 * 8 * (2 * slots // 3)
    return least, least + 64 + 4096


def test_to_dict_plans_its_table_growth():
    # A float cell and an int label per entry, in a table grown by doubling. The
    # refusal of the past-host export is bounded by its components: every value
    # and label object (each as a real export of the same objects measures it)
    # and the final table, never more than every table up to the final one
    # (whose sizes at least halve going back, so they total under two final ones).
    rows_past = int(run_child(textwrap.dedent("""
        import os
        print((os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) // 8 + 1)
    """)))
    planned_past = _planned_bytes_per_row("float", "s.to_dict()") * rows_past
    value = _peak_bytes("float", "s.to_list()") / ROWS - 8
    # Labels below 2**30 take one 30-bit digit, the rest two (rows_past < 2**60).
    one_digit = _peak_bytes("int", "s.to_list()") / ROWS - 8
    two_digit = _peak_bytes("two-digit int", "s.to_list()") / ROWS - 8
    labels = min(rows_past, 1 << 30) * one_digit + max(rows_past - (1 << 30), 0) * two_digit
    objects = rows_past * value + labels
    least, most = _dict_table_bytes(rows_past)
    assert objects * 0.99 + least <= planned_past <= objects * 1.01 + 2 * most, (planned_past, objects, least, most)
    plan, peak = _export_plan_and_peak(_input_setup("float"), "to_dict")
    assert _dict_within_plan(peak, plan), (plan, peak, peak / plan)


def test_an_export_plan_names_an_object_export():
    # Every catalog export has a plan, a native one included (a numeric or
    # datetime frame's default export is its matrix); an unknown name, or an
    # export of the other owner, is refused.
    import numpy as np
    import pyarrow as pa
    import volas

    s = volas.Series.from_arrow(pa.array([0.5, float("nan"), 2.5]))
    assert s._export_plan("to_numpy_object") > 0 and s._export_plan("to_numpy") == 3 * 8
    numeric = volas.DataFrame({"x": np.array([0.5, 1.5])})
    mixed = volas.DataFrame({"x": np.array([0.5, 1.5]), "t": np.array(["a", "b"], dtype=object)})
    assert mixed._export_plan("to_numpy") > 0 and numeric._export_plan("to_numpy_object") > 0
    assert numeric._export_plan("to_numpy") == 2 * 8
    for owner, export in [(s, "to_numpy_objects"), (numeric, "to_list"), (numeric, "items")]:
        with pytest.raises(ValueError):
            owner._export_plan(export)
