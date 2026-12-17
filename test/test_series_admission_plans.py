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
from .harness.admission_bounds import (
    alloc_upper, dict_table_bounds, run_capped_with_env, text_export_bounds,
)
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


def _export_peak(
    setup: str, export: str, flags: tuple[str, ...] = (), env: dict[str, str] | None = None,
) -> int:
    """The most memory ``export`` holds at once on the Series or frame ``setup``
    (one line) builds, in an interpreter started with ``flags`` and ``env``."""
    _, _, statement = OBJECT_EXPORTS[export]
    out = run_measuring_child(textwrap.dedent(f"""
        import gc, json, numpy as np, pyarrow as pa, volas
        {setup}
        s.iloc[0:2].to_list()
        gc.collect()
        gc.disable()
        with measure_interval() as measurement:
            out = {statement}
        print(json.dumps(measurement))
    """), flags, env)
    result = json.loads(out.splitlines()[-1])
    return required_interval_peak(result)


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


def _assert_capped_boundary(
    host_cap_library,
    *,
    setup_over: str,
    setup_fit: str,
    statement: str,
    pages: int = 64,
    flags: tuple[str, ...] = (),
    env: dict[str, str] | None = None,
) -> None:
    """Prove `statement` refuses with MemoryError on `setup_over` and succeeds on `setup_fit`
    under a `pages`-page host cap (with optional interpreter `flags` and `env`)."""
    body = textwrap.dedent(f"""
        import numpy as np, pyarrow as pa, pytest
        {setup_over}
        with pytest.raises(MemoryError, match="physical memory"):
            {statement}
        del s
        {setup_fit}
        out = {statement}
        assert len(out) > 0
    """)
    rc, stdout, stderr, peak, killed = run_capped_with_env(
        body, host_cap_library, pages=pages, flags=flags, extra_env=env,
    )
    assert not killed and rc == 0, (rc, stdout, stderr, peak)


@pytest.mark.parametrize("export", ["to_list", "items", "to_dict", "to_numpy", "to_numpy_object"])
@pytest.mark.parametrize("length", STR_LENGTHS)
def test_a_text_export_plans_the_allocators_blocks(arrow_column, host_cap_library, length, export):
    rows = min(200_000, 60_000_000 // length)
    setup = arrow_column(f"text {length}", rows, f"'%0{length}d' % i")
    peak = _export_peak(setup, export)
    lo, hi = text_export_bounds(rows, length, export)
    assert lo <= peak <= hi, (length, export, peak, lo, hi)
    # When Arrow input bytes/row (length + 8) are strictly less than the boxed
    # export bytes/row, prove admission refuses at a cap between input size and
    # export size and succeeds when the export fits.
    if export != "to_numpy" and length <= 1250:
        _, _, statement = OBJECT_EXPORTS[export]
        n_over = f"int(cap * 0.92) // ({length} + 8)"
        n_fit = f"max(1, cap // (({length} + 256) * 4))"
        _assert_capped_boundary(
            host_cap_library,
            setup_over=f"n = {n_over}; s = volas.Series.from_arrow(pa.array(['%0{length}d' % i for i in range(n)], type=pa.large_string()), copy=False)",
            setup_fit=f"n = {n_fit}; s = volas.Series.from_arrow(pa.array(['%0{length}d' % i for i in range(n)], type=pa.large_string()), copy=False)",
            statement=statement,
        )


# Columns of mixed boxed values (the source of a list), repeated to ROWS cells:
# text of every width (shared singletons included), ints of one to three digits
# beside cached small ones, and floats.
MIXED = {
    "text": repr(["ab", "x" * 23, "abcdefg", "\xe9a", "\u4e2d\u6587", "\U0001f600\U0001f600", "a", "", "\xe9", "z" * 600]),
    "int": repr([257, -6, 2**30 - 1, 2**30, 2**60 - 1, 2**60, -(2**63), 2**63 - 1, 0, -5]),
    "float": "[0.5, -1e300, float('inf')]",
}
# Independent per-row byte bounds (lower, upper) for the mixed columns above.
MIXED_BOUNDS = {
    ("text", "to_list"): (60, 210),
    ("text", "items"): (130, 360),
    ("int", "to_list"): (24, 64),
    ("int", "items"): (90, 220),
    ("float", "to_list"): (28, 64),
    ("float", "items"): (95, 220),
}


@pytest.mark.parametrize("export", ["to_list", "items"])
@pytest.mark.parametrize("column", MIXED)
def test_a_mixed_object_export_plans_its_peak(arrow_column, host_cap_library, column, export):
    values = MIXED[column]
    setup = arrow_column(f"mixed {column}", ROWS, f"{values}[i % len({values})]")
    peak = _export_peak(setup, export)
    lo_bpr, hi_bpr = MIXED_BOUNDS[(column, export)]
    assert lo_bpr * ROWS <= peak <= hi_bpr * ROWS, (column, export, peak, lo_bpr * ROWS, hi_bpr * ROWS)
    _, _, statement = OBJECT_EXPORTS[export]
    # For int/float mixed columns, a cap fitting n * 8 pointers refuses boxed cells.
    if column != "text":
        _assert_capped_boundary(
            host_cap_library,
            setup_over=f"vals = {values}; n = cap // 16; s = volas.Series.from_arrow(pa.array([vals[i % len(vals)] for i in range(n)]), copy=False)",
            setup_fit=f"vals = {values}; n = cap // 512; s = volas.Series.from_arrow(pa.array([vals[i % len(vals)] for i in range(n)]), copy=False)",
            statement=statement,
        )


@pytest.mark.parametrize("kind", ["big int", "datetime"])
def test_an_object_export_plans_each_boxed_value(host_cap_library, kind):
    # An int of three 30-bit digits (from 2**60) and a Timestamp beside a list pointer.
    peak = _export_peak(_input_setup(kind), "to_list")
    lo_bpr, hi_bpr = (38, 72) if kind == "big int" else (32, 96)
    assert lo_bpr * ROWS <= peak <= hi_bpr * ROWS, (kind, peak, lo_bpr * ROWS, hi_bpr * ROWS)
    arrow_type, values = INPUTS[kind]
    _assert_capped_boundary(
        host_cap_library,
        setup_over=f"N = cap // 16; {values}; s = volas.Series.from_arrow(pa.Array.from_buffers({arrow_type}, N, [None, pa.py_buffer(vals)]), copy=False)",
        setup_fit=f"N = cap // 256; {values}; s = volas.Series.from_arrow(pa.Array.from_buffers({arrow_type}, N, [None, pa.py_buffer(vals)]), copy=False)",
        statement="s.to_list()",
    )


@pytest.mark.parametrize("kind", ["float", "int", "big int", "datetime"])
def test_an_object_numpy_export_plans_each_boxed_value(host_cap_library, kind):
    # An object array holds a pointer to each boxed value: the values are priced
    # beside the pointers (a 1000-character text column is checked with the text
    # lengths above).
    peak = _export_peak(_input_setup(kind), "to_numpy_object")
    lo_bpr, hi_bpr = {
        "float": (28, 56),
        "int": (30, 64),
        "big int": (38, 72),
        "datetime": (32, 96),
    }[kind]
    assert lo_bpr * ROWS <= peak <= hi_bpr * ROWS, (kind, peak, lo_bpr * ROWS, hi_bpr * ROWS)
    arrow_type, values = INPUTS[kind]
    _assert_capped_boundary(
        host_cap_library,
        setup_over=f"N = cap // 16; {values}; s = volas.Series.from_arrow(pa.Array.from_buffers({arrow_type}, N, [None, pa.py_buffer(vals)]), copy=False)",
        setup_fit=f"N = cap // 256; {values}; s = volas.Series.from_arrow(pa.Array.from_buffers({arrow_type}, N, [None, pa.py_buffer(vals)]), copy=False)",
        statement="s.to_numpy(dtype='object')",
    )


@pytest.mark.parametrize("export", ["frame to_numpy", "frame to_numpy_object"])
def test_a_mixed_frame_object_export_plans_its_peak(arrow_column, host_cap_library, export):
    # A float, an int and a text column: the default export of a mixed frame and
    # its explicit object export box every cell.
    setup = "; ".join([
        arrow_column("frame text", ROWS, "'%040d' % i"), "t = s",
        _input_setup("int"), "i = s",
        _input_setup("float"),
        "df = volas.DataFrame({'f': s, 'i': i, 't': t})",
    ])
    peak = _export_peak(setup, export)
    # 3 * 8 pointer bytes + float (~24-32) + int (~28-32) + 40-char str (~81-112) = ~157..220 B/row.
    assert 140 * ROWS <= peak <= 260 * ROWS, (export, peak)
    _, _, statement = OBJECT_EXPORTS[export]
    body = textwrap.dedent(f"""
        import numpy as np, pyarrow as pa, pytest
        n_over = cap // 80
        tbl_over = pa.table({{
            "f": pa.array(np.arange(n_over, dtype=np.float64) * 0.5),
            "i": pa.array(np.arange(n_over, dtype=np.int64)),
            "t": pa.array(["%040d" % k for k in range(n_over)], type=pa.large_string()),
        }})
        df = volas.DataFrame.from_arrow(tbl_over, copy=False)
        with pytest.raises(MemoryError, match="physical memory"):
            {statement}
        n_fit = cap // 512
        df = volas.DataFrame.from_arrow(tbl_over.slice(0, n_fit), copy=False)
        out = {statement}
        assert len(out) == n_fit
    """)
    rc, stdout, stderr, _, killed = run_capped_with_env(body, host_cap_library, pages=64)
    assert not killed and rc == 0, (rc, stdout, stderr)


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
def test_an_object_export_plans_the_debug_hooks(arrow_column, host_cap_library, hooks, export):
    flags, env = DEBUG_HOOKS[hooks]
    setup = arrow_column("text 40", 200_000, "'%040d' % i")
    peak = _export_peak(setup, export, flags, env)
    lo, hi = text_export_bounds(200_000, 40, export, debug_hooks=True)
    assert lo <= peak <= hi, (hooks, export, peak, lo, hi)
    if export != "to_numpy":
        # Under debug hooks, a cap between the normal-allocator peak and the
        # debug-hook peak must refuse under debug hooks and succeed without them.
        _, _, statement = OBJECT_EXPORTS[export]
        normal_bpr = 104 if export != "items" else 200
        # Pick n so normal export fits (~93% of cap) while debug-hook overhead pushes it over cap.
        n_mid = f"int(cap * 0.93) // {normal_bpr}"
        setup_mid = f"n = {n_mid}; s = volas.Series.from_arrow(pa.array(['%040d' % i for i in range(n)], type=pa.large_string()), copy=False)"
        setup_fit = f"n = max(1, cap // ({normal_bpr} * 4)); s = volas.Series.from_arrow(pa.array(['%040d' % i for i in range(n)], type=pa.large_string()), copy=False)"
        _assert_capped_boundary(
            host_cap_library,
            setup_over=setup_mid,
            setup_fit=setup_fit,
            statement=statement,
            flags=flags,
            env=env,
        )
        # Same `setup_mid` succeeds without debug hooks, proving the refusal was debug-hook overhead.
        rc, stdout, stderr, _, killed = run_capped_with_env(
            f"import pyarrow as pa\n{setup_mid}\nout = {statement}\nassert len(out) == n\n",
            host_cap_library,
            pages=64,
        )
        assert not killed and rc == 0, (hooks, export, rc, stdout, stderr)


@pytest.mark.parametrize("hooks", DEBUG_HOOKS)
def test_a_float_export_plans_the_debug_hooks(host_cap_library, hooks):
    flags, env = DEBUG_HOOKS[hooks]
    peak = _export_peak(_input_setup("float"), "to_list", flags, env)
    # Normal float to_list is ~32 B/row (8B ptr + 24B float); debug hooks add ~24-48 B/object -> ~56-80 B/row.
    lo = int(ROWS * (8 + 24 + 24) * 0.90)
    hi = int(ROWS * (8 + alloc_upper(24, debug_hooks=True)) * 1.15)
    assert lo <= peak <= hi, (hooks, peak, lo, hi)
    # At n = int(cap * 0.90) // 40: normal float to_list (~40 B/row) fits (~90% of cap),
    # while debug hooks (~56+ B/row) exceed cap and must refuse.
    setup_mid = "N = int(cap * 0.90) // 40; vals = np.arange(N, dtype=np.float64) * 0.5; s = volas.Series.from_arrow(pa.Array.from_buffers(pa.float64(), N, [None, pa.py_buffer(vals)]), copy=False)"
    setup_fit = "N = cap // 256; vals = np.arange(N, dtype=np.float64) * 0.5; s = volas.Series.from_arrow(pa.Array.from_buffers(pa.float64(), N, [None, pa.py_buffer(vals)]), copy=False)"
    _assert_capped_boundary(
        host_cap_library,
        setup_over=setup_mid,
        setup_fit=setup_fit,
        statement="s.to_list()",
        flags=flags,
        env=env,
    )
    rc, stdout, stderr, _, killed = run_capped_with_env(
        f"import numpy as np, pyarrow as pa\n{setup_mid}\nout = s.to_list()\nassert len(out) == N\n",
        host_cap_library,
        pages=64,
    )
    assert not killed and rc == 0, (hooks, rc, stdout, stderr)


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
    peak = _export_peak(_input_setup("float"), "to_dict")
    objects_small = ROWS * (value + one_digit)
    least_small, most_small = _dict_table_bytes(ROWS)
    assert objects_small * 0.90 + least_small <= peak <= objects_small * 1.10 + 2 * most_small, (
        peak, objects_small, least_small, most_small,
    )


def test_an_export_plan_names_an_object_export():
    # Real native and object exports keep their dtypes and values, and removed
    # internal plan hooks are absent.
    import numpy as np
    import pyarrow as pa
    import volas

    s = volas.Series.from_arrow(pa.array([0.5, float("nan"), 2.5]))
    assert s.to_numpy(dtype="object").dtype == np.dtype("object")
    assert s.to_numpy().dtype == np.dtype("float64") and s.to_numpy().nbytes == 3 * 8
    numeric = volas.DataFrame({"x": np.array([0.5, 1.5])})
    mixed = volas.DataFrame({"x": np.array([0.5, 1.5]), "t": np.array(["a", "b"], dtype=object)})
    assert mixed.to_numpy().dtype == np.dtype("object")
    assert numeric.to_numpy(dtype="object").dtype == np.dtype("object")
    assert numeric.to_numpy().dtype == np.dtype("float64") and numeric.to_numpy().nbytes == 2 * 8
    for owner in (s, numeric, mixed):
        assert not hasattr(owner, "_export_plan")
        assert not hasattr(type(owner), "_export_catalog")
