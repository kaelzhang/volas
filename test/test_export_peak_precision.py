"""An export's plan is its measured peak, on the stages it really runs.

Each export runs in a fresh child on input in anonymous memory the child owns,
after a warm-up, and its interval peak (``test.export_peak_measurement``) is
held to its plan (``within_plan``: the peak never more than 1% past the plan,
the plan never more than 10% past the peak). Covered here: a narrow text export
whose boxing stage dominates (and the direct write that needs no box), pandas
exports with the copies pandas makes and the zone conversion, the interval
measurement itself, and the narrow numeric types in the catalog's generator.
"""

from __future__ import annotations

import itertools
import json
import sys
import textwrap

import numpy as np
import pyarrow as pa
import pytest

import volas
from test.export_peak_measurement import (
    required_interval_peak, reset_linux_peak, run_measuring_child, status_bytes,
)
from test.host_cap import run_capped
from test.test_series_admission_plans import within_plan

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="measures the macOS or Linux footprint")


def _measure_peak(
    setup: str, statement: str, *, warmup: str, repeats: int = 1
) -> int:
    """The interval peak of `statement` after `setup`, in a fresh child."""
    out = run_measuring_child("import gc, json, numpy as np, pyarrow as pa, volas\n" + setup + "\n" + textwrap.dedent(f"""
        def run():
            return {statement}
        {warmup}
        gc.collect()
        gc.disable()
        with measure_interval() as measurement:
            out = [run() for _ in range({repeats})]
        print(json.dumps(measurement))
    """))
    result = json.loads(out.splitlines()[-1])
    return required_interval_peak(result) // repeats


# U1 / S1 writes each admitted cell directly. Conversion to a narrow number
# boxes the full text first, using a valid number with 999 leading zeros.
NARROW_ROWS = 65_536
NARROW = {
    "U1": ("to_numpy_dtype", "dict(dtype='U1')"),
    "S1": ("to_numpy_dtype", "dict(dtype='S1')"),
    "object": ("to_numpy_dtype", "dict(dtype='object')"),
}


def _narrow_setup(rows: int | str, copy: bool, width: int) -> str:
    return "\n".join((
        f"rows = {rows}",
        f"offsets = np.arange(rows + 1, dtype=np.int64) * {width}",
        f"data = bytearray(b'0') * (rows * {width})",
        f"data[{width - 1}::{width}] = ((np.arange(rows, dtype=np.int64) % 10) + 48).astype(np.uint8).tobytes()",
        "a = pa.Array.from_buffers(pa.large_string(), rows, [None, pa.py_buffer(offsets), pa.py_buffer(data)])",
        f"s = volas.Series.from_arrow(a, copy={copy})",
    ))


@pytest.mark.parametrize("target", NARROW)
def test_narrow_text_export_models_the_actual_boxing_stage(target, host_cap_library):
    _, kwargs = NARROW[target]
    boxed = target not in ("U1", "S1")
    width = 1000 if boxed else 1
    if not boxed:
        oversized = volas.Series.from_arrow(pa.array(["0" * 999 + "1"] * NARROW_ROWS))
        got = oversized.to_numpy(dtype=target)
        expected = np.full(NARROW_ROWS, b"0" if target == "S1" else "0", dtype=target)
        np.testing.assert_array_equal(got, expected)
    measure_export = dict(
        setup=_narrow_setup(NARROW_ROWS, True, width) + f"\nkw = {kwargs}",
        statement="s.to_numpy(**kw)",
        warmup='volas.Series.from_arrow(pa.array(["1"])).to_numpy(**kw)',
    )
    peak = _measure_peak(**measure_export, repeats=1 if boxed else 1024)
    # A direct write holds only its output; a boxed conversion holds the
    # 1041-byte boxes, far past its narrow output.
    if boxed:
        assert peak > NARROW_ROWS * 1000, (target, peak)
        average = _measure_peak(**measure_export, repeats=3)
        assert within_plan(average, peak), (target, peak, average, average / peak)
    else:
        expected_bytes = NARROW_ROWS * (4 if target == "U1" else 1)
        assert within_plan(peak, expected_bytes), (target, expected_bytes, peak, peak / expected_bytes)

    # Runtime proof at the cap: a direct write of 1000-byte strings within the
    # output-width cap is admitted (proving admission uses output width 4 or 1,
    # not input width 1000 or boxed width ~1041), while boxing the exact same
    # Series is refused by its boxes before anything is allocated. The text is
    # borrowed, so only the export is admitted.
    extra_check = "" if boxed else """
        try:
            s.to_numpy(dtype="object")
            boxed_refusal = None
        except MemoryError as error:
            boxed_refusal = str(error)
        assert boxed_refusal is not None and "physical memory" in boxed_refusal, boxed_refusal
    """
    rc, stdout, stderr, peak_rss, killed = run_capped(textwrap.dedent(f"""
        import json, numpy as np, pyarrow as pa
        from test.export_peak_measurement import measure_interval

        {textwrap.indent(_narrow_setup('cap // 1024', False, 1000), '        ').lstrip()}
        kw = {kwargs}
        with measure_interval() as measurement:
            try:
                out = s.to_numpy(**kw)
                refusal = None
            except MemoryError as error:
                refusal = str(error)
        print("NARROW " + json.dumps({{"refusal": refusal, **measurement, "rows": rows, "cap": cap}}))
        out = None
        {extra_check}
    """), host_cap_library, measure_peak=True)
    assert not killed and rc == 0, (rc, stdout, stderr, peak_rss)
    result = json.loads(next(line for line in stdout.splitlines() if line.startswith("NARROW "))[len("NARROW "):])
    cap = result["cap"]
    peak = required_interval_peak(result)
    if boxed:
        assert result["refusal"] is not None and "physical memory" in result["refusal"], result
        assert peak < cap // 4, result
    else:
        assert result["refusal"] is None, result


# pandas exports: each case's frame or Series, built in anonymous memory, and
# the export statement. Mixed floats and ints; nullable int32 / bool / text;
# naive and zoned datetime indexes; a non-range int index.
PANDAS_ROWS = 2_000_000
PANDAS_SETUP = {
    # Keep the setup arrays resident through the measured interval. An export
    # can otherwise reuse their pages even after the allocator's trim.
    "mixed numbers": (
        "rows = np.arange(N); "
        "inputs = {'f': rows * 0.5, 'i': rows + (1 << 30), 'g': rows.astype(np.float32)}; "
        "o = volas.DataFrame(inputs)"
    ),
    "nullable int32 bool text": (
        "rows = np.arange(N); missing = rows % 7 == 3; "
        "ints = rows.astype(np.int32); flags = rows % 3 == 0; text = ['%012d' % k for k in range(N)]; "
        "inputs = pa.table({'i': pa.array(ints, mask=missing), 'b': pa.array(flags, mask=missing), "
        "'t': pa.array(text, mask=missing, type=pa.large_string())}); "
        "o = volas.DataFrame.from_arrow(inputs, copy=True)"
    ),
    "naive datetime index": (
        "rows = np.arange(N); prices = rows * 0.5; seconds = rows.view('datetime64[s]'); instants = seconds.astype('datetime64[ns]'); "
        "o = volas.DataFrame({'x': prices}, index=instants)"
    ),
    "zoned datetime index": (
        "import pandas as pd; "
        "rows = np.arange(N); prices = rows * 0.5; seconds = rows.view('datetime64[s]'); instants = seconds.astype('datetime64[ns]'); "
        "zoned = pd.DatetimeIndex(instants).tz_localize('UTC').tz_convert('Asia/Tokyo'); "
        "source = pd.DataFrame({'x': prices}, index=zoned, copy=False); o = volas.DataFrame.from_pandas(source)"
    ),
    "datetime column, int index": (
        "rows = np.arange(N); keys = rows * 3 + 7; seconds = rows.view('datetime64[s]'); instants = seconds.astype('datetime64[ns]'); "
        "base = volas.DataFrame({'d': instants, 'k': keys}); o = base.set_index('k')"
    ),
    "series nullable text": (
        "text = ['%012d' % k if k % 5 else None for k in range(N)]; "
        "inputs = pa.array(text, type=pa.large_string()); o = volas.Series.from_arrow(inputs, copy=True)"
    ),
}
PANDAS_BACKENDS = {
    "numpy": ("to_pandas_numpy", "o.to_pandas(dtype_backend='numpy')"),
    "numpy_nullable": ("to_pandas", "o.to_pandas(dtype_backend='numpy_nullable')"),
}


def _pandas_values_agree(frame, pdf) -> None:
    """The pandas result holds the frame's values, missing cells, dtypes,
    zone, index and names."""
    import pandas as pd

    series = isinstance(frame, volas.Series)
    columns = [frame] if series else [frame[name] for name in frame.columns]
    targets = [pdf] if series else [pdf[name] for name in frame.columns]
    for column, target in zip(columns, targets):
        expected = column.to_numpy(dtype="object")
        got = target.to_numpy(dtype=object)
        assert len(got) == len(expected)
        for a, b in zip(expected, got):
            missing_a = a is volas.NA or (isinstance(a, float) and a != a)
            missing_b = b is pd.NA or b is None or (isinstance(b, float) and b != b) or b is pd.NaT
            assert missing_a == missing_b, (a, b)
            if not missing_a:
                if isinstance(a, volas.Timestamp):
                    assert pd.Timestamp(b).value == a.value
                else:
                    assert a == b, (a, b)
    assert len(pdf.index) == len(frame.index)


# Tight independent per-(case, backend) bytes-per-row bounds derived from each
# case's column/index payloads, masks, and pandas copy/boxing behavior.
PANDAS_BYTES_PER_ROW = {
    ("mixed numbers", "numpy"): (18, 56),
    ("mixed numbers", "numpy_nullable"): (18, 56),
    ("nullable int32 bool text", "numpy"): (22, 120),
    ("nullable int32 bool text", "numpy_nullable"): (22, 120),
    ("naive datetime index", "numpy"): (14, 52),
    ("naive datetime index", "numpy_nullable"): (14, 52),
    ("zoned datetime index", "numpy"): (14, 68),
    ("zoned datetime index", "numpy_nullable"): (14, 68),
    ("datetime column, int index", "numpy"): (14, 52),
    ("datetime column, int index", "numpy_nullable"): (14, 52),
    ("series nullable text", "numpy"): (12, 90),
    ("series nullable text", "numpy_nullable"): (12, 90),
}


def test_pandas_copies_and_timezone_are_in_plan(host_cap_library):
    import pandas as pd

    # Values, missing cells, dtypes, zone and index on a small instance of
    # every case, under both backends.
    N = 50
    for name, setup in PANDAS_SETUP.items():
        scope = {"np": np, "pa": pa, "volas": volas, "N": N}
        exec(setup, scope)
        o = scope["o"]
        for backend in PANDAS_BACKENDS:
            pdf = o.to_pandas(dtype_backend=backend)
            _pandas_values_agree(o, pdf)
            if name == "nullable int32 bool text" and backend == "numpy_nullable":
                assert str(pdf["i"].dtype) == "Int32" and str(pdf["b"].dtype) == "boolean"
                assert isinstance(pdf["t"].dtype, pd.StringDtype)
                assert pdf["i"].isna().sum() == (np.arange(N) % 7 == 3).sum()
            if name == "datetime column, int index":
                assert str(pdf["d"].dtype) == "datetime64[ns, UTC]"
                assert not isinstance(pdf.index, pd.RangeIndex) and pdf.index.tolist() == (np.arange(N) * 3 + 7).tolist()
            if name == "zoned datetime index":
                assert str(pdf.index.tz) == "Asia/Tokyo"
            if name == "naive datetime index":
                assert pdf.index.tz is None

    # Neither side's mutation reaches the other: the pandas result owns its
    # buffers.
    frame = volas.DataFrame({"x": np.arange(4) * 0.5, "i": np.arange(4)})
    pdf = frame.to_pandas()
    pdf.iloc[0, 0] = 99.0
    pdf.iloc[1, 1] = -5
    assert frame["x"].to_list() == [0.0, 0.5, 1.0, 1.5] and frame["i"].to_list() == [0, 1, 2, 3]
    frame.iat[2, 0] = 42.0
    assert pdf["x"].tolist() == [99.0, 0.5, 1.0, 1.5]
    series = frame["x"]
    ps = series.to_pandas()
    ps.iloc[3] = -1.0
    assert series.to_list()[3] == 1.5

    # Each case's large pandas export completes within its independent per-row byte model.
    for name, setup in PANDAS_SETUP.items():
        for backend, (_, statement) in PANDAS_BACKENDS.items():
            warmup = statement.replace("o.to_pandas", "warm.to_pandas")
            peak = _measure_peak(
                f"N = {PANDAS_ROWS}\n{setup}\nwarm = o.head(16)",
                statement, warmup=warmup,
            )
            lo_bpr, hi_bpr = PANDAS_BYTES_PER_ROW[(name, backend)]
            assert lo_bpr * PANDAS_ROWS <= peak <= hi_bpr * PANDAS_ROWS, (
                name, backend, peak, lo_bpr * PANDAS_ROWS, hi_bpr * PANDAS_ROWS,
            )

    # Capped-memory boundary check: a 20-bytes/row mixed numeric frame refuses
    # to_pandas when cap < 20 * n and succeeds when cap comfortably fits it.
    rc, stdout, stderr, _, killed = run_capped("""
        import numpy as np, pyarrow as pa, pytest

        n_over = cap // 16
        t_over = pa.table({
            "f": pa.array(np.arange(n_over, dtype=np.float64) * 0.5),
            "i": pa.array(np.arange(n_over, dtype=np.int64)),
            "g": pa.array(np.arange(n_over, dtype=np.float32)),
        })
        f_over = volas.DataFrame.from_arrow(t_over, copy=False)
        for backend in ("numpy", "numpy_nullable"):
            with pytest.raises(MemoryError, match="physical memory"):
                f_over.to_pandas(dtype_backend=backend)

        n_fit = cap // 64
        f_fit = volas.DataFrame.from_arrow(t_over.slice(0, n_fit), copy=False)
        for backend in ("numpy", "numpy_nullable"):
            pdf = f_fit.to_pandas(dtype_backend=backend)
            assert len(pdf) == n_fit
    """, host_cap_library, pages=64)
    assert not killed and rc == 0, (rc, stdout, stderr)


def test_linux_peak_ignores_earlier_allocations():
    # The status parser reads kB fields and refuses any other unit or a
    # missing field.
    status = "Name:\tpython\nVmHWM:\t  900000 kB\nVmRSS:\t   40000 kB\n"
    assert status_bytes(status, "VmHWM") == 900000 * 1024
    assert status_bytes(status, "VmRSS") == 40000 * 1024
    with pytest.raises(OSError):
        status_bytes(status, "VmSwap")
    with pytest.raises(OSError):
        status_bytes("VmHWM:\t1 MB\n", "VmHWM")

    # A reset that takes starts the interval at the resident set; one that
    # leaves an earlier, larger peak in place is refused, never measured.
    writes = []
    after = "VmHWM:\t   40000 kB\nVmRSS:\t   40000 kB\n"
    assert reset_linux_peak(lambda: writes.append(5), lambda: after) == 40000 * 1024 and writes == [5]
    with pytest.raises(OSError, match="did not reset"):
        reset_linux_peak(lambda: None, lambda: status)

    # In a real child: a large buffer touched and freed before the interval
    # never counts; a small one touched within it does, alone.
    out = run_measuring_child(textwrap.dedent("""
        import json, mmap
        large = mmap.mmap(-1, 128 << 20)
        large.write(b"x" * (128 << 20))
        large.close()
        with measure_interval() as measurement:
            small = mmap.mmap(-1, 16 << 20)
            small.write(b"y" * (16 << 20))
        print(json.dumps(measurement))
        small.close()
    """))
    peak = required_interval_peak(json.loads(out.splitlines()[-1]))
    # The 16 MiB buffer, plus the bytes object written into it; never the
    # 256 MiB (the buffer and its bytes) freed before the interval.
    assert 16 << 20 <= peak < 64 << 20, peak


@pytest.mark.skipif(sys.platform != "darwin", reason="exercises the macOS allocator")
def test_darwin_measuring_child_uses_the_warmed_allocator():
    out = run_measuring_child(
        'import os\nprint(os.environ["MallocMediumZone"], os.environ["MallocMaxMagazines"])',
        env={"MallocMediumZone": "1", "MallocMaxMagazines": "2"},
    )
    assert out.split() == ["0", "1"]


@pytest.mark.skipif(sys.platform != "darwin", reason="exercises the macOS allocator")
def test_darwin_peak_excludes_sampler_initialization():
    out = run_measuring_child(textwrap.dedent("""
        import ctypes, json, mmap, os

        page = os.sysconf("SC_PAGE_SIZE")
        pages = mmap.mmap(-1, 8 * page)
        load = ctypes.CDLL
        offset = 0

        def load_and_touch_page(*args, **kwargs):
            global offset
            # Force a fresh page fault on each library binding, regardless
            # of the allocator's placement of the loader's bookkeeping.
            pages[offset] = 1
            offset += page
            return load(*args, **kwargs)

        ctypes.CDLL = load_and_touch_page
        with measure_interval() as measurement:
            pass
        print(json.dumps(measurement))
    """))
    assert required_interval_peak(json.loads(out)) == 0


@pytest.mark.skipif(sys.platform != "darwin", reason="exercises the macOS allocator")
def test_darwin_peak_counts_pages_reused_after_reset():
    out = run_measuring_child(textwrap.dedent("""
        import ctypes as c

        libc = c.CDLL(None)
        libc.malloc.argtypes = (c.c_size_t,)
        libc.malloc.restype = c.c_void_p
        libc.free.argtypes = (c.c_void_p,)
        size = 8_000_000
        warm = libc.malloc(size)
        assert warm
        # Leave resident pages in the freed allocation without touching its
        # entire range, as can happen during input setup.
        c.memset(warm, 23, size // 8)
        libc.free(warm)
        base = begin_interval()
        output = libc.malloc(size)
        assert output
        c.memset(output, 0, size)
        print(size, interval_peak_bytes(base))
        libc.free(output)
    """))
    size, peak = map(int, out.split())
    assert within_plan(peak, size), (size, peak, peak / size)


def test_precision_matrix_includes_narrow_types():
    from test import test_export_plans as plans

    # The real generator holds every narrow cell: int32 and float32 with no,
    # some and only missing cells, through the natural, explicit and object
    # exports of a Series, a frame and exec.
    assert plans.KINDS["int32"][1] == "pa.int32()" and plans.KINDS["float32"][1] == "pa.float32()"
    routes = {
        "Series": ("to_numpy", "to_numpy_dtype", "to_numpy_object"),
        "DataFrame": ("to_numpy", "to_numpy_dtype", "to_numpy_object", "exec", "exec_dtype", "exec_object"),
    }
    cells = {(owner, name, kind, missing) for owner, name, kind, missing, _ in plans.CASES}
    for owner, names in routes.items():
        for name, kind, missing in itertools.product(names, ("int32", "float32"), plans.MISSING):
            assert (owner, name, kind, missing) in cells, (owner, name, kind, missing)

    # Dense exports keep their width. Nullable int32 needs an explicit target
    # or fill, and the masked export also keeps the original width.
    dense_i = volas.Series.from_arrow(pa.array(np.arange(5, dtype=np.int32) + (1 << 20)))
    dense_f = volas.Series.from_arrow(pa.array(np.arange(5, dtype=np.float32) * np.float32(0.5)))
    holes = volas.Series.from_arrow(pa.array([1, None, 3], type=pa.int32()))
    assert dense_i.to_numpy().dtype == np.int32 and dense_i.to_numpy().itemsize == 4
    assert dense_f.to_numpy().dtype == np.float32 and dense_f.to_numpy().itemsize == 4
    assert dense_i.to_numpy().tolist() == (np.arange(5) + (1 << 20)).tolist()
    assert dense_f.to_numpy().tolist() == (np.arange(5, dtype=np.float32) * np.float32(0.5)).tolist()
    with pytest.raises(TypeError, match="missing values"):
        holes.to_numpy()
    got = holes.to_numpy(dtype="float64")
    assert got.dtype == np.float64 and got[0] == 1.0 and np.isnan(got[1]) and got[2] == 3.0
    masked = holes.to_masked_array()
    assert masked.dtype == np.int32 and masked.mask.tolist() == [False, True, False]
    assert masked.compressed().tolist() == [1, 3]
    assert dense_i.to_numpy(dtype=plans.DTYPES["int32"]).dtype == np.int64
    assert dense_f.to_numpy(dtype=plans.DTYPES["float32"]).dtype == np.float64
    assert holes.to_numpy(dtype="int64", na_value=0).tolist() == [1, 0, 3]
    assert holes.to_numpy(dtype="object").tolist()[::2] == [1, 3]
    frame = volas.DataFrame.from_arrow(pa.table({"x": pa.array(np.arange(3, dtype=np.int32))}))
    assert frame.to_numpy().dtype == np.int32 and frame.exec("x").dtype == np.int32
    assert frame.exec("x", dtype="int64").tolist() == [0, 1, 2]
