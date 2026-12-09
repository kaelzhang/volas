"""Every export allocates only through the one plan it admits.

An export lists every buffer it builds in its plan (``_export_plan``) and
admits the plan's peak before the first one exists; it then allocates only
through the admitted build, whose operations consume the listed buffers in
order. These tests hold that contract at its seams: no export path allocates
or admits on its own; explicit-dtype exports (Series, DataFrame, ``__array__``
and ``exec``) admit their whole working set at once; Python boxes are priced
on exactly the paths that create them; a filled native export admits its
output and mask together; and a Row's exports are catalogued and admitted.
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import volas
from test.export_peak_measurement import child_prelude, required_interval_peak, run_child, run_measuring_child
from test.host_cap import run_capped

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "crates" / "volas-python" / "src"

# The export paths: each allocates only through its admitted build
# (export_plan/alloc.rs), and admits only through its plan.
EXPORT_PATHS = [
    "numpy_export.rs", "export_target.rs", "frame_io.rs", "series_io.rs",
    "convert.rs", "frame_row.rs", "pandas_export.rs",
]
# What an export path never does itself: consume a listed buffer without
# allocating it, admit bytes apart from its plan, or construct a row-sized
# NumPy array outside the build.
BARE_TAKE = re.compile(r"\.take\(\s*(crate::export_plan::)?(Buffer|Planned)::")
STANDALONE_ADMISSION = re.compile(r"\b(admit_allocation|admit_copy|admit_bytes|admit_objects)\s*\(")
STANDALONE_ALLOCATION = re.compile(
    r"numpy_array::(zeros|from_vec|matrix_from_vec|object_1d|empty)\b"
    r"|(?<![\w.:])(from_vec|object_1d|matrix_from_vec)\s*\("
    r"|call_method\(\s*\"empty\""
    r"|\"__invert__\""
)

# Admissions outside any export plan: a CSV export is text, admitted by its
# own byte count.
EXEMPT = {"frame_io.rs": ('"CSV bytes"',)}

RSS_LIMIT_BYTES = 256 * 1024 * 1024
MARKER = "EXPORT_ALLOCATION "


def _violations(path: Path) -> list[str]:
    """The lines of `path` outside its test module that allocate or admit on their own."""
    if not path.exists():
        return []
    text = path.read_text()
    text = text.split("#[cfg(test)]\nmod tests", 1)[0]
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        code = line.split("//", 1)[0]
        if any(exempt in code for exempt in EXEMPT.get(path.name, ())):
            continue
        for rule in (BARE_TAKE, STANDALONE_ADMISSION, STANDALONE_ALLOCATION):
            if rule.search(code):
                found.append(f"{path.name}:{number}: {line.strip()}")
    return found


def _capped(body: str, library: Path, pages: int = 64) -> list[dict]:
    """Run `body` in a child under a host cap of `pages` pages, with `report`
    defined, and return what it reported."""
    script = _REPORT + textwrap.dedent(body)
    rc, stdout, stderr, peak, killed = run_capped(script, library, pages=pages, measure_peak=True)
    assert not killed and rc == 0, (rc, stdout, stderr, peak)
    assert peak < RSS_LIMIT_BYTES, peak
    return [json.loads(line[len(MARKER):]) for line in stdout.splitlines() if line.startswith(MARKER)]


# One capped export, reported as a MARKER line: its plan, its refusal or
# result, and the measured interval peak or its error.
_REPORT = """
import json
from test.export_peak_measurement import measure_interval

def report(name, plan, operation):
    result = None
    with measure_interval() as measurement:
        try:
            result = operation()
        except MemoryError as error:
            refusal = str(error)
        else:
            refusal = None
    print("EXPORT_ALLOCATION " + json.dumps({
        "name": name, "plan": plan, "refusal": refusal, **measurement, "cap": cap,
        "values": None if result is None or refusal else repr(result[:3].tolist()),
    }), flush=True)
    del result
"""


def _explicit_reference(cells: list, dtype: str, fill) -> np.ndarray:
    """NumPy's own conversion of the cells, each missing one replaced by `fill`."""
    return np.array([fill if cell is None else cell for cell in cells], dtype=object).astype(dtype)


def test_explicit_export_uses_one_admitted_working_set(host_cap_library):
    # No export path allocates or admits apart from its admitted plan.
    found = [line for name in EXPORT_PATHS for line in _violations(SOURCE / name)]
    found += [line for line in _violations(SOURCE / "export_target" / "flexible.rs") if "admit" in line]
    assert not found, "export paths that allocate or admit outside their plan:\n" + "\n".join(found)

    # Explicit exports keep NumPy's values, dtypes and shapes.
    ints, floats = [1, None, 3, 2**20], [0.5, None, -2.25, 1e6]
    numeric = volas.DataFrame.from_arrow(pa.table({"i": pa.array(ints, type=pa.int64()), "f": pa.array(floats)}))
    with pytest.raises(OverflowError, match="not an exact integer"):
        numeric.to_numpy(dtype="int32", na_value=7)
    for dtype, fill in [("float32", 0.0), ("int32", 7), ("float64", -1.0), ("U", "")]:
        values = [2.0, None, -2.0, 1e6] if dtype == "int32" else floats
        frame = numeric if values is floats else volas.DataFrame({"i": ints, "f": values})
        got = frame.to_numpy(dtype=dtype, na_value=fill)
        reference = np.stack([_explicit_reference(column, dtype, fill) for column in (ints, values)], axis=1)
        if dtype == "U":
            # NumPy sizes an unsized target from the native source descriptors.
            width = np.result_type(np.empty(0, np.int64).astype(dtype), np.empty(0, np.float64).astype(dtype))
            reference = reference.astype(width)
        assert got.dtype == reference.dtype and got.shape == reference.shape, (dtype, got.dtype, got.shape)
        assert got.tolist() == reference.tolist(), dtype
    for dtype in ("U", "U2", "S", "S1", "object"):
        fill = b"" if dtype.startswith("S") else ""
        cells = ["ab", None, "çé", "xyz"] if not dtype.startswith("S") else ["ab", None, "c", "xyz"]
        series = volas.Series.from_arrow(pa.array(cells))
        if dtype in ("U2", "S1"):
            with pytest.raises(OverflowError, match="does not fit"):
                series.to_numpy(dtype=dtype, na_value=fill)
            cells = [x[:int(dtype[1:])] if x is not None else None for x in cells]
            series = volas.Series.from_arrow(pa.array(cells))
        got = series.to_numpy(dtype=dtype, na_value=fill)
        reference = _explicit_reference(cells, dtype, fill)
        assert got.dtype == reference.dtype and got.shape == reference.shape, dtype
        assert got.tolist() == reference.tolist(), dtype
        if dtype != "object":
            with pytest.raises(TypeError, match="without na_value"):
                series.__array__(np.dtype(dtype))
        if dtype in ("U2", "S1"):
            with pytest.raises(TypeError, match="without na_value"):
                np.asarray(series, dtype=dtype)
            dense = series.fillna("")
            assert np.asarray(dense, dtype=dtype).shape == (4,)
        else:
            assert np.asarray(series, dtype=dtype if dtype != "object" else None).shape == (4,)
    exec_frame = volas.DataFrame({"x": np.array([0.5, 1.5, -3.0])})
    assert exec_frame.exec("x", dtype="float32").tolist() == np.array([0.5, 1.5, -3.0], dtype="float32").tolist()
    assert exec_frame.exec("x", dtype="float32").dtype == np.float32
    assert exec_frame._export_plan("exec_dtype", directive="x", dtype="float32") == 3 * (8 + 4)

    # The whole working set is admitted at once: a plan exactly at the cap is
    # admitted, one past it refused before anything is allocated.
    results = _capped("""
        import numpy as np, pyarrow as pa
        # A float64 Series converted to float32 holds its source copy and the
        # converted cells at once: 12 bytes a row.
        n = cap // 12
        for name, rows in (("float32 at cap", n), ("float32 past cap", n + 1)):
            s = volas.Series.from_arrow(pa.array(np.arange(rows) * 0.5), copy=False)
            report(name, s._export_plan("to_numpy_dtype", dtype="float32"), lambda: s.to_numpy(dtype="float32"))
            del s
        # Import text while its offsets and payload fit the cap. The direct
        # fixed-width export can still reach it and exceed it by exactly one byte.
        cases = (
            ("text at cap", cap // 16, "S16"),
            ("text one row past cap", cap // 16 + 1, "S16"),
            ("text one byte past cap", 1, f"S{cap + 1}"),
        )
        for name, rows, dtype in cases:
            t = volas.Series.from_arrow(pa.array(["a"] * rows, type=pa.large_string()))
            report(name, t._export_plan("to_numpy_dtype", dtype=dtype), lambda: t.to_numpy(dtype=dtype))
            del t
    """, host_cap_library, pages=24)
    by_name = {result["name"]: result for result in results}
    assert set(by_name) == {
        "float32 at cap", "float32 past cap", "text at cap", "text one row past cap", "text one byte past cap",
    }, results
    cap = results[0]["cap"]
    assert by_name["float32 at cap"]["plan"] == cap - cap % 12
    assert by_name["float32 past cap"]["plan"] == cap - cap % 12 + 12
    assert by_name["text at cap"]["plan"] == cap
    assert by_name["text one row past cap"]["plan"] == cap + 16
    assert by_name["text one byte past cap"]["plan"] == cap + 1
    for name in ("float32 at cap", "text at cap"):
        assert by_name[name]["refusal"] is None, by_name[name]
    for name in ("float32 past cap", "text one row past cap", "text one byte past cap"):
        result = by_name[name]
        assert result["refusal"] is not None and "physical memory" in result["refusal"], result
        peak = required_interval_peak(result)
        assert peak < cap // 8, result


def test_many_short_strings_pay_for_the_actual_conversion(host_cap_library):
    # Many short text cells: a direct fixed-width write (U, S) holds only its
    # output and mask and is admitted within the cap; every conversion that
    # boxes them (datetime64 from text, object from text or numbers) prices its
    # boxes and is refused before it allocates. The cap lies between the
    # direct output and the boxed working set.
    results = _capped("""
        import numpy as np, pyarrow as pa
        n = cap // 20
        missing = np.arange(n) % 5 == 2
        text = volas.Series.from_arrow(pa.array(["ab"] * n, mask=missing, type=pa.large_string()), copy=False)
        dates = volas.Series.from_arrow(pa.array(["2020-01-01"] * n, mask=missing, type=pa.large_string()), copy=False)
        numbers = volas.Series.from_arrow(pa.array(np.arange(n) * 0.5 + 1000.5), copy=False)
        cases = [
            ("U", text, dict(dtype="U", na_value="")),
            ("S", text, dict(dtype="S", na_value=b"")),
            ("U2 missing", text, dict(dtype="U2", na_value="")),
            ("M8", dates, dict(dtype="datetime64[s]")),
            ("text object", text, dict(dtype="object")),
            ("number object", numbers, dict(dtype="object")),
        ]
        try:
            text.to_numpy(dtype="U2")
        except TypeError as error:
            assert "without na_value" in str(error)
        else:
            raise AssertionError("a fixed-width text target needs a fill value")
        for name, series, kwargs in cases:
            export = "to_numpy_object" if kwargs["dtype"] == "object" else "to_numpy_dtype"
            plan_kwargs = {k: v for k, v in kwargs.items() if not (export == "to_numpy_object" and k == "dtype")}
            report(name, series._export_plan(export, **plan_kwargs), lambda: series.to_numpy(**kwargs))
    """, host_cap_library)
    by_name = {result["name"]: result for result in results}
    assert len(by_name) == 6, results
    for name in ("U", "S", "U2 missing"):
        result = by_name[name]
        assert result["refusal"] is None, result
        assert result["plan"] <= result["cap"], result
        peak = required_interval_peak(result)
        assert peak <= result["cap"], result
    for name in ("M8", "text object", "number object"):
        result = by_name[name]
        assert result["plan"] > result["cap"], result
        assert result["refusal"] is not None and "physical memory" in result["refusal"], result
        peak = required_interval_peak(result)
        assert peak < result["cap"] // 8, result


def test_tracing_affects_only_exports_that_allocate_python_boxes():
    out = run_child(child_prelude() + textwrap.dedent("""
        import json, tracemalloc, numpy as np, pyarrow as pa, pytest, volas
        cells = ["ab", None, "çé", "2020-01-01"]
        s = volas.Series.from_arrow(pa.array(cells))
        short = volas.Series.from_arrow(pa.array(cells[:3] + ["2020"]))
        frame = volas.DataFrame({"x": pa.array(["ab", None, "çé"])})
        direct = {
            "U": lambda: s.to_numpy(dtype="U", na_value=""),
            "U4": lambda: short.to_numpy(dtype="U4", na_value="-"),
            "S": lambda: volas.Series.from_arrow(pa.array(["ab", None, "c"])).to_numpy(dtype="S", na_value=b""),
            "frame U": lambda: frame.to_numpy(dtype="U", na_value=""),
            "exec U": lambda: frame.exec("x", dtype="U", na_value=""),
        }
        with pytest.raises(OverflowError, match="does not fit"):
            s.to_numpy(dtype="U4", na_value="-")
        dates = volas.Series.from_arrow(pa.array(["2020-01-01", None]))
        numbers = volas.Series.from_arrow(pa.array(["1.5", "2"]))
        boxed = {
            "M8": lambda: dates.to_numpy(dtype="datetime64[s]"),
            "float": lambda: numbers.to_numpy(dtype="float64"),
        }
        untraced = {name: export().tolist() for name, export in direct.items()}
        known = {name: repr(export().tolist()) for name, export in boxed.items()}
        tracemalloc.start()
        traced = {name: export().tolist() for name, export in direct.items()}
        refused = {}
        for name, export in boxed.items():
            try:
                export()
            except RuntimeError as error:
                refused[name] = str(error)
            else:
                refused[name] = None
        tracemalloc.stop()
        print(json.dumps({"same": traced == untraced, "untraced": repr(untraced), "refused": refused, "known": known}))
    """))
    result = json.loads(out.splitlines()[-1])
    assert result["same"], result
    for name, message in result["refused"].items():
        assert message is not None and "cannot price Python objects from the interpreter's custom allocator" in message, (name, result)
    assert result["known"]["M8"] == repr(np.array(["2020-01-01", "NaT"], dtype="datetime64[s]").tolist())
    assert result["known"]["float"] == repr([1.5, 2.0])


def test_filled_native_export_prices_output_and_mask_together(host_cap_library):
    # A native float64 export with a fill holds its output and one mask at
    # once: a cap above each but below their sum refuses it before either
    # exists. Dense columns, and no fill, hold only the output; a plan exactly
    # at the cap is admitted.
    results = _capped("""
        import numpy as np, pyarrow as pa
        n = cap // 8 - 1
        dense = np.arange(n) * 0.5
        s = volas.Series.from_arrow(pa.array(dense, mask=np.arange(n) % 7 == 3), copy=False)
        d = volas.Series.from_arrow(pa.array(dense), copy=False)
        h = cap // 16 - 1
        both = volas.DataFrame({"x": s.iloc[:h], "y": s.iloc[:h]})
        mixed = volas.DataFrame({"x": s.iloc[:h], "y": d.iloc[:h]})
        exact = s.iloc[: cap // 9]
        cases = [
            ("series filled", s, dict(dtype="float64", na_value=0.0)),
            ("series unfilled", s, dict(dtype="float64")),
            ("series dense filled", d, dict(dtype="float64", na_value=0.0)),
            ("frame filled", both, dict(dtype="float64", na_value=0.0)),
            ("frame mixed filled", mixed, dict(dtype="float64", na_value=0.0)),
            ("series exact", exact, dict(dtype="float64", na_value=0.0)),
        ]
        for name, owner, kwargs in cases:
            report(name, owner._export_plan("to_numpy_dtype", **kwargs), lambda: owner.to_numpy(**kwargs))
    """, host_cap_library, pages=72)
    by_name = {result["name"]: result for result in results}
    assert len(by_name) == 6, results
    cap = results[0]["cap"]
    n, h = cap // 8 - 1, cap // 16 - 1
    assert by_name["series filled"]["plan"] == 9 * n
    assert by_name["series unfilled"]["plan"] == by_name["series dense filled"]["plan"] == 8 * n
    assert by_name["frame filled"]["plan"] == by_name["frame mixed filled"]["plan"] == 17 * h
    assert by_name["series exact"]["plan"] == 9 * (cap // 9) == cap
    for name in ("series filled", "frame filled", "frame mixed filled"):
        result = by_name[name]
        assert result["refusal"] is not None and "physical memory" in result["refusal"], result
        peak = required_interval_peak(result)
        assert peak < cap // 8, result
    for name in ("series unfilled", "series dense filled", "series exact"):
        assert by_name[name]["refusal"] is None, by_name[name]


def test_row_exports_are_catalogued_and_admitted(host_cap_library):
    assert volas.Row._export_catalog() == ["to_numpy", "to_numpy_object", "to_numpy_dtype", "to_dict"]
    frame = volas.DataFrame.from_arrow(pa.table({
        "b": pa.array([2.5]), "a": pa.array([7], type=pa.int64()), "t": pa.array(["xy"]),
        "d": pa.array([0], type=pa.timestamp("ns")), "k": pa.array([True]), "n": pa.array([None], type=pa.int64()),
    }))
    row = frame.iloc[0]
    got = row.to_dict()
    assert list(got) == ["b", "a", "t", "d", "k", "n"]
    assert got["b"] == 2.5 and type(got["b"]) is float
    assert got["a"] == 7 and type(got["a"]) is int
    assert got["t"] == "xy" and isinstance(got["d"], volas.Timestamp) and got["k"] is True
    assert got["n"] is volas.NA
    assert row._export_plan("to_dict") > 0
    with pytest.raises(TypeError, match="missing values"):
        row.to_numpy()
    with pytest.raises(TypeError, match="missing values"):
        row._export_plan("to_numpy")
    assert row.to_numpy(dtype="object")[-1] is volas.NA
    assert row._export_plan("to_numpy_object") > 0
    numeric = volas.DataFrame.from_arrow(pa.table({"x": pa.array([1.5]), "y": pa.array([3], type=pa.int32())})).iloc[0]
    result = numeric.to_numpy()
    assert result.tolist() == [1.5, 3] and result.dtype == object and type(result[1]) is int
    assert numeric.to_numpy(dtype="float64").tolist() == [1.5, 3.0]
    assert numeric._export_plan("to_numpy_dtype", dtype="float64") == 2 * 8
    wide = volas.DataFrame.from_arrow(pa.table({"x": pa.array([2**60], type=pa.int64())})).iloc[0]
    assert wide.to_numpy().dtype == np.int64 and wide.to_numpy().tolist() == [2**60]
    assert wide.to_numpy(dtype="float64").tolist() == [float(2**60)]
    inexact = volas.DataFrame({"x": [2**60 + 1]}).iloc[0]
    with pytest.raises(OverflowError, match="not exactly representable"):
        inexact.to_numpy(dtype="float64")
    with pytest.raises(ValueError):
        row._export_plan("items")

    # A wide row: its float array fits the cap, its dict (boxed names, boxed
    # values and the dict's tables) does not, and is refused before it exists.
    results = _capped("""
        import pyarrow as pa
        width = cap // 64
        frame = volas.DataFrame.from_arrow(pa.table({f"column{j}": pa.array([j + 0.5]) for j in range(width)}), copy=False)
        row = frame.iloc[0]
        def as_array(export):
            out = export()
            return out if hasattr(out, "tolist") else __import__("numpy").array(list(out.values()))
        report("to_numpy", row._export_plan("to_numpy"), lambda: as_array(row.to_numpy))
        report("to_dict", row._export_plan("to_dict"), lambda: as_array(row.to_dict))
    """, host_cap_library)
    by_name = {result["name"]: result for result in results}
    assert by_name["to_numpy"]["refusal"] is None and by_name["to_numpy"]["plan"] == 8 * (by_name["to_numpy"]["cap"] // 64)
    assert by_name["to_dict"]["plan"] > by_name["to_dict"]["cap"]
    assert by_name["to_dict"]["refusal"] is not None and "physical memory" in by_name["to_dict"]["refusal"]

    # A dict's plan holds every table it replaced: its measured peak stays
    # within the plan's upper bound.
    out = run_measuring_child(textwrap.dedent("""
        import gc, json, pyarrow as pa, volas
        frame = volas.DataFrame.from_arrow(pa.table({f"column{j:06d}": pa.array([j + 0.5]) for j in range(60_000)}))
        row = frame.iloc[0]
        plan = row._export_plan("to_dict")
        row.to_dict()
        gc.collect()
        gc.disable()
        with measure_interval() as measurement:
            out = row.to_dict()
        print(json.dumps({"plan": plan, **measurement}))
    """))
    result = json.loads(out.splitlines()[-1])
    plan, peak = result["plan"], required_interval_peak(result)
    assert peak <= plan * 1.01, (plan, peak)
