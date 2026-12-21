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
import os
import textwrap
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import volas
from test.export_peak_measurement import child_prelude, required_interval_peak, run_child, run_measuring_child
from test.host_cap import run_capped

RSS_LIMIT_BYTES = 256 * 1024 * 1024
MARKER = "EXPORT_ALLOCATION "


def _capped(body: str, library: Path, pages: int = 64) -> list[dict]:
    """Run `body` in a child under a host cap of `pages` pages, with `report`
    defined, and return what it reported."""
    script = _REPORT + textwrap.dedent(body)
    rc, stdout, stderr, peak, killed = run_capped(script, library, pages=pages, measure_peak=True)
    assert not killed and rc == 0, (rc, stdout, stderr, peak)
    assert peak < RSS_LIMIT_BYTES, peak
    return [json.loads(line[len(MARKER):]) for line in stdout.splitlines() if line.startswith(MARKER)]


# One capped export, reported as a MARKER line: its refusal or
# result, and the measured interval peak or its error.
_REPORT = """
import json
from test.export_peak_measurement import measure_interval

def report(name, operation):
    result = None
    with measure_interval() as measurement:
        try:
            result = operation()
        except MemoryError as error:
            refusal = str(error)
        else:
            refusal = None
    print("EXPORT_ALLOCATION " + json.dumps({
        "name": name, "refusal": refusal, **measurement, "cap": cap,
        "values": None if result is None or refusal else repr(result[:3].tolist()),
    }), flush=True)
    del result
"""


def _explicit_reference(cells: list, dtype: str, fill) -> np.ndarray:
    """NumPy's own conversion of the cells, each missing one replaced by `fill`."""
    return np.array([fill if cell is None else cell for cell in cells], dtype=object).astype(dtype)


def test_explicit_export_uses_one_admitted_working_set(host_cap_library):
    # Static export-plan ownership gate lives in crates/volas-python/tests/owner_gates.rs.
    # Explicit exports keep NumPy's values, dtypes and shapes.
    ints, floats = [1, None, 3, 2**20], [0.5, None, -2.25, 1e6]
    numeric = volas.DataFrame.from_arrow(pa.table({"i": pa.array(ints, type=pa.int64()), "f": pa.array(floats)}))
    with pytest.raises(ValueError, match="is not exactly representable as int32"):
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

    # The whole working set is admitted at once: an export exactly at the cap is
    # admitted, one past it refused before anything is allocated.
    results = _capped("""
        import numpy as np, pyarrow as pa
        # A float64 Series converted to float32 holds its source copy and the
        # converted cells at once: 12 bytes a row.
        n = cap // 12
        for name, rows in (("float32 at cap", n), ("float32 past cap", n + 1)):
            s = volas.Series.from_arrow(pa.array(np.arange(rows) * 0.5), copy=False)
            report(name, lambda: s.to_numpy(dtype="float32"))
            del s
        n_exec = (cap - 196_608) // 12
        for name, rows in (("exec float32 at cap", n_exec), ("exec float32 past cap", n_exec + 1)):
            f = volas.DataFrame.from_arrow(pa.table({"x": pa.array(np.arange(rows) * 0.5)}), copy=False)
            report(name, lambda: f.exec("x", dtype="float32"))
            del f
        # Import text while its offsets and payload fit the cap. The direct
        # fixed-width export can still reach it and exceed it by exactly one byte.
        cases = (
            ("text at cap", cap // 16, "S16"),
            ("text one row past cap", cap // 16 + 1, "S16"),
            ("text one byte past cap", 1, f"S{cap + 1}"),
        )
        for name, rows, dtype in cases:
            t = volas.Series.from_arrow(pa.array(["a"] * rows, type=pa.large_string()))
            report(name, lambda: t.to_numpy(dtype=dtype))
            del t
    """, host_cap_library, pages=max(24, 393_216 // os.sysconf("SC_PAGE_SIZE")))
    by_name = {result["name"]: result for result in results}
    assert set(by_name) == {
        "float32 at cap", "float32 past cap",
        "exec float32 at cap", "exec float32 past cap",
        "text at cap", "text one row past cap", "text one byte past cap",
    }, results
    cap = results[0]["cap"]
    for name in ("float32 at cap", "exec float32 at cap", "text at cap"):
        assert by_name[name]["refusal"] is None, by_name[name]
    for name in ("float32 past cap", "exec float32 past cap", "text one row past cap", "text one byte past cap"):
        result = by_name[name]
        assert result["refusal"] is not None and "physical memory" in result["refusal"], result
        peak = required_interval_peak(result)
        assert peak < cap // 8, result


def test_many_short_strings_pay_for_the_actual_conversion(host_cap_library):
    # Many short text cells: a direct fixed-width write (U, S) holds only its
    # output and mask and is admitted within the cap; every conversion that
    # boxes them (StringDType from text, object from text or numbers) prices its
    # boxes and is refused before it allocates. The cap lies between the
    # direct output and the boxed working set.
    results = _capped("""
        import numpy as np, pyarrow as pa
        n = cap // 20
        missing = np.arange(n) % 5 == 2
        text = volas.Series.from_arrow(pa.array(["ab"] * n, mask=missing, type=pa.large_string()), copy=False)
        numbers = volas.Series.from_arrow(pa.array(np.arange(n) * 0.5 + 1000.5), copy=False)
        cases = [
            ("U", text, dict(dtype="U", na_value="")),
            ("S", text, dict(dtype="S", na_value=b"")),
            ("U2 missing", text, dict(dtype="U2", na_value="")),
            ("T", text, dict(dtype="T", na_value="")),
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
            report(name, lambda: series.to_numpy(**kwargs))
    """, host_cap_library)
    by_name = {result["name"]: result for result in results}
    assert len(by_name) == 6, results
    for name in ("U", "S", "U2 missing"):
        result = by_name[name]
        assert result["refusal"] is None, result
        peak = required_interval_peak(result)
        assert peak <= result["cap"], result
    for name in ("T", "text object", "number object"):
        result = by_name[name]
        assert result["refusal"] is not None and "physical memory" in result["refusal"], result
        peak = required_interval_peak(result)
        assert peak < result["cap"] // 8, result


def test_tracing_allows_direct_and_boxed_exports_with_analytic_pricing(host_cap_library):
    out = run_child(child_prelude() + textwrap.dedent("""
        import json, tracemalloc, numpy as np, pyarrow as pa, volas
        cells = ["ab", None, "çé", "2020-01-01"]
        s = volas.Series.from_arrow(pa.array(cells))
        short = volas.Series.from_arrow(pa.array(cells[:3] + ["2020"]))
        frame = volas.DataFrame({"x": pa.array(["ab", None, "çé"])})
        direct = {
            "U": lambda: s.to_numpy(dtype="U", na_value=""),
            "U4": lambda: s.to_numpy(dtype="U4", na_value="-"),
            "U4 short": lambda: short.to_numpy(dtype="U4", na_value="-"),
            "S": lambda: volas.Series.from_arrow(pa.array(["ab", None, "c"])).to_numpy(dtype="S", na_value=b""),
            "frame U": lambda: frame.to_numpy(dtype="U", na_value=""),
            "exec U": lambda: frame.exec("x", dtype="U", na_value=""),
        }
        assert s.to_numpy(dtype="U4", na_value="-").tolist() == ["ab", "-", "çé", "2020"]
        boxed_text = volas.Series.from_arrow(pa.array(["2020-01-01", None]))
        numbers = volas.Series.from_arrow(pa.array(["1.5", "2"]))
        boxed = {
            "T": lambda: boxed_text.to_numpy(dtype="T", na_value=""),
            "object": lambda: numbers.to_numpy(dtype="object"),
        }
        untraced_direct = {name: export().tolist() for name, export in direct.items()}
        untraced_boxed = {name: repr(export().tolist()) for name, export in boxed.items()}
        tracemalloc.start()
        traced_direct = {name: export().tolist() for name, export in direct.items()}
        traced_boxed = {name: repr(export().tolist()) for name, export in boxed.items()}
        tracemalloc.stop()
        print(json.dumps({
            "direct_same": traced_direct == untraced_direct,
            "boxed_same": traced_boxed == untraced_boxed,
            "traced_boxed": traced_boxed,
            "untraced_direct": repr(untraced_direct),
        }))
    """))
    result = json.loads(out.splitlines()[-1])
    assert result["direct_same"], result
    assert result["boxed_same"], result
    assert result["traced_boxed"]["T"] == repr(["2020-01-01", ""])
    assert result["traced_boxed"]["object"] == repr(["1.5", "2"])

    # Admission under tracemalloc matches untraced admission: at a cap that fits
    # n * 8 pointer bytes but not the boxed objects, T and object refuse both
    # untraced and under tracemalloc; at a cap fitting the boxed peak, both succeed.
    results = _capped("""
        import tracemalloc, numpy as np, pyarrow as pa
        n_over = cap // 24
        n_fit = cap // 512
        for mode in ("untraced", "traced"):
            if mode == "traced":
                tracemalloc.start()
            t_over = volas.Series.from_arrow(pa.array(["2020-01-01"] * n_over, type=pa.large_string()), copy=False)
            t_fit = volas.Series.from_arrow(pa.array(["2020-01-01"] * n_fit, type=pa.large_string()), copy=False)
            report(f"{mode} T over", lambda: t_over.to_numpy(dtype="T", na_value=""))
            report(f"{mode} object over", lambda: t_over.to_numpy(dtype="object"))
            report(f"{mode} T fit", lambda: t_fit.to_numpy(dtype="T", na_value=""))
            report(f"{mode} object fit", lambda: t_fit.to_numpy(dtype="object"))
            del t_over, t_fit
            if mode == "traced":
                tracemalloc.stop()
    """, host_cap_library, pages=64)
    by_name = {entry["name"]: entry for entry in results}
    for mode in ("untraced", "traced"):
        for kind in ("T", "object"):
            over = by_name[f"{mode} {kind} over"]
            assert over["refusal"] is not None and "physical memory" in over["refusal"], over
            assert required_interval_peak(over) < over["cap"] // 8, over
            fit = by_name[f"{mode} {kind} fit"]
            assert fit["refusal"] is None, fit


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
        nan_vals = dense.copy()
        nan_vals[3::7] = np.nan
        nan_only = volas.Series.from_arrow(pa.array(nan_vals), copy=False)
        h = cap // 16 - 1
        sh = volas.Series.from_arrow(pa.array(dense[:h], mask=np.arange(h) % 7 == 3), copy=False)
        dh = volas.Series.from_arrow(pa.array(dense[:h]), copy=False)
        both = volas.DataFrame({"x": sh, "y": sh})
        mixed = volas.DataFrame({"x": sh, "y": dh})
        ne = cap // 9
        exact = volas.Series.from_arrow(pa.array(dense[:ne], mask=np.arange(ne) % 7 == 3), copy=False)
        cases = [
            ("series filled", s, dict(dtype="float64", na_value=0.0)),
            ("series unfilled", s, dict(dtype="float64")),
            ("series dense filled", d, dict(dtype="float64", na_value=0.0)),
            ("series valid_nan filled", nan_only, dict(dtype="float64", na_value=0.0)),
            ("frame filled", both, dict(dtype="float64", na_value=0.0)),
            ("frame mixed filled", mixed, dict(dtype="float64", na_value=0.0)),
            ("series exact", exact, dict(dtype="float64", na_value=0.0)),
        ]
        for name, owner, kwargs in cases:
            report(name, lambda: owner.to_numpy(**kwargs))
    """, host_cap_library, pages=72)
    by_name = {result["name"]: result for result in results}
    assert len(by_name) == 7, results
    cap = results[0]["cap"]
    for name in ("series filled", "frame filled", "frame mixed filled"):
        result = by_name[name]
        assert result["refusal"] is not None and "physical memory" in result["refusal"], result
        peak = required_interval_peak(result)
        assert peak < cap // 8, result
    for name in ("series unfilled", "series dense filled", "series valid_nan filled", "series exact"):
        assert by_name[name]["refusal"] is None, by_name[name]


def test_row_exports_are_catalogued_and_admitted(host_cap_library):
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
    with pytest.raises(TypeError, match="missing values"):
        row.to_numpy()
    assert row.to_numpy(dtype="object")[-1] is volas.NA
    numeric = volas.DataFrame.from_arrow(pa.table({"x": pa.array([1.5]), "y": pa.array([3], type=pa.int32())})).iloc[0]
    result = numeric.to_numpy()
    assert result.tolist() == [1.5, 3] and result.dtype == object and type(result[1]) is int
    assert numeric.to_numpy(dtype="float64").tolist() == [1.5, 3.0]
    wide = volas.DataFrame.from_arrow(pa.table({"x": pa.array([2**60], type=pa.int64())})).iloc[0]
    assert wide.to_numpy().dtype == np.int64 and wide.to_numpy().tolist() == [2**60]
    assert wide.to_numpy(dtype="float64").tolist() == [float(2**60)]
    inexact = volas.DataFrame({"x": [2**60 + 1]}).iloc[0]
    with pytest.raises(ValueError, match="not exactly representable"):
        inexact.to_numpy(dtype="float64")

    # A wide row: its float array fits the cap, its dict (boxed names, boxed
    # values and the dict's tables) does not, and is refused before it exists.
    results = _capped("""
        import pyarrow as pa
        # One supplementary character makes each boxed name use four bytes
        # per code point while the preceding ASCII remains one byte in Arrow.
        width = cap // 3600
        names = [f"column{j}".ljust(1023, "x") + "\U0001f600" for j in range(width)]
        assert sum(len(name) * 4 for name in names) > cap
        columns = {name: pa.array([j + 0.5]) for j, name in enumerate(names)}
        frame = volas.DataFrame.from_arrow(pa.table(columns), copy=False)
        row = frame.iloc[0]
        def as_array(export):
            out = export()
            return out if hasattr(out, "tolist") else __import__("numpy").array(list(out.values()))
        report("to_numpy", lambda: as_array(row.to_numpy))
        report("to_dict", lambda: as_array(row.to_dict))
    """, host_cap_library)
    by_name = {result["name"]: result for result in results}
    assert by_name["to_numpy"]["refusal"] is None
    assert by_name["to_dict"]["refusal"] is not None and "physical memory" in by_name["to_dict"]["refusal"]
    assert required_interval_peak(by_name["to_dict"]) < by_name["to_dict"]["cap"] // 8

    # Measuring a large row dict export succeeds within an independent byte model
    # of its 60,000 boxed keys, boxed floats, and CPython dict keys table.
    out = run_measuring_child(textwrap.dedent("""
        import gc, json, sys, pyarrow as pa, volas
        n = 60_000
        frame = volas.DataFrame.from_arrow(pa.table({f"column{j:06d}": pa.array([j + 0.5]) for j in range(n)}))
        row = frame.iloc[0]
        row.to_dict()
        gc.collect()
        gc.disable()
        with measure_interval() as measurement:
            out = row.to_dict()
        print(json.dumps({
            "count": len(out),
            "key_size": sys.getsizeof("column000000"),
            "val_size": sys.getsizeof(0.5),
            **measurement,
        }))
    """))
    result = json.loads(out.splitlines()[-1])
    peak = required_interval_peak(result)
    assert result["count"] == 60_000
    # 60,000 entries need 131,072 dict slots (2/3 * 131072 = 87381 >= 60000):
    # 4-byte index + 3 * 8 bytes per usable slot, up to 2x for table growth.
    slots = 131_072
    table_least = slots * 4 + 3 * 8 * (2 * slots // 3)
    table_most = table_least + 64 + 4096
    # Round each object size up to 16-byte pymalloc quantum for the upper bound.
    key_q = ((result["key_size"] + 15) // 16) * 16
    val_q = ((result["val_size"] + 15) // 16) * 16
    lower = 60_000 * (result["key_size"] + result["val_size"]) + table_least
    upper = int((60_000 * (key_q + val_q) + 2 * table_most) * 1.15)
    assert lower * 0.90 <= peak <= upper, (peak, lower, upper)
