"""Every export allocates exactly the buffers its plan lists.

An export's plan (``_export_plan``) enumerates the buffers it builds: boxed
objects, pointer arrays, masks and their inverses, source and converted cells,
output arrays and the buffers pandas builds from them. The export admits the
plan's peak, then allocates those buffers in the order the plan lists them, and
refuses any other. The catalog of exports with a plan (``_export_catalog``)
generates the property test below: each export runs on every column kind (the
narrow int32 and float32 included), with no, some and only missing cells, with
and without ``na_value``, in a fresh process on input it owns in anonymous
memory, and its interval peak (``test.export_peak_measurement``) is held to the
plan (``within_plan``). A plan raises exactly when its export does.
"""

import itertools
import json
import sys
import textwrap

import pytest

import volas

from .export_peak_measurement import required_interval_peak, run_child, run_measuring_child
from .harness.admission_bounds import (
    export_matrix_bounds, labelled_export_bounds, run_capped_with_env,
)
from .test_series_admission_plans import within_plan

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="measures the macOS or Linux footprint")

ROWS = 2_000_000

# The statement each catalog export runs on its owner ``o``, with the keyword
# arguments ``kw`` (``na_value`` when the case fills); the exports that take a
# fill; and the arguments the plan of each takes beside the fill.
STATEMENTS = {
    ("Series", "to_list"): "o.to_list()",
    ("Series", "items"): "o.items()",
    ("Series", "to_dict"): "o.to_dict()",
    ("Series", "to_numpy"): "o.to_numpy(**kw)",
    ("Series", "to_numpy_object"): "o.to_numpy(dtype='object', **kw)",
    ("Series", "index"): "o.index",
    ("Series", "to_numpy_dtype"): "o.to_numpy(dtype=DTYPE, **kw)",
    ("Series", "to_pandas"): "o.to_pandas()",
    ("Series", "to_pandas_numpy"): "o.to_pandas(dtype_backend='numpy')",
    ("Series", "to_pandas_arrow"): "o.to_pandas(dtype_backend='pyarrow')",
    ("Series", "to_masked_array"): "o.to_masked_array()",
    ("DataFrame", "to_numpy"): "o.to_numpy(**kw)",
    ("DataFrame", "to_numpy_object"): "o.to_numpy(dtype='object', **kw)",
    ("DataFrame", "index"): "o.index",
    ("DataFrame", "exec"): "o.exec('x', **kw)",
    ("DataFrame", "exec_object"): "o.exec('x', dtype='object', **kw)",
    ("DataFrame", "to_numpy_dtype"): "o.to_numpy(dtype=DTYPE, **kw)",
    ("DataFrame", "exec_dtype"): "o.exec('x', dtype=DTYPE, **kw)",
    ("DataFrame", "to_pandas"): "o.to_pandas()",
    ("DataFrame", "to_pandas_numpy"): "o.to_pandas(dtype_backend='numpy')",
    ("DataFrame", "to_pandas_arrow"): "o.to_pandas(dtype_backend='pyarrow')",
    ("DataFrame", "to_masked_array"): "o.to_masked_array()",
    ("Row", "to_numpy"): "o.to_numpy()",
    ("Row", "to_numpy_object"): "o.to_numpy(dtype='object')",
    ("Row", "to_numpy_dtype"): "o.to_numpy(dtype=DTYPE, **kw)",
    ("Row", "to_dict"): "o.to_dict()",
}
FILLED = {"to_numpy", "to_numpy_object", "exec", "exec_object", "to_numpy_dtype", "exec_dtype"}
PLAN_ARGUMENTS = {"exec": {"directive": "x"}, "exec_object": {"directive": "x"}, "exec_dtype": {"directive": "x"}}
# The exports converting to an explicit dtype, and the dtype each case of a
# kind converts to: a narrower or wider number, a native float64, a sized
# integer for bools, fixed-width Unicode for text and a coarser datetime unit.
TYPED = {"to_numpy_dtype", "exec_dtype"}
DTYPES = {
    "float": "float32", "float32": "float64", "int": "int32", "int32": "int64",
    "bool": "int8", "text": "U", "datetime": "datetime64[s]", "mixed": "U",
}

# Each kind's cells (an expression of the row ``i``, as a NumPy array of
# ``N`` rows), its Arrow type, and the fill a case passes as ``na_value``.
KINDS = {
    "float": ("np.arange(N) * 0.5", "pa.float64()", "0.0"),
    "float32": ("np.arange(N, dtype=np.float32) * np.float32(0.5)", "pa.float32()", "0.0"),
    "int": ("np.arange(N) + (1 << 30)", "pa.int64()", "0"),
    "int32": ("np.arange(N, dtype=np.int32) + (1 << 20)", "pa.int32()", "0"),
    "bool": ("np.arange(N) % 3 == 0", "pa.bool_()", "False"),
    "text": ("np.array(['%040d' % i for i in range(N)], dtype=object)", "pa.string()", "''"),
    "datetime": ("np.arange(N) * 1_000_000_007", "pa.timestamp('ns')", "np.datetime64(0, 'ns')"),
}
# A bool cell takes a byte where a number takes eight (a narrow number four), so
# a bool or narrow table has more rows: each of its buffers is then past the
# allocator's medium blocks, which it serves from regions it may keep resident
# when freed.
ROWS_OF = {"bool": 10_000_000, "int32": 4_000_000, "float32": 4_000_000}
# A frame of mixed columns: a float, an int and a text column.
MIXED = ("float", "int", "text")
# Which rows are missing: none, every seventh, or every row.
MISSING = {"none": "np.zeros(N, dtype=bool)", "some": "np.arange(N) % 7 == 3", "all": "np.ones(N, dtype=bool)"}
# The row labels of an index export: a range, ints, text and instants.
INDEXES = {
    "range": None,
    "int": ("np.arange(N) * 3 + (1 << 31)", "pa.int64()"),
    "text": ("np.array(['%012d' % i for i in range(N)], dtype=object)", "pa.string()"),
    "datetime": ("np.arange(N) * 60_000_000_000", "pa.timestamp('ns')"),
}


CATALOG = {
    owner: [name for o, name in STATEMENTS if o == owner]
    for owner in ("Series", "DataFrame", "Row")
}


def _cases():
    # A Row's exports hold a cell per column, far below a page: they are
    # checked against their plan by test_export_allocation.
    for owner, names in CATALOG.items():
        if owner == "Row":
            continue
        for name in names:
            if name == "index":
                yield from ((owner, name, labels, "none", False) for labels in INDEXES)
                continue
            kinds = [*KINDS, "mixed"] if owner == "DataFrame" and not name.startswith("exec") else list(KINDS)
            for kind, missing in itertools.product(kinds, MISSING):
                for filled in (False, True) if name in FILLED else (False,):
                    yield owner, name, kind, missing, filled


CASES = list(_cases())


@pytest.fixture(scope="module")
def table_file(tmp_path_factory):
    """``path(columns, missing, index)``: an Arrow IPC file another process
    wrote, holding ``ROWS`` cells of each kind in ``columns`` (named ``x``,
    ``y``, ...) with ``missing`` rows missing, and an ``index`` key column
    ``k``; each case copies it into memory it owns before its interval, so
    building it never counts."""
    files = {}

    def path(columns: tuple[str, ...], missing: str, index: str) -> str:
        key = (columns, missing, index)
        if key not in files:
            target = tmp_path_factory.mktemp("tables") / f"{len(files)}.arrow"
            fields = [
                f"{name!r}: pa.array({KINDS[kind][0]}, type={KINDS[kind][1]}, mask={MISSING[missing]})"
                for name, kind in zip("xyz", columns)
            ]
            if INDEXES[index] is not None:
                fields.append(f"'k': pa.array({INDEXES[index][0]}, type={INDEXES[index][1]})")
            run_child(textwrap.dedent(f"""
                import numpy as np, pyarrow as pa
                N = {max(ROWS_OF.get(kind, ROWS) for kind in columns)}
                table = pa.table({{{", ".join(fields)}}})
                with pa.OSFile({str(target)!r}, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)
            """))
            files[key] = str(target)
        return files[key]

    return path


def _measure(owner: str, name: str, kind: str, missing: str, filled: bool, path: str, labels: str = "range") -> dict:
    """Run one export in a fresh interpreter and return its error or the most
    memory it holds at once."""
    index = kind if name == "index" else labels
    fill = KINDS.get(kind, KINDS["float"])[2] if filled else None
    statement = STATEMENTS[(owner, name)]
    frame = "volas.DataFrame.from_arrow(table, copy=True)"
    if index != "range":
        frame += ".set_index('k')"
    setup = f"o = {frame}" if owner == "DataFrame" else f"o = {frame}['x']"
    out = run_measuring_child(textwrap.dedent(f"""
        import gc, json, numpy as np, pyarrow as pa, volas
        # The input is copied into memory the child owns, and the mapped
        # file released: its pages never count.
        with pa.memory_map({path!r}) as source:
            table = pa.ipc.open_file(source).read_all()
            {setup}
            del table
        DTYPE = {DTYPES.get(kind)!r}
        kw = {{}} if {fill!r} is None else {{"na_value": {fill}}}
        result = {{"rows": len(o)}}
        small = o.iloc[0:2]
        def run(o):
            return {statement}
        try:
            run(small)
        except Exception:
            pass
        gc.collect()
        gc.disable()
        with measure_interval() as measurement:
            try:
                out = run(o)
                result["out_len"] = len(out)
            except Exception as error:
                result["error"] = type(error).__name__
        print(json.dumps({{**result, **measurement}}))
    """))
    return json.loads(out.splitlines()[-1])


def _expected_error(owner: str, name: str, kind: str, missing: str, filled: bool) -> str | None:
    """Exact expected exception class (or None for success) derived from the
    public export contract for each of the 647 catalog cases."""
    if name in ("to_numpy", "exec"):
        if missing != "none" and not filled and kind in ("bool", "int", "int32", "mixed"):
            return "DTypeError"
        return None
    if name in ("to_numpy_dtype", "exec_dtype"):
        if kind == "datetime" and missing != "all":
            return "PrecisionLossError"
        if kind == "mixed" and filled:
            return "DTypeError"
        if missing != "none" and not filled and kind in ("bool", "int", "int32", "text", "mixed"):
            return "DTypeError"
        return None
    return None


@pytest.mark.parametrize(("owner", "name", "kind", "missing", "filled"), CASES)
def test_an_export_holds_what_its_plan_lists(table_file, owner, name, kind, missing, filled):
    assert (owner, name) in STATEMENTS, f"catalog export {owner}.{name} has no statement in this test"
    if name == "index":
        path = table_file(("float",), "none", kind)
    else:
        path = table_file(MIXED if kind == "mixed" else (kind, kind), missing, "range")
    result = _measure(owner, name, kind, missing, filled, path)
    if "peak_error" in result:
        required_interval_peak(result)
    expected_error = _expected_error(owner, name, kind, missing, filled)
    actual_error = result.get("error")
    assert actual_error == expected_error, (
        f"{owner}.{name} {kind} {missing} filled={filled}: expected {expected_error!r}, got {actual_error!r}"
    )
    if expected_error is not None:
        return
    peak = required_interval_peak(result)
    assert result["out_len"] == result["rows"], result
    lo, hi = export_matrix_bounds(owner, name, kind, missing, filled, result["rows"])
    assert lo <= peak <= hi, (
        f"{owner}.{name} {kind} {missing} filled={filled}: peak {peak} outside [{lo}, {hi}]"
    )


# The exports that box each row's label beside its value, on every kind of
# index: a label is priced as the export boxes it.
@pytest.mark.parametrize("labels", [labels for labels in INDEXES if labels != "range"])
@pytest.mark.parametrize("name", ["items", "to_dict"])
def test_a_labelled_export_holds_what_its_plan_lists(table_file, host_cap_library, name, labels):
    result = _measure("Series", name, "float", "none", False, table_file(("float",), "none", labels), labels)
    assert "error" not in result, result
    peak = required_interval_peak(result)
    assert result["out_len"] == result["rows"], result
    lo, hi = labelled_export_bounds(name, labels, result["rows"])
    assert lo <= peak <= hi, f"Series.{name} on a {labels} index: peak {peak} outside [{lo}, {hi}]"
    # Capped-memory boundary: at a cap fitting only value+index raw storage (~16-20 B/row)
    # but below boxed labels+values, the export refuses with MemoryError; at a smaller
    # row count it succeeds.
    stmt = STATEMENTS[("Series", name)]
    idx_expr, idx_type = INDEXES[labels]
    body = textwrap.dedent(f"""
        import numpy as np, pyarrow as pa, pytest
        N = cap // 32
        tbl = pa.table({{
            "x": pa.array(np.arange(N) * 0.5, type=pa.float64()),
            "k": pa.array({idx_expr}, type={idx_type}),
        }})
        o = volas.DataFrame.from_arrow(tbl, copy=False).set_index("k")["x"]
        with pytest.raises(MemoryError, match="physical memory"):
            {stmt}
        n_fit = cap // 512
        o_fit = volas.DataFrame.from_arrow(tbl.slice(0, n_fit), copy=False).set_index("k")["x"]
        o = o_fit
        out = {stmt}
        assert len(out) == n_fit
    """)
    rc, stdout, stderr, _, killed = run_capped_with_env(body, host_cap_library, pages=64)
    assert not killed and rc == 0, (name, labels, rc, stdout, stderr)


# The public members of each owner that export its values (the manifest's
# "conversion and interchange" members, and the materializing ``items``,
# ``to_dict``, ``index`` and ``exec``; a Row's ``to_numpy`` and ``to_dict``):
# each is a catalog export, for every dtype it takes, or states why it has no
# plan. A new export is neither until it is added to the catalog.
ENTRY_POINTS = {
    "Series": {
        "to_list": "to_list", "items": "items", "to_dict": "to_dict", "index": "index",
        "to_numpy": ("to_numpy", "to_numpy_object", "to_numpy_dtype"),
        "__array__": ("to_numpy", "to_numpy_object", "to_numpy_dtype"),
        "astype": "exempt: a column operation, admitted by the core's column-op plan",
        "to_pandas": ("to_pandas", "to_pandas_numpy", "to_pandas_arrow"),
        "to_masked_array": "to_masked_array",
        "to_arrow": "exempt: hands the column to pyarrow without a copy",
        "from_arrow": "exempt: an import",
        "__arrow_c_array__": "exempt: borrows the column's buffers",
        "__arrow_c_schema__": "exempt: a schema capsule",
        "__dlpack__": "exempt: borrows the column, or its own admitted copy",
        "__dlpack_device__": "exempt: no buffer",
    },
    "DataFrame": {
        "index": "index", "exec": ("exec", "exec_object", "exec_dtype"),
        "to_numpy": ("to_numpy", "to_numpy_object", "to_numpy_dtype"),
        "__array__": ("to_numpy", "to_numpy_object", "to_numpy_dtype"),
        "astype": "exempt: a column operation, admitted by the core's column-op plan",
        "fill_into": "exempt: writes into the caller's array",
        "to_pandas": ("to_pandas", "to_pandas_numpy", "to_pandas_arrow"),
        "to_masked_array": "to_masked_array",
        "to_csv": "exempt: text, admitted by its own byte count",
        "to_arrow": "exempt: hands the frame to pyarrow without a copy",
        "from_arrow": "exempt: an import",
        "from_pandas": "exempt: an import",
        "__arrow_c_stream__": "exempt: borrows the frame's buffers",
    },
    "Row": {
        "to_numpy": ("to_numpy", "to_numpy_object", "to_numpy_dtype"),
        "__array__": ("to_numpy", "to_numpy_object", "to_numpy_dtype"),
        "to_dict": "to_dict",
        "items": "exempt: a mapping view over the row's cells",
    },
}


@pytest.mark.parametrize("owner", ["Series", "DataFrame", "Row"])
def test_the_catalog_covers_every_export(owner):
    from .test_public_api_manifest import CLASSIFICATION

    exports = {m for m, subject in CLASSIFICATION[owner].items() if subject == "conversion and interchange"}
    if owner == "Row":
        # A Row's members are audited as one subject; its materializing ones.
        exports = {"to_numpy", "__array__", "to_dict"} & set(CLASSIFICATION[owner])
    entries = ENTRY_POINTS[owner]
    assert exports | ({"items", "to_dict", "index", "exec"} & set(CLASSIFICATION[owner])) == set(entries), (
        "an export member is neither in the plan catalog nor exempt"
    )
    planned = {
        name for target in entries.values() if not str(target).startswith("exempt")
        for name in ((target,) if isinstance(target, str) else target)
    }
    assert planned == set(CATALOG[owner]) == {name for o, name in STATEMENTS if o == owner}


def test_a_plan_names_only_a_catalog_export():
    import numpy as np

    s = volas.DataFrame({"x": [0.5, None, np.nan, 2.5]})["x"]
    df = volas.DataFrame({"x": np.array([0.5, np.nan, 2.5])})
    for owner in (s, df, df.iloc[0]):
        assert not hasattr(owner, "_export_plan")
        assert not hasattr(type(owner), "_export_catalog")
    # A fill replaces only missing (NA) cells, leaving valid NaN untouched.
    unfilled = s.to_numpy()
    filled = s.to_numpy(na_value=0)
    assert np.isnan(unfilled[1]) and np.isnan(unfilled[2])
    assert filled[1] == 0.0 and np.isnan(filled[2])
    filled_typed = s.to_numpy(dtype="float64", na_value=0)
    assert filled_typed[1] == 0.0 and np.isnan(filled_typed[2])
    valid_nan = df["x"]
    # Capped-memory proof that valid-NaN-only fill admits no mask lives in
    # test_export_allocation.py::test_filled_native_export_prices_output_and_mask_together.
    np.testing.assert_array_equal(valid_nan.to_numpy(dtype="float64", na_value=0), valid_nan.to_numpy(dtype="float64"))
    full = volas.DataFrame({"x": np.array([0.5, 1.5])})
    assert full.to_numpy(dtype="object", na_value=0).tolist() == [[0.5], [1.5]]


def test_an_export_reads_the_allocator_at_every_admission(host_cap_library):
    # Boxed exports remain admitted under tracemalloc with the same exact results.
    out = run_child(textwrap.dedent("""
        import json, tracemalloc, numpy as np, volas
        n = 1000
        s = volas.DataFrame({"x": np.arange(n) * 0.5})["x"]
        expected = [i * 0.5 for i in range(n)]
        exports = {
            "to_list": lambda: s.to_list(),
            "items": lambda: s.items(),
            "to_dict": lambda: s.to_dict(),
            "to_numpy_object": lambda: s.to_numpy(dtype="object").tolist(),
            "index": lambda: s.index.tolist(),
        }
        before_values = {name: export() for name, export in exports.items()}
        tracemalloc.start()
        traced_values = {name: export() for name, export in exports.items()}
        tracemalloc.stop()
        after_list = s.to_list()
        print(json.dumps({
            "values_match": traced_values == before_values,
            "to_list_exact": traced_values["to_list"] == expected and after_list == expected,
            "items_exact": traced_values["items"] == list(enumerate(expected)),
            "to_dict_exact": traced_values["to_dict"] == dict(enumerate(expected)),
            "to_numpy_object_exact": traced_values["to_numpy_object"] == expected,
            "index_exact": traced_values["index"] == list(range(n)),
        }))
    """))
    result = json.loads(out.splitlines()[-1])
    assert result["values_match"], result
    assert result["to_list_exact"], result
    assert result["items_exact"], result
    assert result["to_dict_exact"], result
    assert result["to_numpy_object_exact"], result
    assert result["index_exact"], result

    # Admission invariance under tracemalloc: at n = cap // 10, `index` needs
    # only n * 8 <= cap bytes and succeeds, while all four boxed exports exceed
    # cap and refuse with MemoryError (both untraced and under tracemalloc);
    # at n_fit = cap // 256, all four boxed exports succeed under tracemalloc.
    body = textwrap.dedent("""
        import tracemalloc, numpy as np, pyarrow as pa, pytest
        n_over = cap // 10
        n_fit = cap // 256
        arr_over = pa.array(np.arange(n_over, dtype=np.float64) * 0.5)
        arr_fit = arr_over.slice(0, n_fit)
        for mode in ("untraced", "traced"):
            if mode == "traced":
                tracemalloc.start()
            s_over = volas.Series.from_arrow(arr_over, copy=False)
            assert len(s_over.index) == n_over
            for op in (
                lambda: s_over.to_list(),
                lambda: s_over.items(),
                lambda: s_over.to_dict(),
                lambda: s_over.to_numpy(dtype="object"),
            ):
                with pytest.raises(MemoryError, match="physical memory"):
                    op()
            del s_over
            s_fit = volas.Series.from_arrow(arr_fit, copy=False)
            assert len(s_fit.to_list()) == n_fit
            assert len(s_fit.items()) == n_fit
            assert len(s_fit.to_dict()) == n_fit
            assert len(s_fit.to_numpy(dtype="object")) == n_fit
            del s_fit
            if mode == "traced":
                tracemalloc.stop()
    """)
    rc, stdout, stderr, _, killed = run_capped_with_env(body, host_cap_library, pages=64)
    assert not killed and rc == 0, (rc, stdout, stderr)
