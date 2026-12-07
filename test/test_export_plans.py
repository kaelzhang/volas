"""Every export allocates exactly the buffers its plan lists.

An export's plan (``_export_plan``) enumerates the buffers it builds: boxed
objects, pointer arrays, masks and their inverses, kept-row tables and output
arrays. The export admits the plan's peak, then allocates those buffers in the
order the plan lists them, and refuses any other. The catalog of exports with a
plan (``_export_catalog``) generates the property test below: each export runs
on every column kind, with no, some and only missing cells, with and without
``na_value``, in a fresh process, and its peak is held to the plan
(``within_plan``). A plan raises exactly when its export does.
"""

import itertools
import json
import sys
import textwrap

import pytest

import volas

from .test_series_admission_plans import _run, within_plan

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="measures the macOS or Linux footprint")

ROWS = 2_000_000

# The process's footprint since the last reset: on macOS the kernel's interval
# maximum of the physical footprint (reset right before the export, so nothing
# the setup held counts), elsewhere the lifetime resident maximum. The reset
# first hands the memory the C allocator keeps for blocks the setup freed back
# to the system, so the export cannot reuse it unseen.
INTERVAL = """
import ctypes, os, resource, sys

class _Usage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(36)]

_libc = ctypes.CDLL(None)
if sys.platform == "darwin":
    _proc = ctypes.CDLL("/usr/lib/libproc.dylib")

def reset():
    # The current footprint, which the interval maximum now starts from.
    if sys.platform == "darwin":
        _libc.malloc_zone_pressure_relief(None, ctypes.c_size_t(0))
        assert _proc.proc_reset_footprint_interval(os.getpid()) == 0
    else:
        _libc.malloc_trim(ctypes.c_size_t(0))
    return usage()[0]

def usage():
    # (current, maximum since the last reset) footprint.
    if sys.platform == "darwin":
        u = _Usage()
        assert _proc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(u)) == 0
        return u.f7, u.f33  # ri_phys_footprint, ri_interval_max_phys_footprint
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return peak, peak
"""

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
    ("DataFrame", "to_numpy"): "o.to_numpy(**kw)",
    ("DataFrame", "to_numpy_object"): "o.to_numpy(dtype='object', **kw)",
    ("DataFrame", "index"): "o.index",
    ("DataFrame", "exec"): "o.exec('x', **kw)",
    ("DataFrame", "exec_object"): "o.exec('x', dtype='object', **kw)",
}
FILLED = {"to_numpy", "to_numpy_object", "exec", "exec_object"}
PLAN_ARGUMENTS = {"exec": {"directive": "x"}, "exec_object": {"directive": "x"}}

# Each kind's cells (an expression of the row ``i``, as a NumPy array of
# ``N`` rows), its Arrow type, and the fill a case passes as ``na_value``.
KINDS = {
    "float": ("np.arange(N) * 0.5", "pa.float64()", "0.0"),
    "int": ("np.arange(N) + (1 << 30)", "pa.int64()", "0"),
    "bool": ("np.arange(N) % 3 == 0", "pa.bool_()", "False"),
    "text": ("np.array(['%040d' % i for i in range(N)], dtype=object)", "pa.string()", "''"),
    "datetime": ("np.arange(N) * 1_000_000_007", "pa.timestamp('ns')", "np.datetime64(0, 'ns')"),
}
# A bool cell takes a byte where a number takes eight, so a bool table has more
# rows: each of its buffers is then past the allocator's medium blocks, which
# it serves from regions it may keep resident when freed.
ROWS_OF = {"bool": 10_000_000}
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


def _catalog(owner: str) -> list[str]:
    cls = getattr(volas, owner)
    return list(cls._export_catalog()) if hasattr(cls, "_export_catalog") else []


CATALOG = {owner: _catalog(owner) for owner in ("Series", "DataFrame")}


def _cases():
    for owner, names in CATALOG.items():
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
    ``k``; memory-mapped by each case, so building it never counts."""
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
            _run(textwrap.dedent(f"""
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
    """Run one export in a fresh interpreter: its plan (or the error the plan
    raises), then the export's own error or the most it holds at once."""
    index = kind if name == "index" else labels
    fill = KINDS.get(kind, KINDS["float"])[2] if filled else None
    statement = STATEMENTS[(owner, name)]
    frame = "volas.DataFrame.from_arrow(table, copy=False)"
    if index != "range":
        frame += ".set_index('k')"
    setup = f"o = {frame}" if owner == "DataFrame" else f"o = {frame}['x']"
    plan_kwargs = dict(PLAN_ARGUMENTS.get(name, {}))
    out = _run(INTERVAL + textwrap.dedent(f"""
        import gc, json, numpy as np, pyarrow as pa, volas
        table = pa.ipc.open_file(pa.memory_map({path!r})).read_all()
        {setup}
        kw = {{}} if {fill!r} is None else {{"na_value": {fill}}}
        result = {{}}
        try:
            result["plan"] = o._export_plan({name!r}, **kw, **{plan_kwargs!r})
        except Exception as error:
            result["plan_error"] = type(error).__name__
        small = o.iloc[0:2]
        def run(o):
            return {statement}
        try:
            run(small)
        except Exception:
            pass
        gc.collect()
        gc.disable()
        base = reset()
        try:
            out = run(o)
        except Exception as error:
            result["error"] = type(error).__name__
        else:
            result["peak"] = usage()[1] - base
        print(json.dumps(result))
    """))
    return json.loads(out.splitlines()[-1])


@pytest.mark.parametrize(("owner", "name", "kind", "missing", "filled"), CASES)
def test_an_export_holds_what_its_plan_lists(table_file, owner, name, kind, missing, filled):
    assert (owner, name) in STATEMENTS, f"catalog export {owner}.{name} has no statement in this test"
    if name == "index":
        path = table_file(("float",), "none", kind)
    else:
        path = table_file(MIXED if kind == "mixed" else (kind, kind), missing, "range")
    result = _measure(owner, name, kind, missing, filled, path)
    if "plan_error" in result or "error" in result:
        # A plan names the export's own refusal, and only that.
        assert result.get("plan_error") == result.get("error"), result
        return
    plan, peak = result["plan"], result["peak"]
    # A dict's plan holds every table it replaced, which the allocator may or
    # may not keep resident: only the upper bound applies.
    held = peak <= plan * 1.01 if name == "to_dict" else within_plan(peak, plan)
    assert held, f"{owner}.{name} {kind} {missing} filled={filled}: plan {plan} peak {peak} ratio {peak / plan:.4f}"


# The exports that box each row's label beside its value, on every kind of
# index: a label is priced as the export boxes it.
@pytest.mark.parametrize("labels", [labels for labels in INDEXES if labels != "range"])
@pytest.mark.parametrize("name", ["items", "to_dict"])
def test_a_labelled_export_holds_what_its_plan_lists(table_file, name, labels):
    result = _measure("Series", name, "float", "none", False, table_file(("float",), "none", labels), labels)
    plan, peak = result["plan"], result["peak"]
    held = peak <= plan * 1.01 if name == "to_dict" else within_plan(peak, plan)
    assert held, f"Series.{name} on a {labels} index: plan {plan} peak {peak} ratio {peak / plan:.4f}"


# The public members of each owner that export its values (the manifest's
# "conversion and interchange" members, and the materializing ``items``,
# ``to_dict``, ``index`` and ``exec``): each is a catalog export, or states why
# it has no plan. A new export is neither until it is added to the catalog.
ENTRY_POINTS = {
    "Series": {
        "to_list": "to_list", "items": "items", "to_dict": "to_dict", "index": "index",
        "to_numpy": ("to_numpy", "to_numpy_object"), "__array__": ("to_numpy", "to_numpy_object"),
        "astype": "exempt: a column operation, admitted by the core's column-op plan",
        "to_pandas": "exempt: builds pandas objects through pandas (F181)",
        "to_arrow": "exempt: hands the column to pyarrow without a copy",
        "from_arrow": "exempt: an import",
        "__arrow_c_array__": "exempt: borrows the column's buffers",
        "__arrow_c_schema__": "exempt: a schema capsule",
        "__dlpack__": "exempt: borrows the column, or its own admitted copy",
        "__dlpack_device__": "exempt: no buffer",
    },
    "DataFrame": {
        "index": "index", "exec": ("exec", "exec_object"),
        "to_numpy": ("to_numpy", "to_numpy_object"), "__array__": ("to_numpy", "to_numpy_object"),
        "astype": "exempt: a column operation, admitted by the core's column-op plan",
        "fill_into": "exempt: writes into the caller's array",
        "to_pandas": "exempt: builds pandas objects through pandas (F181)",
        "to_csv": "exempt: text, admitted by its own byte count",
        "to_arrow": "exempt: hands the frame to pyarrow without a copy",
        "from_arrow": "exempt: an import",
        "from_pandas": "exempt: an import",
        "__arrow_c_stream__": "exempt: borrows the frame's buffers",
    },
}


@pytest.mark.parametrize("owner", ["Series", "DataFrame"])
def test_the_catalog_covers_every_export(owner):
    from .test_audit_manifest import CLASSIFICATION

    exports = {m for m, subject in CLASSIFICATION[owner].items() if subject == "conversion and interchange"}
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

    s = volas.DataFrame({"x": np.array([0.5, np.nan, 2.5])})["x"]
    df = volas.DataFrame({"x": np.array([0.5, np.nan, 2.5])})
    for owner, export, kwargs in [
        (s, "to_numpy_objects", {}), (df, "to_list", {}), (s, "to_list", {"na_value": 0}),
        (s, "index", {"na_value": 0}), (df, "exec", {}), (s, "to_numpy", {"directive": "x"}),
    ]:
        with pytest.raises((ValueError, TypeError)):
            owner._export_plan(export, **kwargs)
    # A fill changes a plan only where a cell is missing.
    assert s._export_plan("to_numpy", na_value=0) > s._export_plan("to_numpy")
    full = volas.DataFrame({"x": np.array([0.5, 1.5])})
    assert full._export_plan("to_numpy_object", na_value=0) == full._export_plan("to_numpy_object")


def test_an_export_reads_the_allocator_at_every_admission():
    # A first export prices pymalloc; tracemalloc started afterwards wraps the
    # allocator in hooks the model does not know, so the next export refuses.
    out = _run(textwrap.dedent("""
        import tracemalloc, numpy as np, volas
        s = volas.DataFrame({"x": np.arange(1000) * 0.5})["x"]
        s.to_list()
        tracemalloc.start()
        for export in ("s.to_list()", "s.items()", "s.to_dict()", "s.to_numpy(dtype='object')", "s.index"):
            try:
                eval(export)
            except RuntimeError as error:
                print(export, "RuntimeError", error)
            else:
                print(export, "admitted")
        tracemalloc.stop()
        s.to_list()
        print("stopped admitted")
    """))
    lines = out.splitlines()
    for line in lines[:4]:
        assert "RuntimeError cannot price Python objects from the interpreter's custom allocator" in line, out
    # A range index exports native ints: no object is priced.
    assert lines[4] == "s.index admitted" and lines[5] == "stopped admitted", out
