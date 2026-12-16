"""The public API inventory and its contract test coverage.

Every public symbol has a contract test group or a documented exclusion.
The manifest compares the declared names against the extension's runtime surface.
"""

from __future__ import annotations

import inspect

import pytest

import volas
import volas_rs

# --- shared operator / protocol dispositions -------------------------------
_COMPARE = {"__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"}
_ARITH = {
    "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__",
    "__radd__", "__rsub__", "__rmul__", "__rtruediv__", "__rfloordiv__",
}
_LOGIC = {"__and__", "__or__", "__xor__", "__invert__", "__rand__", "__ror__", "__rxor__"}


def _ops(*sets, subject):
    return {name: subject for s in sets for name in s}


# --- the manifest: {class: {member: disposition}} --------------------------
CLASSIFICATION: dict[str, dict[str, str]] = {
    "DataFrame": {
        **_ops(_COMPARE, subject="binary operations"),
        "__new__": "construction", "__getitem__": "indexing", "__setitem__": "indexing",
        "__hash__": "ignore:object identity", "__bool__": "metadata", "__len__": "metadata",
        "__contains__": "metadata", "__iter__": "metadata", "__array_priority__": "binary operations", "__repr__": "metadata", "__str__": "metadata",
        "_repr_html_": "metadata", "to_string": "metadata",
        "abs": "elementwise", "round": "elementwise", "clip": "elementwise", "cumsum": "elementwise", "cummax": "elementwise",
        "cummin": "elementwise", "cumprod": "elementwise", "shift": "elementwise", "diff": "elementwise", "ffill": "elementwise", "bfill": "elementwise",
        "count": "reductions", "sem": "reductions", "skew": "reductions", "kurt": "reductions", "describe": "reductions",
        # Core per-column reductions.
        **{m: "reductions" for m in ("sum", "mean", "min", "max", "prod", "var", "std",
                             "median", "quantile", "idxmax", "idxmin", "all",
                             "any", "nunique")},
        **{m: "ordering" for m in ("value_counts", "mode", "nlargest", "nsmallest",
                             "drop_duplicates", "duplicated")},
        **{m: "binary operations" for m in ("isin", "replace")},
        **{m: "elementwise" for m in ("interpolate", "rolling", "expanding", "ewm")},
        "corr": "binary operations", "cov": "binary operations",
        "fillna": "fills and masks", "where": "fills and masks", "mask": "fills and masks", "dropna": "fills and masks",
        **{m: "missingness" for m in ("isna", "notna", "isnan", "isfinite", "na_count", "nan_count", "fill_nan", "drop_nans")},
        "sort_index": "ordering", "rank": "ordering", "drop": "ordering", "reset_index": "ordering", "set_index": "ordering",
        "iloc": "indexing", "loc": "indexing", "at": "indexing", "iat": "indexing",
        "__array__": "conversion and interchange",
        "to_numpy": "conversion and interchange", "to_pandas": "conversion and interchange", "to_csv": "conversion and interchange", "astype": "conversion and interchange",
        "to_masked_array": "conversion and interchange",
        "fill_into": "conversion and interchange",
        "to_arrow": "conversion and interchange", "from_arrow": "conversion and interchange", "from_pandas": "conversion and interchange", "__arrow_c_stream__": "conversion and interchange",
        "exec": "directives",
        "cumulate": "state and mutation", "append": "state and mutation", "fulfill": "state and mutation",
        "tz": "timezones", "tz_localize": "timezones", "tz_convert": "timezones",
        "copy": "metadata", "equals": "metadata", "rename": "metadata",
        "columns": "metadata", "shape": "metadata", "index": "metadata", "dtypes": "metadata",
        "is_computed": "metadata", "ready": "metadata",
        "_physical_height": "ignore:windowed-internal (memory-bound test hook)",
        "_export_plan": "ignore:export-internal (export plan test hook)",
        "_export_catalog": "ignore:export-internal (export plan catalog test hook)",
        "head": "ordering", "tail": "ordering",
        # get_column is the
        # compute-free safe accessor — df[name] EXECUTES a directive when the
        # name is not an existing column (an injection surface for external
        # names); get_column only fetches, KeyError otherwise. Kept + documented.
        "get_column": "indexing",
    },
    "Series": {
        **_ops(_COMPARE, _ARITH, _LOGIC, subject="binary operations"),
        "__new__": "ignore:no public Series constructor", "__getitem__": "indexing", "__setitem__": "indexing",
        "__hash__": "ignore:object identity", "__bool__": "metadata", "__len__": "metadata",
        "__array__": "conversion and interchange", "__array_priority__": "binary operations",
        "__contains__": "indexing", "__iter__": "metadata", "__reversed__": "metadata", "__repr__": "metadata", "__str__": "metadata", "to_string": "metadata",
        "abs": "elementwise", "round": "elementwise", "clip": "elementwise", "cumsum": "elementwise", "cummax": "elementwise",
        "cummin": "elementwise", "cumprod": "elementwise", "shift": "elementwise", "diff": "elementwise", "ffill": "elementwise", "bfill": "elementwise",
        "acos": "elementwise", "asin": "elementwise", "atan": "elementwise", "ceil": "elementwise", "cos": "elementwise", "cosh": "elementwise",
        "exp": "elementwise", "floor": "elementwise", "ln": "elementwise", "log10": "elementwise", "sin": "elementwise", "sinh": "elementwise",
        "sqrt": "elementwise", "tan": "elementwise", "tanh": "elementwise",
        "sum": "reductions", "mean": "reductions", "prod": "reductions", "min": "reductions", "max": "reductions", "var": "reductions",
        "std": "reductions", "median": "reductions", "sem": "reductions", "skew": "reductions", "kurt": "reductions", "count": "reductions",
        "nunique": "reductions", "any": "reductions", "all": "reductions", "idxmax": "reductions", "idxmin": "reductions",
        "quantile": "reductions", "describe": "reductions",
        "corr": "binary operations", "cov": "binary operations",
        "fillna": "fills and masks", "where": "fills and masks", "mask": "fills and masks", "dropna": "fills and masks",
        **{m: "missingness" for m in ("isna", "notna", "isnan", "isfinite", "na_count", "nan_count", "fill_nan", "drop_nans")},
        "sort_values": "ordering", "rank": "ordering", "unique": "ordering", "head": "ordering", "tail": "ordering",
        "iloc": "indexing", "loc": "indexing",
        "to_numpy": "conversion and interchange", "to_list": "conversion and interchange", "astype": "conversion and interchange", "to_pandas": "conversion and interchange",
        "to_masked_array": "conversion and interchange",
        "_export_plan": "ignore:export-internal (export plan test hook)",
        "_export_catalog": "ignore:export-internal (export plan catalog test hook)",
        "to_arrow": "conversion and interchange", "from_arrow": "conversion and interchange",
        "__arrow_c_array__": "conversion and interchange", "__arrow_c_schema__": "conversion and interchange",
        "__dlpack__": "conversion and interchange", "__dlpack_device__": "conversion and interchange",
        "name": "metadata", "dtype": "metadata", "index": "metadata", "shape": "metadata", "equals": "metadata",
        "tz": "timezones", "tz_localize": "timezones", "tz_convert": "timezones",
        "dt": "datetime accessors",
        # the owner-confirmed align cluster, landed:
        **{m: "ordering" for m in ("value_counts", "mode", "nlargest", "nsmallest",
                             "drop_duplicates", "duplicated", "sort_index",
                             "is_monotonic_increasing", "is_monotonic_decreasing",
                             "is_unique")},
        **{m: "binary operations" for m in ("isin", "between", "replace")},
        **{m: "elementwise" for m in ("interpolate",)},
        **{m: "metadata" for m in ("reset_index", "rename", "copy", "to_frame",
                             "to_dict", "items")},
        "iat": "indexing", "at": "indexing",
        **{m: "elementwise" for m in ("rolling", "expanding", "ewm")},
    },
    "Row": {
        "__new__": "ignore:no public Row constructor",
        **{m: "Row" for m in ("__eq__", "__ne__", "__len__", "__iter__", "__contains__", "get", "keys", "values", "items")},
        **_ops(_COMPARE - {"__eq__", "__ne__"}, subject="ignore:Row ordering is unsupported"),
        "__hash__": "ignore:unhashable mapping", "__getitem__": "Row", "name": "Row", "to_numpy": "Row", "__array__": "Row", "to_dict": "Row",
        "__repr__": "metadata", "__str__": "metadata", "to_string": "metadata",
        "_export_plan": "ignore:export-internal (export plan test hook)",
        "_export_catalog": "ignore:export-internal (export plan catalog test hook)",
    },
    "Timestamp": {
        **_ops(_COMPARE, subject="datetime scalars"),
        "__array_priority__": "datetime scalars",
        "__add__": "datetime scalars", "__sub__": "datetime scalars", "__radd__": "datetime scalars", "__rsub__": "datetime scalars",
        "__new__": "construction", "__hash__": "datetime scalars", "__repr__": "metadata", "__str__": "metadata",
        "year": "datetime scalars", "month": "datetime scalars", "day": "datetime scalars", "hour": "datetime scalars", "minute": "datetime scalars",
        "second": "datetime scalars", "weekday": "datetime scalars", "strftime": "datetime scalars",
        "to_numpy": "datetime scalars", "to_pydatetime": "datetime scalars", "value": "datetime scalars", "tz": "datetime scalars",
        # Pandas-compatible datetime operations.
        **{m: "datetime scalars" for m in (
            "microsecond", "nanosecond", "quarter", "dayofweek", "day_of_week",
            "isoweekday", "dayofyear", "day_of_year", "week", "weekofyear",
            "isocalendar", "days_in_month", "daysinmonth", "is_month_start",
            "is_month_end", "is_quarter_start", "is_quarter_end", "is_year_start",
            "is_year_end", "is_leap_year", "day_name", "month_name", "date",
            "time", "replace", "floor", "ceil", "round", "normalize",
            "tz_localize", "tz_convert", "astimezone", "utcoffset", "tzname",
            "dst", "tzinfo", "timestamp", "to_datetime64", "isoformat", "unit",
            "as_unit", "now", "today",
        )},
    },
    "TimeFrame": {
        "__new__": "ignore:no public TimeFrame constructor",
        "__repr__": "metadata", "__str__": "metadata",
        **{p: "state and mutation" for p in ("s1", "m1", "m3", "m5", "m15", "m30", "H1", "H2", "H4",
                              "H6", "H8", "H12", "D1", "D3", "W1", "M1", "Y1")},
    },
    "NAType": {
        "__new__": "ignore:singleton", "__bool__": "metadata", "__repr__": "metadata",
    },
    "DataFrameILoc": {"__getitem__": "indexing", "__setitem__": "indexing", "__new__": "ignore:accessor"},
    "DataFrameLoc": {"__getitem__": "indexing", "__setitem__": "indexing", "__new__": "ignore:accessor"},
    "DataFrameIat": {"__getitem__": "indexing", "__setitem__": "indexing", "__new__": "ignore:accessor"},
    "DataFrameAt": {"__getitem__": "indexing", "__setitem__": "indexing", "__new__": "ignore:accessor"},
    "SeriesILoc": {"__getitem__": "indexing", "__setitem__": "indexing", "__new__": "ignore:accessor"},
    "SeriesLoc": {"__getitem__": "indexing", "__setitem__": "indexing", "__new__": "ignore:accessor"},
    "SeriesIat": {"__getitem__": "indexing", "__setitem__": "indexing", "__new__": "ignore:accessor"},
    "SeriesAt": {"__getitem__": "indexing", "__setitem__": "indexing", "__new__": "ignore:accessor"},
    # window aggregator results (like the indexers: in the stub for typing, not
    # in the runtime __all__ — reached only through rolling()/expanding()/ewm()).
    "Rolling": {**{m: "window methods" for m in ("count", "nunique", "sum", "mean", "median", "min", "max", "var", "std", "sem", "skew", "kurt", "quantile", "rank", "first", "last")},
                "corr": "window methods", "cov": "window methods", "__new__": "ignore:accessor"},
    "Expanding": {**{m: "window methods" for m in ("count", "nunique", "sum", "mean", "median", "min", "max", "var", "std", "sem", "skew", "kurt", "quantile", "rank", "first", "last")},
                  "corr": "window methods", "cov": "window methods", "__new__": "ignore:accessor"},
    "Ewm": {**{m: "window methods" for m in ("mean", "sum", "var", "std", "corr", "cov")},
            "__new__": "ignore:accessor"},
    "DatetimeAccessor": {
        **{m: "datetime accessors" for m in (
            "year", "month", "day", "hour", "minute", "second", "microsecond",
            "nanosecond", "dayofweek", "day_of_week", "weekday", "dayofyear",
            "day_of_year", "quarter", "days_in_month", "daysinmonth",
            "is_month_start", "is_month_end", "is_quarter_start",
            "is_quarter_end", "is_year_start", "is_year_end", "is_leap_year",
            "day_name", "month_name", "strftime", "normalize", "floor", "ceil",
            "round", "isocalendar", "tz", "unit",
        )},
        "__new__": "ignore:accessor",
    },
    "RollingFrame": {**{m: "window methods" for m in ("count", "nunique", "sum", "mean", "median", "min", "max", "var", "std", "sem", "skew", "kurt", "quantile", "rank", "first", "last")}, "__new__": "ignore:accessor"},
    "ExpandingFrame": {**{m: "window methods" for m in ("count", "nunique", "sum", "mean", "median", "min", "max", "var", "std", "sem", "skew", "kurt", "quantile", "rank", "first", "last")}, "__new__": "ignore:accessor"},
    "EwmFrame": {**{m: "window methods" for m in ("mean", "sum", "var", "std")},
                 "__new__": "ignore:accessor"},
    "VolasError": {}, "DTypeError": {}, "UnsupportedDTypeError": {},
    "OutOfBoundsError": {}, "PrecisionLossError": {}, "InvalidCastValueError": {},
    "DirectiveError": {}, "DirectiveSyntaxError": {}, "DirectiveValueError": {},
}

TOPLEVEL = {
    "read_csv": "conversion and interchange", "to_datetime": "conversion and interchange",
    "tz_database": "timezones",
    "directive_stringify": "directives", "directive_lookback": "directives",
    "__version__": "ignore:package metadata",
    "errors": "ignore:exception hierarchy submodule",
    "NA": "ignore:singleton instance — NAType has its own class coverage",
}

_DUNDER_KEEP = set(_COMPARE) | set(_ARITH) | set(_LOGIC) | {
    "__getitem__", "__setitem__", "__bool__", "__len__", "__contains__", "__iter__",
    "__array__", "__array_priority__", "__reversed__", "__hash__", "__repr__", "__str__", "__new__",
    # Arrow PyCapsule protocol — public interop surface, covered alongside __array__.
    "__arrow_c_array__", "__arrow_c_schema__", "__arrow_c_stream__",
    # DLPack protocol — zero-copy numeric export, covered alongside __array__.
    "__dlpack__", "__dlpack_device__",
}


def _public_members(cls) -> set[str]:
    out = set()
    for n in vars(cls):
        if n.startswith("__") and n not in _DUNDER_KEEP:
            continue
        out.add(n)
    return out


def _resolve(name: str):
    return getattr(volas_rs, name, None) or getattr(volas, name, None)


def test_every_public_symbol_has_a_disposition():
    """No unknown public symbol, no orphan classification."""
    problems = []
    for cls_name, mapping in CLASSIFICATION.items():
        cls = _resolve(cls_name)
        assert cls is not None, f"manifest names a missing class {cls_name}"
        runtime = _public_members(cls)
        classified = set(mapping)
        for unknown in runtime - classified:
            problems.append(f"UNKNOWN public symbol {cls_name}.{unknown} — classify it")
        for orphan in classified - runtime:
            problems.append(f"ORPHAN classification {cls_name}.{orphan} — not on the runtime surface")
    # top-level: every non-class name in __all__ (functions + value singletons)
    top_runtime = {n for n in volas.__all__ if not inspect.isclass(getattr(volas, n))}
    for unknown in top_runtime - set(TOPLEVEL):
        problems.append(f"UNKNOWN top-level {unknown}")
    for orphan in set(TOPLEVEL) - top_runtime:
        problems.append(f"ORPHAN top-level {orphan}")
    assert not problems, "manifest drift:\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("name", [
    name for name, members in CLASSIFICATION.items()
    if members.get("__new__", "").startswith("ignore:")
])
def test_factory_only_classes_reject_direct_construction(name):
    cls = _resolve(name)
    for args, kwargs in [((), {}), ((1,), {"value": 2})]:
        with pytest.raises(TypeError) as caught:
            cls(*args, **kwargs)
        assert str(caught.value) == f"No constructor defined for {name}"


def test_no_unclassified_class_on_the_surface():
    """Every public class is in the manifest — including the REACHED-only
    classes (accessor / window result types) that never appear in `__all__`.
    The universe is reflected from the extension module itself, so a newly
    registered pyclass must have a manifest entry."""
    universe = {n for n in volas.__all__ if inspect.isclass(getattr(volas, n))}
    universe |= {n for n in dir(volas_rs)
                 if not n.startswith("_") and inspect.isclass(getattr(volas_rs, n))}
    for cls_name in sorted(universe | {"NAType"}):
        assert cls_name in CLASSIFICATION, f"public class {cls_name} not in manifest"


def test_removals_landed_and_reversal_kept():
    """The removed unify and tolist methods are absent from the
    runtime surface. get_column is kept as the
    compute-free safe accessor vs df[name]'s directive execution)."""
    import volas
    assert not hasattr(volas.TimeFrame, "unify")
    assert not hasattr(volas.DataFrame({"x": [1]})["x"], "tolist")
    assert hasattr(volas.DataFrame({"x": [1]}), "get_column")
    assert CLASSIFICATION["DataFrame"]["get_column"] == "indexing"


@pytest.mark.parametrize(("spelling", "canonical", "value"), [
    ("float64", "float64", 2.),
    ("double", "float64", 2.),
    ("float32", "float32", 2.),
    ("single", "float32", 2.),
    ("int64", "int64", 2),
    ("long", "int64", 2),
    ("int32", "int32", 2),
    ("i32", "int32", 2),
    ("bool", "bool", True),
    ("boolean", "bool", True),
    ("str", "str", "plain"),
    ("string", "str", "plain"),
    ("datetime64[ns]", "datetime64[ns]", "2024-01-01"),
    ("datetime", "datetime64[ns]", "2024-01-01"),
])
def test_dtype_spellings_return_the_canonical_dtype(spelling, canonical, value):
    frame = volas.DataFrame({"x": [value]}, dtype=spelling)
    assert frame["x"].dtype == canonical
