"""Supported pandas-compatible methods and changes to the public name sets."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest

import volas

_pub = lambda o: {n for n in dir(o) if not n.startswith("_")}
_S = volas.DataFrame({"x": [1.0, 2.0, 3.0]})["x"]
_DF = volas.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})

# Supported pandas-compatible methods. The `change` directive computes
# percentage change. The pandas-compatible `dt` accessor belongs to Series.
_SERIES_IMPLEMENTED = {
    "tz_localize", "tz_convert",                                # Datetime timezone methods
    "value_counts", "mode", "isin", "between", "replace",
    "nlargest", "nsmallest", "drop_duplicates", "duplicated",
    "is_monotonic_increasing", "is_monotonic_decreasing", "is_unique",
    "reset_index", "sort_index", "rename", "copy", "to_frame", "to_dict", "items",
    "iat", "at",
    "rolling", "ewm", "expanding", "interpolate",
}
_DATAFRAME_IMPLEMENTED = {
    "sum", "mean", "min", "max", "prod", "var", "std", "median", "quantile",
    "idxmax", "idxmin", "all", "any", "nunique",
    "value_counts", "isin", "replace", "nlargest", "nsmallest",
    "drop_duplicates", "duplicated", "mode",
    "rolling", "ewm", "expanding", "interpolate",
}


@pytest.mark.parametrize("m", sorted(_SERIES_IMPLEMENTED))
def test_series_exposes_alignment_methods(m):
    assert hasattr(_S, m)


@pytest.mark.parametrize("m", sorted(_DATAFRAME_IMPLEMENTED))
def test_dataframe_exposes_alignment_methods(m):
    assert hasattr(_DF, m)


def test_series_exposes_the_datetime_accessor():
    """Series exposes `dt`. Its components are compared with pandas separately."""
    assert "dt" in _pub(_S)


# Accessors that optional third-party oracle libs register onto pandas classes at
# import (pandas' extension-accessor API), e.g. `pandas_ta` adds `DataFrame.ta` /
# `Series.ta`. They are not part of the pandas surface volas tracks, and whether
# they are present depends on test import order — exclude them so the snapshot is
# deterministic regardless of which parity test ran first.
_EXTERNAL_ACCESSORS = {"ta"}


def _missing_hash(pd_obj, vol_obj):
    names = sorted(_pub(pd_obj) - _pub(vol_obj) - _EXTERNAL_ACCESSORS)
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


def test_surface_drift_snapshot():
    """The SHA of the sorted name set
    of pandas members volas lacks. A +1/-1 swap (a method removed AND another
    added) leaves the count unchanged but changes the set -> trips here, forcing
    re-disposition. (pandas 3.0.x pinned; rerun the differential to see the diff.)"""
    snap = {
        "Series": _missing_hash(pd.Series(dtype="float64"), _S),
        "DataFrame": _missing_hash(pd.DataFrame(), _DF),
    }
    assert snap == {"Series": "f483e371d48cbbac", "DataFrame": "cd6988c37f8c0494"}, \
        f"surface name-set drift (recompute differential to locate): {snap}"
