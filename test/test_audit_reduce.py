"""Systematic audit — reductions (reduce): Series reductions to a scalar.

  sum mean prod min max median count nunique · idxmax idxmin · any all · describe

Value is first-class: the reductions are checked exactly against the
integer-valued N-basis with pandas NA-skip semantics (skipna defaults True, so a
hole is dropped, not propagated). The all-NA / empty edges have defined
identities (sum=0, prod=1, count=0) and missing-valued mean/min/max.

Cell IDs:  reductions.<reduction>/D=<d>/N=<n>
"""

from __future__ import annotations


import pytest

import volas
from . import audit_dims as A

_D = ("f64", "f32", "i64", "i32")

# Exact reduction values over the [1,2,3] basis, NA skipped (# pandas skipna).
_VALUES = {
    "sum": {"N0": 6, "N1": 4}, "prod": {"N0": 6, "N1": 3},
    "mean": {"N0": 2.0, "N1": 2.0}, "median": {"N0": 2.0, "N1": 2.0},
    "min": {"N0": 1, "N1": 1}, "max": {"N0": 3, "N1": 3},
    "count": {"N0": 3, "N1": 2}, "nunique": {"N0": 3, "N1": 2},
}
# Count and nunique have empty identities. Sum and product require min_count=0.
_DEFINED_EDGE = {"sum": 0, "prod": 1, "count": 0, "nunique": 0}
_MISSING_EDGE = ("mean", "min", "max", "median")


@pytest.mark.parametrize("n", ("N0", "N1"))
@pytest.mark.parametrize("d", _D)
@pytest.mark.parametrize("reduction", list(_VALUES))
def test_reduce_values(reduction, d, n):
    got = getattr(A.series(d, n), reduction)()
    assert float(got) == float(_VALUES[reduction][n]), f"reductions.{reduction}/D={d}/N={n}"


@pytest.mark.parametrize("n", ("N2", "N3"))
@pytest.mark.parametrize("reduction", list(_DEFINED_EDGE) + list(_MISSING_EDGE))
def test_reduce_allna_empty(reduction, n):
    operation = getattr(A.series("i64", n), reduction)
    got = operation()
    if reduction in ("sum", "prod"):
        assert got is volas.NA
        assert float(operation(min_count=0)) == float(_DEFINED_EDGE[reduction])
    elif reduction in _DEFINED_EDGE:
        assert float(got) == float(_DEFINED_EDGE[reduction]), f"reductions.{reduction}/N={n}"
    else:
        assert got is volas.NA, f"reductions.{reduction}/N={n} should be missing, got {got!r}"


@pytest.mark.parametrize("reduction", _MISSING_EDGE)
def test_reduce_allna_is_na_singleton(reduction):
    got = getattr(A.series("i64", "N2"), reduction)()
    assert got is volas.NA


# --- idxmax / idxmin: the index *label* of the extreme (value-faithful) -----
@pytest.mark.parametrize("n", ("N0", "N1"))
@pytest.mark.parametrize("d", _D)
def test_idxmax_idxmin(d, n):
    s = A.series(d, n)               # values 1,(NA),3 at labels 0,1,2
    assert s.idxmax() == 2           # label of the max (3)
    assert s.idxmin() == 0           # label of the min (1)


# --- any / all on bool ------------------------------------------------------
def test_any_all():
    def b(x):  # reductions return a numpy bool scalar
        return bool(x)
    assert b(volas.DataFrame({"x": [True, False, True]})["x"].any()) is True
    assert b(volas.DataFrame({"x": [True, False, True]})["x"].all()) is False
    assert b(volas.DataFrame({"x": [False, False]})["x"].any()) is False
    assert b(volas.DataFrame({"x": [True, True]})["x"].all()) is True
    # skipna default drops the hole.
    assert b(volas.DataFrame({"x": [True, None, True]})["x"].all()) is True


# --- describe: the standard 8-stat summary ---------------------------------
def test_describe_shape():
    d = A.series("f64", "N0").describe()
    assert isinstance(d, volas.Series)
    assert len(d) == 8                       # count mean std min 25% 50% 75% max
    assert d.loc["count"] == 3.0
    assert d.loc["min"] == 1.0 and d.loc["max"] == 3.0


# --- typed-order reductions: min/max/idxmax are ORDER-based, so they serve
# str (lexicographic) and datetime (instant order) — not the f64 funnel. The
# Datetime extrema return the original row labels.
@pytest.mark.parametrize("d,lo,hi", [
    ("str", "a", "c"),
    ("datetime", volas.Timestamp("2021-01-01", tz="UTC"), volas.Timestamp("2021-01-03", tz="UTC")),
])
@pytest.mark.parametrize("n", ("N0", "N1"))
def test_typed_order_min_max_idx(d, lo, hi, n):
    s = A.series(d, n)                  # basis a/b/c · 2021-01-01..03, NA skipped
    assert s.min() == lo and s.max() == hi
    assert s.idxmin() == 0 and s.idxmax() == 2
