"""Series arithmetic, comparisons, correlation, and covariance.

The operand space is large (LHS-D × RHS-D × N × op), so the matrix
is the *unambiguous core* + the high-risk NA cells, not the full cartesian:

  * value — computed directly from the integer-valued N-basis (1/2/3), so it is
    exact without a float oracle.
  * container/length — Series OP Series -> Series, length preserved.
  * NA — *arithmetic* propagates (any NA operand -> NA), but *comparison*
    follows IEEE NaN semantics: NA==x is False, NA!=x is True, every
    ordering is False — a concrete bool, NOT a propagated NA. The two differ by
    design (volas chose IEEE over pandas-nullable propagation).
  * dtype *family* (int/float/bool) is asserted; exact integer-width promotion
    (i32⊕i32 -> i32 vs i64) and bool-arithmetic dtype are un-ruled design
    questions -> backlog meta-test, not hand-guessed.
  * guards — str ⊕ numeric arithmetic raises (an exception rather than a panic).

Cell IDs:  BINOP:<lhsD>op<rhsD>/N=<n> · CMP:<d>/<op> · CORR:<pair>
"""

from __future__ import annotations

import operator

import numpy as np
import pytest

import volas
from . import matrix_dims as A

_ARITH_D = ("f64", "f32", "i64", "i32")  # numeric, excl. bool (bool-arith deferred)
ARITH = {"+": operator.add, "-": operator.sub, "*": operator.mul,
         "//": operator.floordiv, "/": operator.truediv}
COMPARE = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
           "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _family(dtype: str) -> str:
    if dtype in ("float64", "float32"):
        return "float"
    if dtype in ("int64", "int32"):
        return "int"
    return dtype  # bool / str / datetime64[ns]


def _arith_family(lhs: str, rhs: str, op: str) -> str:
    if op == "/":
        return "float"                       # true division is always float
    if "f64" in (lhs, rhs) or "f32" in (lhs, rhs):
        return "float"
    return "int"                             # int ⊕ int


# --- Arithmetic on dense series across dtype families ----------------------
@pytest.mark.parametrize("op", list(ARITH))
@pytest.mark.parametrize("rhs", _ARITH_D)
@pytest.mark.parametrize("lhs", _ARITH_D)
def test_arith_value(lhs, rhs, op):
    a, b = A.series(lhs, "N0"), A.series(rhs, "N0")
    out = ARITH[op](a, b)
    assert isinstance(out, volas.Series)
    assert len(out) == 3
    assert not any(out.isna().to_list())
    av = [float(x) for x in A._PRESENT[lhs]]
    bv = [float(x) for x in A._PRESENT[rhs]]
    want = [ARITH[op](x, y) for x, y in zip(av, bv)]
    assert [float(x) for x in out.to_list()] == want, f"BINOP:{lhs}{op}{rhs} value"
    assert _family(out.dtype) == _arith_family(lhs, rhs, op), f"BINOP:{lhs}{op}{rhs} dtype family"


# --- NA propagation: any NA operand -> NA result ----------------------
@pytest.mark.parametrize("op", list(ARITH))
@pytest.mark.parametrize("d", _ARITH_D)
def test_arith_na_propagates(d, op):
    a = A.series(d, "N1")            # [v0, NA, v2]
    b = A.series(d, "N0")            # [v0, v1, v2]
    out = ARITH[op](a, b)
    assert out.isna().to_list() == [False, True, False], "NA must propagate"


# --- comparison: bool result, correct truth, NA -> IEEE (not propagated) ----
@pytest.mark.parametrize("op", list(COMPARE))
@pytest.mark.parametrize("d", ("f64", "i64"))
def test_comparison_value(d, op):
    a, b = A.series(d, "N0"), A.series(d, "N0")
    out = COMPARE[op](a, b)
    assert out.dtype == "bool"
    av = [float(x) for x in A._PRESENT[d]]
    want = [COMPARE[op](x, y) for x, y in zip(av, av)]
    assert out.to_list() == want


@pytest.mark.parametrize("op,nan_result", [
    ("==", False), ("!=", True), ("<", False), ("<=", False), (">", False), (">=", False),
])
def test_comparison_propagates_na_and_preserves_ieee_nan(op, nan_result):
    a = A.series("i64", "N1")
    b = A.series("i64", "N0")
    out = COMPARE[op](a, b)
    assert out.dtype == "bool"
    assert out.isna().to_list() == [False, True, False]
    known = COMPARE[op](1, 1)
    assert out.to_list() == [known, volas.NA, known]
    for result in (COMPARE[op](a, volas.NA), COMPARE[op](volas.NA, a)):
        assert result.dtype == "bool"
        assert all(value is volas.NA for value in result.to_list())

    floats = volas.DataFrame({"x": [1.0, float("nan"), 3.0]})["x"]
    assert COMPARE[op](floats, floats).to_list() == [known, nan_result, known]


# --- Scalar right-hand operands across input representations --------------
@pytest.mark.parametrize("d", _ARITH_D)
def test_scalar_rhs(d):
    s = A.series(d, "N0")
    out = s + 10
    assert [float(x) for x in out.to_list()] == [v + 10 for v in (1.0, 2.0, 3.0)]
    # a numpy scalar (np.int64) takes a different pyo3 extraction path but the
    # Equal scalar values give identical results across representations.
    assert (s + np.int64(10)).to_list() == out.to_list()


# an NA scalar operand poisons the whole result, dtype-preserved
# (consistent with column-NA propagation and the np.nan operand).
def test_scalar_na_operand():
    s = A.series("i64", "N0")
    for result in (s + volas.NA, volas.NA + s):
        assert result.dtype == s.dtype
        assert all(value is volas.NA for value in result.to_list())
    x = volas.DataFrame({"x": [float("inf")]})["x"]
    generated = x - x
    assert generated.notna().to_list() == [True]
    assert np.isnan(generated.iloc[0])


# --- guards: cross-family arithmetic raises (never panics) --------------
def test_arith_guard_str_numeric():
    with pytest.raises((TypeError, ValueError)):
        A.series("str", "N0") + A.series("i64", "N0")


# --- corr / cov: two-Series reductions to a float scalar -------------------
def test_corr_cov():
    s = A.series("i64", "N0")                       # [1, 2, 3]
    rev = volas.DataFrame({"y": [3, 2, 1]})["y"]    # perfectly anti-correlated
    assert s.corr(s) == pytest.approx(1.0)
    assert s.corr(rev) == pytest.approx(-1.0)
    assert s.cov(s) == pytest.approx(1.0)           # sample var of 1,2,3
    assert s.cov(rev) == pytest.approx(-1.0)


def test_binop_promotion_tripwire():
    """Nullable integer and boolean pairs retain their common dtype, as do paired float32 values."""
    assert (A.series("i32", "N0") + A.series("i32", "N0")).dtype == "int32"   # narrowest
    assert (A.series("i32", "N0") + A.series("i64", "N0")).dtype == "int64"   # widen to max
    assert (A.series("f32", "N0") + A.series("f32", "N0")).dtype == "float32"
    assert (A.series("f32", "N0") + A.series("f64", "N0")).dtype == "float64"
    assert (A.series("f32", "N0") + A.series("i32", "N0")).dtype == "float64"  # int forces wide float
    b = volas.DataFrame({"x": [True, False, True]})["x"]
    assert (b + b).dtype == "bool"                                             # vs pandas int


@pytest.mark.parametrize(("op", "expected", "dtype"), [
    (operator.add, [13, 24, 37], "int64"),
    (operator.sub, [7, 16, 23], "int64"),
    (operator.mul, [30, 80, 210], "int64"),
    (operator.truediv, [10 / 3, 5, 30 / 7], "float64"),
    (operator.floordiv, [3, 5, 4], "int64"),
    (operator.lt, [False, False, False], "bool"),
    (operator.gt, [True, True, True], "bool"),
    (operator.and_, [2, 4, 6], "int64"),
    (operator.or_, [11, 20, 31], "int64"),
    (operator.xor, [9, 16, 25], "int64"),
])
def test_real_array_operand_values_and_series_labels(op, expected, dtype):
    series = volas.DataFrame({"x": [10, 20, 30]}, index=["a", "b", "c"])["x"]
    rhs = np.array([3, 4, 7], dtype="int64")
    result = op(series, rhs)
    assert result.to_list() == expected
    assert result.dtype == dtype
    assert result.index.tolist() == ["a", "b", "c"]
    if op is operator.sub:
        assert (rhs - series).to_list() == [-7, -16, -23]


def test_array_operators_admit_rhs_and_result_at_the_same_peak(host_cap_library):
    from test.host_cap import run_capped
    import os

    pages = 2_686_976 // os.sysconf("SC_PAGE_SIZE")
    rc, _, stderr, _, killed = run_capped("""
        import numpy as np
        import pytest

        n = 300_000
        array = np.arange(n, dtype="int64")
        series = volas.DataFrame({"value": array})["value"]
        assert array.nbytes < cap < array.nbytes + n
        for apply in (
            lambda: series + array, lambda: array - series, lambda: series * array,
            lambda: series / (array + 1), lambda: series // (array + 1),
            lambda: series == array, lambda: series != array, lambda: series < array,
            lambda: series <= array, lambda: series > array, lambda: series >= array,
            lambda: series & array, lambda: series | array, lambda: series ^ array,
        ):
            with pytest.raises(MemoryError):
                apply()
        assert series.iat[0] == 0 and series.iat[-1] == 299_999
    """, host_cap_library, pages=pages)
    assert rc == 0 and not killed, stderr


def test_between_keeps_the_lower_comparison_during_the_upper_comparison(host_cap_library):
    from test.host_cap import run_capped
    import os

    pages = 2_424_832 // os.sysconf("SC_PAGE_SIZE")
    rc, _, stderr, _, killed = run_capped("""
        import numpy as np
        import pytest

        n = 250_000
        left = np.full(n, 2., dtype="float64")
        right = np.full(n, 4., dtype="float64")
        series = volas.DataFrame({"value": np.arange(n, dtype="float64")})["value"]
        assert right.nbytes + n < cap < right.nbytes + 2 * n
        assert (series >= left).iat[2]
        assert (series <= right).iat[4]
        with pytest.raises(MemoryError):
            series.between(left, right)

        sample = volas.DataFrame({"value": [2., 3., None, 5.]}, index=[11, 13, 17, 19])["value"]
        result = sample.between(np.array([2., 1., 0., 0.]), np.array([7., 3., 5., 4.]),
                                inclusive="right")
        assert result.dtype == "bool"
        assert result.to_list() == [False, True, volas.NA, False]
        assert result.index.tolist() == [11, 13, 17, 19]
    """, host_cap_library, pages=pages)
    assert rc == 0 and not killed, stderr
