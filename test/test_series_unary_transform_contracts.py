"""Shape-preserving Series transforms.

  abs round clip · cumsum cumprod cummax cummin · shift diff · ffill bfill ·
  15 math fns (acos…tanh)

Invariants: a unary op preserves the container (Series->Series) and length;
NA either propagates (math, abs, cum*) or is filled (ffill/bfill); values match
pandas exactly on the integer-valued basis.

Cell IDs:  elementwise.<fn>/D=<d>/N=<n>
"""

from __future__ import annotations

import math

import pytest

import volas
from . import matrix_dims as A

_NUM = ("f64", "f32", "i64", "i32")
_MATH = ("acos", "asin", "atan", "ceil", "cos", "cosh", "exp", "floor",
         "ln", "log10", "sin", "sinh", "sqrt", "tan", "tanh")

# Cumulative values for dense [1, 2, 3] and masked [1, NA, 3] (NA stays in place,
# the scan resumes past it — # pandas).
_CUM = {
    "cumsum": {"N0": [1, 3, 6], "N1": [1, None, 4]},
    "cumprod": {"N0": [1, 2, 6], "N1": [1, None, 3]},
    "cummax": {"N0": [1, 2, 3], "N1": [1, None, 3]},
    "cummin": {"N0": [1, 1, 1], "N1": [1, None, 1]},
}


def _vals_match(out, expected):
    mask = out.isna().to_list()
    assert mask == [e is None for e in expected]
    for got, exp, m in zip(out.to_list(), expected, mask):
        if not m:
            assert float(got) == float(exp)


# --- cumulative scans -------------------------------------------------------
@pytest.mark.parametrize("n", ("N0", "N1"))
@pytest.mark.parametrize("d", _NUM)
@pytest.mark.parametrize("fn", list(_CUM))
def test_cumulative(fn, d, n):
    out = getattr(A.series(d, n), fn)()
    assert isinstance(out, volas.Series) and len(out) == 3
    _vals_match(out, _CUM[fn][n])


# --- ffill / bfill ----------------------------------------------------------
@pytest.mark.parametrize("d", _NUM)
def test_ffill_bfill(d):
    s = A.series(d, "N1")            # [v0, NA, v2]
    _vals_match(s.ffill(), [1, 1, 3])
    _vals_match(s.bfill(), [1, 3, 3])
    # a leading hole has nothing to pull forward -> stays NA after ffill.
    lead = volas.DataFrame({"x": [None, 2.0, 3.0]})["x"]
    assert lead.ffill().isna().to_list() == [True, False, False]


# --- shift / diff (introduce NA at the boundary) ---------------------------
@pytest.mark.parametrize("d", _NUM)
def test_shift_diff(d):
    s = A.series(d, "N0")           # [1, 2, 3]
    _vals_match(s.shift(1), [None, 1, 2])
    _vals_match(s.shift(-1), [2, 3, None])
    _vals_match(s.diff(1), [None, 1, 1])


# --- abs / round / clip -----------------------------------------------------
def test_abs_round_clip():
    _vals_match(volas.DataFrame({"x": [-1.0, 2.0, -3.0]})["x"].abs(), [1, 2, 3])
    _vals_match(volas.DataFrame({"x": [1.27, 2.34]})["x"].round(1), [1.3, 2.3])
    _vals_match(A.series("f64", "N0").clip(1.5, 2.5), [1.5, 2.0, 2.5])
    # NA is preserved through abs.
    assert A.series("f64", "N1").abs().isna().to_list() == [False, True, False]


# --- the 15 math fns: NA propagation + shape + a value anchor --------------
@pytest.mark.parametrize("fn", _MATH)
def test_math_na_propagation_and_shape(fn):
    # 0.5 is inside every fn's domain (acos/asin need [-1,1], ln/sqrt need >0),
    # so the only missing output is the propagated input NA — not a domain NaN.
    s = volas.DataFrame({"x": [0.5, None, 0.5]})["x"]
    out = getattr(s, fn)()
    assert isinstance(out, volas.Series) and len(out) == 3
    assert out.isna().to_list() == [False, True, False], f"elementwise.{fn}: NA must propagate"


def test_math_value_anchors():
    _vals_match(volas.DataFrame({"x": [1.0, 4.0, 9.0]})["x"].sqrt(), [1.0, 2.0, 3.0])
    _vals_match(volas.DataFrame({"x": [0.0, 1.0]})["x"].exp(), [1.0, math.e])
    _vals_match(volas.DataFrame({"x": [1.0, 10.0]})["x"].log10(), [0.0, 1.0])
    _vals_match(volas.DataFrame({"x": [1.0, math.e]})["x"].ln(), [0.0, 1.0])


def test_reorders_distinguish_na_nan_and_keep_first_equal_zero():
    import numpy as np

    source = volas.DataFrame(
        {"x": [-0.0, 3.0, float("nan"), None, 0.0, 3.0, float("nan")]},
        index=[29, 11, 41, 17, 23, 31, 37],
    )["x"]
    unique = source.unique()
    assert unique.dtype == "float64"
    assert unique.index.tolist() == [0, 1, 2, 3]
    assert np.signbit(unique.iat[0]) and unique.iat[0] == 0.0
    assert unique.iat[1] == 3.0 and math.isnan(unique.iat[2])
    assert unique.iat[3] is volas.NA

    first = source.drop_duplicates()
    last = source.drop_duplicates(keep="last")
    assert first.index.tolist() == [29, 11, 41, 17]
    assert last.index.tolist() == [17, 23, 31, 37]
    assert np.signbit(first.iat[0]) and not np.signbit(last.iat[1])
    assert math.isnan(first.iat[2]) and math.isnan(last.iat[3])
    assert last.iat[0] is volas.NA

    ordered = source.sort_values()
    assert ordered.index.tolist() == [29, 23, 11, 31, 41, 37, 17]
    assert ordered.isna().to_list() == [False] * 6 + [True]
    assert ordered.isnan().to_list() == [False] * 4 + [True, True, False]
    by_label = source.sort_index()
    assert by_label.index.tolist() == [11, 17, 23, 29, 31, 37, 41]
    assert by_label.iat[0] == 3.0 and by_label.iat[1] is volas.NA
    assert not np.signbit(by_label.iat[2]) and np.signbit(by_label.iat[3])


def test_value_counts_uses_first_appearance_for_ties_and_excludes_missing():
    series = volas.DataFrame({"x": [9, 2, None, 7, 2, 9, 2]}, dtype="int32")["x"]
    counts = series.value_counts()
    assert counts.index.tolist() == [2, 9, 7]
    assert counts.to_list() == [3, 2, 1]
    assert counts.index.dtype.name == "int64"
    assert counts.dtype == "int64"
    normalized = series.value_counts(sort=False, normalize=True)
    assert normalized.index.tolist() == [9, 2, 7]
    assert normalized.to_list() == [2 / 6, 3 / 6, 1 / 6]
    assert normalized.dtype == "float64"
    with pytest.raises(ValueError, match="missing-label"):
        series.value_counts(dropna=False)


def test_index_order_and_gather_share_one_peak(host_cap_library):
    import os
    from test.host_cap import run_capped

    pages = 1_048_576 // os.sysconf("SC_PAGE_SIZE")
    rc, _, stderr, _, killed = run_capped("""
        import numpy as np
        import pytest

        values = np.arange(45_000, dtype="int64")
        labels = 17 + 3 * values + values % 2
        series = volas.DataFrame({"x": values}, index=labels)["x"]
        assert 2 * values.nbytes < cap < 3 * values.nbytes
        with pytest.raises(MemoryError):
            series.sort_index(ascending=False)
        assert series.iat[0] == 0 and series.iat[-1] == 44_999
        assert series.index[[0, -1]].tolist() == [17, 135_015]
    """, host_cap_library, pages=pages)
    assert rc == 0 and not killed, stderr


def test_value_counts_checks_unordered_labels_while_counts_are_live(host_cap_library):
    import os
    from test.host_cap import run_capped

    pages = 1_572_864 // os.sysconf("SC_PAGE_SIZE")
    rc, _, stderr, _, killed = run_capped("""
        import numpy as np
        import pytest

        rows, width = 8_000, 147
        order = np.random.default_rng(7).permutation(rows)
        labels = [f"{i:05}" + "u" * (width - 5) for i in order]
        series = volas.DataFrame({"x": labels})["x"]
        assert rows * width + (2 * rows + 1) * 8 < cap
        with pytest.raises(MemoryError, match="index label uniqueness table"):
            series.value_counts(sort=False)
        assert series.iat[0] == labels[0] and series.iat[-1] == labels[-1]
        small = series.head(3).value_counts(sort=False)
        assert small.index.tolist() == labels[:3]
        assert small.to_list() == [1, 1, 1]
    """, host_cap_library, pages=pages)
    assert rc == 0 and not killed, stderr
