"""Systematic audit — conversion and interchange (boundary): the export surface.

  Series.to_list / Series.to_numpy / __array__ / DataFrame.to_numpy

These leave the volas type-system, so the internal "no object dtype" lock
does NOT bind here — an object array at the boundary is legitimate (owner ruling,
to_numpy/to_pandas exist to produce system-external objects). Oracle is
`# pandas` for the export shape/values.

  * to_list — fully contract-clear: a python list, missing -> the volas.NA
    singleton, length preserved. Asserted across the whole D×N matrix.
  * to_numpy / __array__ — typed array, values preserved, for the no-NA states;
    the NA *representation* (object-with-NA vs float-with-NaN per source dtype)
    is an un-ruled boundary design choice -> backlog meta-test, not guessed.

Cell IDs:  TOLIST:<dtype>/N=<n> · TONUMPY:<dtype>/N=<n> · TONUMPY.frame/F=<f>
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import volas
from . import audit_dims as A

_NO_NA = ("N0", "N4")  # dense, single — present values, nothing missing


def _present_values(d: str, n: str):
    """The non-NA values, in order, that audit_dims.series(d, n) carries."""
    p = A._PRESENT[d]
    return {
        "N0": [p[0], p[1], p[2]],
        "N1": [p[0], p[2]],     # middle held out
        "N2": [], "N3": [],
        "N4": [p[0]],
    }[n]


# --- to_list: dtype-specific NA representation, full D×N --------------------
# Missing cells surface as the NA singleton for every dtype.
@pytest.mark.parametrize("n", A.NA_STATES)
@pytest.mark.parametrize("d", A.DTYPES)
def test_to_list_matrix(d, n):
    s = A.series(d, n)
    lst = s.to_list()
    assert isinstance(lst, list)
    assert len(lst) == len(s)
    miss = [x is volas.NA for x in lst]
    assert miss == s.isna().to_list(), f"TOLIST:{d}/{n} NA surface"
    # present numeric values survive exactly (the integer-valued N-basis).
    if d in ("f64", "f32", "i64", "i32", "bool"):
        present = [float(x) for x, m in zip(lst, s.isna().to_list()) if not m]
        assert present == [float(v) for v in _present_values(d, n)]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_to_list_preserves_a_valid_nan_beside_na(dtype):
    s = volas.DataFrame({"x": np.ma.array(np.array([np.nan, np.nan], dtype=dtype), mask=[False, True])})["x"]
    value, missing = s.to_list()
    assert type(value) is float and math.isnan(value)
    assert missing is volas.NA
    assert s.isna().to_list() == [False, True]


# --- to_numpy: typed array + values, no-NA states --------------------------
@pytest.mark.parametrize("n", _NO_NA)
@pytest.mark.parametrize("d", A.DTYPES)
def test_to_numpy_series_no_na(d, n):
    s = A.series(d, n)
    arr = s.to_numpy()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (len(s),)
    if d == "datetime":
        assert arr.dtype.kind == "M"          # datetime64, value detail in datetime scalars
    elif d in ("f64", "f32", "i64", "i32", "bool"):
        assert [float(x) for x in arr.tolist()] == [float(v) for v in A._PRESENT[d][: len(s)]]
    else:  # str
        assert list(arr.tolist()) == list(A._PRESENT[d][: len(s)])


def test_to_numpy_empty():
    for d in A.DTYPES:
        arr = A.series(d, "N3").to_numpy()
        assert isinstance(arr, np.ndarray) and arr.shape == (0,)


@pytest.mark.parametrize("d", A.DTYPES)
def test_array_protocol_matches_to_numpy(d):
    """np.asarray(series) ≡ series.to_numpy() (the __array__ hook)."""
    s = A.series(d, "N0")
    assert np.asarray(s).tolist() == s.to_numpy().tolist()


def test_to_numpy_na_representation():
    """Float and datetime have missing encodings. Integers and bool need a target."""
    for n in ("N1", "N2"):
        assert A.series("f64", n).to_numpy().dtype == np.float64
        ints = A.series("i64", n)
        with pytest.raises(TypeError, match="int64 column with missing values"):
            ints.to_numpy()
        numeric = ints.to_numpy(dtype="float64")
        assert numeric.dtype == np.float64
        assert np.isnan(numeric).tolist() == ints.isna().to_list()
        s = A.series("bool", n)
        with pytest.raises(TypeError, match="bool column with missing values"):
            s.to_numpy()
        b = s.to_numpy(dtype="object")
        if n == "N1":
            assert b[0] is True and b[1] is volas.NA and b[2] is True
            assert math.isnan(s.to_numpy(dtype="float64")[1])
        assert A.series("str", n).to_numpy().dtype == object
        assert str(A.series("datetime", n).to_numpy().dtype).startswith("datetime64")


# --- DataFrame.to_numpy: the F (frame-composition) axis, no NA -------------
@pytest.mark.parametrize("f", A.FRAMES)
def test_to_numpy_frame(f):
    df = A.wide_frame(f)
    arr = df.to_numpy()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (3, len(df.columns))
    if f == "single":
        assert arr.tolist() == [[1.0], [2.0], [3.0]]
    elif f == "homogeneous":
        assert arr.tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    else:
        # mixed-kind -> a boundary object array.
        assert arr.dtype == object
        assert [row[0] for row in arr.tolist()] == [1.0, 2.0, 3.0]
