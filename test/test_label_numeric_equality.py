"""Purpose-built regressions for integer-index numeric label equality and slicing.

Integer indexes (Range, ascending/descending IntRange, ascending/descending/unsorted
Int64) match Python/NumPy integer and finite integral float keys by exact value equality
without calling ``__index__`` or ``__float__``, and compare numeric slice bounds against
exact int64 labels without rounding large integers to float64.
"""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from volas import DataFrame


def test_pass88_minimal_repro():
    df = DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    assert df.loc[20.0, "x"] == 20
    assert df.loc[[20.0], "x"].to_list() == [20]
    assert df.loc[10.5:30.5, "x"].to_list() == [20, 30]
    assert df.drop([20.0], errors="ignore").index.tolist() == [10, 30]


@pytest.mark.parametrize(
    "key",
    [
        20.0,
        np.float64(20.0),
        np.float32(20.0),
        np.float16(20.0),
        np.longdouble(20.0),
        np.array(20.0),
        np.array(20.0, dtype=np.float32),
    ],
    ids=["float", "f64", "f32", "f16", "longdouble", "0d-f64", "0d-f32"],
)
def test_integral_float_keys_match_all_lookup_and_drop_entries(key):
    df = DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    assert df.loc[key]["x"] == 20
    assert df.loc[key, "x"] == 20
    assert df.loc[[key], "x"].to_list() == [20]
    assert df.at[key, "x"] == 20
    assert df["x"].loc[key] == 20
    assert df["x"].loc[[key]].to_list() == [20]
    assert df["x"].at[key] == 20
    assert df["x"][key] == 20
    assert df.drop([key]).index.tolist() == [10, 30]
    assert df.drop([key], errors="ignore").index.tolist() == [10, 30]


def test_negative_zero_and_1d_float_arrays_match_integer_labels():
    df = DataFrame({"x": [10, 20, 30]})
    assert df.loc[-0.0, "x"] == 10
    assert df.at[np.float32(-0.0), "x"] == 10
    assert df["x"][-0.0] == 10
    assert df.drop([-0.0], errors="ignore").index.tolist() == [1, 2]
    assert df.loc[np.array([2.0, 0.0]), "x"].to_list() == [30, 10]
    assert df.loc[np.array([1.0], dtype=np.float32), "x"].to_list() == [20]
    assert df.loc[(2.0, 0.0), "x"].to_list() == [30, 10]
    # Non-0-d float arrays are never individual scalar labels or slice bounds.
    for arr in (np.array([1.0]), np.array([[1.0]])):
        with pytest.raises(KeyError, match="not found"):
            df.at[arr, "x"]
        assert df.drop([arr], errors="ignore").index.tolist() == [0, 1, 2]
        with pytest.raises(TypeError, match="cannot do slice indexing"):
            df.loc[arr:]
    with pytest.raises(KeyError, match="not found"):
        df.loc[np.array([[1.0]])]


@pytest.mark.parametrize(
    "index, target, remaining",
    [
        (None, 1, [0, 2]),
        (pd.RangeIndex(10, 40, 10), 20, [10, 30]),
        (pd.RangeIndex(30, 0, -10), 20, [30, 10]),
        ([10, 20, 30], 20, [10, 30]),
        ([30, 20, 10], 20, [30, 10]),
        ([20, 10, 30], 20, [10, 30]),
    ],
    ids=["range", "intrange-asc", "intrange-desc", "int64-asc", "int64-desc", "int64-unsorted"],
)
def test_integral_float_read_write_and_drop_across_all_integer_index_kinds(index, target, remaining):
    df = DataFrame({"x": [100, 200, 300]}, index=index)
    pdf = pd.DataFrame({"x": [100, 200, 300]}, index=index)
    key = float(target)
    f32 = np.float32(target)

    assert df.loc[key, "x"] == pdf.loc[key, "x"]
    assert df.at[f32, "x"] == pdf.at[f32, "x"]
    assert df["x"].loc[key] == pdf["x"].loc[key]
    assert df["x"].at[f32] == pdf["x"].at[f32]
    assert df["x"][key] == pdf["x"][key]
    assert df.drop([key], errors="ignore").index.tolist() == remaining
    assert df.drop([f32]).index.tolist() == remaining

    df.loc[key, "x"] = 777
    pdf.loc[key, "x"] = 777
    assert df["x"].to_list() == pdf["x"].to_list()

    df.at[f32, "x"] = 888
    pdf.at[f32, "x"] = 888
    assert df["x"].to_list() == pdf["x"].to_list()

    df.loc[[key], "x"] = [999]
    pdf.loc[[key], "x"] = [999]
    assert df["x"].to_list() == pdf["x"].to_list()


def test_windowed_integer_index_resolves_float_labels_on_visible_rows_only():
    wf = DataFrame({"x": [1, 2, 3, 4]}, index=[10, 20, 30, 40], window=2, max_lookback=0)
    assert wf.loc[30.0, "x"] == 3
    assert wf.at[np.float32(40), "x"] == 4
    assert wf.loc[25.5:35.5, "x"].to_list() == [3]
    wf.loc[30.0, "x"] = 30
    assert wf["x"].to_list() == [30, 4]
    with pytest.raises(KeyError):
        wf.loc[10.0, "x"]


@pytest.mark.parametrize(
    "key",
    [
        20.5,
        np.float32(20.5),
        np.array(20.5),
        float("inf"),
        float("-inf"),
        float("nan"),
        np.float64("nan"),
        np.float32("nan"),
        np.array(float("nan")),
    ],
    ids=["20.5", "f32-20.5", "0d-20.5", "inf", "-inf", "nan", "f64-nan", "f32-nan", "0d-nan"],
)
def test_non_integral_and_non_finite_floats_are_absent_on_point_lookups(key):
    df = DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    for op in (
        lambda: df.loc[key],
        lambda: df.loc[key, "x"],
        lambda: df.loc[[key]],
        lambda: df.at[key, "x"],
        lambda: df["x"].loc[key],
        lambda: df["x"].at[key],
        lambda: df["x"][key],
        lambda: df.drop([key]),
    ):
        with pytest.raises(KeyError, match="not found"):
            op()
    assert df.drop([key], errors="ignore").index.tolist() == [10, 20, 30]


def test_fractional_and_infinite_slice_bounds_compare_numerically():
    # RangeIndex [0, 1, 2]
    df_rng = DataFrame({"x": [10, 20, 30]})
    assert df_rng.loc[-0.5:0.5, "x"].to_list() == [10]
    assert df_rng.loc[0.5:1.5, "x"].to_list() == [20]
    assert df_rng.loc[2.5:0.5:-1, "x"].to_list() == [30, 20]
    assert df_rng.loc[float("-inf"):float("inf"), "x"].to_list() == [10, 20, 30]
    assert df_rng.loc[float("inf"):, "x"].to_list() == []
    assert df_rng.loc[:float("-inf"), "x"].to_list() == []

    # Ascending IntRange [10, 20, 30]
    df_ir_asc = DataFrame({"x": [10, 20, 30]}, index=pd.RangeIndex(10, 40, 10))
    assert df_ir_asc.loc[10.5:30.5, "x"].to_list() == [20, 30]
    assert df_ir_asc.loc[float("inf"):, "x"].to_list() == []
    assert df_ir_asc.loc[:float("-inf"), "x"].to_list() == []

    # Descending IntRange [30, 20, 10]
    df_ir_desc = DataFrame({"x": [30, 20, 10]}, index=pd.RangeIndex(30, 0, -10))
    assert df_ir_desc.loc[30.5:10.5, "x"].to_list() == [30, 20]
    assert df_ir_desc.loc[29.5:10.5, "x"].to_list() == [20]
    assert df_ir_desc.loc[float("inf"):float("-inf"), "x"].to_list() == [30, 20, 10]
    assert df_ir_desc.loc[float("-inf"):, "x"].to_list() == []
    assert df_ir_desc.loc[:float("inf"), "x"].to_list() == []

    # Ascending Int64 [10, 20, 30]
    df_asc = DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    assert df_asc.loc[10.5:30.5, "x"].to_list() == [20, 30]
    assert df_asc.loc[20.5:25.5, "x"].to_list() == []
    assert df_asc.loc[30.5:10.5:-1, "x"].to_list() == [30, 20]
    assert df_asc.loc[np.float32(10.5):np.float64(30.5), "x"].to_list() == [20, 30]
    assert df_asc.loc[np.array(10.5):np.array(30.5), "x"].to_list() == [20, 30]
    assert df_asc.loc[float("-inf"):float("inf"), "x"].to_list() == [10, 20, 30]
    assert df_asc.loc[float("inf"):, "x"].to_list() == []
    assert df_asc.loc[:float("-inf"), "x"].to_list() == []
    assert df_asc.loc[2**64:, "x"].to_list() == []
    assert df_asc.loc[:2**64, "x"].to_list() == [10, 20, 30]
    assert df_asc.loc[-2**64:, "x"].to_list() == [10, 20, 30]
    assert df_asc.loc[:-2**64, "x"].to_list() == []
    df_asc.loc[10.5:30.5, "x"] = 99
    assert df_asc["x"].to_list() == [10, 99, 99]

    # Descending Int64 [30, 20, 10]
    df_desc = DataFrame({"x": [30, 20, 10]}, index=[30, 20, 10])
    assert df_desc.loc[30.5:10.5, "x"].to_list() == [30, 20]
    assert df_desc.loc[29.5:10.5, "x"].to_list() == [20]
    assert df_desc.loc[10.5:30.5:-1, "x"].to_list() == [20, 30]
    assert df_desc.loc[float("inf"):float("-inf"), "x"].to_list() == [30, 20, 10]
    assert df_desc.loc[float("-inf"):, "x"].to_list() == []
    assert df_desc.loc[:float("inf"), "x"].to_list() == []
    assert df_desc.loc[2**64:, "x"].to_list() == [30, 20, 10]
    assert df_desc.loc[:2**64, "x"].to_list() == []
    assert df_desc.loc[-2**64:, "x"].to_list() == []
    assert df_desc.loc[:-2**64, "x"].to_list() == [30, 20, 10]
    df_desc.loc[29.5:10.5, "x"] = 99
    assert df_desc["x"].to_list() == [30, 99, 10]

    # Unsorted Int64 [20, 10, 30]
    df_uns = DataFrame({"x": [20, 10, 30]}, index=[20, 10, 30])
    assert df_uns.loc[20.0:30.0, "x"].to_list() == [20, 10, 30]
    assert df_uns.loc[30.0:20.0:-1, "x"].to_list() == [30, 10, 20]
    with pytest.raises(KeyError, match="left slice bound.*20.5"):
        df_uns.loc[20.5:30.0]
    with pytest.raises(KeyError, match="right slice bound.*30.5"):
        df_uns.loc[20.0:30.5]
    with pytest.raises(KeyError, match="left slice bound.*inf"):
        df_uns.loc[float("inf"):]
    with pytest.raises(KeyError, match="left slice bound"):
        df_uns.loc[2**64:]


def test_nan_and_masked_float_slice_bounds_fail_loudly():
    for index in (None, [10, 20, 30], [30, 20, 10], [20, 10, 30]):
        df = DataFrame({"x": [10, 20, 30]}, index=index)
        for bad in (float("nan"), np.float32("nan"), np.array(float("nan"))):
            with pytest.raises(KeyError, match="not found"):
                df.loc[bad:]
            with pytest.raises(KeyError, match="not found"):
                df.loc[:bad]
    df = DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    masked = np.ma.array(20.0, mask=True)
    for op in (
        lambda: df.loc[masked],
        lambda: df.at[masked, "x"],
        lambda: df.drop([masked], errors="ignore"),
        lambda: df.loc[masked:],
    ):
        with pytest.raises(ValueError, match="masked value is not a valid timestamp"):
            op()


def test_precision_boundaries_2_53_and_int64_extrema():
    # 2^53 boundary: float(2^53 + 1) rounds to 2^53 in IEEE-754 float64, so it equals
    # label 2^53 and never matches int label 2^53 + 1.
    base = 2**53
    df_big = DataFrame({"x": [1, 2, 3]}, index=[base, base + 1, base + 2])
    assert df_big.loc[float(base), "x"] == 1
    assert df_big.loc[float(base + 1), "x"] == 1
    assert df_big.loc[base + 1, "x"] == 2
    assert df_big.loc[float(base + 2), "x"] == 3
    assert df_big.loc[:float(base), "x"].to_list() == [1]
    assert df_big.loc[float(base):float(base), "x"].to_list() == [1]
    assert df_big.loc[float(base + 2):, "x"].to_list() == [3]
    assert df_big.loc[:float(base + 2), "x"].to_list() == [1, 2, 3]

    df_odd = DataFrame({"x": [2]}, index=[base + 1])
    with pytest.raises(KeyError, match="not found"):
        df_odd.loc[float(base + 1)]
    assert df_odd.drop([float(base + 1)], errors="ignore").index.tolist() == [base + 1]

    # i64::MAX boundary: 2^63 - 1024 is exact in f64; float(2^63 - 1) == float(2^63) > i64::MAX.
    hi_exact = 2**63 - 1024
    df_max = DataFrame({"x": [1, 2, 3]}, index=[hi_exact, 2**63 - 2, 2**63 - 1])
    assert df_max.loc[float(hi_exact), "x"] == 1
    with pytest.raises(KeyError, match="not found"):
        df_max.loc[float(2**63 - 1)]
    assert df_max.loc[float(2**63):, "x"].to_list() == []
    assert df_max.loc[:float(2**63), "x"].to_list() == [1, 2, 3]
    assert df_max.loc[:float(hi_exact), "x"].to_list() == [1]
    assert df_max.loc[float(hi_exact):, "x"].to_list() == [1, 2, 3]

    # i64::MIN boundary: -2^63 is exact in f64; -2^63 - 2048 is strictly below i64::MIN.
    lo_exact = -(2**63)
    df_min = DataFrame({"x": [1, 2]}, index=[lo_exact, lo_exact + 1])
    assert df_min.loc[float(lo_exact), "x"] == 1
    with pytest.raises(KeyError, match="not found"):
        df_min.loc[float(lo_exact - 2048)]
    assert df_min.loc[:float(lo_exact), "x"].to_list() == [1]
    assert df_min.loc[float(lo_exact):, "x"].to_list() == [1, 2]
    assert df_min.loc[:float(lo_exact - 2048), "x"].to_list() == []
    assert df_min.loc[float(lo_exact - 2048):, "x"].to_list() == [1, 2]

    # Descending extremes: large int64 labels still compare without float64 rounding.
    df_desc_max = DataFrame({"x": [3, 2, 1]}, index=[2**63 - 1, 2**63 - 2, hi_exact])
    assert df_desc_max.loc[:float(2**63), "x"].to_list() == []
    assert df_desc_max.loc[float(2**63):, "x"].to_list() == [3, 2, 1]
    assert df_desc_max.loc[float(hi_exact):, "x"].to_list() == [1]


@pytest.mark.parametrize(
    "key",
    [Decimal(20), Fraction(20, 1), complex(20, 0), np.complex128(20)],
    ids=["decimal", "fraction", "complex", "np-complex128"],
)
def test_decimal_fraction_and_complex_stay_keyerror_and_incomparable_slice(key):
    df = DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    pdf = pd.DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    with pytest.raises(KeyError):
        pdf.loc[key]
    for op in (
        lambda: df.loc[key],
        lambda: df.loc[[key]],
        lambda: df.at[key, "x"],
        lambda: df["x"].loc[key],
        lambda: df["x"].at[key],
        lambda: df["x"][key],
        lambda: df.drop([key]),
    ):
        with pytest.raises(KeyError, match="not found"):
            op()
    assert df.drop([key], errors="ignore").index.tolist() == [10, 20, 30]
    with pytest.raises(TypeError, match="cannot do slice indexing"):
        df.loc[key:]
    with pytest.raises(TypeError, match="cannot do slice indexing"):
        df.loc[:key]


def test_label_lookup_and_slice_never_call_index_or_float_protocols():
    class Poison:
        def __index__(self):
            raise AssertionError("__index__ must not be called")

        def __float__(self):
            raise AssertionError("__float__ must not be called")

    class FloatSub(float):
        def __float__(self):
            raise AssertionError("__float__ must not be called on float subclass")

    df = DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    p = Poison()
    with pytest.raises(KeyError, match="not found"):
        df.loc[p]
    assert df.drop([p], errors="ignore").index.tolist() == [10, 20, 30]
    with pytest.raises(TypeError, match="cannot do slice indexing"):
        df.loc[p:]

    sub = FloatSub(20.0)
    assert df.loc[sub, "x"] == 20
    assert df.loc[FloatSub(10.5):FloatSub(30.5), "x"].to_list() == [20, 30]


def test_datetime_index_keeps_its_own_admission_for_floats():
    days = np.array(["1970-01-01", "1970-01-02"], dtype="datetime64[ns]")
    df = DataFrame({"x": [10, 20]}, index=days)
    for key in (0.0, np.float64(0.0), np.float32(0.0)):
        with pytest.raises(KeyError, match="cannot convert float.* to a timestamp"):
            df.loc[key]
        with pytest.raises(KeyError, match="cannot convert float.* to a timestamp"):
            df.at[key, "x"]
        with pytest.raises(KeyError, match="cannot convert float.* to a timestamp"):
            df.drop([key])
        assert df.drop([key], errors="ignore")["x"].to_list() == [10, 20]
        with pytest.raises(TypeError, match="cannot do slice indexing on a datetime index"):
            df.loc[key:]
