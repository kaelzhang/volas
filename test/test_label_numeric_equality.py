"""Numeric label equality and slicing for integer indexes.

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

from volas import DataFrame, to_datetime


def test_integer_labels_use_numeric_equality_for_lookup_slicing_and_drop():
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
    with pytest.raises(TypeError, match="one-dimensional"):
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


def test_int_subclass_beyond_i64_never_calls_lt_or_index_on_loc_and_drop():
    class EvilIntFalse(int):
        def __lt__(self, other):
            return False

        def __index__(self):
            raise AssertionError("__index__ must not be called")

    class EvilIntTrue(int):
        def __lt__(self, other):
            return True

        def __index__(self):
            raise AssertionError("__index__ must not be called")

    class PoisonInt(int):
        def __lt__(self, other):
            raise RuntimeError("PoisonInt.__lt__ called")

        def __gt__(self, other):
            raise RuntimeError("PoisonInt.__gt__ called")

        def __eq__(self, other):
            raise RuntimeError("PoisonInt.__eq__ called")

        def __index__(self):
            raise RuntimeError("PoisonInt.__index__ called")

    df = DataFrame({"x": [10, 20, 30]}, index=[0, 1, 2])
    assert df.loc[EvilIntFalse(-(10**30)):1, "x"].to_list() == [10, 20]
    assert df.loc[EvilIntTrue(10**30):, "x"].to_list() == []
    assert df.loc[:EvilIntTrue(10**30), "x"].to_list() == [10, 20, 30]
    assert df.loc[PoisonInt(-(10**30)):PoisonInt(10**30), "x"].to_list() == [10, 20, 30]

    df_desc = DataFrame({"x": [30, 20, 10]}, index=[30, 20, 10])
    assert df_desc.loc[EvilIntTrue(10**30):EvilIntFalse(-(10**30)), "x"].to_list() == [30, 20, 10]

    df_ir = DataFrame({"x": [10, 20, 30]}, index=pd.RangeIndex(10, 40, 10))
    assert df_ir.loc[EvilIntFalse(-(10**30)):20, "x"].to_list() == [10, 20]

    df_w1 = DataFrame({"x": [10, 20, 30]}, index=[0, 1, 2])
    df_w1.loc[EvilIntFalse(-(10**30)):1, "x"] = 99
    assert df_w1["x"].to_list() == [99, 99, 30]

    df_w2 = DataFrame({"x": [10, 20, 30]}, index=[0, 1, 2])
    df_w2.loc[EvilIntTrue(10**30):, "x"] = 99
    assert df_w2["x"].to_list() == [10, 20, 30]

    df_rng = DataFrame({"x": [10, 20, 30]})
    df_rng.loc[EvilIntTrue(10**30):, "x"] = 77
    assert df_rng["x"].to_list() == [10, 20, 30]

    for op in (
        lambda: df.loc[PoisonInt(10**30)],
        lambda: df.loc[PoisonInt(-(10**30))],
        lambda: df.at[PoisonInt(10**30), "x"],
        lambda: df["x"].loc[PoisonInt(10**30)],
        lambda: df["x"].at[PoisonInt(10**30)],
        lambda: df.drop([PoisonInt(10**30)]),
    ):
        with pytest.raises(KeyError, match="not found"):
            op()
    with pytest.raises(IndexError, match="index out of range"):
        df["x"][PoisonInt(10**30)]
    assert df.drop([PoisonInt(10**30)], errors="ignore")["x"].to_list() == [10, 20, 30]


def test_int_subclass_beyond_i64_never_reenters_under_borrow():
    df = DataFrame({"x": [10, 20, 30]}, index=[0, 1, 2])
    calls: list[str] = []

    class ReentLtInt(int):
        def __lt__(self, other):
            calls.append("lt")
            df["y"] = [1, 2, 3]
            return False

        def __index__(self):
            calls.append("index")
            df["y"] = [1, 2, 3]
            return 0

    assert df.loc[ReentLtInt(-(10**30)):1, "x"].to_list() == [10, 20]
    df.loc[ReentLtInt(-(10**30)):1, "x"] = 5
    assert df["x"].to_list() == [5, 5, 30]
    assert calls == []


def test_int_subclass_beyond_i64_on_iloc_and_shared_integer_range_sites():
    class HostileInt(int):
        def __lt__(self, other):
            raise AssertionError("__lt__ must not be called")

        def __gt__(self, other):
            raise AssertionError("__gt__ must not be called")

        def __eq__(self, other):
            raise AssertionError("__eq__ must not be called")

        def __index__(self):
            raise AssertionError("__index__ must not be called")

        def __str__(self):
            raise AssertionError("__str__ must not be called")

    df = DataFrame({"x": [10.5, 20.5, 30.5]}, index=[0, 1, 2])
    assert df.iloc[HostileInt(1), 0] == 20.5
    assert df.iloc[HostileInt(-(10**30)):HostileInt(10**30):HostileInt(1), 0].to_list() == [
        10.5,
        20.5,
        30.5,
    ]
    assert df.loc[0:2:HostileInt(10**30), "x"].to_list() == [10.5]
    assert df.loc[0:2:HostileInt(-(10**30)), "x"].to_list() == []
    with pytest.raises(IndexError, match="index out of range"):
        df.iloc[HostileInt(10**30)]

    assert df["x"].round(HostileInt(10**30)).to_list() == [10.5, 20.5, 30.5]
    assert df["x"].round(HostileInt(-(10**30))).to_list() == [0.0, 0.0, 0.0]

    assert DataFrame.from_arrow(df, max_bytes=HostileInt(10**30))["x"].to_list() == [
        10.5,
        20.5,
        30.5,
    ]
    with pytest.raises(ValueError, match="max_bytes must be at least 0"):
        DataFrame.from_arrow(df, max_bytes=HostileInt(-(10**30)))

    df.iat[0, 0] = HostileInt(2**64)
    assert df.iat[0, 0] == float(2**64)
    with pytest.raises(ValueError, match="not exactly representable"):
        df.iat[0, 0] = HostileInt(2**64 + 1)


def test_non_monotonic_slice_missing_bound_propagates_base_exceptions_outside_borrow():
    df_nm = DataFrame({"x": [1, 2, 3]}, index=[10, 5, 20])

    class InterruptStrInt(int):
        def __str__(self):
            raise KeyboardInterrupt("str interrupt")

    class SystemExitStrInt(int):
        def __str__(self):
            raise SystemExit(7)

    with pytest.raises(KeyboardInterrupt, match="str interrupt"):
        df_nm.loc[InterruptStrInt(99):20]
    with pytest.raises(KeyboardInterrupt, match="str interrupt"):
        df_nm.loc[10:InterruptStrInt(99)]
    with pytest.raises(KeyboardInterrupt, match="str interrupt"):
        df_nm.loc[InterruptStrInt(99):20, "x"] = 5
    with pytest.raises(SystemExit):
        df_nm.loc[SystemExitStrInt(99):20]

    # __str__ mutating the frame must not observe a live borrow on read or write.
    reent_errors: list[tuple[str, str]] = []
    df_read = DataFrame({"x": [1, 2, 3]}, index=[10, 5, 20])
    df_write = DataFrame({"x": [1, 2, 3]}, index=[10, 5, 20])

    class ReentStrInt(int):
        def __init__(self, value, target):
            self._target = target

        def __new__(cls, value, target):
            return super().__new__(cls, value)

        def __str__(self):
            try:
                self._target["y"] = [4, 5, 6]
            except Exception as exc:
                reent_errors.append((type(exc).__name__, str(exc)))
            return "99"

    with pytest.raises(KeyError, match="left slice bound.*99"):
        df_read.loc[ReentStrInt(99, df_read):20]
    assert reent_errors == []
    assert df_read["y"].to_list() == [4, 5, 6]

    with pytest.raises(KeyError, match="left slice bound.*99"):
        df_write.loc[ReentStrInt(99, df_write):20, "x"] = 5
    assert reent_errors == []
    assert df_write["y"].to_list() == [4, 5, 6]


def test_datetime_and_label_error_formatting_propagates_base_exceptions_outside_borrow():
    ts = to_datetime(["2024-01-01", "2024-01-02"])
    df_dt = DataFrame({"x": [1, 2]}, index=ts)
    df_int = DataFrame({"x": [10, 20]}, index=[1, 2])

    class InterruptReprObj:
        def __repr__(self):
            raise KeyboardInterrupt("obj repr interrupt")

    class InterruptReprStr(str):
        def __repr__(self):
            raise KeyboardInterrupt("str repr interrupt")

    class SystemExitReprObj:
        def __repr__(self):
            raise SystemExit(9)

    for op in (
        lambda: df_dt.loc[InterruptReprObj()],
        lambda: df_dt.loc[[InterruptReprObj()]],
        lambda: df_dt.at[InterruptReprObj(), "x"],
        lambda: df_dt.drop([InterruptReprObj()]),
        lambda: df_dt["x"][InterruptReprObj()],
        lambda: df_int["x"][InterruptReprObj()],
        lambda: df_dt.loc[InterruptReprStr("not-a-date"):],
        lambda: df_dt.loc[InterruptReprStr("not-a-date"):, "x"],
        lambda: df_dt[InterruptReprStr("not-a-date"):],
    ):
        with pytest.raises(KeyboardInterrupt, match="repr interrupt"):
            op()

    with pytest.raises(KeyboardInterrupt, match="str repr interrupt"):
        df_dt.loc[InterruptReprStr("not-a-date"):, "x"] = 5
    with pytest.raises(SystemExit):
        df_dt.loc[SystemExitReprObj()]

    # errors='ignore' skips absent labels without invoking __repr__.
    assert df_dt.drop([InterruptReprObj()], errors="ignore")["x"].to_list() == [1, 2]
    assert df_int.drop([InterruptReprObj()], errors="ignore")["x"].to_list() == [10, 20]

    # __repr__ / __str__ mutating the frame on error must run outside any borrow.
    reent_errors: list[tuple[str, str]] = []

    class ReentObj:
        def __init__(self, target, tag):
            self._target = target
            self._tag = tag

        def _mutate(self):
            try:
                self._target["y"] = [7, 8]
            except Exception as exc:
                reent_errors.append((type(exc).__name__, str(exc)))

        def __repr__(self):
            self._mutate()
            return self._tag

        def __str__(self):
            self._mutate()
            return self._tag

    for target, op, exc_type, pattern in (
        (df_dt, lambda o: df_dt.loc[o], KeyError, "bad-dt-loc"),
        (df_dt, lambda o: df_dt.at[o, "x"], KeyError, "bad-dt-at"),
        (df_dt, lambda o: df_dt.drop([o]), KeyError, "bad-dt-drop"),
        (df_int, lambda o: df_int.loc[o], KeyError, "bad-int-loc"),
        (df_int, lambda o: df_int.loc[[o]], KeyError, "bad-int-list"),
        (df_int, lambda o: df_int.at[o, "x"], KeyError, "bad-int-at"),
        (df_int, lambda o: df_int.drop([o]), KeyError, "bad-int-drop"),
        (df_int, lambda o: df_int.loc[o:], TypeError, "bad-int-slice"),
    ):
        probe = ReentObj(target, pattern)
        with pytest.raises(exc_type, match=pattern):
            op(probe)
        assert reent_errors == []

    df_dt_w = DataFrame({"x": [1, 2]}, index=ts)
    with pytest.raises(KeyError, match="bad-dt-write"):
        df_dt_w.at[ReentObj(df_dt_w, "bad-dt-write"), "x"] = 99
    assert reent_errors == []
    assert df_dt_w["y"].to_list() == [7, 8]


def test_longdouble_labels_and_slices_never_call_subclass_hooks():
    class HostileLongDouble(np.longdouble):
        def __float__(self):
            raise AssertionError("__float__ must not be called")

        def __int__(self):
            raise AssertionError("__int__ must not be called")

        def __index__(self):
            raise AssertionError("__index__ must not be called")

        def __lt__(self, other):
            raise AssertionError("__lt__ must not be called")

    class HostileArray(np.ndarray):
        def __float__(self):
            raise AssertionError("array __float__ must not be called")

        def item(self, *args):
            raise AssertionError("array.item override must not be called")

    df = DataFrame({"x": [10, 20, 30]}, index=[10, 20, 30])
    for key in (
        HostileLongDouble(20.0),
        np.array(20.0, dtype=np.longdouble).view(HostileArray),
        np.array(20.0, dtype=">g"),
    ):
        assert df.loc[key, "x"] == 20
        assert df.at[key, "x"] == 20
        assert df["x"][key] == 20
        assert df.drop([key]).index.tolist() == [10, 30]

    assert df.loc[np.longdouble(10.5):np.longdouble(30.5), "x"].to_list() == [20, 30]
    assert df.loc[np.longdouble("-inf"):np.longdouble("inf"), "x"].to_list() == [10, 20, 30]
    assert df.loc[np.longdouble("inf"):, "x"].to_list() == []
    assert df.loc[:np.longdouble("-inf"), "x"].to_list() == []
    for bad in (
        np.longdouble(20.5),
        np.longdouble("nan"),
        np.longdouble("inf"),
        np.longdouble("-inf"),
        np.array(np.longdouble("nan")),
    ):
        with pytest.raises(KeyError, match="not found"):
            df.loc[bad]
    with pytest.raises(KeyError, match="not found"):
        df.loc[np.longdouble("nan"):]

    df_bounds = DataFrame(
        {"x": [1, 2, 3]},
        index=[-(2**63), 0, 2**63 - 1024],
    )
    assert df_bounds.loc[np.longdouble(-(2**63)), "x"] == 1
    assert df_bounds.loc[np.longdouble(-0.0), "x"] == 2
    assert df_bounds.loc[np.longdouble(2**63 - 1024), "x"] == 3
    assert df_bounds.loc[np.longdouble(float(-(2**63) - 2048)):, "x"].to_list() == [1, 2, 3]
    assert df_bounds.loc[:np.longdouble(float(-(2**63) - 2048)), "x"].to_list() == []
    assert df_bounds.loc[np.longdouble(float(2**63)):, "x"].to_list() == []
    assert df_bounds.loc[:np.longdouble(float(2**63)), "x"].to_list() == [1, 2, 3]


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= 52,
    reason="platform np.longdouble has <= 52 mantissa bits (binary64)",
)
def test_wide_longdouble_exact_integer_labels_and_slices():
    base = 2**53
    key_odd = np.longdouble(str(base + 1))
    key_odd_0d = np.array(key_odd, dtype=np.longdouble)

    df = DataFrame({"x": [10, 20, 30]}, index=[base, base + 1, base + 2])
    for key in (key_odd, key_odd_0d):
        assert df.loc[key, "x"] == 20
        assert df.at[key, "x"] == 20
        assert df["x"].loc[key] == 20
        assert df["x"][key] == 20
        assert df.drop([key]).index.tolist() == [base, base + 2]
        assert df.drop([key], errors="ignore").index.tolist() == [base, base + 2]
        assert df.loc[:key, "x"].to_list() == [10, 20]
        assert df.loc[key:, "x"].to_list() == [20, 30]
        assert df.loc[key:base:-1, "x"].to_list() == [20, 10]

    df_w = DataFrame({"x": [10, 20]}, index=[base, base + 1])
    df_w.at[key_odd, "x"] = 99
    assert df_w["x"].to_list() == [10, 99]
    df_w.loc[key_odd_0d, "x"] = 77
    assert df_w["x"].to_list() == [10, 77]

    # Non-integer adjacent to 2**53 that rounds to 2**53 in float64 must never match 2**53.
    eps = np.ldexp(np.longdouble(1.0), -10)
    just_above = np.longdouble(base) + eps
    just_below = np.longdouble(base) - eps
    for non_int in (just_above, just_below, np.array(just_above, dtype=np.longdouble)):
        with pytest.raises(KeyError, match="not found"):
            df.loc[non_int]
        with pytest.raises(KeyError, match="not found"):
            df.at[non_int, "x"]
        with pytest.raises(KeyError, match="not found"):
            df["x"][non_int]
        assert df.drop([non_int], errors="ignore").index.tolist() == [base, base + 1, base + 2]
    assert df.loc[just_above:, "x"].to_list() == [20, 30]
    assert df.loc[:just_above, "x"].to_list() == [10]
    assert df.loc[just_below:, "x"].to_list() == [10, 20, 30]
    assert df.loc[:just_below, "x"].to_list() == []

    # i64::MAX is exact on >= 63-mantissa-bit platforms (x87 80-bit, binary128, double-double).
    if np.finfo(np.longdouble).nmant >= 63:
        i64_max = 2**63 - 1
        key_max = np.longdouble(str(i64_max))
        key_max_0d = np.array(key_max, dtype=np.longdouble)
        df_max = DataFrame({"x": [1, 2]}, index=[i64_max - 1, i64_max])
        for key in (key_max, key_max_0d):
            assert df_max.loc[key, "x"] == 2
            assert df_max.at[key, "x"] == 2
            assert df_max["x"][key] == 2
            assert df_max.drop([key]).index.tolist() == [i64_max - 1]
            assert df_max.loc[key:, "x"].to_list() == [2]
            assert df_max.loc[:key, "x"].to_list() == [1, 2]
        df_max.at[key_max, "x"] = 88
        assert df_max["x"].to_list() == [1, 88]

    # Non-integer strictly between i64::MAX and 2**63 on >= 64-mantissa-bit platforms.
    if np.finfo(np.longdouble).nmant >= 64:
        above_max = np.longdouble(str(2**63 - 1)) + np.longdouble(0.5)
        df_max2 = DataFrame({"x": [1, 2]}, index=[2**63 - 2, 2**63 - 1])
        with pytest.raises(KeyError, match="not found"):
            df_max2.loc[above_max]
        assert df_max2.loc[above_max:, "x"].to_list() == []
        assert df_max2.loc[:above_max, "x"].to_list() == [1, 2]
