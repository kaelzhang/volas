"""Purpose-built regressions for unified Python scalar classification and DataFrame(dtype=datetime64[...]).

Covers:
- 0-d NumPy arrays (bool, <U*, |S*, object(Timestamp/pd.NA), datetime64) and pd.NA across
  list inference, scalar read/write/arithmetic/compare/fill/replace, index= tz detection,
  and whole-column broadcast;
- DataFrame(data, dtype='datetime64[s|ms|us|ns]') parity with DataFrame.astype / Series.astype;
- bool scalar broadcast in Series arithmetic (+, -, *, /, // and reflected forms) vs bool vectors;
- np.bool_ in non-dense list inference under -W error::DeprecationWarning.
"""

from __future__ import annotations

import datetime
import operator
import warnings
import zoneinfo

import numpy as np
import pandas as pd
import pytest

from volas import NA, DataFrame, Timestamp

from .common import BYTES_REFUSAL


# --- 0-d NumPy arrays and pd.NA share one scalar classification owner ---


def test_zero_dim_bool_array_preserves_bool_across_all_paths():
    df = DataFrame({"a": [1, 2], "c": [True, False]})

    # List inference
    listed = DataFrame({"b": [np.array(True), np.array(False)]})["b"]
    assert listed.dtype == "bool"
    assert listed.to_list() == [True, False]

    # isin
    assert df["c"].isin([np.array(True)]).to_list() == [True, False]

    # Arithmetic keeps int64 (matching True / np.bool_(True)), not float64
    added = df["a"] + np.array(True)
    assert added.dtype == "int64"
    assert added.to_list() == [2, 3]

    # Cell writes & append on bool column
    w = df.copy()
    w.iat[0, 1] = np.array(False)
    w.loc[1, "c"] = np.array(True)
    w.append({"a": 3, "c": np.array(True)})
    assert w["c"].dtype == "bool"
    assert w["c"].to_list() == [False, True, True]
    with pytest.raises(TypeError, match="expected a bool"):
        w.iat[0, 1] = 1
    with pytest.raises(TypeError, match="datetime column"):
        w.iat[0, 1] = Timestamp(0)

    # Whole-column broadcast
    b = df.copy()
    b["x"] = np.array(True)
    assert b.dtypes["x"] == "bool"
    assert b["x"].to_list() == [True, True]


def test_zero_dim_unicode_array_classifies_as_text_across_all_paths():
    df = DataFrame({"a": [1, 2], "s": ["x", "y"]})

    # List inference & isin
    listed = DataFrame({"s": [np.array("x"), np.array("y")]})["s"]
    assert listed.dtype == "str"
    assert listed.to_list() == ["x", "y"]
    assert df["s"].isin([np.array("x")]).to_list() == [True, False]

    # fillna / replace / comparison
    assert DataFrame({"s": ["a", None]})["s"].fillna(np.array("z")).to_list() == ["a", "z"]
    assert df["s"].replace(np.array("x"), np.array("z")).to_list() == ["z", "y"]
    assert (df["s"] == np.array("x")).to_list() == [True, False]

    # Cell writes (iat / loc / Series.__setitem__ / append)
    w = df.copy()
    w.iat[0, 1] = np.array("z")
    w.loc[1, "s"] = np.array("w")
    w.append({"a": 3, "s": np.array("k")})
    assert w["s"].to_list() == ["z", "w", "k"]
    s = df["s"].copy()
    s[0] = np.array("q")
    assert s.to_list() == ["q", "y"]

    # Whole-column broadcast
    b = df.copy()
    b["t"] = np.array("hi")
    assert b.dtypes["t"] == "str"
    assert b["t"].to_list() == ["hi", "hi"]

    # Numeric column raises TypeError (never leaks internal float ValueError)
    with pytest.raises(TypeError):
        df.copy().iat.__setitem__((0, 0), np.array("z"))
    with pytest.raises(TypeError):
        _ = df["a"] == np.array("z")


def test_zero_dim_bytes_array_rejected_consistently_as_type_error():
    df_num = DataFrame({"a": [1.0]})
    df_str = DataFrame({"s": ["x"]})
    for raw in (np.array(b"123"), np.array(b"abc"), np.bytes_(b"123")):
        with pytest.raises(TypeError, match=BYTES_REFUSAL):
            DataFrame({"a": [raw]})
        with pytest.raises(TypeError, match=BYTES_REFUSAL):
            df_num.copy().iat.__setitem__((0, 0), raw)
        with pytest.raises(TypeError, match=BYTES_REFUSAL):
            df_str.copy().iat.__setitem__((0, 0), raw)
        with pytest.raises(TypeError, match=BYTES_REFUSAL):
            df_num.copy().__setitem__("b", raw)


def test_zero_dim_object_timestamp_preserves_index_zone_and_rejects_mixed_zones():
    ny = Timestamp("2024-01-01 00:00:00", tz="America/New_York")
    wrapped_ny = np.array(ny, dtype=object)

    df = DataFrame({"a": [1]}, index=[wrapped_ny])
    assert df.tz == "America/New_York"
    assert df.iloc[0].name == ny
    assert df.iloc[0].name.value == ny.value

    # Aware stdlib datetime inside 0-d object array
    py_dt = datetime.datetime(2024, 1, 1, 0, 0, tzinfo=zoneinfo.ZoneInfo("America/New_York"))
    df_dt = DataFrame({"a": [1]}, index=[np.array(py_dt, dtype=object)])
    assert df_dt.tz == "America/New_York"
    assert df_dt.iloc[0].name == ny

    # Aware 0-d + naive -> ValueError
    with pytest.raises(ValueError, match="tz-aware and tz-naive"):
        DataFrame({"a": [1, 2]}, index=[wrapped_ny, Timestamp("2024-01-02 00:00:00")])

    # Two distinct zones in 0-d object arrays -> ValueError
    sh = np.array(Timestamp("2024-01-02 00:00:00", tz="Asia/Shanghai"), dtype=object)
    with pytest.raises(ValueError, match="two zones"):
        DataFrame({"a": [1, 2]}, index=[wrapped_ny, sh])

    # Unzoned 0-d datetime64 alongside an aware Timestamp keeps the aware zone
    unzoned = np.array(np.datetime64("2024-01-02", "s"))
    df_mix = DataFrame({"a": [1, 2]}, index=[wrapped_ny, unzoned])
    assert df_mix.tz == "America/New_York"


def test_zero_dim_datetime64_array_consistent_across_all_paths():
    d_s = np.array(np.datetime64("2024-01-01", "s"))
    d_ns = np.array(np.datetime64("2024-01-02", "ns"))
    d_be = np.array(np.datetime64("2024-01-03", "s"), dtype=">M8[s]")
    d_nat = np.array(np.datetime64("NaT", "ns"))
    t1 = Timestamp("2024-01-01", tz="UTC")
    t2 = Timestamp("2024-01-02", tz="UTC")
    t3 = Timestamp("2024-01-03", tz="UTC")

    # List inference (present + NaT + big-endian)
    listed = DataFrame({"t": [d_s, d_be, d_nat]})["t"]
    assert listed.dtype == "datetime64[ns]"
    assert listed.to_list() == [t1, t3, NA]
    assert DataFrame({"t": [d_nat]})["t"].dtype == "datetime64[ns]"

    # Cell writes, append, fillna, replace, comparison
    df = DataFrame({"t": [t1, None]})
    assert df["t"].fillna(d_ns).to_list() == [t1, t2]
    assert df["t"].replace(d_s, d_ns).to_list() == [t2, NA]
    assert (df["t"] == d_s).to_list() == [True, NA]
    df.iat[1, 0] = d_ns
    df.append({"t": d_be})
    assert df["t"].to_list() == [t1, t2, t3]
    df.iat[0, 0] = d_nat
    assert df["t"].to_list() == [NA, t2, t3]

    # Whole-column broadcast
    b = DataFrame({"a": [1, 2]})
    b["t"] = d_s
    b["tnat"] = d_nat
    assert b.dtypes["t"] == "datetime64[ns]"
    assert b["t"].to_list() == [t1, t1]
    assert b.dtypes["tnat"] == "datetime64[ns]"
    assert b["tnat"].to_list() == [NA, NA]

    # Numeric column rejects 0-d datetime64 with TypeError
    with pytest.raises(TypeError, match="datetime column"):
        DataFrame({"a": [1]}).iat.__setitem__((0, 0), d_ns)

    # Out-of-range 0-d datetime64 preserves unit and raises OverflowError
    with pytest.raises(OverflowError):
        DataFrame({"t": [np.array(np.datetime64("2500-01-01", "D"))]})


def test_pandas_na_and_zero_dim_broadcast_edges():
    df = DataFrame({"a": [1, 2]})
    for missing in (pd.NA, np.array(pd.NA, dtype=object)):
        w = df.copy()
        w["x"] = missing
        assert w.dtypes["x"] == "float64"
        assert w["x"].isna().to_list() == [True, True]
        empty = DataFrame({"a": []})
        empty["x"] = missing
        assert empty.dtypes["x"] == "float64"
        assert empty.shape == (0, 2)

    # Nested array inside 0-d object array rejected on whole-column broadcast too
    nested = np.empty((), dtype=object)
    nested[()] = np.array(1.0)
    with pytest.raises(TypeError, match="nested array"):
        df.copy().__setitem__("x", nested)

    # Whole-column broadcast preserves NumPy widths, rejects void / overflow / unsupported object
    class MyFloat(float):
        pass

    w = df.copy()
    w["py_i"] = 7
    w["py_f"] = 1.5
    w["i32"] = np.int32(7)
    w["i32_0d"] = np.array(np.int32(8), dtype=">i4")
    w["i64"] = np.int8(9)
    w["u"] = np.uint32(10)
    w["f32"] = np.float32(0.5)
    w["f32_0d"] = np.array(np.float32(1.5), dtype=">f4")
    w["f64"] = np.float16(2.0)
    w["fsub"] = MyFloat(3.5)
    assert w.dtypes == {
        "a": "int64",
        "py_i": "int64",
        "py_f": "float64",
        "i32": "int32",
        "i32_0d": "int32",
        "i64": "int64",
        "u": "int64",
        "f32": "float32",
        "f32_0d": "float32",
        "f64": "float64",
        "fsub": "float64",
    }
    assert w["py_i"].to_list() == [7, 7]
    assert w["py_f"].to_list() == [1.5, 1.5]
    assert w["i32"].to_list() == [7, 7]
    assert w["i32_0d"].to_list() == [8, 8]
    assert w["f32_0d"].to_list() == [1.5, 1.5]
    assert w["fsub"].to_list() == [3.5, 3.5]

    for big in (2**63, np.uint64(2**63), np.array(np.uint64(2**63))):
        with pytest.raises(OverflowError, match="int64"):
            df.copy().__setitem__("big", big)

    for bad in (np.void((1, 2), dtype="i4,i4"), np.array((1, 2), dtype="i4,i4")):
        with pytest.raises(TypeError, match=BYTES_REFUSAL):
            df.copy().__setitem__("bad", bad)
    with pytest.raises(TypeError, match="^column values must be a 1-D numeric array, a list of numbers, or a list of strings$"):
        df.copy().__setitem__("bad", np.array(object(), dtype=object))


# --- DataFrame(data, dtype='datetime64[...]') shares astype's dtype owner ---


@pytest.mark.parametrize(
    ("dtype_str", "expected"),
    [
        ("datetime64[s]", Timestamp("2024-01-01 00:00:00", tz="UTC")),
        ("datetime64[ms]", Timestamp("1970-01-20 17:21:07.200", tz="UTC")),
        ("datetime64[us]", Timestamp("1970-01-01 00:28:24.067200", tz="UTC")),
        ("datetime64[ns]", Timestamp("1970-01-01 00:00:01.704067200", tz="UTC")),
        ("datetime64", Timestamp("1970-01-01 00:00:01.704067200", tz="UTC")),
        ("datetime", Timestamp("1970-01-01 00:00:01.704067200", tz="UTC")),
    ],
)
def test_dataframe_constructor_datetime_dtype_matches_astype(dtype_str, expected):
    raw = {"t": [1704067200]}
    constructed = DataFrame(raw, dtype=dtype_str)["t"]
    via_frame_astype = DataFrame(raw).astype({"t": dtype_str})["t"]
    via_series_astype = DataFrame(raw)["t"].astype(dtype_str)

    assert constructed.dtype == "datetime64[ns]"
    assert constructed.to_list() == [expected]
    assert constructed.to_list() == via_frame_astype.to_list() == via_series_astype.to_list()


def test_dataframe_constructor_datetime_dtype_strings_floats_and_errors():
    import volas
    from fractions import Fraction

    epoch = 1704067200.9
    s_df = DataFrame({"s": ["2024-01-01"], "i": [1704067200]}, dtype="datetime64[s]")
    want = [Timestamp("2024-01-01 00:00:00", tz="UTC")]
    assert s_df["s"].to_list() == want
    assert s_df["i"].to_list() == want
    with pytest.raises(TypeError, match="need int64"):
        DataFrame({"f": [epoch]}, dtype="datetime64[s]")
    expected = np.datetime64(round(Fraction(epoch) * 10**9), "ns")
    assert volas.to_datetime([epoch], unit="s").to_numpy()[0] == expected
    with pytest.raises(TypeError):
        DataFrame({"b": [True]}, dtype="datetime64[s]")


# --- bool scalar broadcasts as bool column in Series arithmetic ---


ARITH_OPS = [
    ("add", operator.add),
    ("sub", operator.sub),
    ("mul", operator.mul),
    ("truediv", operator.truediv),
    ("floordiv", operator.floordiv),
]


@pytest.mark.parametrize("scalar", [True, False, np.bool_(True), np.bool_(False), np.array(True), np.array(False)],
                         ids=["True", "False", "np_True", "np_False", "0d_True", "0d_False"])
@pytest.mark.parametrize(("op_name", "op"), ARITH_OPS)
@pytest.mark.parametrize("reflected", [False, True], ids=["direct", "reflected"])
def test_bool_scalar_arithmetic_matches_bool_vector(scalar, op_name, op, reflected):
    s = DataFrame({"b": [True, False]})["b"]
    vec = [bool(scalar), bool(scalar)]

    def run(rhs):
        return op(rhs, s) if reflected else op(s, rhs)

    if op_name in ("add", "mul"):
        got = run(scalar)
        expected = run(vec)
        assert got.dtype == "bool" == expected.dtype
        assert got.to_list() == expected.to_list()
    else:
        with pytest.raises(TypeError):
            run(scalar)
        with pytest.raises(TypeError):
            run(vec)


def test_bool_scalar_arithmetic_mixed_numeric_dtypes_match_vector():
    for values, want_dtype in [
        (np.array([1, 2], dtype=np.int32), "int32"),
        (np.array([1, 2], dtype=np.int64), "int64"),
        (np.array([1.5, 2.5], dtype=np.float32), "float64"),
        (np.array([1.5, 2.5], dtype=np.float64), "float64"),
    ]:
        s = DataFrame({"x": values})["x"]
        for scalar in (True, np.bool_(True), np.array(True)):
            got = s + scalar
            ref = s + [True, True]
            assert got.dtype == want_dtype == ref.dtype
            assert got.to_list() == ref.to_list()
            rgot = scalar + s
            rref = [True, True] + s
            assert rgot.dtype == want_dtype == rref.dtype
            assert rgot.to_list() == rref.to_list()


# --- np.bool_ in list inference emits no NumPy 2.x DeprecationWarning ---


def test_numpy_bool_list_inference_emits_no_deprecation_warning():
    s_bool = DataFrame({"c": [True, False]})["c"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)

        c1 = DataFrame({"c": [np.bool_(True), None]})["c"]
        assert c1.dtype == "bool" and c1.to_list() == [True, NA]

        c2 = DataFrame({"c": [np.bool_(True), 1]})["c"]
        assert c2.dtype == "int64" and c2.to_list() == [1, 1]

        c3 = DataFrame({"c": [np.bool_(True), 1, None]})["c"]
        assert c3.dtype == "int64" and c3.to_list() == [1, 1, NA]

        c4 = DataFrame({"c": pd.Series([True, pd.NA], dtype="boolean")})["c"]
        assert c4.dtype == "bool" and c4.to_list() == [True, NA]

        c5 = DataFrame({"c": np.array([np.bool_(True), None], dtype=object)})["c"]
        assert c5.dtype == "bool" and c5.to_list() == [True, NA]

        assert s_bool.isin([np.bool_(True), None]).to_list() == [True, False]

        df = DataFrame({"a": [1, 2]})
        df["x"] = [np.bool_(True), None]
        assert df["x"].dtype == "bool" and df["x"].to_list() == [True, NA]
