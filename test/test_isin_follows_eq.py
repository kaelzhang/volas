"""isin follows == admission (isin([a, b]) means '== a or == b') on Series and DataFrame."""

import numpy as np
import pandas as pd
import pytest

from volas import NA, DataFrame, DTypeError, Timestamp, to_datetime


def test_datetime_isin_parses_text_like_eq():
    s = to_datetime(["2024-01-01 00:00:00", "2024-01-01 00:00:05.123456789", None])
    # Exact text match and offset-aware text (identical tz handling to ==)
    assert s.isin(["2024-01-01 00:00:00"]).to_list() == [True, False, False]
    assert s.isin(["2024-01-01 08:00:00+08:00"]).to_list() == [True, False, False]
    assert s.isin(["2024-01-01 00:00:05.123456789000"]).to_list() == [False, True, False]
    # Sub-nanosecond text never matches (does not raise PrecisionLossError)
    assert s.isin(["2024-01-01 00:00:05.1234567895"]).to_list() == [False, False, False]
    assert s.isin(["2024-01-01 00:00:00", "2024-01-01 00:00:05.1234567895"]).to_list() == [True, False, False]
    # NaT text matches missing datetime cells
    assert s.isin(["NaT"]).to_list() == [False, False, True]
    # Mixed datetime text and Timestamp / NaT in one list
    assert s.isin(["2024-01-01 00:00:00", Timestamp("2024-01-01 00:00:05.123456789")]).to_list() == [True, True, False]
    assert s.isin(["2024-01-01 00:00:00", pd.NaT]).to_list() == [True, False, True]
    # Unparseable text raises ValueError as == does
    with pytest.raises(ValueError):
        s.isin(["not-a-date"])
    with pytest.raises(ValueError):
        s.isin(["2024-01-01", "not-a-date"])

    # DataFrame.isin follows the same rules on datetime columns
    df = DataFrame({"t": s})
    assert df.isin(["2024-01-01 08:00:00+08:00"])["t"].to_list() == [True, False, False]
    assert df.isin(["2024-01-01 00:00:05.1234567895"])["t"].to_list() == [False, False, False]
    with pytest.raises(ValueError):
        df.isin(["not-a-date"])


def test_datetime_isin_rejects_integers():
    s = to_datetime(["1970-01-01", None])
    df = DataFrame({"t": s})
    with pytest.raises(DTypeError):
        s.isin([0])
    with pytest.raises(DTypeError):
        df.isin([0])
    mixed = DataFrame({"n": [0, 1], "t": s})
    with pytest.raises(DTypeError):
        mixed.isin([0])


@pytest.mark.parametrize("values,dtype", [
    (np.array([1.0, 2.0], dtype=np.float64), "float64"),
    (np.array([1.0, 2.0], dtype=np.float32), "float32"),
    (np.array([1, 2], dtype=np.int64), "int64"),
    (np.array([1, 2], dtype=np.int32), "int32"),
], ids=["float64", "float32", "int64", "int32"])
def test_numeric_isin_rejects_text(values, dtype):
    df = DataFrame({"x": values})
    assert df.dtypes["x"] == dtype
    with pytest.raises(DTypeError):
        df["x"].isin(["1"])
    with pytest.raises(DTypeError):
        df.isin(["1"])


@pytest.mark.parametrize("probe", [[1], [1.5], [True]], ids=["int", "float", "bool"])
def test_utf8_isin_rejects_numbers(probe):
    df = DataFrame({"s": ["1", "a", None]})
    with pytest.raises(DTypeError):
        df["s"].isin(probe)
    with pytest.raises(DTypeError):
        df.isin(probe)
    mixed = DataFrame({"n": [1, 2, 3], "s": ["1", "a", None]})
    with pytest.raises(DTypeError):
        mixed.isin(probe)


def test_isin_preserves_numeric_and_bool_equality_and_empty_and_missing():
    df = DataFrame({
        "i64": np.array([0, 1, 2], dtype=np.int64),
        "i32": np.array([0, 1, 2], dtype=np.int32),
        "f64": np.array([0.0, 1.0, 2.5], dtype=np.float64),
        "f32": np.array([0.0, 1.0, 2.5], dtype=np.float32),
        "b": [False, True, False],
    })
    assert df["i64"].isin([1.0, 2.5]).to_list() == [False, True, False]
    assert df["f64"].isin([1, 2]).to_list() == [False, True, False]
    assert df["b"].isin([1, 0.0]).to_list() == [True, True, True]
    assert df["i32"].isin([True]).to_list() == [False, True, False]
    frame_res = df.isin([1.0, False])
    assert frame_res["i64"].to_list() == [True, True, False]
    assert frame_res["f32"].to_list() == [True, True, False]
    assert frame_res["b"].to_list() == [True, True, True]
    # Empty probe is always all False; untyped [None]/[NA] matches missing in every dtype
    s_str = DataFrame({"s": ["a", None]})["s"]
    s_dt = to_datetime(["2024-01-01", None])
    assert s_str.isin([]).to_list() == [False, False]
    assert s_dt.isin([]).to_list() == [False, False]
    assert s_str.isin([NA]).to_list() == [False, True]
    assert s_dt.isin([None]).to_list() == [False, True]
