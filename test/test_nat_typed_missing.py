"""NaT is a datetime-typed missing value: accepted on datetime columns, DTypeError on others."""

import operator

import numpy as np
import pandas as pd
import pytest

from volas import NA, DataFrame, DTypeError, Timestamp

NATS = [
    pd.NaT,
    np.datetime64("NaT"),
    np.datetime64("NaT", "ns"),
    np.array(np.datetime64("NaT", "s")),
]
NAT_IDS = ["pandas-nat", "numpy-generic", "numpy-ns", "numpy-0d"]

NON_DATETIME_DTYPES = [
    ("float64", lambda: DataFrame({"x": np.ma.array([1.5, 0.0], dtype=np.float64, mask=[False, True])}), 1.5),
    ("float32", lambda: DataFrame({"x": np.ma.array([1.5, 0.0], dtype=np.float32, mask=[False, True])}), np.float32(1.5)),
    ("int64", lambda: DataFrame({"x": np.ma.array([7, 0], dtype=np.int64, mask=[False, True])}), 7),
    ("int32", lambda: DataFrame({"x": np.ma.array([7, 0], dtype=np.int32, mask=[False, True])}), np.int32(7)),
    ("bool", lambda: DataFrame({"x": [True, None]}), True),
    ("str", lambda: DataFrame({"x": ["a", None]}), "a"),
]


def _run_entry(entry, df, first, nat):
    series = df["x"]
    if entry == "loc":
        df.loc[0, "x"] = nat
    elif entry == "iloc":
        df.iloc[0, 0] = nat
    elif entry == "at":
        df.at[0, "x"] = nat
    elif entry == "iat":
        df.iat[0, 0] = nat
    elif entry == "series-setitem":
        series[0] = nat
    elif entry == "series-loc":
        series.loc[0] = nat
    elif entry == "series-iloc":
        series.iloc[0] = nat
    elif entry == "series-at":
        series.at[0] = nat
    elif entry == "series-iat":
        series.iat[0] = nat
    elif entry == "row-mask":
        df[[True, False]] = nat
    elif entry == "cell-mask":
        df[df.notna()] = nat
    elif entry == "append":
        df.append({"x": nat})
    elif entry == "series-fillna":
        series.fillna(nat)
    elif entry == "frame-fillna":
        df.fillna(nat)
    elif entry == "series-where":
        series.where(series.isna(), nat)
    elif entry == "series-mask":
        series.mask(series.notna(), nat)
    elif entry == "frame-where":
        df.where(df.isna(), nat)
    elif entry == "frame-mask":
        df.mask(df.notna(), nat)
    elif entry == "series-replace-value":
        series.replace(first, nat)
    elif entry == "frame-replace-value":
        df.replace(first, nat)
    elif entry == "series-replace-to-replace":
        series.replace(nat, first)
    elif entry == "frame-replace-to-replace":
        df.replace(nat, first)
    elif entry == "series-isin-alone":
        series.isin([nat])
    elif entry == "frame-isin-alone":
        df.isin([nat])
    elif entry == "series-isin-mixed":
        series.isin([first, nat])
    elif entry == "frame-isin-mixed":
        df.isin([first, nat])
    else:
        raise AssertionError(f"unknown entry {entry}")


ALL_ENTRIES = [
    "loc", "iloc", "at", "iat", "series-setitem",
    "series-loc", "series-iloc", "series-at", "series-iat",
    "row-mask", "cell-mask", "append",
    "series-fillna", "frame-fillna",
    "series-where", "series-mask", "frame-where", "frame-mask",
    "series-replace-value", "frame-replace-value",
    "series-replace-to-replace", "frame-replace-to-replace",
    "series-isin-alone", "frame-isin-alone",
    "series-isin-mixed", "frame-isin-mixed",
]


@pytest.mark.parametrize("nat", NATS, ids=NAT_IDS)
@pytest.mark.parametrize("dtype_name,make_df,first", NON_DATETIME_DTYPES, ids=[d[0] for d in NON_DATETIME_DTYPES])
@pytest.mark.parametrize("entry", ALL_ENTRIES)
def test_nat_raises_dtype_error_on_non_datetime_columns(entry, dtype_name, make_df, first, nat):
    df = make_df()
    assert df.dtypes["x"] == dtype_name
    before = [repr(v) for v in df["x"].to_list()]
    with pytest.raises(DTypeError):
        _run_entry(entry, df, first, nat)
    assert [repr(v) for v in df["x"].to_list()] == before


@pytest.mark.parametrize("nat", NATS, ids=NAT_IDS)
@pytest.mark.parametrize("sample", [1.5, np.float32(1.5), 7, np.int32(7), True, "a"],
                         ids=["float64", "float32", "int64", "int32", "bool", "str"])
def test_list_mixing_nat_with_non_datetime_raises_dtype_error(sample, nat):
    with pytest.raises(DTypeError):
        DataFrame({"x": [sample, nat]})
    with pytest.raises(DTypeError):
        DataFrame({"x": [nat, sample]})


@pytest.mark.parametrize("nat", NATS, ids=NAT_IDS)
def test_nat_remains_missing_value_on_datetime_column(nat):
    t1 = Timestamp("2024-01-01", tz="UTC")
    t2 = Timestamp("2024-01-02", tz="UTC")
    df = DataFrame({"x": [t1, None]})
    assert df["x"].isin([nat]).to_list() == [False, True]
    assert df.isin([nat])["x"].to_list() == [False, True]
    assert df["x"].isin([t1, nat]).to_list() == [True, True]
    assert df["x"].replace(nat, t2).to_list() == [t1, t2]
    assert df["x"].replace(t1, nat).to_list() == [NA, NA]
    assert df["x"].fillna(nat).to_list() == [t1, NA]
    assert df["x"].where(df["x"].isna(), nat).to_list() == [NA, NA]
    assert df["x"].mask(df["x"].notna(), nat).to_list() == [NA, NA]
    df.iat[0, 0] = nat
    df.append({"x": nat})
    assert df["x"].to_list() == [NA, NA, NA]


@pytest.mark.parametrize("nat", NATS, ids=NAT_IDS)
def test_nat_inference_unchanged(nat):
    # Whole-column NaT assignment creates a new datetime column
    df = DataFrame({"x": [1, 2]})
    df["x"] = nat
    assert df.dtypes["x"] == "datetime64[ns]"
    assert df["x"].to_list() == [NA, NA]
    # List holding only NaT (with optional None / NA) infers datetime
    for values in ([nat], [nat, None], [NA, nat]):
        col = DataFrame({"x": values})["x"]
        assert col.dtype == "datetime64[ns]"
        assert col.isna().to_list() == [True] * len(values)


@pytest.mark.parametrize("op", [operator.add, operator.eq, operator.lt])
def test_nat_operations_on_non_datetime_still_raise(op):
    s = DataFrame({"x": [1, 2]})["x"]
    with pytest.raises(TypeError):
        op(s, pd.NaT)
