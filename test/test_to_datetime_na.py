"""epoch -> datetime conversion maps a missing input to ``NaT``, never to
``1970-01-01``.

Regression for silent data corruption: ``to_datetime`` / ``DataFrame.astype`` /
``Series.astype`` used to truncate a float ``NaN`` (or ignore an int ``volas.NA``
bit) to epoch ``0``, turning a missing timestamp into ``1970-01-01``. A missing
input must become ``NaT`` for every entry path, dtype, and unit — matching
``pandas.to_datetime``. A genuine conversion error (bad unit / overflow) is a
plain ``ValueError``, not a directive-specific exception.
"""

import numpy as np
import pytest

from volas import DataFrame, to_datetime

nan = float("nan")
EPOCH_S = 1609770600  # 2021-01-04 14:30:00 UTC


def _isnat(series):
    return np.isnat(series.to_numpy()).tolist()


def test_to_datetime_float_nan_raises_or_maps_to_nat():
    with pytest.raises(ValueError, match="NaN"):
        to_datetime([nan, float(EPOCH_S)], unit="s")
    s = to_datetime([nan, float(EPOCH_S)], unit="s", errors="coerce")
    assert s.dtype == "datetime64[ns]"
    assert s.isna().to_list() == [True, False]
    assert _isnat(s) == [True, False]
    assert s.to_numpy()[1] == np.datetime64("2021-01-04T14:30:00")


def test_to_datetime_int_na_maps_to_nat():
    # an int column with volas.NA (from a None in construction) keeps int64
    si = DataFrame({"t": [EPOCH_S, None]})["t"]
    assert si.dtype == "int64"
    out = to_datetime(si, unit="s")
    assert out.isna().to_list() == [False, True]  # the NA bit -> NaT, not epoch 0
    assert _isnat(out) == [False, True]


def test_astype_datetime_float_nan_requires_explicit_datetime_conversion():
    with pytest.raises(TypeError, match="need int64"):
        DataFrame({"t": [nan, float(EPOCH_S)]}).astype({"t": "datetime64[s]"})


def test_astype_datetime_int_na_maps_to_nat():
    out = DataFrame({"t": [EPOCH_S, None]}).astype({"t": "datetime64[s]"})["t"]
    assert out.isna().to_list() == [False, True]


def test_series_astype_datetime_na():
    out = DataFrame({"t": [EPOCH_S, None]})["t"].astype("datetime64[s]")
    assert out.isna().to_list() == [False, True]
    with pytest.raises(TypeError, match="need int64"):
        DataFrame({"t": [nan, float(EPOCH_S)]})["t"].astype("datetime64[s]")


def test_to_datetime_all_na_and_mixed_positions():
    assert to_datetime([None, None], unit="s").isna().to_list() == [True, True]
    s = to_datetime([None, EPOCH_S, None, EPOCH_S + 60, None], unit="s")
    assert s.isna().to_list() == [True, False, True, False, True]


def test_to_datetime_every_unit_handles_na():
    for unit in ["s", "ms", "us", "ns"]:
        s = to_datetime([nan, 1.0], unit=unit, errors="coerce")
        assert s.isna().to_list() == [True, False], unit
        # the present value still scales by the unit
        assert not np.isnat(s.to_numpy()[1])


def test_to_datetime_matches_pandas_nat():
    import pandas as pd

    for data in ([nan, float(EPOCH_S)], [float(EPOCH_S), nan, float(EPOCH_S + 1)]):
        got = to_datetime(data, unit="s", errors="coerce").to_numpy()
        want = pd.to_datetime(data, unit="s").to_numpy()
        assert np.isnat(got).tolist() == np.isnat(want).tolist()
        assert (got[~np.isnat(got)] == want[~np.isnat(want)]).all()


def test_to_datetime_bad_unit_is_plain_valueerror_not_directive():
    # a real conversion error is a plain ValueError (these conversions are NOT
    # directives, so they must not raise the directive-specific subclass)
    with pytest.raises(ValueError) as ei:
        to_datetime([1.0, 2.0], unit="weeks")
    assert type(ei.value).__name__ == "ValueError"
    with pytest.raises(TypeError) as ei2:
        DataFrame({"t": [1, 2]}).astype({"t": "datetime64[weeks]"})
    assert type(ei2.value).__name__ == "UnsupportedDTypeError"


def test_to_datetime_non_numeric_column_is_typeerror():
    # reading a bool column as an epoch is a type error, surfaced as TypeError
    with pytest.raises(TypeError):
        DataFrame({"t": [True, False]}).astype({"t": "datetime64[s]"})


def test_to_datetime_str_column_na_maps_to_nat():
    # a str column with a missing cell parses to NaT, not a `could not parse ""`
    # error (regression: the str parse path ignored validity)
    s = to_datetime(DataFrame({"t": ["2021-01-01", None, "2021-01-03"]})["t"])
    assert s.dtype == "datetime64[ns]"
    assert s.isna().to_list() == [False, True, False]
    # an explicit format honours NA too
    assert to_datetime(["2021-01-01", None], format="%Y-%m-%d").isna().to_list() == [False, True]
    # astype on a str column with a hole
    a = DataFrame({"t": ["2021-01-01", None]}).astype({"t": "datetime64[s]"})["t"]
    assert a.isna().to_list() == [False, True]


def test_read_csv_parse_dates_with_blank_cell():
    import os
    import tempfile

    from volas import read_csv

    p = tempfile.mktemp(suffix=".csv")
    with open(p, "w") as f:
        f.write("date,px\n2021-01-01,10\n,20\n2021-01-03,30\n")  # blank date on row 2
    try:
        df = read_csv(p, parse_dates=["date"])  # used to raise `could not parse ""`
        assert df["date"].dtype == "datetime64[ns]"
        assert df["date"].isna().to_list() == [False, True, False]  # blank -> NaT
        # a blank cell in a plain (unparsed) str column reads as NA, like pandas
        assert read_csv(p)["date"].isna().to_list() == [False, True, False]
    finally:
        os.unlink(p)
