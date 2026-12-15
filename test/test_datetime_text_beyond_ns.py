"""Datetime text beyond nanosecond precision: exact comparisons & slicing, PrecisionLossError on writes."""

import operator

import pytest

from volas import NA, DataFrame, PrecisionLossError, Timestamp, read_csv, to_datetime

LO = "2024-01-01 00:00:05.123456789"
HI = "2024-01-01 00:00:05.123456790"
MID = "2024-01-01 00:00:05.1234567895"
EXACT_TRAILING_ZEROS = "2024-01-01 00:00:05.123456789000"


@pytest.mark.parametrize("op,expected", [
    (operator.ge, [False, True, NA]),
    (operator.gt, [False, True, NA]),
    (operator.le, [True, False, NA]),
    (operator.lt, [True, False, NA]),
    (operator.eq, [False, False, NA]),
    (operator.ne, [True, True, NA]),
], ids=["ge", "gt", "le", "lt", "eq", "ne"])
def test_datetime_comparisons_with_sub_ns_text_are_exact(op, expected):
    s = to_datetime([LO, HI, None])
    got = op(s, MID)
    assert got.dtype == "bool"
    assert got.to_list() == expected


def test_dataframe_equality_and_reflected_comparisons_with_sub_ns_text():
    df = DataFrame({"t": to_datetime([LO, HI, None])})
    assert (df == MID)["t"].to_list() == [False, False, NA]
    assert (df != MID)["t"].to_list() == [True, True, NA]
    s = df["t"]
    assert (MID < s).to_list() == [False, True, NA]
    assert (MID <= s).to_list() == [False, True, NA]
    assert (MID > s).to_list() == [True, False, NA]
    assert (MID >= s).to_list() == [True, False, NA]


def test_datetime_index_lookup_and_slicing_with_sub_ns_text():
    idx = to_datetime([LO, HI])
    df = DataFrame({"v": [10, 20]}, index=idx)
    s = df["v"]

    # Exact lookup -> KeyError (and membership -> False)
    with pytest.raises(KeyError):
        _ = df.loc[MID]
    with pytest.raises(KeyError):
        _ = df.at[MID, "v"]
    with pytest.raises(KeyError):
        _ = s.loc[MID]
    with pytest.raises(KeyError):
        _ = s.at[MID]
    assert MID not in s

    # Slicing: loc[T:] starts at ceil, loc[:T] ends at floor
    assert df.loc[MID:]["v"].to_list() == [20]
    assert df.loc[:MID]["v"].to_list() == [10]
    assert df.loc[MID:MID]["v"].to_list() == []
    assert s.loc[MID:].to_list() == [20]
    assert s.loc[:MID].to_list() == [10]
    assert s.loc[MID:MID].to_list() == []


def test_pre_1970_sub_ns_text_comparisons_and_slicing():
    pre_lo = "1969-12-31 23:59:59.123456789"
    pre_hi = "1969-12-31 23:59:59.123456790"
    pre_mid = "1969-12-31 23:59:59.1234567895"
    s = to_datetime([pre_lo, pre_hi])
    assert (s >= pre_mid).to_list() == [False, True]
    assert (s > pre_mid).to_list() == [False, True]
    assert (s <= pre_mid).to_list() == [True, False]
    assert (s < pre_mid).to_list() == [True, False]
    assert (s == pre_mid).to_list() == [False, False]
    assert (s != pre_mid).to_list() == [True, True]

    df = DataFrame({"v": [1, 2]}, index=s)
    with pytest.raises(KeyError):
        _ = df.loc[pre_mid]
    assert df.loc[pre_mid:]["v"].to_list() == [2]
    assert df.loc[:pre_mid]["v"].to_list() == [1]


def test_sub_ns_text_write_and_creation_paths_still_raise_precision_loss(tmp_path):
    with pytest.raises(PrecisionLossError):
        Timestamp(MID)
    with pytest.raises(PrecisionLossError):
        to_datetime([MID])
    with pytest.raises(PrecisionLossError):
        DataFrame({"s": [MID]})["s"].astype("datetime64[ns]")
    csv = tmp_path / "subns.csv"
    csv.write_text(f"t\n{MID}\n")
    with pytest.raises(PrecisionLossError):
        read_csv(csv, parse_dates=["t"])
    df = DataFrame({"t": to_datetime([LO])})
    with pytest.raises(PrecisionLossError):
        df.iat[0, 0] = MID
    with pytest.raises(PrecisionLossError):
        df.loc[0, "t"] = MID
    with pytest.raises(PrecisionLossError):
        df.append({"t": MID})
    with pytest.raises(PrecisionLossError):
        DataFrame({"t": to_datetime([LO, None])})["t"].fillna(MID)


def test_trailing_zeros_past_nine_digits_remain_exact():
    expected = Timestamp(LO, tz="UTC")
    assert Timestamp(EXACT_TRAILING_ZEROS, tz="UTC") == expected
    assert to_datetime([EXACT_TRAILING_ZEROS]).to_list() == [expected]
    s = to_datetime([LO, HI])
    assert (s == EXACT_TRAILING_ZEROS).to_list() == [True, False]
    assert s.isin([EXACT_TRAILING_ZEROS]).to_list() == [True, False]
    df = DataFrame({"v": [10, 20]}, index=s)
    assert df.loc[EXACT_TRAILING_ZEROS]["v"] == 10
    assert df.loc[EXACT_TRAILING_ZEROS:]["v"].to_list() == [10, 20]
    assert df.loc[:EXACT_TRAILING_ZEROS]["v"].to_list() == [10]


FIRST_NS = "1677-09-21T00:12:43.145224193"
LAST_NS = "2262-04-11T23:47:16.854775807"
BEFORE_FIRST_NS = "1677-09-21T00:12:43.1452241925"
AFTER_LAST_NS = "2262-04-11T23:47:16.8547758075"


def test_sub_ns_text_at_axis_endpoints_preserves_order_and_exact_lookup():
    values = to_datetime([FIRST_NS, LAST_NS, None])
    frame = DataFrame({"v": [10, 20]}, index=to_datetime([FIRST_NS, LAST_NS]))
    for text, below, above in [
        (BEFORE_FIRST_NS, [False, False, NA], [True, True, NA]),
        (AFTER_LAST_NS, [True, True, NA], [False, False, NA]),
    ]:
        assert (values < text).to_list() == below
        assert (values <= text).to_list() == below
        assert (values > text).to_list() == above
        assert (values >= text).to_list() == above
        assert (values == text).to_list() == [False, False, NA]
        assert (values != text).to_list() == [True, True, NA]
        assert values.isin([text]).to_list() == [False, False, False]
        assert text not in frame["v"]
        for get in (lambda: frame.loc[text], lambda: frame.at[text, "v"],
                    lambda: frame["v"].loc[text], lambda: frame["v"].at[text]):
            with pytest.raises(KeyError):
                get()
    for select in (lambda key: frame.loc[key]["v"], lambda key: frame.loc[key, ["v"]]["v"],
                   lambda key: frame["v"].loc[key], lambda key: frame[key]["v"]):
        assert select(slice(BEFORE_FIRST_NS, AFTER_LAST_NS)).to_list() == [10, 20]
        assert select(slice(None, BEFORE_FIRST_NS)).to_list() == []
        assert select(slice(AFTER_LAST_NS, None)).to_list() == []
        assert select(slice(AFTER_LAST_NS, LAST_NS, -1)).to_list() == [20]
        assert select(slice(BEFORE_FIRST_NS, AFTER_LAST_NS, -1)).to_list() == []
        with pytest.raises(ValueError, match="strictly increasing"):
            select(slice(AFTER_LAST_NS, BEFORE_FIRST_NS, -1))


@pytest.mark.parametrize("text", [BEFORE_FIRST_NS, AFTER_LAST_NS])
def test_creating_an_instant_just_outside_the_axis_reports_precision_loss(text, tmp_path):
    values = DataFrame({"x": [text]})["x"]
    for convert in (lambda: Timestamp(text), lambda: to_datetime([text]),
                    lambda: to_datetime([text], format="%Y-%m-%dT%H:%M:%S%.f"),
                    lambda: values.astype("datetime64[ns]")):
        with pytest.raises(PrecisionLossError):
            convert()
    assert to_datetime([text], errors="coerce").to_list() == [NA]
    path = tmp_path / "instant.csv"
    path.write_text(f"stamp\n{text}\n")
    with pytest.raises(PrecisionLossError):
        read_csv(path, parse_dates=["stamp"])


@pytest.mark.parametrize("text,epoch", [
    ("2262-04-11T23:47:16.8547758085", "9223372036854775808.5"),
    ("1677-09-21T00:12:43.1452241915", "-9223372036854775808.5"),
    ("2400-01-01T00:00:00.0000000001", "13569465600000000000.1"),
])
def test_fractional_calendar_and_epoch_text_report_precision_before_range(text, epoch, tmp_path):
    for format in (None, "%Y-%m-%dT%H:%M:%S%.f"):
        with pytest.raises(PrecisionLossError):
            to_datetime([text], format=format, errors="raise")
        assert to_datetime([text], format=format, errors="coerce").to_list() == [NA]

    path = tmp_path / "date.csv"
    path.write_text(f"stamp,value\n{text},1\n")
    with pytest.raises(PrecisionLossError):
        read_csv(path, parse_dates=["stamp"])
    path.write_text(f"stamp,value\n{epoch},1\n")
    with pytest.raises(PrecisionLossError):
        read_csv(path, index_col="stamp", date_unit="ns")


@pytest.mark.parametrize("text,epoch", [
    ("1677-09-21T00:12:43.1452241920", "-9223372036854775808.0"),
    ("2262-04-11T23:47:16.8547758080", "9223372036854775808.0"),
])
def test_exact_sentinel_and_out_of_range_instants_raise_overflow(text, epoch, tmp_path):
    for format in (None, "%Y-%m-%dT%H:%M:%S%.f"):
        for errors in ("raise", "coerce"):
            with pytest.raises(OverflowError):
                to_datetime([text], format=format, errors=errors)
    path = tmp_path / "date.csv"
    path.write_text(f"stamp,value\n{epoch},1\n")
    with pytest.raises(OverflowError):
        read_csv(path, index_col="stamp", date_unit="ns")
