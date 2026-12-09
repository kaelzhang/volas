"""Boundary cases for public epoch, civil time and label parsing."""

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pytest

import volas


@pytest.mark.parametrize("seconds", ["-86400", "+1", "-9223372036"])
def test_explicit_epoch_seconds_accept_a_sign(seconds):
    ns = int(seconds) * 1_000_000_000
    if ns < 0:
        assert volas.Timestamp(ns).strftime("%s") == seconds
    assert volas.to_datetime([seconds], format="%s")[0].value == ns


def test_an_epoch_second_below_the_nanosecond_range_overflows():
    with pytest.raises(OverflowError, match="outside the datetime64"):
        volas.to_datetime(["-9223372037"], format="%s")


@pytest.mark.parametrize("text, fmt, expected", [
    ("68-01-01", "%y-%m-%d", "2068-01-01"),
    ("69-01-01", "%y-%m-%d", "1969-01-01"),
    ("70-01-01", "%y-%m-%d", "1970-01-01"),
    ("01/01/69", "%x", "1969-01-01"),
    ("01/01/69", "%D", "1969-01-01"),
    ("69 001", "%y %j", "1969-01-01"),
    ("69 01 0", "%y %U %w", "1969-01-05"),
    ("69-W01-1", "%g-W%V-%u", "1968-12-30"),
])
def test_two_digit_years_use_the_strptime_century_boundary(text, fmt, expected):
    assert volas.to_datetime([text], format=fmt)[0].value == volas.Timestamp(expected).value


@pytest.mark.parametrize("text, fmt, expected", [
    ("2024-03", "%Y-%m", "2024-03-01"),
    ("202403", "%Y%m", "2024-03-01"),
    ("2024", "%Y", "2024-01-01"),
    ("Mar 2024", "%b %Y", "2024-03-01"),
    ("09:30", "%H:%M", "1900-01-01 09:30"),
    ("2024-01-02 03", "%Y-%m-%d %I", "2024-01-02 03:00"),
    ("2024-01-02 12", "%Y-%m-%d %I", "2024-01-02 00:00"),
    ("2024-01-02 Z", "%Y-%m-%d %z", "2024-01-02"),
])
def test_explicit_formats_fill_omitted_date_fields_and_accept_utc(text, fmt, expected):
    assert volas.to_datetime([text], format=fmt)[0].value == volas.Timestamp(expected).value


@pytest.mark.parametrize("text, fmt", [
    ("2020-W53-5 01-01", "%G-W%V-%u %m-%d"),
    ("2020-W53-5 001", "%G-W%V-%u %j"),
])
def test_an_iso_week_date_supplies_the_calendar_year_for_redundant_fields(text, fmt):
    # Friday of ISO week 53 in 2020 falls in calendar year 2021.
    assert volas.to_datetime([text], format=fmt)[0].value == volas.Timestamp("2021-01-01").value


@pytest.mark.parametrize("fmt, text", [
    ("%z%Y-%m-%d", "+08002024-01-01"),
    ("%:z%Y-%m-%d", "+08:002024-01-01"),
    ("%::z%Y-%m-%d", "+08:00:002024-01-01"),
    ("%:::z%Y-%m-%d", "+082024-01-01"),
    ("%#z%Y-%m-%d", "+08002024-01-01"),
    ("%z:%Y-%m-%d", "+0800:2024-01-01"),
    ("%:z:%Y-%m-%d", "+08:00:2024-01-01"),
    ("%+0", "2024-01-01T00:00:00+08:000"),
])
def test_offset_parser_leaves_the_following_token(fmt, text):
    original = volas.Timestamp("2024-01-01", tz="+08:00")
    if fmt != "%#z%Y-%m-%d":
        assert original.strftime(fmt) == text
    assert volas.to_datetime([text], format=fmt)[0].value == original.value


def test_offset_followed_by_year_from_an_array_or_series():
    values = ["+05:21:101900-01-01"]
    fmt = "%::z%Y-%m-%d"
    expected = volas.Timestamp("1899-12-31 18:38:50", tz="UTC").value
    assert volas.to_datetime(np.array(values, dtype=object), format=fmt)[0].value == expected
    assert volas.to_datetime(volas.DataFrame({"t": values})["t"], format=fmt)[0].value == expected


@pytest.mark.parametrize("dtype, value", [("int32", -2), ("float32", -1.25)])
@pytest.mark.parametrize("unit, scale", [("s", 10**9), ("ms", 10**6), ("us", 10**3), ("ns", 1)])
def test_narrow_epoch_ingestion_preserves_units_and_rounds_to_ns(dtype, value, unit, scale):
    # Negative 1.25 is exactly representable as f32.
    values = np.array([value], dtype=dtype)
    frame = volas.DataFrame({"t": values})
    rounded = volas.Timestamp(round(value * scale), tz="UTC")
    assert volas.to_datetime(values, unit=unit)[0].value == rounded.value
    assert volas.to_datetime(frame["t"], unit=unit)[0].value == rounded.value


@pytest.mark.parametrize("dtype", ["int32", "float32"])
def test_narrow_epoch_astype_is_rejected_for_series_and_frames(dtype):
    frame = volas.DataFrame({"t": np.array([1], dtype=dtype)})
    with pytest.raises(TypeError, match=r"need int64\)"):
        frame["t"].astype("datetime64[s]")
    with pytest.raises(TypeError, match=r"need int64\)"):
        frame.astype({"t": "datetime64[s]"})


@pytest.mark.parametrize("values", [
    np.ma.array(np.array([7], dtype="int32"), mask=[True]),
    np.array([np.nan], dtype="float32"),
])
def test_a_missing_narrow_epoch_is_nat(values):
    for source in (values, volas.DataFrame({"t": values})["t"]):
        if values.dtype.kind == "f":
            with pytest.raises(ValueError, match="NaN is not a finite epoch"):
                volas.to_datetime(source, unit="s")
        result = volas.to_datetime(source, unit="s", errors="coerce")
        assert result.isna().to_list() == [True]
        assert result.to_list() == [volas.NA]


def test_a_present_float32_epoch_outside_the_nanosecond_range_overflows():
    # 2**34 seconds already exceeds the ns axis, while the f32 is exact.
    with pytest.raises(OverflowError, match="outside the datetime64"):
        volas.to_datetime(np.array([2**34], dtype="float32"), unit="s")


@pytest.mark.parametrize("values", [[], [None], np.array([], dtype=np.int64)])
def test_invalid_numeric_epoch_unit_errors_before_reading_cells(values):
    with pytest.raises(ValueError, match="unknown epoch unit"):
        volas.to_datetime(values, unit="bad")


@pytest.mark.parametrize("body", ["", "NA,1\n"])
def test_invalid_csv_epoch_unit_errors_before_reading_cells(tmp_path, body):
    path = tmp_path / "bars.csv"
    path.write_text("t,x\n" + body)
    with pytest.raises(ValueError, match="unknown epoch unit"):
        volas.read_csv(path, index_col="t", date_unit="bad")


@pytest.mark.parametrize("zone, fields", [
    ("America/New_York", (2024, 11, 3, 1, 30)),
    ("Australia/Lord_Howe", (2024, 4, 7, 1, 45)),
])
@pytest.mark.parametrize("fold", [0, 1])
def test_timestamp_replace_preserves_which_occurrence_it_started_from(zone, fields, fold):
    source = dt.datetime(*fields, tzinfo=ZoneInfo(zone), fold=fold)
    stamp = volas.Timestamp(source) + 123
    assert stamp.replace().value == stamp.value
    assert stamp.replace(second=30).value == stamp.value + 30_000_000_000
    assert stamp.replace(second=30).to_pydatetime().fold == fold


def test_timestamp_replace_from_an_unambiguous_time_uses_the_first_occurrence():
    zone = "America/New_York"
    stamp = volas.Timestamp("2024-11-03 00:30", tz=zone)
    changed = stamp.replace(hour=1)
    assert changed.value == stamp.value + 3_600_000_000_000
    assert changed.to_pydatetime().fold == 0


def test_timestamp_replace_into_a_gap_still_reports_the_gap():
    stamp = volas.Timestamp("2024-03-10 01:30", tz="America/New_York")
    with pytest.raises(ValueError, match="DST gap"):
        stamp.replace(hour=2)


@pytest.mark.parametrize("zone, fields", [
    ("America/New_York", (2024, 11, 3, 1, 30)),
    ("Australia/Lord_Howe", (2024, 4, 7, 1, 45)),
])
def test_timestamp_time_recombines_to_the_second_occurrence(zone, fields):
    stamp = volas.Timestamp(dt.datetime(*fields, tzinfo=ZoneInfo(zone), fold=1))
    time = stamp.time()
    assert time.tzinfo is None
    assert time.fold == 1
    assert volas.Timestamp(dt.datetime.combine(stamp.date(), time, stamp.tzinfo)).value == stamp.value


@pytest.mark.parametrize("text, reason", [
    ("2024-03-10 02", "DST gap"),
    ("2024-11-03 01", "DST fold"),
])
def test_dst_anomaly_in_an_hour_bound_reports_the_wall_clock_error(text, reason):
    frame = volas.DataFrame({"close": [1]}, index=[volas.Timestamp("2024-01-01", tz="America/New_York")])
    with pytest.raises(TypeError, match=reason):
        frame.loc[text:]
    with pytest.raises(TypeError, match=reason):
        frame.loc[:text]


@pytest.mark.parametrize("zone, expected", [
    ("America/New_York", 1704128400000000000),
    ("+08:00", 1704081600000000000),
])
def test_construction_anchors_a_naive_timestamp_but_preserves_an_aware_instant(zone, expected):
    naive = volas.Timestamp("2024-01-01 12:00")
    assert volas.Timestamp(naive, tz=zone).value == expected
    instant = volas.Timestamp(naive.value, tz="UTC")
    assert volas.Timestamp(instant, tz=zone).value == instant.value


def test_naive_timestamp_labels_target_the_wall_clock_row_for_read_write_and_drop():
    labels = [volas.Timestamp(f"2024-01-01 {hour}:00", tz="America/New_York") for hour in (7, 12)]
    frame = volas.DataFrame({"close": [7, 12]}, index=labels)
    noon = volas.Timestamp("2024-01-01 12:00")
    assert frame.loc[noon]["close"] == 12
    assert frame.at[noon, "close"] == 12
    assert frame["close"].loc[noon] == 12
    assert frame.loc[noon:noon]["close"].to_list() == [12]
    assert frame.drop([noon])["close"].to_list() == [7]
    frame.loc[noon, "close"] = 99
    assert frame["close"].to_list() == [7, 99]


@pytest.mark.parametrize("text, reason", [
    ("2024-03-10 02:30", "DST gap"),
    ("2024-11-03 01:30", "DST fold"),
])
def test_naive_timestamp_cannot_anchor_a_dst_gap_or_fold(text, reason):
    with pytest.raises(ValueError, match=reason):
        volas.Timestamp(volas.Timestamp(text), tz="America/New_York")


@pytest.mark.parametrize("make_key", [volas.Timestamp, dt.datetime.fromisoformat])
@pytest.mark.parametrize("text, reason", [
    ("2024-03-10 02:30", "DST gap"),
    ("2024-11-03 01:30", "DST fold"),
])
def test_naive_wall_clock_in_a_dst_anomaly_is_a_missing_row_label(make_key, text, reason):
    frame = volas.DataFrame({"close": [1]}, index=[volas.Timestamp("2024-01-01", tz="America/New_York")])
    key = make_key(text)
    with pytest.raises(KeyError, match=reason):
        frame.loc[key]
    assert frame.drop([key], errors="ignore")["close"].to_list() == [1]
