"""Round named-zone wall times at the destination's UTC offset."""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import volas


def _timestamp(source, reference):
    if source == "index label":
        frame = volas.DataFrame({"v": [1]}, index=pd.DatetimeIndex([reference]))
        return frame.iloc[0].name
    return volas.Timestamp(reference.value, tz=reference.tz)


@pytest.mark.parametrize("source", ["scalar", "index label"])
@pytest.mark.parametrize("zone, wall, op, args, expected", [
    ("America/New_York", "2024-03-10 12:00", "normalize", (), "2024-03-10T00:00:00-05:00"),
    ("America/New_York", "2024-11-03 12:00", "floor", ("D",), "2024-11-03T00:00:00-04:00"),
    ("America/New_York", "2024-03-10 01:55", "ceil", ("3h",), "2024-03-10T03:00:00-04:00"),
    ("Europe/London", "2024-03-31 11:59", "round", ("D",), "2024-03-31T00:00:00+00:00"),
    ("Europe/London", "2024-03-31 00:10", "ceil", ("D",), "2024-04-01T00:00:00+01:00"),
    ("Australia/Lord_Howe", "2024-10-06 12:00", "normalize", (), "2024-10-06T00:00:00+10:30"),
])
def test_rounding_resolves_the_destination_offset(source, zone, wall, op, args, expected):
    reference = pd.Timestamp(wall, tz=ZoneInfo(zone))
    actual = getattr(_timestamp(source, reference), op)(*args)
    assert actual.value == getattr(reference, op)(*args).value == pd.Timestamp(expected).value
    assert actual.isoformat() == expected
    assert actual.tz == zone


@pytest.mark.parametrize("source", ["scalar", "index label"])
@pytest.mark.parametrize("zone, wall, op, freq, target, reason", [
    ("America/New_York", "2024-11-03 00:45", "ceil", "h", "2024-11-03 01:00:00", "ambiguous"),
    ("Europe/London", "2024-03-31 00:50", "ceil", "30min", "2024-03-31 01:00:00", "does not exist"),
    ("Europe/London", "2024-10-27 00:50", "round", "30min", "2024-10-27 01:00:00", "ambiguous"),
    ("Australia/Lord_Howe", "2024-10-06 02:34", "floor", "h", "2024-10-06 02:00:00", "does not exist"),
    ("Australia/Lord_Howe", "2024-10-06 01:54", "ceil", "15min", "2024-10-06 02:00:00", "does not exist"),
    ("Australia/Lord_Howe", "2024-04-07 01:24", "round", "15min", "2024-04-07 01:30:00", "ambiguous"),
])
def test_rounding_rejects_a_gap_or_fold_at_the_destination(source, zone, wall, op, freq, target, reason):
    reference = pd.Timestamp(wall, tz=ZoneInfo(zone))
    value = _timestamp(source, reference)
    with pytest.raises(ValueError, match=target) as error:
        getattr(reference, op)(freq)
    with pytest.raises(type(error.value), match=f"{target}.*{reason}"):
        getattr(value, op)(freq)


@pytest.mark.parametrize("op, args, expected", [
    ("normalize", (), "2024-11-03 00:00"),
    ("floor", ("h",), "2024-11-03 06:00"),
    ("ceil", ("30min",), "2024-11-03 07:00"),
    ("round", ("15min",), "2024-11-03 06:45"),
])
def test_datetime_column_rounds_in_utc_even_on_a_named_zone_index(op, args, expected):
    # The first value is 01:46 in the repeated New York hour. An hour floor
    # would be ambiguous if the column borrowed the index's zone.
    zone = ZoneInfo("America/New_York")
    utc = pd.DatetimeIndex(["2024-11-03 06:46", "2024-11-03 07:46"], tz="UTC")
    index = utc.tz_convert(zone)
    values = pd.Series([index[0], pd.NaT], index=index)
    column = volas.DataFrame({"t": values}, index=index)["t"]
    result = getattr(column.dt, op)(*args)
    reference = getattr(values.dt.tz_convert("UTC").dt, op)(*args)
    assert result.tz == zone.key
    np.testing.assert_array_equal(result.index, utc.to_numpy(dtype="datetime64[ns]"))
    np.testing.assert_array_equal(result.to_numpy(), reference.to_numpy(dtype="datetime64[ns]"))
    assert result.to_numpy()[0] == np.datetime64(expected, "ns")
    assert np.isnat(result.to_numpy()[1])
