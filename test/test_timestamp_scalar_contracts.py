"""Timestamp fields, arithmetic, and comparison.

Datetime scalars are value-critical for a quant library. The input
representation matters: a numpy datetime64 operand takes a
different extraction path than a python/pandas scalar and must agree.

Cell IDs:  datetime scalars.field/<f> · datetime scalars.cmp/<irep> · datetime scalars.arith/<op>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import volas


def test_fields():
    t = volas.Timestamp("2021-06-15 13:45:30")
    assert (t.year, t.month, t.day) == (2021, 6, 15)
    assert (t.hour, t.minute, t.second) == (13, 45, 30)
    assert t.weekday() == 1                       # 2021-06-15 is a Tuesday
    assert t.strftime("%Y/%m/%d") == "2021/06/15"
    assert t.value == 1623764730000000000         # ns since epoch


def test_comparison_and_arithmetic():
    t1, t2 = volas.Timestamp("2021-06-15"), volas.Timestamp("2021-06-16")
    assert (t1 < t2) is True
    assert (t1 == volas.Timestamp("2021-06-15")) is True
    assert (t2 - t1) == 86400000000000            # one day, in ns
    assert volas.Timestamp("2021-06-15") + 0 == t1


def test_comparison_irep_numpy():
    """A NumPy datetime64 operand compares by instant."""
    t2 = volas.Timestamp("2021-06-16")
    assert (t2 == np.datetime64("2021-06-16")) is True
    assert (t2 < np.datetime64("2021-06-17")) is True


# pandas / stdlib datetime scalars are recognised datetime
# operands (isoformat round-trip in the parse layer) — the label-KeyError
# leak is gone.
def test_comparison_irep_pandas():
    t2 = volas.Timestamp("2021-06-16")
    assert (t2 == pd.Timestamp("2021-06-16")) is True


def test_timestamp_value_epochs_use_index_protocol_but_labels_use_value_equality():
    from datetime import datetime, timedelta, timezone

    import pytest

    expected = 1_577_836_800_000_000_000

    class Epoch:
        def __index__(self):
            return expected

    class NoLabelProtocol:
        def __index__(self):
            raise AssertionError("label lookup must use value equality")

    assert volas.Timestamp(Epoch()).value == expected
    raw = np.array(["2020-01-01T00:00:00"], dtype="datetime64[ns]")
    frame = volas.DataFrame({"x": [7]}, index=raw).tz_localize("UTC")
    aware = datetime(2020, 1, 1, 8, tzinfo=timezone(timedelta(hours=8)))
    for value in ("2020-01-01", aware, np.datetime64("2020-01-01", "D"), np.int64(expected)):
        assert volas.Timestamp(value).value == expected
        assert frame.at[value, "x"] == 7

    with pytest.raises(KeyError):
        frame.at[NoLabelProtocol(), "x"]
    with pytest.raises(TypeError, match="bool"):
        volas.Timestamp(True)
    with pytest.raises(KeyError):
        frame.at[True, "x"]
    with pytest.raises(KeyError):
        frame.at["not a datetime", "x"]
    with pytest.raises(ValueError):
        volas.Timestamp("not a datetime")
    for missing in (None, pd.NaT, np.datetime64("NaT")):
        with pytest.raises(ValueError):
            volas.Timestamp(missing)
        with pytest.raises(ValueError):
            frame.at[missing, "x"]


def test_default_datetime_export_preserves_callback_exceptions_and_native_subclasses():
    from datetime import datetime, timedelta

    import pytest

    frame = volas.DataFrame({"time": np.array(["2020-01-01", "NaT"], dtype="datetime64[ns]")})
    for error in (KeyboardInterrupt("offset"), MemoryError("offset"), ValueError("offset")):
        class BrokenOffset(datetime):
            def utcoffset(self):
                raise error

        for source in (frame, frame["time"]):
            with pytest.raises(type(error)) as caught:
                source.to_numpy(na_value=BrokenOffset(2020, 1, 2))
            assert caught.value is error

    class Offset(datetime):
        def utcoffset(self):
            return timedelta(hours=8)

    fill = Offset(2020, 1, 2, 8)
    expected = np.array(["2020-01-01T00:00", "2020-01-02T00:00"], dtype="datetime64[ns]")
    for source in (frame, frame["time"]):
        actual = source.to_numpy(na_value=fill)
        assert actual.dtype == np.dtype("datetime64[ns]")
        np.testing.assert_array_equal(actual.reshape(-1), expected)
        incompatible = datetime(1500, 1, 1)
        fallback = source.to_numpy(na_value=incompatible)
        assert fallback.dtype == np.dtype("object")
        assert fallback.reshape(-1)[1] is incompatible
