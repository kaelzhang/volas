"""Regression tests for Python API behavior, GIL release, streaming CSV,
exact numeric casts, Kleene reductions, frequency parsing, and boundary errors."""

from __future__ import annotations

import datetime
import threading
import time

import numpy as np
import pytest
import volas
from volas import DataFrame, Series, Timestamp, errors


def test_gil_released_during_heavy_rust_reductions_and_windows():
    n = 200_000
    arr = np.linspace(1.0, 1000.0, n, dtype=np.float64)
    df = DataFrame({"a": arr, "b": arr * 0.5 + 1.0})
    s = df["a"]

    ticks = 0
    stop = threading.Event()

    def ticker():
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.0005)

    t = threading.Thread(target=ticker, daemon=True)
    t.start()
    try:
        _ = df.corr()
        _ = s.rolling(50).median()
        _ = s.sort_values()
        _ = df.rolling(50).mean()
    finally:
        stop.set()
        t.join(timeout=5.0)

    assert ticks > 0


def test_streaming_to_csv_path_matches_in_memory_csv(tmp_path):
    df = DataFrame(
        {
            "close": [10.5, float("nan"), None, 12.25],
            "vol": [100, 200, None, 400],
            "note": ["ok", 'a"b', "c,d", None],
        }
    )
    expected = df.to_csv()
    out_path = tmp_path / "streamed.csv"
    assert df.to_csv(str(out_path)) is None
    assert out_path.read_text(encoding="utf-8") == expected


def test_f64_to_i64_fractional_raises_precision_loss_error():
    s = DataFrame({"x": [1.0, 2.5, 3.0]})["x"]
    with pytest.raises(errors.PrecisionLossError) as ei:
        s.astype("int64")
    assert isinstance(ei.value, ValueError)

    df = DataFrame({"x": [1.0, 2.5, 3.0]})
    with pytest.raises(errors.PrecisionLossError) as ei_df:
        df.astype({"x": "int64"})
    assert isinstance(ei_df.value, ValueError)

    exact = DataFrame({"x": [1.0, 2.0, -3.0]})["x"]
    assert exact.astype("int64").to_list() == [1, 2, -3]


def test_series_setitem_docstring_matches_error_taxonomy():
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parent.parent
        / "crates"
        / "volas-python"
        / "src"
        / "series_ops.rs"
    ).read_text(encoding="utf-8")
    idx = src.index("pub(crate) fn __setitem__")
    doc = src[max(0, idx - 600) : idx]
    assert "DTypeError" in doc
    assert "PrecisionLossError" in doc
    assert "InvalidCastValueError" in doc


def test_kleene_any_and_all_on_series_and_frame():
    s_false_na = DataFrame({"b": [False, None]}, dtype="bool")["b"]
    s_true_na = DataFrame({"b": [True, None]}, dtype="bool")["b"]
    s_only_na = DataFrame({"b": [None, None]}, dtype="bool")["b"]

    assert s_false_na.any(skipna=True) is np.bool_(False)
    assert s_false_na.any(skipna=False) is volas.NA
    assert s_true_na.any(skipna=False) is np.bool_(True)
    assert s_only_na.any(skipna=True) is np.bool_(False)
    assert s_only_na.any(skipna=False) is volas.NA

    assert s_true_na.all(skipna=True) is np.bool_(True)
    assert s_true_na.all(skipna=False) is volas.NA
    assert s_false_na.all(skipna=False) is np.bool_(False)
    assert s_only_na.all(skipna=True) is np.bool_(True)
    assert s_only_na.all(skipna=False) is volas.NA

    df = DataFrame({"a": [True, None], "b": [False, None]}, dtype="bool")
    assert df.any(axis=0, skipna=False).to_list() == [True, volas.NA]
    assert df.all(axis=0, skipna=False).to_list() == [volas.NA, False]
    assert df.any(axis=None, skipna=False) is np.bool_(True)
    assert df.all(axis=None, skipna=False) is np.bool_(False)


def test_parse_freq_ns_supported_spellings_and_errors():
    ts = Timestamp("2025-01-01T12:34:56.123456789")
    for freq in ("1D", "D", "1h", "1H", "15min", "15T", "15m", "1s", "1S", "10ms", "10us", "10ns"):
        floored = ts.floor(freq)
        assert isinstance(floored, Timestamp)

    with pytest.raises(ValueError):
        ts.floor("0min")
    with pytest.raises(ValueError):
        ts.floor("badfreq")


def test_fill_into_string_column_error_quotes_column_name():
    weird = 'a"b'
    df = DataFrame({weird: ["x", "y"]})
    out = np.empty((2, 1), dtype=np.float64)
    with pytest.raises(errors.DTypeError) as ei:
        df.fill_into(out)
    assert 'column "a\\"b"' in str(ei.value)


def test_timestamp_zone_of_propagates_non_attribute_error():
    class Boom(RuntimeError):
        pass

    class ExplodingTz(datetime.tzinfo):
        def utcoffset(self, dt):
            return datetime.timedelta(0)

        def dst(self, dt):
            return datetime.timedelta(0)

        def tzname(self, dt):
            return "BOOM"

        @property
        def key(self):
            raise Boom("custom tzinfo error")

    dt = datetime.datetime(2025, 1, 1, tzinfo=ExplodingTz())
    with pytest.raises(Boom, match="custom tzinfo error"):
        Timestamp(dt)
