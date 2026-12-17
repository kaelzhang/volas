"""Boundary regressions for frame writes, time operands, and integer arguments."""

import operator
import pickle
from datetime import datetime, timedelta, timezone, tzinfo

import numpy as np
import pandas as pd
import pytest

import volas as vl


def test_empty_time_frame_column_write_cannot_invent_timestamps():
    df = vl.DataFrame({}, index=pd.DatetimeIndex([], tz="UTC", name="time"), time_frame="1h")
    with pytest.raises(ValueError, match="append"):
        df["close"] = [1.0, 2.0]
    assert df.shape == (0, 0)
    assert df.tz == "UTC"
    restored = pickle.loads(pickle.dumps(df))
    restored["close"] = np.array([], dtype="float64")
    restored.append(vl.DataFrame({"close": [3.0]}, index=pd.DatetimeIndex(["2024-01-01"], tz="UTC")))
    assert restored["close"].to_list() == [3.0]


def test_empty_window_column_write_compacts_before_pickle_and_append():
    df = vl.DataFrame({}, window=3, max_lookback=1)
    df["a"] = list(range(20))
    assert df["a"].to_list() == [17, 18, 19]
    df = pickle.loads(pickle.dumps(df))
    df.append(vl.DataFrame({"a": [20]}, index=[20]))
    assert list(df.index) == [18, 19, 20]
    assert df["a"].to_list() == [18, 19, 20]


def test_empty_window_column_write_cannot_invent_datetime_labels():
    df = vl.DataFrame({}, index=pd.DatetimeIndex([], tz="UTC"), window=3, max_lookback=0)
    with pytest.raises(ValueError, match="append"):
        df["a"] = [1]
    assert df.shape == (0, 0)
    assert pickle.loads(pickle.dumps(df)).tz == "UTC"


@pytest.mark.parametrize("zoned", [True, False], ids=["cross-zone", "different-name"])
def test_time_frame_rollover_pickle_keeps_target_index_metadata(zoned):
    target = pd.DatetimeIndex(["2024-01-01 00:00"], tz="UTC", name="time")
    incoming = pd.date_range("2024-01-01 01:00", periods=3, freq="10min", tz="UTC", name="feed")
    if zoned:
        incoming = incoming.tz_convert("Asia/Shanghai")
    df = vl.DataFrame(vl.DataFrame.from_pandas(pd.DataFrame({"close": [1.0]}, index=target)), time_frame="1h")
    df.append(vl.DataFrame.from_pandas(pd.DataFrame({"close": [2.0, 3.0]}, index=incoming[:2])))
    # A rollover owns the target metadata even when its first raw bar came from another feed.
    restored = pickle.loads(pickle.dumps(df))
    assert restored.to_pandas().index.name == "time"
    assert restored.tz == "UTC"
    state = restored.__reduce__()[1][0]
    assert state["version"] == 9 and isinstance(state["continuation"], bytes)
    restored.append(vl.DataFrame({"close": [4.0]}, index=incoming[2:]))
    assert restored["close"].to_list() == [1.0, 4.0]
    assert restored.to_pandas().index.name == "time"
    assert restored.tz == "UTC"


def _date_container(kind):
    dates = np.array(["2024-01-02"], dtype="datetime64[ns]")
    return {
        "ndarray": lambda: dates,
        "zero-dimensional": lambda: dates.reshape(()),
        "masked": lambda: np.ma.array(dates, mask=[True]),
        "series": lambda: pd.Series(dates),
        "index": lambda: pd.DatetimeIndex(dates),
    }[kind]()


@pytest.mark.parametrize("kind", ["ndarray", "masked", "series", "index"])
def test_fillna_rejects_datetime_containers_as_scalars(kind):
    s = vl.DataFrame({"t": vl.to_datetime(["2024-01-01", None])})["t"]
    with pytest.raises(TypeError):
        s.fillna(_date_container(kind))
    assert s.to_list()[1] is vl.NA


def test_fillna_accepts_zero_dimensional_datetime_scalar():
    s = vl.DataFrame({"t": vl.to_datetime(["2024-01-01", None])})["t"]
    filled = s.fillna(_date_container("zero-dimensional"))
    assert filled.to_list() == [
        vl.Timestamp("2024-01-01", tz="UTC"),
        vl.Timestamp("2024-01-02", tz="UTC"),
    ]


@pytest.mark.parametrize("kind", ["series", "index"])
def test_timestamp_defers_to_pandas_datetime_containers(kind):
    dates = _date_container(kind)
    assert vl.Timestamp("2024-01-02").__eq__(dates) is NotImplemented


def test_masked_datetime_array_comparison_keeps_the_mask():
    dates = _date_container("masked")
    result = vl.Timestamp("2024-01-02", tz="UTC") == dates
    np.testing.assert_array_equal(np.ma.getmaskarray(result), [True])


@pytest.mark.parametrize("zoned", [True, False], ids=["zoned", "naive"])
def test_pandas_series_index_preserves_its_dtype_timezone(zoned):
    tz = "Asia/Shanghai" if zoned else None
    labels = pd.Series(pd.date_range("2024-01-01", periods=2, tz=tz))
    df = vl.DataFrame({"x": [1, 2]}, index=labels)
    assert df.tz == tz
    pd.testing.assert_index_equal(df.to_pandas().index, pd.DatetimeIndex(labels).as_unit("ns"))


@pytest.mark.parametrize("op", [operator.eq, operator.lt], ids=["eq", "lt"])
def test_timestamp_comparison_propagates_offset_failure(op):
    error = ZeroDivisionError("offset failed")

    class BrokenZone(tzinfo):
        def utcoffset(self, dt):
            raise error

    other = datetime(2024, 1, 1, tzinfo=BrokenZone())
    with pytest.raises(ZeroDivisionError, match="offset failed") as failure:
        op(vl.Timestamp("2024-01-01", tz="UTC"), other)
    assert failure.value is error


@pytest.mark.parametrize("offset_us", [500, -500])
def test_timestamp_compares_and_hashes_equal_subsecond_offsets(offset_us):
    offset = timedelta(microseconds=offset_us)
    other = datetime(2024, 1, 1, tzinfo=timezone(offset)) + offset
    ts = vl.Timestamp("2024-01-01", tz="UTC")
    assert ts == other
    assert not (ts != other)
    assert hash(ts) == hash(other)


def test_timestamp_can_order_python_datetimes_outside_its_storage_range():
    ts = vl.Timestamp("2024-01-01")
    assert datetime(1000, 1, 1) < ts < datetime(3000, 1, 1)
    assert ts != pd.NaT
    with pytest.raises(ValueError, match="NaT is not a valid timestamp"):
        vl.Timestamp(pd.NaT)
    with pytest.raises(TypeError):
        operator.lt(ts, pd.NaT)


@pytest.mark.parametrize("operation", ["getitem", "iloc-row", "iloc-col", "loc-row", "loc-col"])
def test_self_frame_is_not_a_one_dimensional_selector(operation):
    df = vl.DataFrame({"a": [True, False]})
    with pytest.raises(TypeError):
        if operation == "getitem":
            df[df]
        elif operation == "iloc-row":
            df.iloc[df, 0] = True
        elif operation == "iloc-col":
            df.iloc[0, df] = True
        elif operation == "loc-row":
            df.loc[df, "a"] = True
        else:
            df.loc[0, df] = True
    assert df["a"].to_list() == [True, False]


def test_csv_numpy_bool_uses_the_python_bool_option(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("label,a\nfoo,1\n")
    df = vl.read_csv(str(path), index_col=np.bool_(False))
    assert df.columns == ["label", "a"]
    assert list(df.index) == [0]
    with pytest.raises(ValueError, match="index_col couldn't be 'True'"):
        vl.read_csv(str(path), index_col=np.bool_(True))


def _integer_case(owner, method, arg):
    df = vl.DataFrame({"a": [1.0, np.nan, 3.0]})
    s = df["a"]
    if owner == "constructor":
        if arg == "window":
            return lambda value: vl.DataFrame({}, window=value, max_lookback=0)
        return lambda value: vl.DataFrame({}, window=2, max_lookback=value)
    if owner == "Timestamp":
        target = vl.Timestamp("2024-01-02")
    elif owner.startswith("Frame"):
        target = df
    else:
        target = s
    if "/" in owner:
        window = owner.split("/")[1]
        target = getattr(target, window)(2) if window == "rolling" else getattr(target, window)()
    extra = {}
    if method in ("nlargest", "nsmallest") and owner == "Frame":
        extra["column"] = "a"
    elif method == "drop":
        extra["labels"] = [0]
    elif method == "fillna":
        extra["value"] = 0.0
    elif method == "ewm":
        extra["alpha"] = 0.5
    elif method == "cov":
        extra["other"] = s
    elif method == "rolling" and arg == "min_periods":
        extra["window"] = 2
    return lambda value: getattr(target, method)(**extra, **{arg: value})


_INTEGER_CASES = [
    ("constructor", "DataFrame", arg) for arg in ("window", "max_lookback")
] + [
    (owner, method, arg)
    for owner in ("Frame", "Series")
    for methods, arg in [
        (("head", "tail", "shift", "diff", "nlargest", "nsmallest"), "n"),
        (("var", "std"), "ddof"),
        (("rolling",), "window"),
        (("rolling", "expanding", "ewm"), "min_periods"),
        (("fillna",), "limit"),
        (("to_string",), "max_rows"),
        (("sum",), "axis"),
    ]
    for method in methods
] + [
    ("Frame", "drop", "axis"),
    ("Frame", "to_string", "min_rows"),
] + [
    (f"{owner}/{window}", method, "ddof")
    for owner in ("Frame", "Series")
    for window in ("rolling", "expanding")
    for method in (("var", "std", "sem", "cov") if owner == "Series" else ("var", "std", "sem"))
] + [
    ("Timestamp", "replace", arg)
    for arg in ("year", "month", "day", "hour", "minute", "second")
]


@pytest.mark.parametrize("owner,method,arg", _INTEGER_CASES)
@pytest.mark.parametrize("invalid", [True, np.bool_(True), np.ma.array(1, mask=True)],
                         ids=["bool", "numpy-bool", "masked"])
def test_public_integer_arguments_reject_bool_and_masked(owner, method, arg, invalid):
    with pytest.raises(TypeError):
        _integer_case(owner, method, arg)(invalid)


def test_integer_arguments_use_index_and_propagate_its_exception():
    error = TypeError("index conversion failed")

    class Broken:
        def __index__(self):
            raise error

    class Index:
        def __index__(self):
            return 1

    df = vl.DataFrame({"a": [1, 2]})
    for operation in (df.head, lambda value: df.sum(axis=value),
                      lambda value: vl.DataFrame({}, window=2, max_lookback=value)):
        with pytest.raises(TypeError, match="index conversion failed") as failure:
            operation(Broken())
        assert failure.value is error
    assert df.head(Index()).shape == (1, 1)
    assert vl.DataFrame({}, window=2, max_lookback=Index()).shape == (0, 0)
    assert df.sum(axis=np.array(0)).to_list() == [3]


def test_empty_time_frame_column_write_checks_the_aggregator():
    df = vl.DataFrame({}, index=pd.DatetimeIndex([], tz="UTC"),
                      time_frame="1h")
    with pytest.raises(TypeError, match=r'cannot sum the datetime64\[ns\] column "volume"'):
        df["volume"] = np.array([], dtype="datetime64[ns]")
    assert df.shape == (0, 0)
    assert pickle.loads(pickle.dumps(df)).tz == "UTC"


def test_axis_never_unmasks_a_zero():
    df = vl.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(TypeError, match="axis must be an integer"):
        df.sum(axis=np.ma.array(0, mask=True))


def test_integer_protocol_class_names_cannot_spoof_booleans():
    integer = type("bool", (), {"__index__": lambda self: 0})()
    assert vl.DataFrame({"a": [1, 2]}).sum(axis=integer).to_list() == [3]


def test_masked_integer_subclass_cannot_hide_its_mask():
    class View(np.ma.MaskedArray):
        @property
        def mask(self):
            raise AttributeError("no public mask property")

    hidden = np.ma.array(1, mask=True).view(View)
    with pytest.raises(AttributeError, match="no public mask property"):
        _ = hidden.mask
    with pytest.raises(TypeError):
        vl.DataFrame({"a": [1, 2]}).head(hidden)


def test_positional_index_conversion_preserves_a_type_error():
    error = TypeError("position conversion failed")

    class Broken:
        def __index__(self):
            raise error

    with pytest.raises(TypeError, match="position conversion failed") as failure:
        vl.DataFrame({"a": [1, 2]}).iloc[Broken()]
    assert failure.value is error


def test_timestamp_epoch_uses_index_without_coercing_numpy_bool():
    import warnings

    class Broken:
        def __index__(self):
            raise TypeError("epoch conversion failed")

    with pytest.raises(TypeError, match="epoch conversion failed"):
        vl.Timestamp(Broken())
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(TypeError):
            vl.Timestamp(np.bool_(False))



def test_timestamp_comparison_rejects_an_out_of_range_offset():
    class InvalidOffset(datetime):
        def utcoffset(self):
            return timedelta(days=1)

    with pytest.raises(ValueError, match="a UTC offset must be under a day"):
        operator.eq(vl.Timestamp("2024-01-01", tz="UTC"), InvalidOffset(2024, 1, 1))


@pytest.mark.parametrize("kind", ["datetime", "timedelta"])
def test_timestamp_scalar_ingress_excludes_datetime_and_timedelta_arrays(kind):
    with pytest.raises(TypeError):
        if kind == "datetime":
            vl.Timestamp(_date_container("ndarray"))
        else:
            vl.Timestamp("2024-01-01") + np.array([1], dtype="timedelta64[ns]")


def test_index_dtype_can_explicitly_declare_no_timezone():
    class NaiveDtype:
        kind = "M"
        tz = None

    dates = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[ns]")

    class NaiveLabels:
        dtype = NaiveDtype()
        values = dates

        def __len__(self):
            return len(dates)

    df = vl.DataFrame({"a": [1, 2]}, index=NaiveLabels())
    assert df.tz is None
    np.testing.assert_array_equal(df.index, dates)
