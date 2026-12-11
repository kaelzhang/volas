"""Regression tests for fixed-width text, bytes, and boolean NumPy export targets."""

import datetime

import numpy as np
import pytest

from volas import DataFrame, Series, Timestamp, errors, to_datetime


def _export(df, entry, **kwargs):
    if entry == "series":
        return df["x"].to_numpy(**kwargs)
    if entry == "frame":
        return df.to_numpy(**kwargs)[:, 0]
    if entry == "exec":
        return df.exec("x", **kwargs)
    raise ValueError(entry)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("dtype", ["U4", "S4"])
def test_fixed_width_text_truncates_values_like_numpy(entry, dtype):
    values = ["BTCUSDT", "ETH"]
    df = DataFrame({"x": values})
    got = _export(df, entry, dtype=dtype)
    expected = np.array(values).astype(dtype)
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("dtype, fill", [
    ("U4", "MISSING"),
    ("S4", "MISSING"),
    ("S4", b"MISSING"),
    ("<U2", "abcdef"),
    (">U2", "abcdef"),
])
def test_fixed_width_text_truncates_na_value_like_numpy(entry, dtype, fill):
    df = DataFrame({"x": ["BTCUSDT", None, "ETH"]})
    got = _export(df, entry, dtype=dtype, na_value=fill)
    expected = np.array(["BTCUSDT", fill, "ETH"], dtype=object).astype(dtype)
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


def test_row_to_numpy_truncates_fixed_width_text():
    df = DataFrame({"a": ["BTCUSDT"], "b": [None]})
    row = df.iloc[0]
    got = row.to_numpy(dtype="U4", na_value="MISSING")
    expected = np.array(["BTCUSDT", "MISSING"]).astype("U4")
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
def test_bytes_target_accepts_ascii_str_and_bytes_na_value(entry):
    df = DataFrame({"x": ["ab", None, "cd"]})
    for fill in ("N/A", b"N/A"):
        got = _export(df, entry, dtype="S8", na_value=fill)
        expected = np.array([b"ab", b"N/A", b"cd"], dtype="S8")
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)

    for fill in ("ab", b"ab"):
        got = _export(df, entry, dtype="S2", na_value=fill)
        expected = np.array([b"ab", b"ab", b"cd"], dtype="S2")
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("dtype", ["S8", "S2", "S"])
def test_non_ascii_value_into_bytes_target_raises_invalid_cast_value_error(entry, dtype):
    df = DataFrame({"x": ["café"]})
    with pytest.raises(errors.InvalidCastValueError) as ei:
        _export(df, entry, dtype=dtype)
    assert isinstance(ei.value, ValueError)
    assert isinstance(ei.value, errors.VolasError)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("dtype", ["S8", "S2", "S"])
def test_non_ascii_na_value_into_bytes_target_raises_invalid_cast_value_error(entry, dtype):
    df = DataFrame({"x": ["ok", None]})
    with pytest.raises(errors.InvalidCastValueError) as ei:
        _export(df, entry, dtype=dtype, na_value="café")
    assert isinstance(ei.value, ValueError)
    assert isinstance(ei.value, errors.VolasError)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("int_dtype", ["int64", "int32"])
def test_int_column_to_bool_follows_numpy_truthiness(entry, int_dtype):
    values = np.array([1, 0, -1, 2], dtype=int_dtype)
    df = DataFrame({"x": values})
    got = _export(df, entry, dtype="?")
    expected = values.astype("?")
    assert got.dtype == np.dtype("bool")
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("na_value, expected_fill", [
    (False, False),
    (True, True),
    (np.bool_(False), False),
    (np.bool_(True), True),
    (0, False),
    (1, True),
    (-1, True),
    (2, True),
    (10**30, True),
    (np.int64(0), False),
    (np.int64(-5), True),
    (0.0, False),
    (-0.0, False),
    (0.5, True),
    (-2.5, True),
    (np.float32(0.0), False),
    (np.float64(1.5), True),
])
def test_bool_target_na_value_accepts_bool_int_float_by_truthiness(entry, na_value, expected_fill):
    df = DataFrame({"x": [1, None, 0]})
    got = _export(df, entry, dtype="?", na_value=na_value)
    expected = np.array([True, expected_fill, False], dtype="?")
    assert got.dtype == np.dtype("bool")
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("bad_fill", ["True", "False", "", "0", b"1", complex(1, 0), object()])
def test_bool_target_na_value_refuses_str_and_other_types(entry, bad_fill):
    df = DataFrame({"x": [1, None, 0]})
    with pytest.raises(errors.DTypeError) as ei:
        _export(df, entry, dtype="?", na_value=bad_fill)
    assert isinstance(ei.value, TypeError)
    assert isinstance(ei.value, errors.VolasError)


def test_series_non_ascii_bytes_and_bool_na_value():
    s = DataFrame({"x": ["café"]})["x"]
    with pytest.raises(errors.InvalidCastValueError) as ei:
        s.to_numpy(dtype="S8")
    assert isinstance(ei.value, ValueError)

    ints = DataFrame({"x": [1, 0, -1, 2]})["x"]
    np.testing.assert_array_equal(ints.to_numpy(dtype="?"), np.array([True, False, True, True]))


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("float_dtype", ["float64", "float32"])
def test_float_to_bool_follows_truthiness_and_rejects_nan(entry, float_dtype):
    values = np.array([0.5, -0.5, 0.0, -0.0, float("inf"), float("-inf")], dtype=float_dtype)
    df = DataFrame({"x": values})
    got = _export(df, entry, dtype="?")
    expected = values.astype("?")
    assert got.dtype == np.dtype("bool")
    np.testing.assert_array_equal(got, expected)

    with_nan = DataFrame({"x": np.array([1.0, float("nan")], dtype=float_dtype)})
    with pytest.raises(errors.InvalidCastValueError) as ei:
        _export(with_nan, entry, dtype="?")
    assert isinstance(ei.value, ValueError)

    with_na = DataFrame({"x": [1, None]})
    with pytest.raises(errors.InvalidCastValueError) as ei:
        _export(with_na, entry, dtype="?", na_value=float("nan"))
    assert isinstance(ei.value, ValueError)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
def test_datetime_and_str_to_bool_and_series_str_to_numeric_raise_dtype_error(entry):
    dt_df = DataFrame({"x": np.array(["2020-01-01"], dtype="datetime64[ns]")})
    with pytest.raises(errors.DTypeError) as ei:
        _export(dt_df, entry, dtype="?")
    assert isinstance(ei.value, TypeError)

    str_df = DataFrame({"x": ["1", "0"]})
    for target in ("?", "bool", "int64", "float64"):
        with pytest.raises(errors.DTypeError) as ei:
            _export(str_df, entry, dtype=target)
        assert isinstance(ei.value, TypeError)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("dtype", ["U4", "S4"])
@pytest.mark.parametrize("na_value", [0, -1, 12345, 3.5])
def test_non_text_na_value_for_text_targets_formats_like_numpy(entry, dtype, na_value):
    df = DataFrame({"x": ["ok", None]})
    got = _export(df, entry, dtype=dtype, na_value=na_value)
    expected = np.array(["ok", str(na_value)]).astype(dtype)
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
def test_non_ascii_non_text_na_value_for_bytes_target_raises_invalid_cast_value_error(entry):
    class _Cafe:
        def __str__(self):
            return "café"

    df = DataFrame({"x": ["ok", None]})
    for dtype in ("S8", "S"):
        with pytest.raises(errors.InvalidCastValueError) as ei:
            _export(df, entry, dtype=dtype, na_value=_Cafe())
        assert isinstance(ei.value, ValueError)


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
@pytest.mark.parametrize("target", ["int64", "int32", "uint8"])
def test_negative_zero_to_integer_converts_to_zero_everywhere(entry, target):
    df = DataFrame({"x": [-0.0, 2.0]})
    got = _export(df, entry, dtype=target)
    np.testing.assert_array_equal(got, np.array([0, 2], dtype=target))

    holes = DataFrame({"x": [2, None]})
    filled = _export(holes, entry, dtype=target, na_value=-0.0)
    np.testing.assert_array_equal(filled, np.array([2, 0], dtype=target))


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
def test_finite_float_overflow_to_narrower_float_raises_out_of_bounds(entry):
    f64_big = DataFrame({"x": [1e300]})
    for target in ("float32", "complex64"):
        with pytest.raises(errors.OutOfBoundsError, match="out of the float32 range") as ei:
            _export(f64_big, entry, dtype=target)
        assert isinstance(ei.value, OverflowError)

    f64_f16 = DataFrame({"x": [1e5]})
    with pytest.raises(errors.OutOfBoundsError, match="out of the float16 range") as ei:
        _export(f64_f16, entry, dtype="float16")
    assert isinstance(ei.value, OverflowError)

    f32_f16 = DataFrame({"x": np.array([1e5], dtype=np.float32)})
    with pytest.raises(errors.OutOfBoundsError, match="out of the float16 range") as ei:
        _export(f32_f16, entry, dtype="float16")
    assert isinstance(ei.value, OverflowError)


def test_fill_into_rejects_finite_float64_overflow_without_writing():
    df = DataFrame({"x": [1.0, 1e300]})
    out = np.full((2, 1), -7.0, dtype=np.float32)
    with pytest.raises(errors.OutOfBoundsError, match=r'^column "x": [0-9eE.+\-]+ is out of the float32 range$') as ei:
        df.fill_into(out)
    assert isinstance(ei.value, OverflowError)
    np.testing.assert_array_equal(out, [[-7.0], [-7.0]])


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
def test_float_na_value_rounds_in_range_and_rejects_overflow(entry):
    holes = DataFrame({"x": [1.0, None]})
    got = _export(holes, entry, dtype="float32", na_value=0.1)
    np.testing.assert_array_equal(got, np.array([1.0, 0.1], dtype=np.float32))

    with pytest.raises(errors.OutOfBoundsError, match="out of the float32 range") as ei:
        _export(holes, entry, dtype="float32", na_value=1e300)
    assert isinstance(ei.value, OverflowError)

    with pytest.raises(errors.OutOfBoundsError, match="out of the float16 range") as ei:
        _export(holes, entry, dtype="float16", na_value=1e5)
    assert isinstance(ei.value, OverflowError)


def test_fill_into_float32_accepts_in_range_float_na_value_and_rejects_overflow():
    holes = DataFrame({"x": [1.0, None]})
    out = np.empty((2, 1), dtype=np.float32)
    holes.fill_into(out, na_value=0.1)
    np.testing.assert_array_equal(out[:, 0], np.array([1.0, 0.1], dtype=np.float32))

    sentinel = np.full((2, 1), -3.0, dtype=np.float32)
    with pytest.raises(errors.OutOfBoundsError, match="out of the float32 range"):
        holes.fill_into(sentinel, na_value=1e300)
    np.testing.assert_array_equal(sentinel, [[-3.0], [-3.0]])


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
def test_non_timestamp_instant_na_value_checks_precision_and_overflow(entry):
    import datetime as dt

    holes = DataFrame({"x": [np.datetime64("2020-01-01", "ns"), None]})
    sub_us = np.datetime64("2020-01-02T09:30:00.000001456", "ns")
    with pytest.raises(errors.PrecisionLossError, match="na_value is not exactly representable") as ei:
        _export(holes, entry, dtype="datetime64[us]", na_value=sub_us)
    assert isinstance(ei.value, ValueError)

    sub_sec = dt.datetime(2020, 1, 2, 9, 30, 0, 123)
    with pytest.raises(errors.PrecisionLossError, match="na_value is not exactly representable") as ei:
        _export(holes, entry, dtype="datetime64[s]", na_value=sub_sec)
    assert isinstance(ei.value, ValueError)

    for fill in (np.datetime64("2020-01-01", "ns"), dt.datetime(2020, 1, 1, 0, 0, 0)):
        with pytest.raises(errors.OutOfBoundsError, match="na_value is not exactly representable") as ei:
            _export(holes, entry, dtype="datetime64[as]", na_value=fill)
        assert isinstance(ei.value, OverflowError)

    exact_np = np.datetime64("2020-01-02T09:30:00.000001", "ns")
    got = _export(holes, entry, dtype="datetime64[us]", na_value=exact_np)
    assert got[1] == np.datetime64("2020-01-02T09:30:00.000001", "us")

    nat_got = _export(holes, entry, dtype="datetime64[us]", na_value=np.datetime64("NaT", "ns"))
    assert np.isnat(nat_got[1])


def test_exact_wide_integers_agree_across_float64_export_paths():
    for value in (2**60, -(2**63)):
        df = DataFrame({"x": [value, None]})
        s = df["x"]
        assert s.astype("float64").to_list()[0] == float(value)
        np.testing.assert_array_equal(
            s.to_numpy(dtype="float64", na_value=np.nan),
            np.array([float(value), np.nan], dtype=np.float64),
        )
        out = np.empty((2, 1), dtype=np.float64)
        df.fill_into(out)
        np.testing.assert_array_equal(out[:, 0], np.array([float(value), np.nan], dtype=np.float64))
        ps = s.to_pandas(dtype_backend="numpy")
        assert ps.dtype == np.float64
        assert ps.iloc[0] == float(value) and np.isnan(ps.iloc[1])

    for inexact in (2**53 + 1, 2**60 + 1):
        df = DataFrame({"x": [inexact, None]})
        s = df["x"]
        with pytest.raises(errors.PrecisionLossError):
            s.astype("float64")
        with pytest.raises(errors.PrecisionLossError):
            s.to_numpy(dtype="float64", na_value=np.nan)
        with pytest.raises(errors.PrecisionLossError):
            df.fill_into(np.empty((2, 1), dtype=np.float64))
        with pytest.raises(errors.PrecisionLossError):
            s.to_pandas(dtype_backend="numpy")


def test_user_float_protocol_type_error_is_not_rewrapped_as_dtype_error():
    class _BrokenFloat:
        def __float__(self):
            raise TypeError("broken user __float__")

    holes = DataFrame({"x": [1, None]})
    for dtype in ("float64", "int64", "bool"):
        with pytest.raises(TypeError, match="broken user __float__") as ei:
            holes.to_numpy(dtype=dtype, na_value=_BrokenFloat())
        assert not isinstance(ei.value, errors.DTypeError)

        with pytest.raises(errors.DTypeError) as ei:
            holes.to_numpy(dtype=dtype, na_value=object())
        assert isinstance(ei.value, TypeError)


def test_explicit_exports_and_to_pandas_name_the_offending_column_without_variant_prefix():
    df_float = DataFrame({"a": [1.0], "b": [1e300]})
    with pytest.raises(
        errors.OutOfBoundsError,
        match=r'^column "b": [0-9eE.+\-]+ is out of the float32 range$',
    ):
        df_float.to_numpy(dtype="float32")

    df_int = DataFrame({"a": [1], "b": [2**53 + 1]})
    with pytest.raises(
        errors.PrecisionLossError,
        match=rf'^column "b": {2**53 + 1} is not exactly representable as float64$',
    ):
        df_int.to_numpy(dtype="float64")

    df_frac = DataFrame({"a": [1.0], "b": [1.5]})
    with pytest.raises(
        errors.PrecisionLossError,
        match=r'^column "b": 1\.5 is not exactly representable as int64$',
    ):
        df_frac.to_numpy(dtype="int64")

    df_nan = DataFrame({"a": [1.0], "b": [float("nan")]})
    with pytest.raises(
        errors.InvalidCastValueError,
        match=r'^column "b": cannot convert NaN at row 0 to bool$',
    ):
        df_nan.to_numpy(dtype="bool")

    with pytest.raises(
        errors.OutOfBoundsError,
        match=r'^column "b": [0-9eE.+\-]+ is out of the float32 range$',
    ):
        df_float.exec("b", dtype="float32")

    df_pd = DataFrame({"ok": [1, None], "big": [2**53 + 1, None]})
    with pytest.raises(
        errors.PrecisionLossError,
        match=rf'^column "big": {2**53 + 1} is not exactly representable as float64$',
    ):
        df_pd.to_pandas(dtype_backend="numpy")

    pa = pytest.importorskip("pyarrow")
    unnamed = Series.from_arrow(pa.array([2**53 + 1, None]))
    assert unnamed.name is None
    with pytest.raises(
        errors.PrecisionLossError,
        match=rf'^{2**53 + 1} is not exactly representable as float64$',
    ):
        unnamed.to_pandas(dtype_backend="numpy")


def test_float16_integer_overflow_and_astype_datetime_to_float_match_docs():
    with pytest.raises(errors.OutOfBoundsError) as ei:
        DataFrame({"x": [70000]})["x"].to_numpy(dtype="float16")
    assert isinstance(ei.value, OverflowError)

    with pytest.raises(errors.PrecisionLossError) as ei:
        DataFrame({"x": [2049]})["x"].to_numpy(dtype="float16")
    assert isinstance(ei.value, ValueError)

    with pytest.raises(errors.DTypeError) as ei:
        DataFrame({"t": to_datetime([0], unit="ns")})["t"].astype("float64")
    assert isinstance(ei.value, TypeError)

    for method in (DataFrame.to_pandas, Series.to_pandas):
        doc = method.__doc__ or ""
        assert "2⁵³" in doc
        assert "lies outside ±2⁵³" not in doc
        assert "for present integers outside ±2⁵³" not in doc


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
def test_datetime64_na_value_admission_and_same_rank_non_dividing_steps(entry):
    holes = DataFrame({"x": [0, None]})

    # Naive datetime is UTC; tz-aware converts to its UTC instant.
    naive_exact = datetime.datetime(2020, 1, 2, 3, 4, 5)
    got = _export(holes, entry, dtype="datetime64[s]", na_value=naive_exact)
    assert got[1] == np.datetime64("2020-01-02T03:04:05", "s")

    tz_plus8 = datetime.timezone(datetime.timedelta(hours=8))
    aware_exact = datetime.datetime(2020, 1, 2, 8, 0, 0, tzinfo=tz_plus8)
    got_aware = _export(holes, entry, dtype="datetime64[D]", na_value=aware_exact)
    assert got_aware[1] == np.datetime64("2020-01-02", "D")

    aware_sub = datetime.datetime(2020, 1, 2, 8, 0, 0, 123, tzinfo=tz_plus8)
    with pytest.raises(errors.PrecisionLossError) as ei:
        _export(holes, entry, dtype="datetime64[s]", na_value=aware_sub)
    assert isinstance(ei.value, ValueError)

    with pytest.raises(errors.OutOfBoundsError) as ei:
        _export(holes, entry, dtype="datetime64[ns]", na_value=datetime.datetime(3000, 1, 1, tzinfo=tz_plus8))
    assert isinstance(ei.value, OverflowError)

    # datetime.date
    got_date = _export(holes, entry, dtype="datetime64[D]", na_value=datetime.date(2020, 1, 2))
    assert got_date[1] == np.datetime64("2020-01-02", "D")
    with pytest.raises(errors.PrecisionLossError):
        _export(holes, entry, dtype="datetime64[Y]", na_value=datetime.date(2020, 1, 2))
    with pytest.raises(errors.OutOfBoundsError):
        _export(holes, entry, dtype="datetime64[ns]", na_value=datetime.date(3000, 1, 1))

    # Ambiguous str and int na_value raise DTypeError.
    for bad in ("2020-01-02", "2020-01-02T00:00:00.5", 0, -(1 << 63), 1 << 63):
        with pytest.raises(errors.DTypeError) as ei:
            _export(holes, entry, dtype="datetime64[s]", na_value=bad)
        assert isinstance(ei.value, TypeError)

    # Same-rank non-dividing steps (3s -> 2s): 3s loses precision, 6s is exact.
    with pytest.raises(errors.PrecisionLossError) as ei:
        _export(holes, entry, dtype="datetime64[2s]", na_value=np.datetime64(1, "3s"))
    assert isinstance(ei.value, ValueError)
    got_step = _export(holes, entry, dtype="datetime64[2s]", na_value=np.datetime64(2, "3s"))
    assert got_step[1] == np.datetime64(3, "2s")


@pytest.mark.parametrize("entry", ["series", "frame", "exec"])
def test_timedelta64_na_value_admission_and_datetime_to_timedelta_refusal(entry):
    holes = DataFrame({"x": [0, None]})

    got_np = _export(holes, entry, dtype="timedelta64[s]", na_value=np.timedelta64(2000, "ms"))
    assert got_np[1] == np.timedelta64(2, "s")

    got_nat = _export(holes, entry, dtype="timedelta64[s]", na_value=np.timedelta64("NaT", "ns"))
    assert np.isnat(got_nat[1])

    got_py = _export(holes, entry, dtype="timedelta64[s]", na_value=datetime.timedelta(seconds=5))
    assert got_py[1] == np.timedelta64(5, "s")

    with pytest.raises(errors.PrecisionLossError) as ei:
        _export(holes, entry, dtype="timedelta64[s]", na_value=np.timedelta64(1500, "ms"))
    assert isinstance(ei.value, ValueError)

    with pytest.raises(errors.PrecisionLossError) as ei:
        _export(holes, entry, dtype="timedelta64[s]", na_value=datetime.timedelta(microseconds=500))
    assert isinstance(ei.value, ValueError)

    with pytest.raises(errors.OutOfBoundsError) as ei:
        _export(holes, entry, dtype="timedelta64[as]", na_value=np.timedelta64(10**9, "s"))
    assert isinstance(ei.value, OverflowError)

    with pytest.raises(errors.OutOfBoundsError) as ei:
        _export(holes, entry, dtype="timedelta64[ns]", na_value=datetime.timedelta(days=10**8))
    assert isinstance(ei.value, OverflowError)

    # Same-rank non-dividing steps (3s -> 2s): 3s loses precision, 6s is exact.
    with pytest.raises(errors.PrecisionLossError) as ei:
        _export(holes, entry, dtype="timedelta64[2s]", na_value=np.timedelta64(1, "3s"))
    assert isinstance(ei.value, ValueError)
    got_step = _export(holes, entry, dtype="timedelta64[2s]", na_value=np.timedelta64(2, "3s"))
    assert got_step[1] == np.timedelta64(3, "2s")

    # Anything other than np.timedelta64 or datetime.timedelta raises DTypeError.
    for bad in ("1", 0, -(1 << 63), np.datetime64("2020-01-01", "s")):
        with pytest.raises(errors.DTypeError) as ei:
            _export(holes, entry, dtype="timedelta64[s]", na_value=bad)
        assert isinstance(ei.value, TypeError)

    # Cross-unit-family timedelta64 NaT is refused with DTypeError before writing;
    # generic timedelta64("NaT") is accepted for any timedelta64 target.
    with pytest.raises(errors.DTypeError) as ei:
        _export(holes, entry, dtype="timedelta64[Y]", na_value=np.timedelta64("NaT", "ns"))
    assert isinstance(ei.value, TypeError)

    with pytest.raises(errors.DTypeError) as ei:
        _export(holes, entry, dtype="timedelta64[s]", na_value=np.timedelta64("NaT", "Y"))
    assert isinstance(ei.value, TypeError)

    got_generic_nat = _export(holes, entry, dtype="timedelta64[Y]", na_value=np.timedelta64("NaT"))
    assert np.isnat(got_generic_nat[1])

    # Datetime column exported to timedelta64 raises DTypeError before reading rows.
    dt_df = DataFrame({"x": to_datetime([0, None], unit="ns")})
    with pytest.raises(errors.DTypeError, match="datetime values cannot be exported as timedelta") as ei:
        _export(dt_df, entry, dtype="timedelta64[ns]", na_value="not-a-duration")
    assert isinstance(ei.value, TypeError)


def test_sub_nanosecond_time_input_raises_precision_loss_error():
    with pytest.raises(errors.PrecisionLossError) as ei:
        Timestamp(np.datetime64(1001, "ps"))
    assert isinstance(ei.value, ValueError)

    with pytest.raises(errors.PrecisionLossError) as ei:
        _ = Timestamp(0) + np.timedelta64(1001, "ps")
    assert isinstance(ei.value, ValueError)

    with pytest.raises(errors.PrecisionLossError) as ei:
        DataFrame({"t": np.array([1001], dtype="datetime64[ps]")})
    assert isinstance(ei.value, ValueError)


def test_cached_frame_lead_precision_loss_uses_float64_without_variant_prefix():
    df = DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, window=2, max_lookback=["ma:2"])
    _ = df["ma:2"]
    for v in range(5, 15):
        df.append({"close": float(v)})
    inexact = 2**53 + 1
    with pytest.raises(errors.PrecisionLossError) as ei:
        df["close"] = [inexact] * len(df)
    msg = str(ei.value)
    assert isinstance(ei.value, ValueError)
    assert "float64" in msg
    assert "F64" not in msg
    assert "precision loss:" not in msg


def test_unsized_bytes_target_reports_column_name_for_non_ascii():
    df = DataFrame({"label": ["café"]})
    with pytest.raises(errors.InvalidCastValueError, match=r'^column "label": value at row 0 ') as ei:
        df.to_numpy(dtype="S")
    assert isinstance(ei.value, ValueError)
