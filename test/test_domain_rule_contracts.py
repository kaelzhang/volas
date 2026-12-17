"""Regression tests for consolidated domain rules.

Rust-source static ownership gates live in `crates/volas-numeric/tests/owner_gates.rs`,
`crates/volas-compute/tests/owner_gates.rs`, `crates/volas-directive/tests/owner_gates.rs`,
and `crates/volas-python/tests/owner_gates.rs` so all Rust scanning shares the single
`crates/test-support/prod_source.rs` lexer.
"""

from __future__ import annotations

import datetime

import numpy as np
import pytest
import volas
import volas_rs
from volas import DataFrame, Series, Timestamp, errors


def _series(values, dtype=None):
    return DataFrame({"s": values}, dtype=dtype)["s"]


# ---------------------------------------------------------------------------
# Float -> bool exactness (single owner in volas-core::numeric)
# ---------------------------------------------------------------------------


def test_astype_bool_rejects_valid_float_nan_and_matches_to_numpy():
    for values in ([float("nan")], np.array([np.nan], dtype="float32")):
        s = _series(values)
        with pytest.raises(errors.InvalidCastValueError, match="NaN") as ei:
            s.astype("bool")
        assert isinstance(ei.value, ValueError)

        with pytest.raises(errors.InvalidCastValueError, match="NaN") as ei:
            s.to_numpy(dtype="bool")
        assert isinstance(ei.value, ValueError)

    df = DataFrame({"b": [float("nan")]})
    with pytest.raises(errors.InvalidCastValueError, match="NaN") as ei:
        df.astype({"b": "bool"})
    assert isinstance(ei.value, ValueError)

    with pytest.raises(errors.InvalidCastValueError, match="NaN") as ei:
        DataFrame({"b": [float("nan")]}, dtype="bool")
    assert isinstance(ei.value, ValueError)

    mixed = _series([0.0, -0.0, 1.5, float("inf"), float("-inf"), None])
    assert mixed.astype("bool").to_list() == [False, False, True, True, True, volas.NA]

    dense = _series([0.0, -0.0, 1.5, float("inf"), float("-inf")])
    assert dense.astype("bool").to_list() == dense.to_numpy(dtype="bool").tolist()


def test_unknown_dtype_raises_unsupported_dtype_error_across_all_export_entries():
    df = DataFrame({"x": [1.0, 2.0]})
    s = df["x"]
    row = df.iloc[0]
    for call in (
        lambda: df.exec("x", dtype="not_a_dtype"),
        lambda: s.to_numpy(dtype="not_a_dtype"),
        lambda: df.to_numpy(dtype="not_a_dtype"),
        lambda: row.to_numpy(dtype="not_a_dtype"),
        lambda: s.__array__(dtype="not_a_dtype"),
        lambda: df.__array__(dtype="not_a_dtype"),
        lambda: row.__array__(dtype="not_a_dtype"),
    ):
        with pytest.raises(errors.UnsupportedDTypeError) as ei:
            call()
        assert isinstance(ei.value, errors.DTypeError)
        assert isinstance(ei.value, TypeError)
        assert isinstance(ei.value, errors.VolasError)


# ---------------------------------------------------------------------------
# Count argument validation (single owner PyCount)
# ---------------------------------------------------------------------------


def test_wide_negative_count_arguments_raise_value_error_not_overflow():
    wide_neg = -(2**70)
    wide_pos = 2**70
    s = _series([1.0, 2.0, 3.0])
    df = DataFrame({"x": [1.0, 2.0, 3.0]})

    for call, expected in (
        (lambda: s.nlargest(wide_neg), "n must be >= 0"),
        (lambda: s.nsmallest(wide_neg), "n must be >= 0"),
        (lambda: df.nlargest(wide_neg, "x"), "n must be >= 0"),
        (lambda: df.nsmallest(wide_neg, "x"), "n must be >= 0"),
        (lambda: s.var(ddof=wide_neg), "ddof must be >= 0"),
        (lambda: s.std(ddof=wide_neg), "ddof must be >= 0"),
        (lambda: df.var(ddof=wide_neg), "ddof must be >= 0"),
        (lambda: df.std(ddof=wide_neg), "ddof must be >= 0"),
        (lambda: s.sum(min_count=wide_neg), "min_count must be >= 0"),
        (lambda: s.rolling(0), "window must be a positive integer"),
        (lambda: df.rolling(0), "window must be a positive integer"),
        (lambda: s.rolling(wide_neg), "window must be a positive integer"),
        (lambda: df.rolling(wide_neg), "window must be a positive integer"),
        (lambda: s.fillna(0.0, limit=wide_neg), "limit must be >= 0"),
    ):
        with pytest.raises(ValueError, match=expected) as ei:
            call()
        assert not isinstance(ei.value, errors.OutOfBoundsError)

    for call in (lambda: s.rolling(wide_pos), lambda: df.rolling(wide_pos)):
        with pytest.raises(errors.OutOfBoundsError, match="window is too large") as ei:
            call()
        assert isinstance(ei.value, OverflowError)


# ---------------------------------------------------------------------------
# Temporal input exactness & NaT sentinel
# ---------------------------------------------------------------------------


def test_nat_sentinel_timestamp_raises_out_of_bounds():
    with pytest.raises(errors.OutOfBoundsError) as ei:
        Timestamp(-(2**63))
    assert isinstance(ei.value, OverflowError)


def test_huge_timedelta_subclass_raises_out_of_bounds_everywhere():
    class HugeDelta(datetime.timedelta):
        @property
        def days(self):
            return 10**20

    huge = HugeDelta(0)
    with pytest.raises(errors.OutOfBoundsError) as ei:
        _ = Timestamp(0) + huge
    assert isinstance(ei.value, OverflowError)

    holes = _series([1, None], dtype="int64")
    with pytest.raises(errors.OutOfBoundsError) as ei:
        holes.to_numpy(dtype="timedelta64[s]", na_value=huge)
    assert isinstance(ei.value, OverflowError)


def test_huge_datetime_subclass_field_raises_out_of_bounds_everywhere():
    class HugeYear(datetime.datetime):
        @property
        def year(self):
            return 10**20

    huge = HugeYear(2024, 1, 1)
    with pytest.raises(errors.OutOfBoundsError) as ei:
        Timestamp(huge)
    assert isinstance(ei.value, OverflowError)

    holes = _series([1, None], dtype="int64")
    with pytest.raises(errors.OutOfBoundsError) as ei:
        holes.to_numpy(dtype="datetime64[s]", na_value=huge)
    assert isinstance(ei.value, OverflowError)


def test_epoch_units_reject_undocumented_micro_sign_alias(tmp_path):
    with pytest.raises(ValueError, match="unknown epoch unit"):
        volas.to_datetime([1], unit="μs")

    with pytest.raises(errors.UnsupportedDTypeError):
        _series([1], dtype="int64").astype("datetime64[μs]")

    csv_path = tmp_path / "epoch.csv"
    csv_path.write_text("ts,x\n1,2.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown epoch unit"):
        volas.read_csv(str(csv_path), index_col="ts", date_unit="μs")


# ---------------------------------------------------------------------------
# Error message composition without Display variant prefixes
# ---------------------------------------------------------------------------


def test_continuation_lead_refusal_has_no_variant_prefix():
    close = np.arange(1.0, 120.0)
    part = DataFrame({"close": close})
    _ = part["ema:5"]
    state = part.iloc[100:].__reduce_ex__(4)[1][0]
    assert state["version"] == 9
    assert isinstance(state["continuation"], bytes) and state["continuation"]

    # Inexact int64 visible column against a float64 continuation binding:
    # LiveFrame::restore refuses via ContinuationError::Binding (no variant prefixes).
    inexact_cols = [
        (name, ("int64", np.full(len(values), 2**53 + 1, dtype=np.int64), None))
        if name == "close"
        else (name, payload)
        for name, payload in state["columns"]
        for _, values, _ in [payload]
    ]
    with pytest.raises(ValueError) as ei:
        volas_rs._unpickle({**state, "columns": inexact_cols})
    msg = str(ei.value)
    assert msg == 'invalid volas pickle: live continuation does not match the data for column "close"'
    assert "precision loss:" not in msg
    assert "dtype error:" not in msg

    # Incompatible str visible column against a float64 continuation binding:
    # LiveFrame::restore refuses via ContinuationError::Binding (no variant prefixes).
    str_cols = [
        (name, ("str", [str(i) for i in range(len(values))], None))
        if name == "close"
        else (name, payload)
        for name, payload in state["columns"]
        for _, values, _ in [payload]
    ]
    with pytest.raises(ValueError) as ei:
        volas_rs._unpickle({**state, "columns": str_cols})
    msg = str(ei.value)
    assert msg == 'invalid volas pickle: live continuation does not match the data for column "close"'
    assert "dtype error:" not in msg


def test_check_lead_dtype_and_checkpoint_error_have_no_variant_prefix():
    # check_lead_dtype -> check_join_lossless branch (str write over float64 lead)
    df = DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, window=2, max_lookback=["ma:2"])
    _ = df["ma:2"]
    for v in range(5, 15):
        df.append({"close": float(v)})
    with pytest.raises(errors.DTypeError) as ei:
        df["close"] = ["a"] * len(df)
    msg = str(ei.value)
    assert isinstance(ei.value, TypeError)
    assert "dtype error:" not in msg

    # checkpoint_error branch: sliced frame with retained float64 warmup history
    # refuses an inexact int64 column write without Display variant prefixes.
    close = np.arange(1.0, 120.0)
    full = DataFrame({"close": close})
    _ = full["ma:144"]
    restored = full.iloc[99:]
    with pytest.raises(errors.PrecisionLossError) as ei:
        restored["close"] = [2**53 + 1] * len(restored)
    msg = str(ei.value)
    assert isinstance(ei.value, ValueError)
    assert "float64" in msg
    assert "F64" not in msg
    assert "precision loss:" not in msg


def test_missing_column_quoting_consistent_across_python_entries():
    df = DataFrame({"x": [1]})
    weird = 'a"b'
    with pytest.raises(KeyError) as ei_is_computed:
        df.is_computed(weird)
    with pytest.raises(KeyError) as ei_construct:
        DataFrame({"x": [1]}, columns=[weird])
    assert ei_is_computed.value.args == ei_construct.value.args
    assert ei_is_computed.value.args == ('column "a\\"b" not found',)

    with pytest.raises(errors.PrecisionLossError) as ei_with_col:
        DataFrame({weird: [2**53 + 1]}).to_numpy(dtype="float64")
    assert str(ei_with_col.value).startswith('column "a\\"b": ')


# ---------------------------------------------------------------------------
# Runtime docstring completeness
# ---------------------------------------------------------------------------


def test_runtime_docstrings_cover_nan_to_na_and_sub_unit_precision_loss():
    assert "nan_to_na" in (DataFrame.from_pandas.__doc__ or "")
    assert "nan_to_na" in (DataFrame.from_arrow.__doc__ or "")
    assert "nan_to_na" in (Series.from_arrow.__doc__ or "")
    assert "sub-unit remainder" in (errors.__doc__ or "")


# ---------------------------------------------------------------------------
# Scalar missing-operand arithmetic, fill_nan zero-count dtype checks,
# float epoch ±inf/NaN taxonomy, string-to-numeric overflow/target naming,
# bool-to-temporal export refusal, pickle wide-int refusal, single time-unit table
# ---------------------------------------------------------------------------


def test_division_by_missing_scalar_returns_float64_matching_column_division():
    for values, dtype in (
        ([1, 2], "int64"),
        ([1, 2], "int32"),
        ([1.0, 2.0], "float32"),
    ):
        s = _series(values, dtype=dtype)
        col_na = _series([volas.NA, volas.NA], dtype=dtype)
        expected_dtype = (s / col_na).dtype
        assert expected_dtype == "float64"

        fwd = s / volas.NA
        rev = volas.NA / s
        assert fwd.dtype == expected_dtype
        assert rev.dtype == expected_dtype
        assert fwd.isna().to_list() == [True, True]
        assert rev.isna().to_list() == [True, True]


def test_fill_nan_checks_dtype_even_when_zero_nans():
    floats = _series([1.0, 2.0])
    for bad_fill in ("bad", _series(["a", "b"])):
        with pytest.raises(errors.DTypeError) as ei:
            floats.fill_nan(bad_fill)
        assert isinstance(ei.value, TypeError)

    strings = _series(["a", "b"])
    with pytest.raises(errors.DTypeError) as ei:
        strings.fill_nan(0.0)
    assert isinstance(ei.value, TypeError)

    assert floats.fill_nan(0.0).to_list() == [1.0, 2.0]
    assert strings.fill_nan("x").to_list() == ["a", "b"]


def test_to_datetime_float_epoch_inf_and_nan_taxonomy():
    for inf_val in (float("inf"), float("-inf")):
        for mode in ("raise", "coerce"):
            with pytest.raises(errors.OutOfBoundsError) as ei:
                volas.to_datetime([inf_val], unit="s", errors=mode)
            assert isinstance(ei.value, OverflowError)

    with pytest.raises(errors.InvalidCastValueError, match="NaN") as ei:
        volas.to_datetime([float("nan")], unit="s", errors="raise")
    assert isinstance(ei.value, ValueError)
    assert volas.to_datetime([float("nan")], unit="s", errors="coerce").isna().to_list() == [True]


def test_cast_str_to_numeric_float64_overflow_and_int32_target_name():
    for cell in ("1e400", "-1e400"):
        with pytest.raises(errors.OutOfBoundsError, match=f'string "{cell}" is out of the float64 range') as ei:
            _series([cell]).astype("float64")
        assert isinstance(ei.value, OverflowError)
    assert _series(["inf", "-infinity"]).astype("float64").to_list() == [float("inf"), float("-inf")]

    with pytest.raises(errors.InvalidCastValueError, match='cannot convert string "x" to int32') as ei:
        _series(["x"]).astype("int32")
    assert isinstance(ei.value, ValueError)
    with pytest.raises(errors.OutOfBoundsError, match='string "99999999999999999999" is out of the int32 range') as ei:
        _series(["99999999999999999999"]).astype("int32")
    assert isinstance(ei.value, OverflowError)


@pytest.mark.parametrize(
    "target",
    ["datetime64[ns]", "datetime64[s]", "datetime64", "timedelta64[ns]", "timedelta64[s]", "timedelta64"],
)
def test_bool_explicit_temporal_export_refused_before_reading_rows(target):
    df = DataFrame({"b": [True, False], "close": [1.0, 2.0]})
    empty_bool = _series(np.array([], dtype=bool))

    for call in (
        lambda: df["b"].to_numpy(dtype=target),
        lambda: df[["b"]].to_numpy(dtype=target),
        lambda: df.exec("close > 0", dtype=target),
        lambda: empty_bool.to_numpy(dtype=target),
        lambda: df["b"].to_numpy(dtype=target, na_value="not-a-time"),
    ):
        with pytest.raises(errors.DTypeError) as ei:
            call()
        assert isinstance(ei.value, TypeError)


def test_pickle_timestamp_ns_out_of_range_raises_value_error():
    state = Timestamp(0).__reduce_ex__(4)[1][0]
    with pytest.raises(ValueError, match="invalid volas pickle: ns out of range"):
        volas_rs._unpickle({**state, "ns": 2**64})
    with pytest.raises(ValueError, match="invalid volas pickle: ns out of range"):
        volas_rs._unpickle({**state, "ns": -(2**64)})
