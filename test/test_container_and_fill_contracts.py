"""Small, exact edge cases for indexing, typed fills, and container protocols."""

from collections.abc import Iterable, Mapping
import operator

import numpy as np
import pandas as pd
import pytest

from volas import DataFrame, Timestamp, errors


@pytest.mark.parametrize(("operation", "error", "message"), [
    (lambda df: df.quantile(99), ValueError, "q must be in"),
    (lambda df: df.rank(method="bogus"), ValueError, "method"),
    (lambda df: df.rank(na_option="bogus"), TypeError, "na_option"),
    (lambda df: df.isin(123), TypeError, "list|sequence|iterable"),
    (lambda df: df.replace(object(), object()), TypeError, ".+"),
    (lambda df: df.rolling(2).quantile(99), ValueError, "q must be in"),
    (lambda df: df.rolling(2).quantile(0.5, interpolation="bogus"), ValueError, "interpolation"),
    (lambda df: df.rolling(2).rank(method="bogus"), ValueError, "method"),
    (lambda df: df.expanding().quantile(99), ValueError, "q must be in"),
    (lambda df: df.expanding().quantile(0.5, interpolation="bogus"), ValueError, "interpolation"),
    (lambda df: df.expanding().rank(method="bogus"), ValueError, "method"),
    (lambda df: df.ewm(alpha=0.5, adjust=False).sum(), ValueError, "adjust=False"),
], ids=[
    "quantile", "rank-method", "rank-na-option", "isin", "replace",
    "rolling-q", "rolling-interpolation", "rolling-rank", "expanding-q",
    "expanding-interpolation", "expanding-rank", "ewm-sum",
])
def test_parameter_validation_does_not_depend_on_columns(operation, error, message):
    frame = DataFrame({"x": [1]})
    # Check the established error on a column before requiring it on zero columns.
    with pytest.raises(error, match=message) as populated:
        operation(frame)
    with pytest.raises(error) as empty:
        operation(frame.drop(["x"], axis=1))
    assert str(empty.value) == str(populated.value)


def test_text_only_quantile_still_checks_probability():
    with pytest.raises(ValueError, match="q must be in"):
        DataFrame({"text": ["x"]}).quantile(99)


@pytest.mark.parametrize("target", ["series", "rows", "cells"])
def test_all_false_assignment_validates_value(target):
    frame = DataFrame({"x": [1]})
    obj = frame["x"] if target == "series" else frame
    key = DataFrame({"x": [False]}) if target == "cells" else [False]
    with pytest.raises(TypeError):
        operator.setitem(obj, key, object())
    assert (obj if target == "series" else obj["x"]).to_list() == [1]


@pytest.mark.parametrize("method", ["any", "all"])
@pytest.mark.parametrize("numpy", [False, True])
@pytest.mark.parametrize("real", [0.0, 1.0])
def test_whole_frame_truth_reduction_does_not_coerce_integers(method, numpy, real):
    # The odd integer cannot share a lossless float64 representation.
    frame = DataFrame({"big": [2**53 + 1], "real": [real]})
    result = getattr(np, method)(frame) if numpy else getattr(frame, method)(axis=None)
    assert isinstance(result, np.bool_)
    assert bool(result) is (method == "any" or real != 0)


def test_membership_uses_column_names_and_series_labels():
    frame = DataFrame({"x": [10]}, index=["label"])
    assert "x" in frame
    assert 10 not in frame
    assert "label" in frame["x"]
    assert 10 not in frame["x"]


@pytest.mark.parametrize(("accessor", "key"), [("iat", slice(0, 1)), ("at", slice("a", "b"))])
def test_series_scalar_accessors_reject_slice_keys(accessor, key):
    series = DataFrame({"x": [10, 20]}, index=["a", "b"])["x"]
    with pytest.raises(TypeError):
        getattr(series, accessor)[key]


@pytest.mark.parametrize("is_series", [False, True])
@pytest.mark.parametrize("make_bound", [int, np.int64, np.array])
def test_clip_preserves_exact_integer_bounds(is_series, make_bound):
    edge = 2**53 + 1
    frame = DataFrame({"x": [edge, -edge, edge + 1, -edge - 1]})
    obj = frame["x"] if is_series else frame
    clipped = obj.clip(lower=make_bound(-edge), upper=make_bound(edge))
    assert (clipped if is_series else clipped["x"]).to_list() == [edge, -edge, edge, -edge]


@pytest.mark.parametrize("is_series", [False, True])
def test_clip_compares_integer_and_float_bounds_before_rounding(is_series):
    edge = 2**53 + 1
    frame = DataFrame({"x": [edge]})
    obj = frame["x"] if is_series else frame
    with pytest.raises(ValueError, match="lower.*upper"):
        obj.clip(lower=edge, upper=float(edge - 1))


@pytest.mark.parametrize(("accessor", "column"), [("loc", "x"), ("iloc", 0)])
@pytest.mark.parametrize("masked", [False, True])
def test_indexer_assignment_checks_labels_of_selected_rows(accessor, column, masked):
    frame = DataFrame({"x": [1, 2]}, index=["a", "b"])
    key = ([False, True], [True]) if masked else (slice(None), column)
    wrong = DataFrame({"v": [99] if masked else [99, 98]}, index=["a"] if masked else ["b", "a"])
    with pytest.raises(ValueError, match="different indexes"):
        operator.setitem(getattr(frame, accessor), key, wrong["v"])
    assert frame["x"].to_list() == [1, 2]

    right = DataFrame({"v": [99] if masked else [99, 98]}, index=["b"] if masked else ["a", "b"])
    getattr(frame, accessor)[key] = right["v"]
    assert frame["x"].to_list() == ([1, 99] if masked else [99, 98])


def fill(obj, operation, value, keep, replace):
    if operation == "where":
        return obj.where(keep, value)
    if operation == "mask":
        return obj.mask(replace, value)
    return obj.fillna(value)


@pytest.mark.parametrize("operation", ["where", "mask", "fillna"])
@pytest.mark.parametrize(("value", "expected"), [(2.0**-35 + 1, 2.0**-35 + 1), (1e40, 1e40), (2**24 + 1, 16777217.0)])
def test_series_fill_promotes_typed_operand(operation, value, expected):
    frame = DataFrame({"x": np.ma.array([np.nan], dtype=np.float32, mask=[True]), "v": [value]})
    cond = DataFrame({"keep": [False], "replace": [True]})
    result = fill(frame["x"], operation, frame["v"], cond["keep"], cond["replace"])
    assert result.dtype == "float64"
    assert result.to_list() == [expected]


def test_frame_limit_zero_leaves_nullable_dtype_and_values_intact():
    frame = DataFrame({"big": [2**53 + 1, None], "text": ["a", None]})
    result = frame.fillna(0.5, limit=0)
    assert result.dtypes == frame.dtypes == {"big": "int64", "text": "str"}
    assert result.equals(frame)
    with pytest.raises(TypeError):
        frame.fillna(object(), limit=0)


@pytest.mark.parametrize("is_series", [False, True])
@pytest.mark.parametrize("operation", ["where", "mask", "fillna"])
@pytest.mark.parametrize("make_value", [int, np.uint64, pytest.param(lambda big: -big, id="negative")])
def test_fill_rejects_integer_that_only_fits_float64_exactly(is_series, operation, make_value):
    # The 25th significant bit fits float64 and cannot fit float32.
    big = (1 << 63) + (1 << 39)
    frame = DataFrame({"x": np.ma.array([np.nan], dtype=np.float32, mask=[True])})
    keep = DataFrame({"x": [False]})
    replace = DataFrame({"x": [True]})
    obj, keep, replace = (frame["x"], keep["x"], replace["x"]) if is_series else (frame, keep, replace)
    value = make_value(big)
    with pytest.raises(ValueError, match=rf"{value} is not exactly representable as float32"):
        fill(obj, operation, value, keep, replace)
    filled = fill(obj, operation, 2**64, keep, replace)
    filled = filled if is_series else filled["x"]
    assert filled.dtype == "float32"
    assert filled.to_list() == [float(2**64)]


@pytest.mark.parametrize(("target", "dtype"), [
    ("series", None), ("series", "datetime64[ns]"), ("series", "datetime64[us]"),
    ("frame", None), ("frame", "datetime64[ns]"), ("frame", "datetime64[us]"),
    ("exec", None), ("exec", "datetime64[ns]"), ("exec", "datetime64[us]"),
])
@pytest.mark.parametrize("zone", [None, "UTC", "+08:00", "America/New_York"])
def test_numpy_datetime_fill_preserves_timestamp_instant(target, dtype, zone):
    frame = DataFrame({"x": [Timestamp("2020-01-01"), None]})
    # Sub-microsecond digits also expose the naive datetime conversion fallback.
    stamp = Timestamp("2020-01-02 09:30:00.000001456", tz=zone)
    def export(fill):
        options = {"dtype": dtype, "na_value": fill} if dtype else {"na_value": fill}
        if target == "exec":
            return frame.exec("x", **options)
        if target == "series":
            return frame["x"].to_numpy(**options)
        return frame.to_numpy(**options).ravel()

    if dtype == "datetime64[us]":
        with pytest.raises(errors.PrecisionLossError, match="na_value is not exactly representable") as ei:
            export(stamp)
        assert isinstance(ei.value, ValueError)
        stamp = Timestamp("2020-01-02 09:30:00.000001", tz=zone)
    result = export(stamp)
    assert result[1] == np.datetime64(stamp.value, "ns").astype(dtype or "datetime64[ns]")


def test_series_iterates_python_values_for_pandas():
    series = DataFrame({"x": [1, 2]}, index=["a", "b"])["x"]
    assert isinstance(series, Iterable)
    assert pd.api.types.is_list_like(series)
    assert pd.Series(series).tolist() == [1, 2]
    assert list(series) == series.to_list() == [1, 2]
    assert all(type(value) is int for value in series)


def test_series_can_be_iterated_in_reverse():
    series = DataFrame({"x": [1, 2]})["x"]
    assert list(reversed(series)) == [2, 1]


def test_numpy_scalar_comparison_preserves_frame_type_and_labels():
    frame = DataFrame({"x": [2**53 + 1]}, index=["a"])
    result = np.int64(2**53 + 1) == frame
    assert isinstance(result, DataFrame)
    assert result.index.tolist() == ["a"]
    assert result["x"].to_list() == [True]


def test_numpy_datetime_comparison_propagates_frame_type_error():
    with pytest.raises(TypeError, match="datetime scalar requires a datetime column"):
        np.datetime64("2020-01-01") == DataFrame({"x": [1]})


@pytest.mark.parametrize(("accessor", "key", "expected"), [
    ("iloc", [1, 0], [20, 10]),
    ("iloc", np.array([False, True]), [20]),
    ("loc", ["b", "a"], [20, 10]),
    ("loc", DataFrame({"cond": [False, True]}, index=["a", "b"])["cond"], [20]),
])
def test_series_accessors_share_frame_selection(accessor, key, expected):
    series = DataFrame({"x": [10, 20]}, index=["a", "b"])["x"]
    assert getattr(series, accessor)[key].to_list() == expected


@pytest.mark.parametrize(("accessor", "key"), [
    ("iloc", 1.5), ("iloc", True), ("iloc", np.bool_(True)),
])
def test_invalid_series_selector_matches_frame_error(accessor, key):
    frame = DataFrame({"x": [10]}, index=["a"])
    with pytest.raises(TypeError) as frame_error:
        getattr(frame, accessor)[key]
    with pytest.raises(TypeError) as series_error:
        getattr(frame["x"], accessor)[key]
    assert str(series_error.value) == str(frame_error.value)


@pytest.mark.parametrize(("accessor", "key"), [("iloc", [0]), ("loc", ["a"]), ("iat", 0), ("at", "a")])
def test_series_accessors_can_write_to_the_parent(accessor, key):
    series = DataFrame({"x": [10]}, index=["a"])["x"]
    getattr(series, accessor)[key] = 99
    assert series.to_list() == [99]


@pytest.mark.parametrize(("accessor", "key"), [("iloc", 0), ("loc", "a"), ("iat", 0), ("at", "a")])
def test_saved_series_indexer_reads_parent_after_mask_assignment(accessor, key):
    series = DataFrame({"x": [10]}, index=["a"])["x"]
    indexer = getattr(series, accessor)
    series[[True]] = 99
    assert indexer[key] == 99


def test_saved_datetime_accessor_reads_parent_after_position_assignment():
    series = DataFrame({"x": [Timestamp("2020-01-01")]})["x"]
    accessor = series.dt
    series[0] = Timestamp("2024-01-01")
    assert accessor.year.to_list() == [2024]
    assert accessor.strftime("%Y").to_list() == ["2024"]
    assert accessor.floor("D").to_list() == series.to_list()


def test_row_is_a_read_only_mapping_for_pandas():
    frame = DataFrame({"x": [7, 9], "text": ["a", "b"]})
    row = frame.iloc[0]
    assert isinstance(row, Mapping)
    assert len(row) == 2
    assert list(row) == list(row.keys()) == ["x", "text"]
    assert "text" in row and 7 not in row
    assert dict(row) == dict(row.items()) == {"x": 7, "text": "a"}
    assert list(row.values()) == [7, "a"]
    assert pd.DataFrame([row, frame.iloc[1]]).to_dict("records") == [dict(row), {"x": 9, "text": "b"}]


def test_row_equality_compares_values_and_ignores_row_label():
    frame = DataFrame({"x": [7, 7, 9]})
    assert frame.iloc[0] == frame.iloc[1]
    assert frame.iloc[0] != frame.iloc[2]
    with pytest.raises(TypeError, match="unhashable"):
        hash(frame.iloc[0])


@pytest.mark.parametrize("value", [2**53 + 1, "a", Timestamp("2020-01-01")])
def test_row_numpy_default_keeps_each_value(value):
    row = DataFrame({"first": [1], "problem": [value]}).iloc[0]
    result = row.to_numpy()
    assert result.shape == (2,)
    assert result[0] == 1 and result[1] == row.to_dict()["problem"]
    if isinstance(value, int):
        assert result.dtype == np.int64
    else:
        assert result.dtype == object
        assert type(result[0]) is int and type(result[1]) is type(value)


@pytest.mark.parametrize(("values", "smallest"), [([2, 1], 1), (["b", "a"], "a")])
def test_dataframe_mode_documents_its_value_order_tie_break(values, smallest):
    assert DataFrame({"x": values}).mode()["x"].to_list() == [smallest]
    assert "smallest value" in DataFrame.mode.__doc__


def test_float32_clip_promotes_for_inexact_integer_bound():
    series = DataFrame({"x": np.array([0], dtype=np.float32)})["x"]
    bound = 2**24 + 1
    result = series.clip(lower=bound)
    assert result.dtype == "float64"
    assert result.to_list() == [float(bound)]


def test_clip_rejects_inexact_float64_bound():
    frame = DataFrame({"x": [0.0]})
    with pytest.raises(ValueError, match="9007199254740993 is not exactly representable as float64"):
        frame.clip(lower=2**53 + 1)


def test_clip_promotes_for_wide_integer_that_only_fits_float64():
    bound = (1 << 63) + (1 << 39)
    series = DataFrame({"x": np.array([0], dtype=np.float32)})["x"]
    result = series.clip(lower=bound)
    assert result.dtype == "float64"
    assert result.to_list() == [float(bound)]


def test_reversed_clip_bounds_rejected_even_on_zero_columns():
    frame = DataFrame({"x": [1]}).drop(["x"], axis=1)
    with pytest.raises(ValueError, match="lower.*upper"):
        frame.clip(lower=float(2**53 + 2), upper=2**53 + 1)


def test_numpy_timestamp_object_fill_keeps_python_object():
    stamp = Timestamp("2020-01-02 00:00:00.000000123", tz="UTC")
    series = DataFrame({"x": [Timestamp("2020-01-01"), None]})["x"]
    assert series.to_numpy(dtype="object", na_value=stamp)[1] is stamp


def test_dataframe_position_error_names_the_column_axis():
    frame = DataFrame({"x": [1]})
    with pytest.raises(TypeError, match="boolean is not a column position"):
        frame.iat[0, True]
    with pytest.raises(TypeError, match="boolean is not a column position"):
        frame.iloc[:, np.bool_(True)]


def test_loc_does_not_convert_integer_like_objects_to_labels():
    class Indexable:
        def __index__(self):
            raise AssertionError("label lookup must not call __index__")

    frame = DataFrame({"x": [1]})
    series = frame["x"]
    assert Indexable() not in series
    with pytest.raises(KeyError):
        series.loc[Indexable()]
    with pytest.raises(KeyError):
        frame.loc[Indexable()]


def test_row_equality_is_independent_of_column_order():
    frame = DataFrame({"x": [1], "y": ["a"]})
    assert frame.iloc[0] == frame[["y", "x"]].iloc[0]
    assert frame.iloc[0] != frame[["x"]].iloc[0]
    assert frame.iloc[0] != object()


def test_wide_integer_fill_preserves_exact_value_in_float64():
    series = DataFrame({"x": np.ma.array([np.nan], mask=[True])})["x"]
    assert series.fillna(2**64).to_list() == [float(2**64)]
    frame = DataFrame({"x": np.ma.array([np.nan], mask=[True])})
    assert frame.fillna(2**64)["x"].to_list() == [float(2**64)]


def test_series_iterator_uses_one_snapshot_across_writes():
    series = DataFrame({"x": [1, 2]})["x"]
    values = iter(series)
    assert iter(values) is values
    assert next(values) == 1
    series[1] = 99
    assert list(values) == [2]
    assert list(series) == [1, 99]


def test_row_equality_matches_mapping_values_across_integer_widths():
    narrow = DataFrame({"x": np.array([1], dtype=np.int32)}).iloc[0]
    wide = DataFrame({"x": [1]}).iloc[0]
    assert narrow.to_dict() == wide.to_dict() == {"x": 1}
    assert narrow == wide
    assert narrow == {"x": 1}
    assert {"x": 1} == narrow


def test_row_mapping_get_returns_default_for_an_absent_column():
    row = DataFrame({"x": [1]}).iloc[0]
    assert isinstance(row, Mapping)
    assert row.get("x") == 1
    assert row.get("absent") is None
    assert row.get("absent", 7) == 7


def test_wide_integer_fill_reads_index_once():
    class IndexOnce:
        def __init__(self):
            self.calls = 0
        def __index__(self):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("second __index__ conversion")
            return 2**64

    value = IndexOnce()
    frame = DataFrame({"x": np.ma.array([np.nan], dtype=np.float32, mask=[True])})
    assert frame.fillna(value)["x"].to_list() == [float(2**64)]
    assert value.calls == 1


def test_all_false_series_assignment_rejects_fraction_for_integer():
    series = DataFrame({"x": [1]})["x"]
    with pytest.raises(errors.PrecisionLossError):
        operator.setitem(series, [False], 2.5)
    assert series.to_list() == [1]


@pytest.mark.parametrize("reflected", [False, True])
def test_dataframe_rejects_ordering_against_numpy_scalar(reflected):
    frame = DataFrame({"x": [1.0]})
    scalar = np.float64(1.5)
    operands = (scalar, frame) if reflected else (frame, scalar)
    with pytest.raises(TypeError, match="not supported"):
        operator.lt(*operands)


def test_numpy_masked_left_arithmetic_cannot_materialize_frame():
    frame = DataFrame({"x": [1.0]})
    with pytest.raises(TypeError, match="unsupported operand"):
        operator.mul(np.ma.masked, frame)


def test_row_membership_matches_directive_column_lookup():
    frame = DataFrame({"close": [1.0, 2.0]})
    frame["ma:2"]
    row = frame.iloc[-1]
    assert row["ma: 2"] == 1.5
    assert "ma: 2" in row
    assert row.get("ma: 2") == 1.5


def test_clip_rejects_a_string_bound():
    series = DataFrame({"x": [1]})["x"]
    with pytest.raises(TypeError, match="clip bound must be a numeric scalar"):
        series.clip(lower="x")


def test_integer_cell_write_rejects_integer_past_its_storage_width():
    series = DataFrame({"x": [1]})["x"]
    with pytest.raises(OverflowError, match="out of the int64 range"):
        series[0] = 2**63
    assert series.to_list() == [1]


def test_labelled_assignment_checks_rhs_length_before_matching_labels():
    frame = DataFrame({"x": [1, 2]}, index=["a", "b"])
    right = DataFrame({"v": [99]}, index=["a"])["v"]
    with pytest.raises(ValueError, match="cannot assign 1 values to 2 selected rows"):
        frame.loc[:, "x"] = right
    assert frame["x"].to_list() == [1, 2]


def test_column_truth_reductions_skip_text_columns():
    frame = DataFrame({"zero": [0], "nonzero": [2**53 + 1], "text": ["x"]})
    assert frame.any(axis=0).to_dict() == {"zero": False, "nonzero": True}
    assert frame.all(axis=0).to_dict() == {"zero": False, "nonzero": True}


def test_row_get_uses_default_for_a_non_string_key():
    row = DataFrame({"x": [1]}).iloc[0]
    assert row.get(7, "default") == "default"


def test_frame_isin_shares_membership_between_columns():
    frame = DataFrame({"x": [1, None], "y": [7, 1]})
    result = frame.isin([1])
    assert result["x"].to_list() == [True, False]
    assert result["y"].to_list() == [False, True]


def test_masked_scalar_cannot_name_a_series_label():
    frame = DataFrame({"x": [1]})
    masked = np.ma.array(0, mask=True)
    with pytest.raises(ValueError, match="masked value") as frame_error:
        frame.loc[masked]
    with pytest.raises(ValueError) as series_error:
        operator.contains(frame["x"], masked)
    assert str(series_error.value) == str(frame_error.value)


def test_na_fill_preserves_nullable_integer():
    from volas import NA

    series = DataFrame({"x": [1, None]})["x"]
    result = series.fillna(NA)
    assert result.dtype == "int64"
    assert result.iloc[0] == 1
    assert result.iloc[1] is NA
