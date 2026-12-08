"""Series bitwise operators preserve integer width and boolean validity."""

import numpy as np
import pytest

import volas


def test_bitwise_operands_follow_their_dtype():
    na = volas.NA
    high = (1 << 54) + 1
    labels = [10, 20, 30]
    frame = volas.DataFrame(
        {
            "narrow": np.ma.array([2, 0, 7], dtype="int32", mask=[False, False, True]),
            "wide": np.array([3, high, 6], dtype="int64"),
            "flags": [True, False, na],
        },
        index=labels,
    )
    narrow, wide, flags = frame["narrow"], frame["wide"], frame["flags"]

    def check(series, dtype, values):
        assert series.dtype == dtype
        assert series.to_list() == values
        assert series.index.tolist() == labels

    check(~narrow, "int32", [-3, -1, na])
    check(~wide, "int64", [-4, ~high, -7])
    check(narrow & np.int32(1), "int32", [0, 0, na])
    check(np.int32(1) & narrow, "int32", [0, 0, na])
    check(narrow & 1, "int64", [0, 0, na])
    check(1 & narrow, "int64", [0, 0, na])
    check(narrow | np.array(1, dtype=">i4"), "int32", [3, 1, na])
    check(narrow | np.array([1, 1, 1], dtype="int32"), "int32", [3, 1, na])
    check(np.array([1, 1, 1], dtype="int32") | narrow, "int32", [3, 1, na])
    check(narrow ^ wide, "int64", [1, high, na])
    check(wide ^ narrow, "int64", [1, high, na])
    check(narrow ^ wide.to_numpy(), "int64", [1, high, na])
    check(wide.to_numpy() ^ narrow, "int64", [1, high, na])
    check(narrow ^ narrow, "int32", [0, 0, na])
    check(narrow | na, "int32", [na, na, na])
    check(None ^ wide, "int64", [na, na, na])

    check(~flags, "bool", [False, True, na])
    check(flags & flags, "bool", [True, False, na])
    check(flags & narrow, "bool", [True, False, na])
    check(narrow & flags, "bool", [True, False, na])
    check(narrow | True, "bool", [True, True, True])
    check(flags & float("nan"), "bool", [na, False, na])
    check(flags | na, "bool", [True, na, na])
    check(flags ^ na, "bool", [na, na, na])

    with pytest.raises(ValueError, match="different indexes"):
        narrow & volas.DataFrame({"x": np.array([1, 2, 3], dtype="int32")})["x"]

    dtype_error = "^bitwise operands require boolean or integer dtype$"
    for values in (
        np.array([0.0, 1.0, np.nan], dtype="float32"),
        np.array([0.0, 1.0, np.nan], dtype="float64"),
        ["", "x", None],
        np.array(["1970-01-01", "2024-01-01", "NaT"], dtype="datetime64[ns]"),
    ):
        bad = volas.DataFrame({"value": values}, index=labels)["value"]
        with pytest.raises(TypeError, match=dtype_error):
            ~bad
        with pytest.raises(TypeError, match=dtype_error):
            bad | False
        with pytest.raises(TypeError, match=dtype_error):
            flags & bad
        with pytest.raises(TypeError, match=dtype_error):
            flags & values
        with pytest.raises(TypeError, match=dtype_error):
            bool(bad.iloc[:1])
        with pytest.raises(TypeError, match="NA is ambiguous"):
            bool(bad.iloc[-1:])

    for value in (0.0, np.float32(0), "", np.datetime64("1970-01-01", "ns")):
        with pytest.raises(TypeError, match=dtype_error):
            flags ^ value
    with pytest.raises(TypeError, match="NA is ambiguous"):
        bool(narrow.iloc[-1:])
    with pytest.raises(ValueError, match="truth value of a Series is ambiguous"):
        bool(narrow)
    assert bool(narrow.iloc[:1]) is True
    assert bool(narrow.iloc[1:2]) is False

    numbers = volas.DataFrame({"x": [np.nan, -2.0]})["x"]
    assert bool(numbers.any()) is True
    assert bool(numbers.all()) is True
