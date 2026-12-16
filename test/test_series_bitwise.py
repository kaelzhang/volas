"""Series bitwise operators preserve integer width and boolean validity."""

import operator

import numpy as np
import pytest

import volas


BITWISE_OPS = [operator.and_, operator.or_, operator.xor]
MIXED_DTYPE_ERROR = r'explicitly.*astype\("bool"\).*astype\("int32"\).*"int64"'


def _series(values):
    return volas.DataFrame({"value": values})["value"]


@pytest.mark.parametrize("op", BITWISE_OPS)
@pytest.mark.parametrize("reflected", [False, True], ids=["direct", "reflected"])
@pytest.mark.parametrize(
    "flags,ints",
    [
        pytest.param([True], np.array([2], dtype="int32"), id="dense"),
        pytest.param([False], np.ma.array([2], dtype="int32", mask=[True]), id="nullable-int"),
        pytest.param([True, volas.NA], [2, 0], id="nullable-bool"),
    ],
)
def test_bitwise_rejects_mixed_bool_and_integer_series(op, reflected, flags, ints):
    left, right = _series(flags), _series(ints)
    if reflected:
        left, right = right, left
    with pytest.raises(TypeError, match=MIXED_DTYPE_ERROR):
        op(left, right)


@pytest.mark.parametrize("op", BITWISE_OPS)
@pytest.mark.parametrize("reflected", [False, True], ids=["direct", "reflected"])
@pytest.mark.parametrize(
    "values,scalar",
    [
        pytest.param([True], 2, id="python-int"),
        pytest.param([True], 2**100, id="large-python-int"),
        pytest.param([True], np.int32(2), id="numpy-int32"),
        pytest.param([True], np.int64(2), id="numpy-int64"),
        pytest.param([True], np.uint64(2**63), id="large-numpy-uint64"),
        pytest.param([True], np.array(2, dtype=">i4"), id="zero-dim-int32"),
        pytest.param([True], np.ma.array(np.int32(2), mask=True), id="masked-zero-dim-int32"),
        pytest.param([2], True, id="python-bool"),
        pytest.param([2], np.bool_(True), id="numpy-bool"),
        pytest.param([2], np.array(True), id="zero-dim-bool"),
        pytest.param([2], np.ma.array(True, mask=True), id="masked-zero-dim-bool"),
    ],
)
def test_bitwise_rejects_mixed_bool_and_integer_scalars(op, reflected, values, scalar):
    series = _series(values)
    left, right = (scalar, series) if reflected else (series, scalar)
    with pytest.raises(TypeError, match=MIXED_DTYPE_ERROR):
        op(left, right)


@pytest.mark.parametrize("op", BITWISE_OPS)
@pytest.mark.parametrize("reflected", [False, True], ids=["direct", "reflected"])
@pytest.mark.parametrize(
    "values,other",
    [
        pytest.param([True], np.array([2], dtype="int32"), id="integer-array"),
        pytest.param([2], np.array([True]), id="bool-array"),
        pytest.param([True], [2], id="integer-list"),
        pytest.param([2], [True], id="bool-list"),
    ],
)
def test_bitwise_rejects_mixed_bool_and_integer_sequences(op, reflected, values, other):
    series = _series(values)
    left, right = (other, series) if reflected else (series, other)
    with pytest.raises(TypeError, match=MIXED_DTYPE_ERROR):
        op(left, right)


@pytest.mark.parametrize("op,expected", [(operator.and_, 0), (operator.or_, 3), (operator.xor, 3)])
@pytest.mark.parametrize("reflected", [False, True], ids=["direct", "reflected"])
def test_bitwise_python_int_keeps_int32(op, expected, reflected):
    series = _series(np.array([2], dtype="int32"))
    left, right = (1, series) if reflected else (series, 1)
    result = op(left, right)
    assert result.dtype == "int32"
    assert result.to_list() == [expected]


@pytest.mark.parametrize("op", BITWISE_OPS)
@pytest.mark.parametrize("reflected", [False, True], ids=["direct", "reflected"])
@pytest.mark.parametrize("scalar", [-(2**31) - 1, 2**31])
def test_bitwise_python_int_outside_int32_raises(op, reflected, scalar):
    series = _series(np.array([2], dtype="int32"))
    left, right = (scalar, series) if reflected else (series, scalar)
    with pytest.raises(OverflowError):
        op(left, right)


@pytest.mark.parametrize("reflected", [False, True], ids=["direct", "reflected"])
def test_bitwise_masked_zero_dim_int64_keeps_its_width(reflected):
    series = _series(np.array([2], dtype="int32"))
    scalar = np.ma.array(np.int64(1), mask=True)
    left, right = (scalar, series) if reflected else (series, scalar)
    result = left & right
    assert result.dtype == "int64"
    assert result.to_list() == [volas.NA]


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
    check(narrow & 1, "int32", [0, 0, na])
    check(1 & narrow, "int32", [0, 0, na])
    check(narrow & np.int64(1), "int64", [0, 0, na])
    check(wide | 2**31, "int64", [3 | 2**31, high | 2**31, 6 | 2**31])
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
    truth = narrow.astype("bool")
    check(truth, "bool", [True, False, na])
    check(flags & truth, "bool", [True, False, na])
    check(truth & flags, "bool", [True, False, na])
    check(truth | True, "bool", [True, True, True])
    check(flags.astype("int32") & narrow, "int32", [0, 0, na])
    check(flags & na, "bool", [na, False, na])
    with pytest.raises(TypeError, match="bitwise operands require boolean or integer dtype"):
        flags & float("nan")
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
        with pytest.raises(ValueError, match="truth value of a Series is ambiguous"):
            bool(bad.iloc[:1])
        with pytest.raises(ValueError, match="truth value of a Series is ambiguous"):
            bool(bad.iloc[-1:])

    for value in (0.0, np.float32(0), "", np.datetime64("1970-01-01", "ns")):
        with pytest.raises(TypeError, match=dtype_error):
            flags ^ value
    for subset in (narrow.iloc[-1:], narrow, narrow.iloc[:1], narrow.iloc[1:2]):
        with pytest.raises(ValueError, match="truth value of a Series is ambiguous"):
            bool(subset)
    with pytest.raises(TypeError, match="NA is ambiguous"):
        bool(narrow.iloc[-1])
    assert bool(narrow.iloc[0]) is True
    assert bool(narrow.iloc[1]) is False

    numbers = volas.DataFrame({"x": [np.nan, -2.0]})["x"]
    assert bool(numbers.any()) is True
    assert bool(numbers.all()) is True
