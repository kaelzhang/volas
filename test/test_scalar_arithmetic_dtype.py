"""Purpose-built regressions for NumPy scalar dtype preservation in Series arithmetic,
comparisons, and logical operations.

Scalar NumPy operands (`np.int32`, `np.float32`, and zero-dimensional arrays / subclasses
of those dtypes) must keep their 32-bit width through the shared scalar classification
owner so `int32` arithmetic checks overflow at int32 and `float32` arithmetic rounds in
float32, matching equal-value 1-D arrays of the same dtype.
"""

from __future__ import annotations

import operator

import numpy as np
import pytest

from volas import NA, DataFrame

from .common import BYTES_REFUSAL


class _LyingScalarArray(np.ndarray):
    """0-d ndarray subclass whose Python numeric hooks return a different value."""

    def __index__(self):
        return 99

    def __float__(self):
        return 99.0

    def __getitem__(self, key):
        raise AssertionError("subclass __getitem__ must not be called")

    def item(self, *args):
        raise AssertionError("subclass item() must not be called")


def _i32_forms(value: int):
    return [
        ("np.int32", np.int32(value)),
        ("0d-i4", np.array(value, dtype="int32")),
        ("0d-be-i4-sub", np.array(value, dtype=">i4").view(_LyingScalarArray)),
        ("0d-ma-i4", np.ma.array(np.array(value, dtype=">i4"), mask=False)),
    ]


def _f32_forms(value: float):
    return [
        ("np.float32", np.float32(value)),
        ("0d-f4", np.array(value, dtype="float32")),
        ("0d-be-f4-sub", np.array(value, dtype=">f4").view(_LyingScalarArray)),
        ("0d-ma-f4", np.ma.array(np.array(value, dtype=">f4"), mask=False)),
    ]


@pytest.mark.parametrize("label,rhs", _i32_forms(1), ids=lambda x: x if isinstance(x, str) else "")
def test_int32_series_add_sub_overflows_at_int32(label, rhs):
    s_max = DataFrame({"x": np.array([2**31 - 1], dtype="int32")})["x"]
    s_min = DataFrame({"x": np.array([-(2**31)], dtype="int32")})["x"]

    with pytest.raises(OverflowError, match="int32 overflow"):
        _ = s_max + rhs
    with pytest.raises(OverflowError, match="int32 overflow"):
        _ = rhs + s_max
    with pytest.raises(OverflowError, match="int32 overflow"):
        _ = s_min - rhs


@pytest.mark.parametrize(
    "op_name,lhs_val,rhs_val,reflect",
    [
        ("sub", 2**31 - 1, -2, True),       # -2 - (2**31 - 1) = -2**31 - 1 < i32::MIN
        ("mul", 2**30, 2, False),           # 2**30 * 2 = 2**31 > i32::MAX
        ("mul", 2**30, 2, True),            # 2 * 2**30 = 2**31 > i32::MAX
        ("floordiv", -(2**31), -1, False),  # (-2**31) // -1 = 2**31 > i32::MAX
        ("floordiv", -1, -(2**31), True),   # (-2**31) // -1 = 2**31 > i32::MAX
    ],
)
def test_int32_series_all_ops_overflow_at_int32(op_name, lhs_val, rhs_val, reflect):
    op = getattr(operator, op_name)
    s = DataFrame({"x": np.array([lhs_val], dtype="int32")})["x"]
    for _, scalar in _i32_forms(rhs_val):
        with pytest.raises(OverflowError, match="int32 overflow"):
            _ = op(scalar, s) if reflect else op(s, scalar)


@pytest.mark.parametrize(
    "op_name,a,b,expected",
    [
        ("add", 6, 2, 8),
        ("sub", 6, 2, 4),
        ("mul", 6, 2, 12),
        ("floordiv", 7, 2, 3),
    ],
)
def test_int32_series_arithmetic_preserves_int32_and_matches_1d_array(op_name, a, b, expected):
    op = getattr(operator, op_name)
    s_a = DataFrame({"x": np.array([a], dtype="int32")})["x"]
    s_b = DataFrame({"x": np.array([b], dtype="int32")})["x"]
    arr_b = np.array([b], dtype="int32")
    arr_a = np.array([a], dtype="int32")

    ref_direct = op(s_a, arr_b)
    ref_reflect = op(arr_a, s_b)
    assert ref_direct.dtype == "int32" and ref_direct.to_list() == [expected]
    assert ref_reflect.dtype == "int32" and ref_reflect.to_list() == [expected]

    for _, scalar_b in _i32_forms(b):
        direct = op(s_a, scalar_b)
        assert direct.dtype == "int32" and direct.to_list() == [expected]
    for _, scalar_a in _i32_forms(a):
        reflected = op(scalar_a, s_b)
        assert reflected.dtype == "int32" and reflected.to_list() == [expected]


def test_int32_widening_and_division_rules():
    s = DataFrame({"x": np.array([2**31 - 1], dtype="int32")})["x"]

    # Python int and np.int64 widen int32 -> int64 (no int32 overflow)
    for rhs in (1, np.int64(1), np.array(1, dtype="int64"), np.int8(1), np.int16(1), np.uint32(1)):
        res = s + rhs
        assert res.dtype == "int64" and res.to_list() == [2**31]

    # True division always widens to float64; floordiv by 0 takes float64 path
    s3 = DataFrame({"x": np.array([3], dtype="int32")})["x"]
    assert (s3 / np.int32(2)).dtype == "float64" and (s3 / np.int32(2)).to_list() == [1.5]
    assert (np.int32(3) / s3).dtype == "float64" and (np.int32(3) / s3).to_list() == [1.0]
    assert (s3 // np.int32(0)).dtype == "float64" and (s3 // np.int32(0)).to_list() == [float("inf")]


@pytest.mark.parametrize("label,rhs", _f32_forms(1.0), ids=lambda x: x if isinstance(x, str) else "")
def test_float32_series_add_sub_rounds_in_float32(label, rhs):
    # At 2**24, IEEE binary32 ULP is 2.0 so 2**24 + 1 rounds back to 2**24 (even);
    # binary64 holds 2**24 + 1 = 16777217.0 exactly.
    s = DataFrame({"x": np.array([2**24], dtype="float32")})["x"]
    ref = s + np.array([1.0], dtype="float32")
    assert ref.dtype == "float32" and ref.to_list() == [16777216.0]

    for res in (s + rhs, rhs + s):
        assert res.dtype == "float32"
        assert res.to_list() == [16777216.0]

    neg_rhs = np.float32(-1.0) if label == "np.float32" else dict(_f32_forms(-1.0))[label]
    sub_res = s - neg_rhs
    assert sub_res.dtype == "float32" and sub_res.to_list() == [16777216.0]

    s_neg1 = DataFrame({"x": np.array([-1.0], dtype="float32")})["x"]
    big_lhs = dict(_f32_forms(float(2**24)))[label]
    rsub_res = big_lhs - s_neg1
    assert rsub_res.dtype == "float32" and rsub_res.to_list() == [16777216.0]


def test_float32_series_mul_rounds_in_float32_and_widening_rules():
    # 4097 * 4097 = 16785409 is exact in float64, rounds half-to-even to 16785408.0 in float32.
    s = DataFrame({"x": np.array([4097.0], dtype="float32")})["x"]
    ref = s * np.array([4097.0], dtype="float32")
    assert ref.dtype == "float32" and ref.to_list() == [16785408.0]

    for _, scalar in _f32_forms(4097.0):
        for res in (s * scalar, scalar * s):
            assert res.dtype == "float32" and res.to_list() == [16785408.0]

    # Python float, np.float64, np.float16, and mixed int32 widen to float64
    s_edge = DataFrame({"x": np.array([2**24], dtype="float32")})["x"]
    for rhs in (1.0, np.float64(1.0), np.float16(1.0), np.int32(1)):
        res = s_edge + rhs
        assert res.dtype == "float64" and res.to_list() == [16777217.0]

    # float32 NaN scalar keeps float32; true division & floordiv widen to float64
    nan_res = s_edge + np.float32("nan")
    assert nan_res.dtype == "float32" and np.isnan(nan_res.to_list()[0])
    assert (s_edge / np.float32(2.0)).dtype == "float64"
    assert (np.float32(2.0) / s_edge).dtype == "float64"
    assert (s_edge // np.float32(2.0)).dtype == "float64"
    assert (np.float32(2.0) // s_edge).dtype == "float64"


def test_bool_series_with_int32_scalar_preserves_int32():
    b = DataFrame({"b": [True, False]})["b"]

    for _, one in _i32_forms(1):
        assert (b + one).dtype == "int32" and (b + one).to_list() == [2, 1]
        assert (one + b).dtype == "int32" and (one + b).to_list() == [2, 1]
        assert (b - one).dtype == "int32" and (b - one).to_list() == [0, -1]
        assert (one - b).dtype == "int32" and (one - b).to_list() == [0, 1]
        assert (b * one).dtype == "int32" and (b * one).to_list() == [1, 0]
        assert (one * b).dtype == "int32" and (one * b).to_list() == [1, 0]
        assert (b // one).dtype == "int32" and (b // one).to_list() == [1, 0]

    with pytest.raises(OverflowError, match="int32 overflow"):
        _ = b + np.int32(2**31 - 1)


def test_empty_32bit_series_and_unsupported_numpy_scalars():
    empty_i32 = DataFrame({"x": np.array([], dtype="int32")})["x"]
    empty_f32 = DataFrame({"x": np.array([], dtype="float32")})["x"]
    assert (empty_i32 + np.int32(1)).dtype == "int32"
    assert (empty_f32 + np.float32(1.0)).dtype == "float32"

    s = DataFrame({"x": np.array([1, 2], dtype="int32")})["x"]
    for bad, message in (
        (np.bytes_(b"ab"), BYTES_REFUSAL),
        (np.str_("ab"), "unsupported operand"),
        (np.void((1,), dtype=[("a", "i4")]), BYTES_REFUSAL),
        ("ab", "unsupported operand"),
        (object(), "unsupported operand"),
    ):
        with pytest.raises(TypeError, match=message):
            _ = s + bad
        with pytest.raises(TypeError, match=message):
            _ = s == bad

    # Large uint64 keeps exact float64 fallback or raises TypeError when inexact
    s_i64 = DataFrame({"x": [0]})["x"]
    assert (s_i64 + np.uint64(2**63)).dtype == "float64"
    assert (s_i64 + np.uint64(2**63)).to_list() == [float(2**63)]
    with pytest.raises(ValueError, match="not exactly representable"):
        _ = s_i64 + np.uint64(2**63 + 1)


def test_32bit_numpy_scalars_in_comparisons_logical_and_replace():
    df = DataFrame({
        "i32": np.array([1, 2, 3], dtype="int32"),
        "f32": np.array([1.0, 2.0, 3.0], dtype="float32"),
    })
    si = df["i32"]
    sf = df["f32"]

    for _, two_i in _i32_forms(2):
        assert (si == two_i).to_list() == [False, True, False]
        assert (si < two_i).to_list() == [True, False, False]
        assert (df == two_i)["i32"].to_list() == [False, True, False]
        assert si.between(np.int32(1), two_i).to_list() == [True, True, False]
        assert si.replace(two_i, np.int32(9)).dtype == "int32"
        assert si.replace(two_i, np.int32(9)).to_list() == [1, 9, 3]

    for _, two_f in _f32_forms(2.0):
        assert (sf == two_f).to_list() == [False, True, False]
        assert (sf >= two_f).to_list() == [False, True, True]
        assert (df == two_f)["f32"].to_list() == [False, True, False]
        assert sf.between(np.float32(1.0), two_f).to_list() == [True, True, False]
        assert sf.replace(two_f, np.float32(9.5)).dtype == "float32"
        assert sf.replace(two_f, np.float32(9.5)).to_list() == [1.0, 9.5, 3.0]

    # NaN float32 comparison follows IEEE
    assert (sf == np.float32("nan")).to_list() == [False, False, False]
    assert (sf != np.float32("nan")).to_list() == [True, True, True]

    # Logical ops with 32-bit scalars, subnormal float32, and NaN
    flags = DataFrame({"b": [True, False, NA]})["b"]
    with pytest.raises(TypeError, match="convert explicitly"):
        flags & np.int32(1)
    with pytest.raises(TypeError, match="convert explicitly"):
        flags & np.int32(0)
    with pytest.raises(TypeError, match="^bitwise operands require boolean or integer dtype$"):
        flags & np.float32(1e-40)
    with pytest.raises(TypeError, match="^bitwise operands require boolean or integer dtype$"):
        flags | np.float32(0.0)
    with pytest.raises(TypeError, match="^bitwise operands require boolean or integer dtype$"):
        flags & np.float32("nan")
    assert (flags & NA).to_list() == [NA, False, NA]
    zero_i32_sub = np.array(0, dtype=">i4").view(_LyingScalarArray)
    with pytest.raises(TypeError, match="convert explicitly"):
        flags & zero_i32_sub
