"""Exact sums and extended-range products for floating-point columns."""

import math
import random
from fractions import Fraction
from itertools import accumulate
from operator import add, mul

import numpy as np
import pytest

from volas import DataFrame

DTYPES = [(np.float32, 127), (np.float64, 1023)]
CASES = [
    ("sum", "overflow"),
    ("sum", "cancellation"),
    ("prod", "overflow"),
    ("prod", "underflow"),
    ("cumsum", "overflow"),
    ("cumprod", "overflow"),
    ("cumprod", "underflow"),
]


def power_of_two(exponent):
    return Fraction(2) ** exponent


def rounded(exact, dtype):
    """Round directly onto the destination dtype's grid, including subnormals."""
    if not exact:
        return 0.0
    magnitude = abs(exact)
    info = np.finfo(dtype)
    # Fractions made from binary floats have power-of-two denominators, also
    # after exact addition or multiplication.
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    step = power_of_two(max(exponent, info.minexp) - info.nmant)
    value = round(magnitude / step) * step
    result = math.inf if value > Fraction(float(info.max)) else float(value)
    return -result if exact < 0 else result


def run(operation, values, container, *, cells=False, **options):
    if container == "whole":
        # Split the input across columns. The whole-frame reduction must carry
        # the state across the column boundary in column order.
        df = DataFrame({"x": values[: len(values) // 2], "y": values[len(values) // 2 :]})
        return getattr(df, operation)(axis=None, **options)
    df = DataFrame({"x": values})
    obj = df["x"] if container == "series" else df
    result = getattr(obj, operation)(**options)
    if operation.startswith("cum"):
        series = result if container == "series" else result["x"]
        return series if cells else series.to_numpy()
    return result if container == "series" else result.iloc[0]


def expected_prefixes(operation, values):
    product = operation.endswith("prod")
    return list(accumulate((Fraction(float(x)) for x in values if not np.isnan(x)),
                           mul if product else add, initial=Fraction(int(product))))


def assert_exact_case(operation, values, container):
    dtype = values.dtype
    exact = expected_prefixes(operation, values)
    result = run(operation, values, container, nan_policy="omit")
    if operation.startswith("cum"):
        assert result.dtype == dtype
        prefixes = iter(exact[1:])
        expected = [math.nan if np.isnan(x) else rounded(next(prefixes), dtype) for x in values]
        np.testing.assert_array_equal(result, expected)
    else:
        assert result == rounded(exact[-1], dtype)


@pytest.mark.parametrize("operation,edge", CASES)
@pytest.mark.parametrize("dtype,exponent", DTYPES)
@pytest.mark.parametrize("container", ["series", "frame"])
def test_reduction_recovers_representable_result(operation, edge, dtype, exponent, container):
    high, low = 2.0**exponent, 2.0**-exponent
    values = {
        ("sum", "overflow"): [high, high, -high],
        ("sum", "cancellation"): [high, 1.0, -high],
        ("prod", "overflow"): [high, high, low],
        ("prod", "underflow"): [low, low, high, high],
    }[operation.removeprefix("cum"), edge]
    assert_exact_case(operation, np.array(values, dtype=dtype), container)


@pytest.mark.parametrize("dtype,exponent", DTYPES)
@pytest.mark.parametrize("container", ["series", "frame"])
def test_cumsum_recovers_exact_zero_after_overflow(dtype, exponent, container):
    high = 2.0**exponent
    values = np.array([high, high, -high, -high], dtype=dtype)
    assert_exact_case("cumsum", values, container)


@pytest.mark.parametrize("dtype,exponent", DTYPES)
@pytest.mark.parametrize("operation,container", [
    ("sum", "series"), ("sum", "frame"), ("sum", "whole"),
    ("cumsum", "series"), ("cumsum", "frame"),
])
def test_sum_matches_fraction_after_cancellation(dtype, exponent, operation, container):
    rng = random.Random(934)
    high = 2.0**exponent
    for _ in range(12):
        # A small randomized residual, much smaller than one ULP at high.
        # A NaN tests that skipna leaves the exact state intact.
        residual = math.ldexp(rng.randrange(-127, 128), rng.randrange(-30, 30))
        values = np.array([high, residual, math.nan, -high], dtype=dtype)
        assert_exact_case(operation, values, container)


@pytest.mark.parametrize("dtype,exponent", DTYPES)
@pytest.mark.parametrize("operation,container", [
    ("prod", "series"), ("prod", "frame"), ("prod", "whole"),
    ("cumprod", "series"), ("cumprod", "frame"),
])
def test_product_matches_fraction_after_exponent_excursion(dtype, exponent, operation, container):
    rng = random.Random(719)
    info = np.finfo(dtype)
    min_subnormal = power_of_two(info.minexp - info.nmant)
    for _ in range(12):
        # The first two factors force an exponent excursion. Two ordinary
        # factors test significand rounding while the prefix is out of range.
        excursion = rng.choice([-1, 1]) * (exponent - 2)
        high, low = 2.0**excursion, 2.0**-excursion
        factors = [1 + rng.getrandbits(info.nmant) * 2.0**-info.nmant for _ in range(2)]
        values = np.array([high, -high, *factors, math.nan, low, low, 1.0], dtype=dtype)
        exact = expected_prefixes(operation, values)
        result = run(operation, values, container, nan_policy="omit")
        if not operation.startswith("cum"):
            result = [result]
            exact = exact[-1:]
        else:
            assert result.dtype == dtype
            assert np.isnan(result[4])
            result = result[~np.isnan(values)]
            exact = exact[1:]
        for actual, reference in zip(result, exact, strict=True):
            nearest = rounded(reference, dtype)
            if not math.isfinite(nearest) or nearest == 0:
                assert actual == nearest
            else:
                assert math.isfinite(actual) and actual != 0
                # Bound the pre-output accumulator error and destination rounding.
                error = abs(Fraction(float(actual)) - reference)
                relative = 2 * len(values) * power_of_two(-63) + power_of_two(-info.nmant)
                assert error <= abs(reference) * relative + min_subnormal / 2


@pytest.mark.parametrize("container", ["series", "frame", "whole"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_float32_sum_rounds_once_at_a_midpoint(container, sign):
    # The tiny term breaks a binary32 tie but disappears in a rounded binary64 sum.
    values = np.array([sign, sign * 2.0**-24, math.nan, sign * 2.0**-100], dtype=np.float32)
    assert_exact_case("sum", values, container)
    if container != "whole":
        assert_exact_case("cumsum", values, container)


@pytest.mark.parametrize("container", ["series", "frame", "whole"])
def test_float64_sum_preserves_subnormal_residuals_after_cancellation(container):
    high, tiny = 2.0**1023, math.ulp(0.0)
    values = np.array([high, high, -high, -high, tiny, -2 * tiny], dtype=np.float64)
    assert_exact_case("sum", values, container)
    if container != "whole":
        assert_exact_case("cumsum", values, container)


@pytest.mark.parametrize("dtype,exponent", DTYPES)
@pytest.mark.parametrize("container", ["series", "frame"])
def test_real_infinities_follow_ieee_rules(dtype, exponent, container):
    high, low = 2.0**exponent, 2.0**-exponent
    cases = [
        ("cumsum", [high, high, -math.inf, math.nan, math.inf, 1],
         [high, math.inf, -math.inf, math.nan, math.nan, math.nan]),
        ("cumprod", [-low, low, math.inf, math.nan, -0.0, 1],
         [-low, -0.0, -math.inf, math.nan, math.nan, math.nan]),
        ("cumprod", [high, high, -0.0, -2], [high, math.inf, -0.0, 0.0]),
    ]
    for operation, values, expected in cases:
        values = np.array(values, dtype=dtype)
        result = run(operation, values, container, cells=True)
        actual = result.to_numpy()
        assert result.notna().to_list() == [True] * len(values)
        np.testing.assert_array_equal(actual, expected)
        zeros = actual == 0
        np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(np.array(expected)[zeros]))
        total = run(operation.removeprefix("cum"), values, container)
        if math.isnan(expected[-1]):
            assert math.isnan(total)
        else:
            assert total == expected[-1] and math.copysign(1, total) == math.copysign(1, expected[-1])


@pytest.mark.parametrize("operation", ["prod", "cumprod"])
@pytest.mark.parametrize("edge", ["underflow", "overflow"])
def test_product_does_not_round_a_representable_boundary_result_out_of_range(operation, edge):
    # With a = 2**-26, the first two factors multiply to 1 ± 2**-78.
    # The last two factors scale that perturbation to an IEEE range midpoint.
    a = 2.0**-26
    if edge == "underflow":
        values = [1 + a, 1 - a + a * a, math.ulp(0.0), 0.5]
        expected = math.ulp(0.0)
    else:
        values = [1 - a, 1 + a + a * a,
                  math.ldexp(2**27 - 1, 485), math.ldexp(2**27 + 1, 485)]
        expected = float(np.finfo(np.float64).max)
    result = run(operation, np.array(values), "series")
    assert (result[-1] if operation == "cumprod" else result) == expected
