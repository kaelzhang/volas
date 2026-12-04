"""Series floor division (`//`) — pandas parity.

`int // int` stays integer and floors toward -inf; a present dividend paired with
a present zero divisor promotes the whole result to float (`inf` / `-inf` / `nan`).
Any float operand yields float, NA propagates, and `bool // bool` errors.
"""

import numpy as np
import pandas as pd
import pytest
from volas import NA, DataFrame


def _s(data, dtype=None):
    return DataFrame({'a': np.array(data, dtype=dtype) if dtype is not None else data})['a']


def test_floordiv_int_floor_parity():
    a, b = _s([5, 7, -5, 8]), _s([2, 2, 2, 3])
    r = a // b
    p = pd.Series([5, 7, -5, 8]) // pd.Series([2, 2, 2, 3])
    assert r.dtype == 'int64' and r.to_list() == p.tolist() == [2, 3, -3, 2]


def test_floordiv_zero_divisor_promotes_to_float():
    r = _s([1, -1, 0]) // _s([0, 0, 0])
    assert r.dtype == 'float64'
    v = r.to_list()
    assert v[0] == float('inf') and v[1] == float('-inf') and np.isnan(v[2])


def test_floordiv_partial_zero_divisor_promotes_whole_column():
    # one present zero divisor -> the entire result is float (pandas behaviour)
    r = _s([1, 4]) // _s([0, 2])
    assert r.dtype == 'float64'
    v = r.to_list()
    assert v[0] == float('inf') and v[1] == 2.0


def test_floordiv_float():
    a, b = _s([5.0, 7.0, -5.0]), _s([2.0, 2.0, 2.0])
    assert (a // b).dtype == 'float64' and (a // b).to_list() == [2.0, 3.0, -3.0]


def test_floordiv_mixed_int_float_is_float():
    assert (_s([5, 7]) // _s([2.0, 2.0])).dtype == 'float64'
    assert (_s([5, 7]) // _s([2.0, 2.0])).to_list() == [2.0, 3.0]


def test_floordiv_scalar_and_reflected():
    assert (_s([5, 7, -5]) // 2).to_list() == [2, 3, -3]
    assert (10 // _s([3, 4, -5])).to_list() == [3, 2, -2]   # __rfloordiv__


def test_floordiv_i32_keeps_i32():
    r = _s([7, 8], np.int32) // _s([2, 3], np.int32)
    assert r.dtype == 'int32' and r.to_list() == [3, 2]


def test_floordiv_na_propagates_keeping_int():
    r = _s([10, None, 30]) // _s([3, 3, None])
    assert r.dtype == 'int64' and r.isna().to_list() == [False, True, True]
    assert r.to_list()[0] == 3


@pytest.mark.parametrize(
    'dividends, dividend_dtype, divisors, divisor_dtype, dtype, quotient',
    [
        pytest.param([0, 10], None, [0, 3], None, 'int64', 3, id='int64'),
        pytest.param([0, 4], np.int32, [0, 2], np.int32, 'int32', 2, id='int32'),
        pytest.param([0, 4], np.int32, [False, True], None, 'int32', 4, id='int32-bool'),
        pytest.param([False, True], None, [0, 1], None, 'int64', 1, id='bool-int64'),
    ],
)
def test_floordiv_zero_with_missing_dividend_keeps_dtype(dividends, dividend_dtype, divisors, divisor_dtype, dtype, quotient):
    dividend = _s(dividends, dividend_dtype)
    dividend[0] = None
    result = dividend // _s(divisors, divisor_dtype)
    assert result.dtype == dtype
    assert result.to_list() == [NA, quotient]


@pytest.mark.parametrize(
    'dtype, zero, expected_dtype',
    [
        pytest.param(np.int64, 0, 'int64', id='int64-python-int'),
        pytest.param(np.int32, 0, 'int64', id='int32-python-int'),
        pytest.param(np.int32, np.int32(0), 'int32', id='int32-numpy-int32'),
    ],
)
def test_floordiv_all_missing_slice_by_scalar_zero_keeps_integer_supertype(dtype, zero, expected_dtype):
    dividend = _s([1, 0], dtype)
    dividend[1] = None
    result = dividend.iloc[1:2] // zero
    assert result.dtype == expected_dtype
    assert result.to_list() == [NA]


@pytest.mark.parametrize(
    'dividends, divisors, expected',
    [
        pytest.param([None, 2**53 + 1], [0, 2], [NA, 2**52], id='missing-first'),
        pytest.param([2**53 + 1, None], [2, 0], [2**52, NA], id='missing-last'),
    ],
)
def test_floordiv_keeps_large_dividend_exact_beside_missing_zero_pair(dividends, divisors, expected):
    result = _s(dividends) // _s(divisors)
    pandas_result = pd.Series(dividends, dtype='Int64') // pd.Series(divisors, dtype='Int64')
    assert result.dtype == 'int64' and pandas_result.dtype == pd.Int64Dtype()
    assert result.to_list() == [NA if value is pd.NA else value for value in pandas_result] == expected


def test_reflected_floordiv_missing_scalar_ignores_zero_and_large_divisors():
    result = NA // _s([0, 2**53 + 1])
    assert result.dtype == 'int64'
    assert result.to_list() == [NA, NA]


def test_floordiv_bool_bool_errors():
    with pytest.raises(Exception):
        _ = _s([True, False]) // _s([True, True])
