"""datetime.diff() must not return float64 nanoseconds
(datetime is a logical type, not f64; timedelta64 differences are unsupported). It
raises like datetime subtraction, as does str.diff(). Boolean diff uses
nullable XOR and numeric diff uses subtraction."""

import numpy as np
import pytest
from volas import DataFrame, NA


def _s(data, dtype=None):
    return DataFrame({'a': np.array(data, dtype=dtype) if dtype is not None else data})['a']


def test_datetime_diff_raises():
    with pytest.raises(Exception):
        _s(['2024-01-01', '2024-01-02', '2024-01-03'], 'datetime64[ns]').diff()


def test_str_diff_raises():
    with pytest.raises(Exception):
        _s(['a', 'b', 'c']).diff()


def test_bool_diff_is_nullable_xor():
    b = _s([True, False, NA])
    result = b.diff()
    assert result.dtype == "bool"
    np.testing.assert_array_equal(result.index, b.index)
    assert result.to_list() == [NA, True, NA]


def test_numeric_diff_unchanged():
    assert _s([1.0, 3.0, 6.0]).diff().to_list()[1:] == [2.0, 3.0]
    di = _s([1, 3, 6]).diff()
    assert di.dtype == 'int64' and di.to_list()[1:] == [2, 3]
