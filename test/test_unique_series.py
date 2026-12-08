"""Series.unique() returns a Series that preserves the
dtype and volas.NA — NOT a numpy array that collapses nullable int/bool to
float64+NaN. Distinct values, one NA slot, in order of first appearance."""

import numpy as np
import volas
from volas import DataFrame

NA = volas.NA


def _s(data, dtype=None):
    return DataFrame({'a': np.array(data, dtype=dtype) if dtype is not None else data})['a']


def test_unique_returns_series():
    u = _s([3, 1, 3, 1, 2]).unique()
    assert type(u).__name__ == 'Series'
    assert u.to_list() == [3, 1, 2] and u.dtype == 'int64'


def test_unique_nullable_int_preserves_dtype_and_na():
    u = _s([3, None, 1, 3, None]).unique()
    assert u.dtype == 'int64'                      # NOT float64
    assert u.to_list() == [3, NA, 1]               # one NA slot, appearance order
    assert u.isna().to_list() == [False, True, False]


def test_unique_nullable_bool_preserves_dtype():
    u = DataFrame({'a': [True, None, False, True]})['a'].unique()
    assert u.dtype == 'bool'
    assert u.to_list() == [True, NA, False]


def test_unique_str_preserves_dtype():
    u = _s(['b', 'a', 'b', None, 'c']).unique()
    assert u.dtype == 'str'
    assert u.to_list() == ['b', 'a', NA, 'c']


def test_unique_float_keeps_nan_separate_from_na():
    payloads = np.array([0x7FF8000000000001, 0x7FF8000000000002], dtype=np.uint64)
    nan1, nan2 = payloads.view(np.float64)
    u = _s([2.0, nan1, 2.0, 1.0, NA, nan2]).unique()
    assert u.dtype == 'float64' and u.to_list()[0] == 2.0
    assert len(u) == 4 and u.iloc[2] == 1.0 and u.iloc[3] is NA
    assert u.isna().to_list() == [False, False, False, True]
    assert u.isnan().to_list() == [False, True, False, False]
    assert u.to_numpy().view(np.uint64)[1] == payloads[0]


def test_signed_zeros_are_one_value_in_every_value_matching_method():
    # 0.0 == -0.0 numerically (pandas parity), whatever their bit patterns
    s = _s([0.0, -0.0, 1.0])
    assert s.duplicated().to_list() == [False, True, False]
    assert s.drop_duplicates().to_list() == [0.0, 1.0]
    assert s.mode().to_list() == [0.0]
    assert s.isin([-0.0]).to_list() == [True, True, False]
    assert s.replace(0.0, 9.0).to_list() == [9.0, 9.0, 1.0]
    assert s.nunique() == 2
