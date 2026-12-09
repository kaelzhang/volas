"""Common dtype selection, explicit dtype overrides, and float32 NumPy export."""

import numpy as np
import pytest
from volas import NA, DataFrame


def test_heterogeneous_numeric_frame_is_object_matrix():
    df = DataFrame({'a': [1.0, 2.0], 'b': np.array([10, 20], dtype=np.int64)})
    arr = df.to_numpy()
    assert arr.dtype == object and arr.shape == (2, 2)
    assert arr.tolist() == [[1.0, 10], [2.0, 20]]
    assert type(arr[0, 0]) is float and type(arr[0, 1]) is int
    assert df.to_numpy(dtype='float64').dtype == np.float64


def test_mixed_frame_is_object_array_lossless():
    df = DataFrame({'a': [1.0, 2.0], 's': ['x', 'y']})
    arr = df.to_numpy()
    assert arr.dtype == object
    assert arr[1, 1] == 'y'          # string preserved, not NaN


def test_dtype_float32_export():
    df = DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})
    arr = df.to_numpy(dtype='float32')
    assert arr.dtype == np.float32


def test_dtype_float_over_string_raises():
    df = DataFrame({'a': [1.0], 's': ['x']})
    with pytest.raises(Exception):
        df.to_numpy(dtype='float64')


def test_series_to_numpy_dtype_and_array_protocol():
    s = DataFrame({'a': [1.0, 2.0, 3.0]})['a']
    assert s.to_numpy(dtype='float32').dtype == np.float32
    assert np.asarray(s, dtype=np.int64).dtype == np.int64   # __array__ honors dtype


@pytest.mark.parametrize(('data', 'dtype'), [
    ({'a': [1, None], 'b': [3., 4.]}, None),
    ({'a': [1, None], 'b': [3., 4.]}, np.float32),
    ({'a': [1, 2], 'b': ['x', 'y']}, np.dtype('object')),
    ({}, None),
])
def test_dataframe_array_protocol_matches_to_numpy(data, dtype):
    frame = DataFrame(data)
    if dtype is None and data and data['a'][1] is None:
        with pytest.raises(TypeError, match='missing values'):
            frame.to_numpy()
        with pytest.raises(TypeError, match='missing values'):
            np.asarray(frame)
        with pytest.raises(TypeError, match='missing values'):
            np.array(frame, copy=True)
        dtype = np.dtype('object')
    expected = frame.to_numpy(dtype=None if dtype is None else str(np.dtype(dtype)))
    actual = np.asarray(frame, dtype=dtype)
    assert actual.ndim == 2 and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    copied = np.array(frame, dtype=dtype, copy=True)
    np.testing.assert_array_equal(copied, expected)
    assert not np.shares_memory(actual, copied)


def test_dataframe_array_protocol_refuses_zero_copy_like_series():
    frame = DataFrame({'a': [1, 2]})
    with pytest.raises(ValueError, match='use __dlpack__ / to_arrow') as series_error:
        np.array(frame['a'], copy=False)
    with pytest.raises(ValueError) as frame_error:
        np.array(frame, copy=False)
    assert str(frame_error.value) == str(series_error.value)


def test_dataframe_to_numpy_int_bool_na_is_nan():
    # Explicit floating export must honor the validity bitmap in 2-D and 1-D.
    df = DataFrame({'i': [1, None, 3], 'b': [True, None, False]})
    with pytest.raises(TypeError, match='missing values'):
        df.to_numpy()
    assert all(cell is NA for cell in df.to_numpy(dtype='object')[1])
    arr = df.to_numpy(dtype='float64')
    assert arr.dtype == np.float64
    assert arr[0].tolist() == [1.0, 1.0]
    assert np.isnan(arr[1]).all()                       # NA row -> [nan, nan], not [0, 0]
    assert arr[2, 0] == 3.0 and arr[2, 1] == 0.0        # b[2] is False -> a real 0.0, not NA
    # parity with the (already-correct) 1-D Series export
    assert np.isnan(df['i'].to_numpy(dtype='float64')[1]) and np.isnan(df['b'].to_numpy(dtype='float64')[1])


def test_dataframe_to_numpy_dtype_arg_keeps_na_as_nan():
    df = DataFrame({'i': [1, None, 3]})
    arr = df.to_numpy(dtype='float32')
    assert arr.dtype == np.float32 and np.isnan(arr[1, 0])


def test_row_to_numpy_int_bool_na_is_nan():
    df = DataFrame({'i': [1, None, 3], 'b': [True, None, False]})
    with pytest.raises(TypeError, match='missing values'):
        df.iloc[1].to_numpy()
    assert all(cell is NA for cell in df.iloc[1].to_numpy(dtype='object'))
    row = df.iloc[1].to_numpy(dtype='float64')
    assert np.isnan(row).all()                          # [nan, nan], not [0, 0]
    # a present row is unaffected
    assert df.iloc[0].to_numpy(dtype='float64').tolist() == [1.0, 1.0]
    present = df.iloc[0].to_numpy()
    assert present.dtype == object and present[0] == 1 and present[1] is True
