"""Row contract: Row.to_numpy() preserves typed cells in a heterogeneous row.
An index-label scalar under a DatetimeIndex is a typed volas.Timestamp.
The Row repr has no dtype line."""

import numpy as np
import pytest
from volas import DataFrame


def test_row_to_numpy_mixed_preserves_typed_cells():
    df = DataFrame({'close': [1.0, 2.0], 'sym': ['a', 'b']})
    arr = df.iloc[0].to_numpy()
    assert arr.dtype == object and arr.tolist() == [1.0, 'a']
    with pytest.raises(TypeError, match='cannot convert a string column to float64'):
        df.iloc[0].to_numpy(dtype='float64')


def test_row_to_numpy_all_numeric_works():
    df = DataFrame({'open': [1.0, 2.0], 'close': [3.0, 4.0], 'vol': [10, 20]})
    arr = df.iloc[0].to_numpy()
    assert np.asarray(arr).ravel().tolist() == [1.0, 3.0, 10.0]


def test_index_label_scalar_is_timestamp_on_datetime_index():
    # row.name / idxmax / idxmin return a volas.Timestamp (not a str)
    # under a DatetimeIndex, so .loc/.at round-trip is typed
    df = DataFrame({'close': [3.0, 1.0, 2.0],
                    't': np.array(['2021-01-01', '2021-01-02', '2021-01-03'],
                                  dtype='datetime64[ns]')}).set_index('t')
    assert type(df.iloc[1].name).__name__ == 'Timestamp'
    assert type(df['close'].idxmax()).__name__ == 'Timestamp'
    assert type(df['close'].idxmin()).__name__ == 'Timestamp'
