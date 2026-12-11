"""Regression tests for Python/IO correctness edge cases."""
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import volas
from volas import DataFrame, NA, errors


def test_fill_into_snapshots_mutable_columns_list_before_na_value_callback():
    df = DataFrame({'a': [1.0, None], 's': ['x', 'y']})

    cols_swap = ['a']

    class SwapColumn:
        def __float__(self):
            cols_swap[0] = 's'
            return 0.0

    out = np.empty((2, 1), dtype='float64')
    df.fill_into(out, columns=cols_swap, na_value=SwapColumn())
    assert out.ravel().tolist() == [1.0, 0.0]

    cols_grow = ['a']

    class GrowColumns:
        def __float__(self):
            cols_grow.append('a')
            return -1.0

    out2 = np.empty((2, 1), dtype='float64')
    df.fill_into(out2, columns=cols_grow, na_value=GrowColumns())
    assert out2.ravel().tolist() == [1.0, -1.0]


@pytest.mark.parametrize('dtype', ['datetime64[ns]', 'datetime64[s]', 'timedelta64[ns]'])
def test_series_utf8_export_to_temporal_target_raises_dtype_error(dtype):
    frame = DataFrame({'s': ['2024-01-01', '9999-01-01']})
    with pytest.raises(errors.DTypeError) as ei:
        frame['s'].to_numpy(dtype=dtype)
    assert isinstance(ei.value, TypeError)


def test_exec_utf8_export_to_temporal_target_raises_dtype_error():
    frame = DataFrame({'s': ['2024-01-01']})
    with pytest.raises(errors.DTypeError) as ei:
        frame.exec('s', dtype='datetime64[ns]')
    assert isinstance(ei.value, TypeError)


def test_to_numpy_and_fill_into_validate_na_value_without_missing_cells():
    frame = DataFrame({'x': [1.0, 2.0]})
    with pytest.raises(errors.DTypeError) as ei:
        frame['x'].to_numpy(dtype='float64', na_value='bad')
    assert isinstance(ei.value, TypeError)
    with pytest.raises(errors.DTypeError) as ei:
        frame['x'].to_numpy(dtype='float32', na_value='bad')
    assert isinstance(ei.value, TypeError)
    out = np.empty((2, 1), dtype='float64')
    with pytest.raises(errors.DTypeError) as ei:
        frame.fill_into(out, na_value='bad')
    assert isinstance(ei.value, TypeError)


@pytest.mark.parametrize('nat', [np.datetime64('NaT'), pd.NaT])
def test_cell_write_rejects_nat_on_non_datetime_columns(nat):
    df = DataFrame({'x': [1, 2], 'f': [1.0, 2.0], 'b': [True, False], 's': ['a', 'b']})
    for col_idx, name in enumerate(['x', 'f', 'b', 's']):
        with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
            df.iat[0, col_idx] = nat
        with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
            df.at[0, name] = nat
        with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
            df.loc[0, name] = nat
        with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
            df[name][0] = nat


@pytest.mark.parametrize('nat', [np.datetime64('NaT'), pd.NaT])
def test_fillna_fill_nan_where_mask_reject_nat_on_non_datetime_columns(nat):
    df = DataFrame({'x': [1, None], 'f': [1.0, float('nan')], 's': ['a', None]})
    cond = DataFrame({'c': [True, False]})['c']
    with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
        df['x'].fillna(nat)
    with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
        df['f'].fill_nan(nat)
    with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
        df['x'].where(cond, nat)
    with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
        df['x'].mask(cond, nat)
    with pytest.raises(errors.DTypeError, match='a datetime scalar requires a datetime column'):
        df['s'].fillna(nat)

    dt_df = DataFrame({'t': [volas.Timestamp('2024-01-01', tz='UTC'), None]})
    assert dt_df['t'].fillna(nat).to_list() == [volas.Timestamp('2024-01-01', tz='UTC'), NA]


@pytest.mark.parametrize('nat', [np.datetime64('NaT'), pd.NaT])
def test_replace_nat_does_not_match_na_in_non_datetime_columns(nat):
    stamp = volas.Timestamp('2024-01-01', tz='UTC')
    df_int = DataFrame({'x': [1, NA]})
    assert df_int['x'].replace(nat, 99).to_list() == [1, NA]
    assert df_int.replace(nat, 99)['x'].to_list() == [1, NA]

    df_mixed = DataFrame({'x': [1, NA], 't': [stamp, NA]})
    replaced = df_mixed.replace(nat, stamp)
    assert replaced['x'].to_list() == [1, NA]
    assert replaced['t'].to_list() == [stamp, stamp]


def test_pandas_string_dtype_with_nan_na_value_imports_distinct_nan_instances():
    dtype = pd.StringDtype(storage='python', na_value=float('nan'))
    s = pd.Series(['a', float('nan')], dtype=dtype)
    s.array._ndarray[1] = float('nan')
    assert s.array._ndarray[1] is not dtype.na_value
    frame = DataFrame({'s': s})
    assert frame['s'].to_list() == ['a', NA]

    class StringSubSeries(pd.Series):
        pass

    sub = StringSubSeries(['b', float('nan')], dtype=dtype)
    sub.array._ndarray[1] = float('nan')
    assert sub.array._ndarray[1] is not dtype.na_value
    frame_sub = DataFrame({'s': sub})
    assert frame_sub['s'].to_list() == ['b', NA]


def test_zero_dim_object_int_bitwise_preserves_int32_width():
    s = DataFrame({'a': np.array([1, 2], dtype=np.int32)})['a']
    res = s & np.array(1, dtype=object)
    assert res.dtype == 'int32'
    assert res.to_list() == [1, 0]


def test_pickle_time_frame_omits_obsolete_refold_next_field():
    idx = np.array([0, 60], dtype='datetime64[s]')
    df = DataFrame({'close': [1.0, 2.0]}, index=idx, time_frame='1m')
    _, (state,) = df.__reduce_ex__(pickle.HIGHEST_PROTOCOL)
    assert 'refold_next' not in state['time_frame']
    restored = pickle.loads(pickle.dumps(df))
    assert restored.equals(df)

    import volas_rs

    state['time_frame']['refold_next'] = False
    with pytest.raises(ValueError, match='invalid time frame record fields'):
        volas_rs._unpickle(state)


def test_numpy_string_dtype_export_rejects_non_str_na_value_except_na_object():
    s = DataFrame({'s': ['a', None]})['s']
    with pytest.raises(errors.DTypeError) as ei:
        s.to_numpy(dtype='T', na_value=123)
    assert isinstance(ei.value, TypeError)

    arr = s.to_numpy(dtype='T', na_value='missing')
    assert arr.tolist() == ['a', 'missing']


def test_arrow_column_plan_rejects_incompatible_index_before_reading_other_columns():
    class ExplodingArrayLike:
        dtype = np.dtype('float64')
        ndim = 1

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            raise AssertionError('column must not be materialized before index dtype check')

    with pytest.raises(errors.DTypeError):
        DataFrame({'a': ExplodingArrayLike()}, index=pa.array([1.5, 2.5], type=pa.float64()))
