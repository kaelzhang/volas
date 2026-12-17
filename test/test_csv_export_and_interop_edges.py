"""Array export, Arrow and pandas import, and frame validation edge cases."""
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
    assert state['version'] == 9
    assert set(state) == {'format', 'version', 'type', 'index', 'columns', 'continuation'}
    assert isinstance(state['continuation'], bytes)
    restored = pickle.loads(pickle.dumps(df))
    assert restored.equals(df)

    import volas_rs

    with pytest.raises(ValueError, match='invalid record fields'):
        volas_rs._unpickle({**state, 'refold_next': False})
    with pytest.raises(ValueError, match='invalid record fields'):
        volas_rs._unpickle({**state, 'time_frame': {'refold_next': False}})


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


def _mutating_dt_list(delta):
    import datetime as dt

    ts0 = volas.Timestamp('2024-01-01', tz='UTC')
    ts1 = volas.Timestamp('2024-01-02', tz='UTC')
    data = [ts0]

    class MutTz(dt.tzinfo):
        def utcoffset(self, d):
            data.extend([ts0] * delta)
            return dt.timedelta(0)

        def dst(self, d):
            return dt.timedelta(0)

        def tzname(self, d):
            return 'UTC'

    data.append(dt.datetime(2024, 1, 2, tzinfo=MutTz()))
    return data, [ts0, ts1, volas.Timestamp('2024-01-03', tz='UTC')]


def _mutating_list(prefix, delta):
    data = list(prefix)

    class Mutator:
        def __index__(self):
            if delta > 0:
                data.extend([0] * delta)
            else:
                del data[delta:]
            return 1

    data.append(Mutator())
    return data


@pytest.mark.parametrize(
    'entry',
    [
        'dataframe_column_grow',
        'dataframe_column_none_append',
        'dataframe_column_shrink',
        'dataframe_index_grow',
        'to_datetime_grow',
        'series_isin_grow',
        'frame_isin_grow',
        'frame_setitem_grow',
        'frame_iloc_setitem_grow',
        'frame_iloc_rows_grow',
        'series_iloc_rows_grow',
        'frame_loc_rows_grow',
        'series_loc_rows_grow',
        'frame_drop_grow',
        'dataframe_dt_index_zone_grow',
    ],
)
def test_mutating_list_during_callback_is_rejected(entry):
    df = DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    s = df['a']

    if entry == 'dataframe_column_grow':
        data = _mutating_list([1], 100)
        with pytest.raises(ValueError, match='changed from 2 to 102 rows'):
            DataFrame({'a': data})
    elif entry == 'dataframe_column_none_append':
        data = _mutating_list([None], 1)
        with pytest.raises(ValueError, match='changed from 2 to 3 rows'):
            DataFrame({'a': data})
    elif entry == 'dataframe_column_shrink':
        data = _mutating_list([1], -1)
        with pytest.raises(ValueError, match='changed from 2 to 1 rows'):
            DataFrame({'a': data})
    elif entry == 'dataframe_index_grow':
        data = _mutating_list([0], 5)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            DataFrame({'a': [10, 20]}, index=data)
    elif entry == 'to_datetime_grow':
        data = _mutating_list([0], 5)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            volas.to_datetime(data, unit='s')
    elif entry == 'series_isin_grow':
        data = _mutating_list([1], 5)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            s.isin(data)
    elif entry == 'frame_isin_grow':
        data = _mutating_list([1], 5)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            df.isin(data)
    elif entry == 'frame_setitem_grow':
        data = _mutating_list([1, 2], 5)
        with pytest.raises(ValueError, match='changed from 3 to 8 rows'):
            df['c'] = data
    elif entry == 'frame_iloc_setitem_grow':
        data = _mutating_list([1, 2], 5)
        with pytest.raises(ValueError, match='changed from 3 to 8 rows'):
            df.iloc[:, 0] = data
    elif entry == 'frame_iloc_rows_grow':
        data = _mutating_list([0], 5)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            _ = df.iloc[data]
    elif entry == 'series_iloc_rows_grow':
        data = _mutating_list([0], 5)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            _ = s.iloc[data]
    elif entry == 'frame_loc_rows_grow':
        data, idx = _mutating_dt_list(5)
        dt_df = DataFrame({'a': [1, 2, 3]}, index=idx)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            _ = dt_df.loc[data]
    elif entry == 'series_loc_rows_grow':
        data, idx = _mutating_dt_list(5)
        dt_s = DataFrame({'a': [1, 2, 3]}, index=idx)['a']
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            _ = dt_s.loc[data]
    elif entry == 'frame_drop_grow':
        data, idx = _mutating_dt_list(5)
        dt_df = DataFrame({'a': [1, 2, 3]}, index=idx)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            dt_df.drop(data)
    elif entry == 'dataframe_dt_index_zone_grow':
        data, _ = _mutating_dt_list(5)
        with pytest.raises(ValueError, match='changed from 2 to 7 rows'):
            DataFrame({'a': [10, 20]}, index=data)


def test_from_pandas_sparse_array_nan_fill_value_honours_nan_to_na_false():
    pdf = pd.DataFrame({'a': pd.arrays.SparseArray([1.0, np.nan, 2.0], fill_value=np.nan)})

    preserved = DataFrame.from_pandas(pdf, nan_to_na=False)
    assert preserved['a'].isna().to_list() == [False, False, False]
    assert preserved['a'].isnan().to_list() == [False, True, False]

    default = DataFrame.from_pandas(pdf)
    assert default['a'].isna().to_list() == [False, True, False]
    assert default['a'].isnan().to_list() == [False, False, False]

    explicit_na = DataFrame.from_pandas(pdf, nan_to_na=True)
    assert explicit_na['a'].isna().to_list() == [False, True, False]

    pdf_f32 = pd.DataFrame(
        {'a': pd.arrays.SparseArray(np.array([1.0, np.nan, 2.0], dtype=np.float32), fill_value=np.float32('nan'))}
    )
    preserved_f32 = DataFrame.from_pandas(pdf_f32, nan_to_na=False)
    assert preserved_f32['a'].isna().to_list() == [False, False, False]
    assert preserved_f32['a'].isnan().to_list() == [False, True, False]


@pytest.mark.parametrize(
    'case,expected',
    [
        ('series_fillna_holeless_bad_str', 'dtype_error'),
        ('series_fillna_limit_zero_bad_str', 'dtype_error'),
        ('frame_fillna_holeless_skips_lazy', 'unchanged'),
        ('frame_fill_nan_zero_nans_bad_str', 'dtype_error'),
        ('frame_fill_nan_zero_nans_timestamp', 'dtype_error'),
        ('frame_fill_nan_mixed_valid_float', 'unchanged'),
        ('frame_fill_nan_str_only_str_fill', 'unchanged'),
        ('series_where_unused_other_lazy', 'unchanged'),
        ('series_mask_unused_other_lazy', 'unchanged'),
        ('frame_where_unused_other_lazy', 'unchanged'),
        ('frame_assign_zero_cols_iloc_bad_obj', 'dtype_error'),
        ('frame_assign_zero_cols_loc_bad_obj', 'dtype_error'),
    ],
)
def test_validation_before_short_circuit_matrix(case, expected):
    stamp = volas.Timestamp('2024-01-01', tz='UTC')
    df_int = DataFrame({'a': [1, 2, 3]})
    df_int_na = DataFrame({'a': [1, None, 3]})
    df_flt = DataFrame({'x': [1.0, 2.0]})
    df_mix = DataFrame({'x': [1.0, 2.0], 's': ['a', 'b']})
    df_str = DataFrame({'s': ['a', 'b']})

    def run():
        if case == 'series_fillna_holeless_bad_str':
            return df_int['a'].fillna('bad')
        if case == 'series_fillna_limit_zero_bad_str':
            return df_int_na['a'].fillna('bad', limit=0)
        if case == 'frame_fillna_holeless_skips_lazy':
            return df_str.fillna(0)
        if case == 'frame_fill_nan_zero_nans_bad_str':
            return df_flt.fill_nan('bad')
        if case == 'frame_fill_nan_zero_nans_timestamp':
            return df_flt.fill_nan(stamp)
        if case == 'frame_fill_nan_mixed_valid_float':
            return df_mix.fill_nan(0.0)
        if case == 'frame_fill_nan_str_only_str_fill':
            return df_str.fill_nan('x')
        if case == 'series_where_unused_other_lazy':
            return df_int['a'].where(df_int['a'] > 0, 'bad')
        if case == 'series_mask_unused_other_lazy':
            return df_int['a'].mask(df_int['a'] < 0, 'bad')
        if case == 'frame_where_unused_other_lazy':
            return df_int.where(DataFrame({'a': [True, True, True]}), 'bad')
        if case == 'frame_assign_zero_cols_iloc_bad_obj':
            target = DataFrame({'a': [1, 2], 'b': [3, 4]})
            target.iloc[:, [False, False]] = object()
            return target
        if case == 'frame_assign_zero_cols_loc_bad_obj':
            target = DataFrame({'a': [1, 2], 'b': [3, 4]})
            target.loc[:, [False, False]] = object()
            return target
        raise AssertionError(case)

    if expected == 'dtype_error':
        with pytest.raises(errors.DTypeError) as ei:
            run()
        assert isinstance(ei.value, TypeError)
    else:
        assert run() is not None


@pytest.mark.parametrize('wide_int', [2**63 + 1, 2**2000])
def test_fillna_wide_int_on_non_numeric_columns_raises_dtype_error(wide_int):
    df = DataFrame({
        's': ['a', None],
        't': [volas.Timestamp('2024-01-01', tz='UTC'), None],
        'b': [True, None],
    })
    for col in ('s', 't', 'b'):
        with pytest.raises(errors.DTypeError) as ei:
            df[col].fillna(wide_int)
        assert isinstance(ei.value, TypeError)


def test_assign_zero_columns_still_checks_freshness():
    df = DataFrame({'close': [1.0, 2.0]}, window=2, max_lookback=['ema:2'])
    _ = df['ema:2']
    df.append(DataFrame({'close': [3.0]}))
    with pytest.raises(ValueError, match='stale computed'):
        df.iloc[:, [False, False]] = 1

    target = DataFrame({'a': [1, 2], 'b': [3, 4]})
    target.iloc[:, [False, False]] = 1
    assert target['a'].to_list() == [1, 2]


def test_csv_write_positions_and_names_coexist_with_the_visible_view(host_cap_library, tmp_path):
    import os

    from test.host_cap import run_capped

    path = tmp_path / "out.csv"
    status, _, errors, _, killed = run_capped(f"""
        import numpy as np
        import pytest
        from pathlib import Path

        frame = volas.DataFrame({{"close": np.arange(8000, dtype=np.float64)}},
                                window=4079, max_lookback=3921)
        names = ["close"] * 1800
        positions_bytes = 1800 * np.dtype(np.intp).itemsize
        name_bytes = 1800 * (3 * np.dtype(np.intp).itemsize + len("close"))
        assert name_bytes + positions_bytes < cap < name_bytes + positions_bytes + 4079 * 8
        path = Path({str(path)!r})
        path.write_bytes(b"unchanged")
        for dest in (None, path):
            with pytest.raises(MemoryError, match="CSV column positions"):
                frame.to_csv(dest, columns=names)
        assert path.read_bytes() == b"unchanged"
        control = volas.DataFrame({{"close": [2.5, 7.5], "flag": [True, None]}}, index=[11, 29])
        expected = b",flag,close\\n11,True,2.5\\n29,missing,7.5\\n"
        assert control.to_csv(columns=["flag", "close"], na_rep="missing").encode() == expected
        assert control.to_csv(path, columns=["flag", "close"], na_rep="missing") is None
        assert path.read_bytes() == expected
    """, host_cap_library, pages=98_304 // os.sysconf("SC_PAGE_SIZE"))
    assert status == 0 and not killed, errors


def test_csv_path_requires_writer_workspace_before_touching_destination(host_cap_library, tmp_path):
    import os
    from test.host_cap import run_capped

    page = os.sysconf("SC_PAGE_SIZE")
    # The writer requests 8192 bytes on every platform. A bounded frame keeps
    # its visible labels live, letting either host page size exercise refusal.
    path = tmp_path / "existing.csv"
    path.write_bytes(b"before")
    missing = tmp_path / "missing.csv"
    invalid = path / "child.csv"
    script = f"""
        import numpy as np
        import pytest
        from pathlib import Path
        labels = np.arange(cap // 8 - 512, dtype=np.int64).view("datetime64[ns]")
        frame = volas.DataFrame({{}})
        if cap >= 8192:
            frame = volas.DataFrame({{}}, index=np.concatenate((labels, labels[-1:] + np.timedelta64(1, "ns"))),
                                    window=len(labels), max_lookback=1)
        existing, absent, invalid = map(Path, {[str(path), str(missing), str(invalid)]!r})
        for target in (existing, absent, invalid):
            with pytest.raises(MemoryError, match="CSV writer buffer"):
                frame.to_csv(target)
        assert existing.read_bytes() == b"before"
        assert not absent.exists()
    """
    status, _, stderr, _, killed = run_capped(script, host_cap_library, pages=1)
    assert status == 0 and not killed, stderr
    assert path.read_bytes() == b"before"
    status, _, stderr, _, killed = run_capped(f"""
        import pytest
        with pytest.raises(OSError):
            volas.DataFrame({{}}).to_csv({str(invalid)!r})
    """, host_cap_library, pages=max(1, 16384 // page))
    assert status == 0 and not killed, stderr
