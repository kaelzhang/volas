"""Explicit float64 / datetime64[ns] exports: one typed pass, one missing rule.

A missing instant (NaT) is NaN as a float, and a float that names no instant
(NaN, +inf, -inf) is NaT: for Frame, Series and exec alike, and for every float
or temporal target, native or not.
"""
import math
import tracemalloc

import numpy as np
import pytest

from volas import DataFrame

NAT = -(2**63)
FLOATS = [0.0, 1.0, -1.0, 1.5, -1.5, 0.4, -0.4, np.nan, np.inf, -np.inf, 1e18, 9.2233720368547748e18,
          2.0**63, 1e19, 1e30, -(2.0**63), -9.2233720368547748e18, -1e19, -1e30, 2.0**53 + 2, -0.0, 5e-324]
INSTANTS = [0, 1, -1, 2**53 + 1, 2**62 + 1, NAT, -(2**63) + 1, 2**63 - 1]


def _column(kind):
    """A one-column frame of `kind`, with which of its cells are missing."""
    if kind in ('float64', 'float32'):
        values = np.array(FLOATS, dtype=kind)
        return DataFrame({'x': values}), np.isnan(values)
    if kind == 'datetime':
        values = np.array(INSTANTS, dtype='int64')
        return DataFrame({'x': values.view('M8[ns]')}), values == NAT
    if kind == 'int64':
        return DataFrame({'x': np.array([0, 1, -1, 2**53 + 1, 2**63 - 1, NAT], dtype='int64')}), np.zeros(6, bool)
    if kind == 'int32':
        return DataFrame({'x': np.array([0, 1, -1, 2**31 - 1, -(2**31)], dtype='int32')}), np.zeros(5, bool)
    if kind == 'bool':
        return DataFrame({'x': np.array([True, False, True])}), np.zeros(3, bool)
    if kind == 'int64-na':
        return DataFrame({'x': [1, None, 2**53 + 1, None]}), np.array([False, True, False, True])
    if kind == 'int32-na':
        frame = DataFrame({'x': np.array([7, 0, -3, 0], dtype='int32')})
        frame['x'] = frame['x'].where(frame['x'] != 0)
        assert frame['x'].dtype == 'int32'
        return frame, np.array([False, True, False, True])
    assert kind == 'bool-na'
    return DataFrame({'x': [True, None, False]}), np.array([False, True, False])


KINDS = ['float64', 'float32', 'datetime', 'int64', 'int32', 'bool', 'int64-na', 'int32-na', 'bool-na']


def _cells(frame):
    """The present cells as Python numbers (missing slots hold a placeholder)."""
    return [0 if cell is None or cell != cell or type(cell).__name__ == 'NAType' else cell
            for cell in frame['x'].to_numpy(dtype='object', na_value=None).tolist()]


def _instant_of(value):
    """The owner's rule for a float cell: truncate, hold at the int64 bounds, else NaT."""
    if not math.isfinite(value):
        return NAT
    return max(min(math.trunc(value), 2**63 - 1), NAT)


def _expected(kind, frame, missing, target, fill):
    source = kind.split('-')[0]
    if source in ('float64', 'float32'):
        raw = np.array(FLOATS, dtype=source)
        if target == 'float64':
            out = raw.astype('float64')
        else:
            out = np.array([_instant_of(float(v)) for v in raw], dtype='int64').view('M8[ns]')
    elif source == 'datetime':
        raw = np.array(INSTANTS, dtype='int64')
        if target == 'float64':
            out = np.array([np.nan if v == NAT else float(v) for v in INSTANTS], dtype='float64')
        else:
            out = raw.view('M8[ns]').copy()
    else:
        cells = [int(v) for v in _cells(frame)]
        if target == 'float64':
            out = np.array([np.nan if gone else float(v) for v, gone in zip(cells, missing)], dtype='float64')
        else:
            out = np.array([NAT if gone else v for v, gone in zip(cells, missing)], dtype='int64').view('M8[ns]')
    if fill is not None:
        out[missing] = fill
    return out


def _export(frame, entry, **kwargs):
    if entry == 'frame':
        return frame.to_numpy(**kwargs)
    if entry == 'series':
        return frame['x'].to_numpy(**kwargs)
    return frame.exec('x', **kwargs)


def _same_bits(got, expected):
    assert got.dtype == expected.dtype and got.shape == expected.shape
    if got.dtype.kind == 'f':
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))
    else:
        np.testing.assert_array_equal(got.view('int64'), expected.view('int64'))


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('target', ['float64', 'datetime64[ns]'])
@pytest.mark.parametrize('fill', [None, 3], ids=['default', 'fill'])
def test_native_target_cells_follow_the_owner_rule(entry, kind, target, fill):
    frame, missing = _column(kind)
    kwargs = {'dtype': target} if fill is None else {'dtype': target, 'na_value': fill}
    if kind == 'bool-na' and target == 'datetime64[ns]' and fill is None:
        with pytest.raises(ValueError, match='cannot export a bool column with missing values'):
            _export(frame, entry, **kwargs)
        return
    got = _export(frame, entry, **kwargs)
    expected = _expected(kind, frame, missing, target, fill)
    _same_bits(got, expected.reshape(-1, 1) if entry == 'frame' else expected)
    assert got.flags.writeable and got.flags.c_contiguous and got.flags.owndata


@pytest.mark.parametrize('spelling, native', [('f8', 'float64'), ('<f8', 'float64'), ('d', 'float64'), ('double', 'float64'),
                                              ('M8[ns]', 'datetime64[ns]'), ('<M8[ns]', 'datetime64[ns]')])
@pytest.mark.parametrize('kind', ['float64', 'datetime'])
def test_native_target_is_decided_by_the_descriptor_not_its_spelling(spelling, native, kind):
    frame, _ = _column(kind)
    for entry in ('frame', 'series'):
        _same_bits(_export(frame, entry, dtype=spelling), _export(frame, entry, dtype=native))


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('target', ['float64', 'float32', '>f8', 'complex128'])
def test_missing_instant_is_nan_in_every_float_target(entry, target):
    stamps = np.array(['2024-01-01', 'NaT', '2024-01-03'], dtype='M8[ns]')
    got = _export(DataFrame({'x': stamps}), entry, dtype=target).ravel()
    assert got.dtype == np.dtype(target)
    assert np.isnan(got[1]) and not np.isnan(got[[0, 2]]).any()
    np.testing.assert_array_equal(got[[0, 2]], stamps[[0, 2]].astype('int64').astype(target))


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('source', ['float64', 'float32'])
@pytest.mark.parametrize('target', ['datetime64[ns]', 'datetime64[us]', 'timedelta64[ns]', '>M8[ns]', 'M8[s]'])
@pytest.mark.parametrize('fill', [None, 5], ids=['default', 'fill'])
def test_float_without_an_instant_is_nat_in_every_temporal_target(entry, source, target, fill):
    frame = DataFrame({'x': np.array([1.5, np.inf, -np.inf, np.nan, -2.0], dtype=source)})
    kwargs = {'dtype': target} if fill is None else {'dtype': target, 'na_value': fill}
    got = _export(frame, entry, **kwargs).ravel()
    assert got.dtype == np.dtype(target)
    # A fill replaces the missing cell (NaN) only: an infinity is a value with no instant.
    assert got.astype('int64').tolist() == [1, NAT, NAT, NAT if fill is None else 5, -2]


def test_mixed_frame_writes_each_column_from_its_own_storage():
    stamps = np.array([5, NAT, 7, 2**53 + 1], dtype='int64').view('M8[ns]')
    frame = DataFrame({'f': np.array([1.5, np.nan, np.inf, -4.0]), 'i': [1, None, 2**53 + 1, -9], 't': stamps,
                       'b': np.array([True, False, True, False]), 's': np.array([0.5, 2.0, -np.inf, 1e30], dtype='float32'),
                       'n': np.array([3, -3, 0, 9], dtype='int32')})
    for target in ('float64', 'datetime64[ns]'):
        for fill in (None, 0):
            kwargs = {'dtype': target} if fill is None else {'dtype': target, 'na_value': fill}
            got = frame.to_numpy(**kwargs)
            assert got.shape == (4, 6) and got.flags.c_contiguous
            for j, name in enumerate(frame.columns):
                _same_bits(np.ascontiguousarray(got[:, j]), frame[name].to_numpy(**kwargs))


@pytest.mark.parametrize('target', ['float64', 'datetime64[ns]'])
def test_native_export_shapes_cover_empty_and_windowed_frames(target):
    assert DataFrame({}).to_numpy(dtype=target).shape == (0, 0)
    empty = DataFrame({'x': np.array([], dtype='float64'), 'y': np.array([], dtype='int64')})
    assert empty.to_numpy(dtype=target).shape == (0, 2) and empty['x'].to_numpy(dtype=target).shape == (0,)
    assert empty.to_numpy(dtype=target).dtype == np.dtype(target)
    windowed = DataFrame({'close': [1., 2., 3., 4.], 'volume': [5., 6., 7., 8.]}, window=2, max_lookback=0)
    got = windowed.to_numpy(dtype=target)
    assert got.astype('float64').tolist() == [[3.0, 7.0], [4.0, 8.0]]


def test_text_columns_keep_their_numpy_conversion_and_frame_refusal():
    frame = DataFrame({'x': ['1.5', None, '2']})
    np.testing.assert_array_equal(frame['x'].to_numpy(dtype='float64'), np.array([1.5, np.nan, 2.0]))
    np.testing.assert_array_equal(frame['x'].to_numpy(dtype='float64', na_value=0), np.array([1.5, 0.0, 2.0]))
    with pytest.raises(ValueError, match='cannot convert a string column to float64'):
        frame.to_numpy(dtype='float64')
    with pytest.raises(ValueError, match='cannot convert a string column to datetime64'):
        DataFrame({'x': ['a'], 'y': [1.0]}).to_numpy(dtype='datetime64[ns]')


def test_native_fill_errors_come_from_the_target_and_only_for_missing_cells():
    complete = DataFrame({'x': np.array([1.0, 2.0])})
    assert complete.to_numpy(dtype='float64', na_value='x').ravel().tolist() == [1.0, 2.0]
    holes = DataFrame({'x': np.array([1.0, np.nan])})
    with pytest.raises(ValueError, match='could not convert string to float'):
        holes.to_numpy(dtype='float64', na_value='x')
    with pytest.raises(ValueError, match='Error parsing datetime string'):
        holes['x'].to_numpy(dtype='datetime64[ns]', na_value='x')


@pytest.mark.parametrize('entry', ['frame', 'series'])
@pytest.mark.parametrize('source, target', [('float64', 'datetime64[ns]'), ('datetime64[ns]', 'float64'),
                                            ('float64', 'float64'), ('datetime64[ns]', 'datetime64[ns]')])
@pytest.mark.parametrize('missing', [False, True], ids=['complete', 'missing'])
def test_native_export_allocates_only_its_output(entry, source, target, missing):
    # One typed pass writes straight into the result: no native NumPy copy of
    # the column, no converted temporary and no mask may be allocated on the way.
    length = 200_000
    values = np.ones(length, dtype=source)
    if missing:
        values[:] = np.nan if source == 'float64' else np.datetime64('NaT')
    frame = DataFrame({'x': values})
    obj = frame if entry == 'frame' else frame['x']
    obj.to_numpy(dtype=target)  # imports and caches outside the trace
    tracemalloc.start()
    try:
        got = obj.to_numpy(dtype=target)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert got.nbytes == 8 * length
    assert peak < 1.25 * got.nbytes, peak
