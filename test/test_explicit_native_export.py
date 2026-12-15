"""Explicit float64 / datetime64[ns] exports: one typed pass, one missing rule.

A missing instant is NaN as a float. Valid values require exact conversion
and temporal targets refuse floating source columns.
"""
import tracemalloc

import numpy as np
import pytest

from volas import NA, DataFrame, errors

NAT = -(2**63)
FLOATS = [0.0, 1.0, -1.0, 1.5, -1.5, 0.4, -0.4, np.nan, np.inf, -np.inf, 1e18, 9.2233720368547748e18,
          2.0**63, 1e19, 1e30, -(2.0**63), -9.2233720368547748e18, -1e19, -1e30, 2.0**53 + 2, -0.0, 5e-324]
INSTANTS = [0, 1, -1, 2**53 + 1, 2**62 + 1, NAT, -(2**63) + 1, 2**63 - 1]


def _column(kind):
    """A one-column frame of `kind`, with which of its cells are missing."""
    if kind in ('float64', 'float32'):
        values = np.array(FLOATS, dtype=kind)
        return DataFrame({'x': values}), np.zeros(len(values), bool)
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
    return [0 if cell is NA else cell
            for cell in frame['x'].to_numpy(dtype='object', na_value=None).tolist()]


def _conversion_error(kind, frame, missing, target):
    source = kind.split('-')[0]
    if source in ('float64', 'float32', 'bool'):
        return TypeError if target == 'datetime64[ns]' else None
    values = INSTANTS if source == 'datetime' else _cells(frame)
    valid = [int(v) for v, gone in zip(values, missing) if not gone]
    if target == 'float64':
        return ValueError if any(int(float(v)) != v for v in valid) else None
    return OverflowError if NAT in valid else None


def _expected(kind, frame, missing, target, fill):
    source = kind.split('-')[0]
    if source in ('float64', 'float32'):
        out = np.array(FLOATS, dtype=source).astype('float64')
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
    na_val = None if fill is None else (np.datetime64(fill, 'ns') if target == 'datetime64[ns]' else fill)
    kwargs = {'dtype': target} if na_val is None else {'dtype': target, 'na_value': na_val}
    error = _conversion_error(kind, frame, missing, target)
    if error:
        with pytest.raises(error):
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
    frame, missing = _column(kind)
    for entry in ('frame', 'series'):
        error = _conversion_error(kind, frame, missing, native)
        if error:
            for target in (spelling, native):
                with pytest.raises(error):
                    _export(frame, entry, dtype=target)
        else:
            _same_bits(_export(frame, entry, dtype=spelling), _export(frame, entry, dtype=native))


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('target', ['float64', 'float32', '>f8', 'complex128'])
def test_missing_instant_is_nan_in_every_float_target(entry, target):
    stamps = np.array(['2024-01-01', 'NaT', '2024-01-03'], dtype='M8[ns]')
    if target == 'float32':
        with pytest.raises(errors.PrecisionLossError):
            _export(DataFrame({'x': stamps}), entry, dtype=target)
        stamps = np.array([1 << 24, NAT, 1 << 20], dtype='int64').view('M8[ns]')
    got = _export(DataFrame({'x': stamps}), entry, dtype=target).ravel()
    assert got.dtype == np.dtype(target)
    assert np.isnan(got[1]) and not np.isnan(got[[0, 2]]).any()
    np.testing.assert_array_equal(got[[0, 2]], stamps[[0, 2]].astype('int64').astype(target))


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('source', ['float64', 'float32'])
@pytest.mark.parametrize('target', ['datetime64[ns]', 'datetime64[us]', 'timedelta64[ns]', '>M8[ns]', 'M8[s]'])
@pytest.mark.parametrize('fill', [None, 5], ids=['default', 'fill'])
def test_floating_source_is_refused_in_every_temporal_target(entry, source, target, fill):
    frame = DataFrame({'x': np.array([1.5, np.inf, -np.inf, np.nan, -2.0], dtype=source)})
    dt = np.dtype(target)
    unit = np.datetime_data(dt)
    na_val = None if fill is None else (
        np.timedelta64(fill, unit) if dt.kind == 'm' else np.datetime64(fill, unit)
    )
    kwargs = {'dtype': target} if na_val is None else {'dtype': target, 'na_value': na_val}
    assert frame['x'].notna().to_list() == [True] * 5
    with pytest.raises(TypeError, match='floating values cannot be exported'):
        _export(frame, entry, **kwargs)
    epochs = DataFrame({'x': [1, None, None, None, -2]})
    got = _export(epochs, entry, **kwargs).ravel()
    assert got.dtype == np.dtype(target)
    missing = NAT if fill is None else 5
    assert got.astype('int64').tolist() == [1, missing, missing, missing, -2]


def test_mixed_frame_writes_each_column_from_its_own_storage():
    stamps = np.array([5, NAT, 7, 2**53 + 1], dtype='int64').view('M8[ns]')
    frame = DataFrame({'f': np.array([1.5, np.nan, np.inf, -4.0]), 'i': [1, None, 2**53 + 1, -9], 't': stamps,
                       'b': np.array([True, False, True, False]), 's': np.array([0.5, 2.0, -np.inf, 1e30], dtype='float32'),
                       'n': np.array([3, -3, 0, 9], dtype='int32')})
    for target in ('float64', 'datetime64[ns]'):
        for fill in (None, 0):
            na_val = None if fill is None else (np.datetime64(fill, 'ns') if target == 'datetime64[ns]' else fill)
            kwargs = {'dtype': target} if na_val is None else {'dtype': target, 'na_value': na_val}
            if target == 'float64':
                with pytest.raises(ValueError, match='not exactly representable'):
                    frame.to_numpy(**kwargs)
                replacements = {
                    'i': [1, None, 2**53, -9],
                    't': np.array([5, NAT, 7, 2**53], dtype='int64').view('M8[ns]'),
                }
            else:
                with pytest.raises(TypeError, match='floating values cannot be exported'):
                    frame.to_numpy(**kwargs)
                replacements = {'f': [1, None, 2, -9], 's': [1, None, 2, -9], 'b': [1, 0, 1, 0]}
            compatible = DataFrame({
                name: replacements[name] if name in replacements else frame[name]
                for name in frame.columns
            })
            got = compatible.to_numpy(**kwargs)
            assert got.shape == (4, 6) and got.flags.c_contiguous
            for j, name in enumerate(compatible.columns):
                _same_bits(np.ascontiguousarray(got[:, j]), compatible[name].to_numpy(**kwargs))


@pytest.mark.parametrize('target', ['float64', 'datetime64[ns]'])
def test_native_export_shapes_cover_empty_and_windowed_frames(target):
    assert DataFrame({}).to_numpy(dtype=target).shape == (0, 0)
    empty_float = DataFrame({'x': np.array([], dtype='float64'), 'y': np.array([], dtype='int64')})
    if target == 'datetime64[ns]':
        with pytest.raises(TypeError, match='floating values cannot be exported'):
            empty_float.to_numpy(dtype=target)
        empty = empty_float.astype({'x': 'int64'})
    else:
        empty = empty_float
    assert empty.to_numpy(dtype=target).shape == (0, 2) and empty['x'].to_numpy(dtype=target).shape == (0,)
    assert empty.to_numpy(dtype=target).dtype == np.dtype(target)
    windowed = DataFrame({'close': [1., 2., 3., 4.], 'volume': [5., 6., 7., 8.]}, window=2, max_lookback=0)
    if target == 'datetime64[ns]':
        with pytest.raises(TypeError, match='floating values cannot be exported'):
            windowed.to_numpy(dtype=target)
        windowed = windowed.astype({'close': 'int64', 'volume': 'int64'})
    got = windowed.to_numpy(dtype=target)
    assert got.astype('float64').tolist() == [[3.0, 7.0], [4.0, 8.0]]


def test_text_columns_keep_their_numpy_conversion_and_frame_refusal():
    frame = DataFrame({'x': ['1.5', None, '2']})
    with pytest.raises(TypeError, match='cannot convert a string column to float64'):
        frame['x'].to_numpy(dtype='float64')
    with pytest.raises(TypeError, match='cannot convert a string column to float64'):
        frame['x'].to_numpy(dtype='float64', na_value=0)
    with pytest.raises(TypeError, match='cannot convert a string column to float64'):
        frame.to_numpy(dtype='float64')
    with pytest.raises(TypeError, match='cannot convert a string column to datetime64'):
        DataFrame({'x': ['a'], 'y': [1.0]}).to_numpy(dtype='datetime64[ns]')


def test_native_fill_errors_come_from_the_target_even_without_missing_cells():
    complete = DataFrame({'x': np.array([1.0, 2.0])})
    with pytest.raises(errors.DTypeError):
        complete.to_numpy(dtype='float64', na_value='x')
    holes = DataFrame({'x': [1.0, None]})
    with pytest.raises(TypeError):
        holes.to_numpy(dtype='float64', na_value='x')
    with pytest.raises(errors.DTypeError):
        holes['x'].astype('int64').to_numpy(dtype='datetime64[ns]', na_value='x')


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
        if source == 'float64':
            values = np.ma.array(values, mask=np.ones(length, bool))
        else:
            values[:] = np.datetime64('NaT')
    frame = DataFrame({'x': values})
    obj = frame if entry == 'frame' else frame['x']
    if source == 'float64' and target == 'datetime64[ns]':
        with pytest.raises(TypeError, match='floating values cannot be exported'):
            obj.to_numpy(dtype=target)
        frame = frame.astype({'x': 'int64'})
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



@pytest.mark.parametrize(("dtype", "rows", "fill"), [
    ("S", ["café"], 1),
    ("U", [1, None], b"bytes"),
    ("datetime64", [-(2**63)], "bad"),
    ("datetime64", ["invalid datetime", None], 42),
    ("timedelta64", ["invalid duration", None], "text"),
])
def test_inferred_target_validates_static_fill_before_reading_values(dtype, rows, fill):
    from volas import DTypeError

    frame = DataFrame({"x": rows})
    for value in (frame, frame["x"]):
        with pytest.raises(DTypeError, match="na_value"):
            value.to_numpy(dtype=dtype, na_value=fill)


@pytest.mark.parametrize(("dtype", "fill"), [("U", 123), ("float64", "bad")])
def test_exec_checks_static_fill_after_binding_before_visiting_nan_rows(dtype, fill):
    frame = DataFrame({"close": [1.0, float("nan"), 3.0]}, nan_to_na=False)
    with pytest.raises(errors.DTypeError, match="na_value"):
        frame.exec("ma:2", dtype=dtype, na_value=fill, nan_policy="raise")

    def syntax_error(**kwargs):
        with pytest.raises(ValueError) as caught:
            frame.exec("no_such_command:2", dtype=dtype, **kwargs)
        return str(caught.value)

    expected = syntax_error()
    assert syntax_error(na_value=fill) == expected


def test_fill_into_rejects_the_fill_before_writing_any_cells():
    frame = DataFrame({"close": [1.0, float("nan"), 3.0]}, nan_to_na=False,
                      window=2, max_lookback=1)
    out = np.full((2, 1), -41.0)
    with pytest.raises(errors.DTypeError, match="na_value"):
        frame.fill_into(out, na_value="bad")
    assert out.tolist() == [[-41.0], [-41.0]]
    with pytest.raises(errors.DTypeError, match="string"):
        DataFrame({"word": ["2000-01-01"]}).to_numpy(dtype="datetime64[ns]")


def test_row_major_native_export_preserves_wide_integers_and_float_bits():
    bits = np.array([0x8000000000000000, 0xFFF8000000000024, 0x3FF0000000000000],
                    dtype=np.uint64)
    wide = DataFrame({
        "float": bits.view(np.float64),
        "int": [2**60, None, -(2**63)],
        "bool": [None, False, True],
        "time": np.array([1, NAT, 3], dtype="datetime64[ns]"),
    }, nan_to_na=False)
    out = wide.to_numpy(dtype="float64")
    assert out.shape == (3, 4) and out.flags.c_contiguous
    np.testing.assert_array_equal(out[:, 0].view(np.uint64), bits)
    np.testing.assert_array_equal(out[:, 1], [float(2**60), np.nan, float(-(2**63))])
    np.testing.assert_array_equal(out[:, 2], [np.nan, 0., 1.])
    np.testing.assert_array_equal(out[:, 3], [1., np.nan, 3.])
    out[0, 0] = 24.
    assert np.signbit(wide.iat[0, 0])
    for integer in (2**53 + 1, 2**60 + 1):
        for values in ([integer, 3], [integer, None]):
            with pytest.raises(errors.PrecisionLossError, match=rf'{integer} is not exactly representable as float64'):
                DataFrame({"trade_id": values}).to_numpy(dtype="float64")
    with pytest.raises(errors.PrecisionLossError, match=r"when.*9007199254740993"):
        DataFrame({"when": np.array([2**53 + 1], dtype="datetime64[ns]")}).to_numpy(dtype="float64")
