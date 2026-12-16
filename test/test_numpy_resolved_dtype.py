"""Explicit fills preserve NumPy's resolved units, widths and scalar data."""
import numpy as np
import pytest

from volas import DataFrame, errors


def export(frame, entry, dtype, fill):
    if entry == 'frame':
        result = frame.to_numpy(dtype=dtype, na_value=fill)
        assert result.shape[:2] == (2, 1)
        return result[:, 0]
    if entry == 'series':
        return frame['x'].to_numpy(dtype=dtype, na_value=fill)
    return frame.exec('x', dtype=dtype, na_value=fill)


def assert_metadata_and_data(got, expected):
    assert got.dtype == expected.dtype
    assert got.dtype.str == expected.dtype.str
    assert got.dtype.itemsize == expected.dtype.itemsize
    if got.dtype.kind in 'Mm':
        assert np.datetime_data(got.dtype) == np.datetime_data(expected.dtype)
    if got.dtype.kind in 'MmV':
        assert got.tobytes() == expected.tobytes()
    else:
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('all_missing', [False, True])
@pytest.mark.parametrize('dtype', ['datetime64', 'M', 'M8', 'timedelta64', 'm', 'm8'])
def test_generic_time_retains_source_unit(entry, all_missing, dtype):
    source = np.array([1, 2], dtype='datetime64[ns]')
    mask = np.array([all_missing, True])
    values = source.copy()
    values[mask] = 'NaT'
    fill = np.datetime64(7, 'ns') if np.dtype(dtype).kind == 'M' else np.timedelta64(7, 'ns')
    if np.dtype(dtype).kind == 'm':
        with pytest.raises(errors.DTypeError):
            export(DataFrame({'x': values}), entry, dtype, fill)
        return
    converted = source[~mask].astype(dtype)
    expected = np.empty(2, dtype=converted.dtype)
    expected[~mask] = converted
    expected[mask] = fill
    got = export(DataFrame({'x': values}), entry, dtype, fill)
    assert_metadata_and_data(got, expected)


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('all_missing', [False, True])
@pytest.mark.parametrize('source_dtype', ['int64', 'int32', 'float64', 'float32', 'bool', 'datetime64[ns]'])
@pytest.mark.parametrize('dtype', ['V', 'V0', 'void'])
def test_unsized_void_is_rejected(entry, all_missing, source_dtype, dtype):
    source = np.array([1, 0], dtype=source_dtype)
    mask = np.array([all_missing, True])
    values = np.ma.array(source, mask=mask)
    fill = b'x' * source.dtype.itemsize
    with pytest.raises(errors.UnsupportedDTypeError, match=r'\.to_numpy\(\)\.view\('):
        export(DataFrame({'x': values}), entry, dtype, fill)


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('all_missing', [False, True])
@pytest.mark.parametrize('dtype', ['S', 'S0', 'bytes', 'U', 'U0', 'str'])
@pytest.mark.parametrize('fill', ['x', 'missing value longer than the native integer width'])
def test_unsized_text_retains_resolved_width_and_fits_fill(entry, all_missing, dtype, fill):
    source = np.array([1, 0], dtype='int64')
    mask = np.array([all_missing, True])
    # All explicit entry points retain the same native source array.
    native = source
    frame = DataFrame({'x': np.ma.array(source, mask=mask)})
    converted = native[~mask].astype(dtype)
    resolved = np.result_type(converted.dtype, np.asarray(fill, dtype=dtype).dtype)
    expected = np.empty(2, dtype=resolved)
    expected[~mask] = converted
    expected[mask] = fill
    fills = (fill, fill.encode('ascii')) if np.dtype(dtype).kind == 'S' else (fill,)
    for candidate in fills:
        got = export(frame, entry, dtype, candidate)
        assert_metadata_and_data(got, expected)


# Sweep every scalar target kind registered by the installed NumPy, plus byte
# order, explicit units, sized flexible types, subarrays and structured records.
TARGETS = sorted({np.dtype(t).str for t in np.sctypeDict.values()} | {
    '>i4', '>f8', '>c16', 'M8[D]', 'm8[us]', 'V2', 'S2', 'U2',
    '(2,)i4', 'i4,f8', 'T',
})


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
@pytest.mark.parametrize('all_missing', [False, True])
@pytest.mark.parametrize('dtype', TARGETS)
def test_numpy_target_kind_resolution_sweep(entry, all_missing, dtype):
    source = np.array([1, 0], dtype='int64')
    mask = np.array([all_missing, True])
    if np.dtype(dtype).base.kind == 'V' or np.dtype(dtype).base.fields is not None:
        with pytest.raises(errors.UnsupportedDTypeError):
            export(DataFrame({'x': np.ma.array(source, mask=mask)}), entry, dtype, 0)
        return
    kind = np.dtype(dtype).kind
    native = source
    # The independent oracle performs only valid-slot conversion, then allocates
    # using its resolved dtype. NumPy rejects some source/target combinations.
    try:
        converted = native[~mask].astype(dtype)
        fill = np.zeros((), dtype=converted.dtype)[()] if kind != 'O' else 0
        if kind in 'SU':
            resolved = np.result_type(converted.dtype, np.asarray(fill, dtype=dtype).dtype)
        else:
            resolved = converted.dtype
        expected = np.empty((2,) + converted.shape[1:], dtype=resolved)
        expected[~mask] = converted
        expected[mask] = fill
    except (TypeError, ValueError) as error:
        with pytest.raises(type(error)):
            export(DataFrame({'x': np.ma.array(source, mask=mask)}), entry, dtype, 0)
        return
    got = export(DataFrame({'x': np.ma.array(source, mask=mask)}), entry, dtype, fill)
    assert_metadata_and_data(got, expected)


@pytest.mark.parametrize('entry', ['frame', 'series', 'exec'])
def test_complex_fills_check_both_components(entry):
    frame = DataFrame({'x': [3, None]})
    fill = np.complex128(1.25 + 2.5j)
    actual = export(frame, entry, 'complex64', fill)
    assert_metadata_and_data(actual, np.array([3, fill], dtype='complex64'))
    rounded = np.complex128(complex(1.25, 1.0 + 2**-40))
    got_rounded = export(frame, entry, 'complex64', rounded)
    assert_metadata_and_data(got_rounded, np.array([3, rounded], dtype='complex64'))
    for overflow_fill in (np.complex128(complex(1e300, 1.25)), np.complex128(complex(1.25, 1e300))):
        with pytest.raises(errors.OutOfBoundsError, match='out of the float32 range'):
            export(frame, entry, 'complex64', overflow_fill)


@pytest.mark.parametrize('integer_dtype,float_dtype', [('int64', 'float64'), ('int32', 'float32'), ('int64', 'float32')])
def test_frame_void_is_rejected(integer_dtype, float_dtype):
    integer = 2**53 + 1 if integer_dtype == 'int64' else 2**24 + 1
    sources = [np.array([integer, 0], dtype=integer_dtype), np.array([1.5, 0], dtype=float_dtype)]
    frame = DataFrame({name: np.ma.array(values, mask=[False, True])
                       for name, values in zip(['i', 'f'], sources)})
    fill = b'abcd'
    for dtype in ('V', 'V8'):
        with pytest.raises(errors.UnsupportedDTypeError, match=r'\.to_numpy\(\)\.view\('):
            frame.to_numpy(dtype=dtype, na_value=fill)


def test_frame_void_without_fill_rejects_void_before_na():
    frame = DataFrame({'x': [True, None]})
    with pytest.raises(errors.UnsupportedDTypeError, match=r'\.to_numpy\(\)\.view\('):
        frame.to_numpy(dtype='V')


@pytest.mark.parametrize("entry", ["series", "frame", "row", "exec", "array"])
def test_dtype_descriptor_rejection_preserves_callback_and_resource_errors(entry, monkeypatch):
    frame = DataFrame({"x": [1.25]})
    if entry == "array":
        run = frame.__array__
    elif entry == "exec":
        run = lambda dtype: frame.exec("x", dtype=dtype)
    else:
        run = {"series": frame["x"], "frame": frame, "row": frame.iloc[0]}[entry].to_numpy
    invalid = [("sample", "f4", -1)]
    with pytest.raises(ValueError):
        np.dtype(invalid)
    with pytest.raises(errors.UnsupportedDTypeError):
        run(invalid)

    error = ValueError("dtype callback stopped")

    class DType:
        @property
        def dtype(self):
            raise error

    with pytest.raises(ValueError) as raised:
        run(DType())
    assert raised.value is error
    exhausted = MemoryError("descriptor allocator refused")

    def refused(*args, **kwargs):
        raise exhausted

    with monkeypatch.context() as patch:
        patch.setattr(np, "dtype", refused)
        with pytest.raises(MemoryError) as raised:
            run("float64")
    assert raised.value is exhausted


@pytest.mark.parametrize("entry", ["series", "frame", "row", "exec"])
def test_default_datetime_fill_propagates_callback_identity_and_keeps_native_subclasses(entry):
    from datetime import datetime, timedelta

    frame = DataFrame({"x": np.array(["NaT"], dtype="datetime64[ns]")})

    def export(fill):
        if entry == "series":
            return frame["x"].to_numpy(na_value=fill)
        if entry == "row":
            return frame.iloc[0].to_numpy(na_value=fill)
        if entry == "exec":
            return frame.exec("x", na_value=fill)
        return frame.to_numpy(na_value=fill)

    for error in (ValueError("utcoffset callback"), MemoryError("callback capacity"), KeyboardInterrupt()):
        class Failing(datetime):
            def utcoffset(self):
                raise error

        with pytest.raises(type(error)) as raised:
            export(Failing(1970, 1, 1))
        assert raised.value is error

    class Convertible(datetime):
        def utcoffset(self):
            return timedelta(seconds=1)

    result = export(Convertible(1970, 1, 1, 0, 0, 2))
    assert result.dtype == np.dtype("datetime64[ns]")
    assert result.view(np.int64).ravel().tolist() == [1_000_000_000]
    outside = datetime(2500, 1, 1)
    result = export(outside)
    assert result.dtype == np.dtype("object")
    assert result.ravel()[0] is outside
