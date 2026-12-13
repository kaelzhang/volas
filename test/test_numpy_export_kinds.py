"""NumPy descriptor classification and the fixed-width text export path.

Static Rust-source ownership gates live in `crates/volas-python/tests/owner_gates.rs`.
"""

from pathlib import Path

import numpy as np
import pytest

import volas
from volas import DataFrame, errors, to_datetime


SOURCE = Path(__file__).resolve().parents[1] / 'crates' / 'volas-python' / 'src'


def all_python_sources(exclude=()):
    excluded = set(exclude)
    return tuple(
        rel
        for rel in sorted(p.relative_to(SOURCE).as_posix() for p in SOURCE.rglob('*.rs'))
        if rel not in excluded
    )


@pytest.mark.parametrize('dtype', ['U0', '<U2', '>U2', 'S0', 'S2', 'T', 'O'])
def test_text_export_preserves_numpy_descriptor_and_cells(dtype):
    requested = np.dtype(dtype)
    frame = DataFrame({'text': ['abc', None, 'xy']})
    fill = b'missing' if dtype.startswith('S') else 'missing'
    expected = np.asarray(['abc', fill, 'xy'], dtype=object).astype(requested)
    for result in (frame['text'].to_numpy(dtype=dtype, na_value=fill),
                   frame.to_numpy(dtype=dtype, na_value=fill)[:, 0]):
        assert result.dtype == expected.dtype
        assert result.dtype.str == expected.dtype.str
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('dtype', ['?'])
def test_bool_export_keeps_numpy_conversion(dtype):
    cells = np.array([257, 0, -1], dtype=np.int64)
    frame = DataFrame({'value': cells})
    expected = cells.astype(dtype)
    for result in (frame['value'].to_numpy(dtype=dtype), frame.to_numpy(dtype=dtype)[:, 0]):
        assert result.dtype == expected.dtype
        assert result.dtype.str == expected.dtype.str
        assert result.tobytes() == expected.tobytes()


def test_custom_dtype_export_keeps_numpy_conversion():
    from numpy._core._multiarray_umath import _get_sfloat_dtype

    dtype_class = _get_sfloat_dtype()
    requested = dtype_class()
    assert requested.kind not in set('biufcMmUTSVO')
    cells = np.array([1.25, -2.5, 0.0], dtype=np.float64)
    expected = cells.astype(requested)
    frame = DataFrame({'value': cells})
    for result in (np.asarray(frame['value'], dtype=requested),
                   np.asarray(frame, dtype=requested)[:, 0]):
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result.astype(np.float64), expected.astype(np.float64))


@pytest.mark.parametrize('dtype', ['S0', 'S2', 'V0', 'V2'])
def test_bytes_and_void_declarations_keep_the_same_zero_read_refusal(dtype):
    class Declared:
        ndim = 1
        shape = (2,)
        reads = 0

        def __len__(self):
            return 2

        def __getitem__(self, index):
            self.reads += 1
            raise AssertionError(f'read {index} from a refused declaration')

    values = Declared()
    values.dtype = np.dtype(dtype)
    with pytest.raises(TypeError, match='NumPy byte-string and void values hold bytes'):
        DataFrame({'value': values})
    assert values.reads == 0


def test_unsupported_conversions_keep_the_numpy_error_classes():
    frame = DataFrame({'text': ['é', None]})
    with pytest.raises(TypeError, match='without na_value'):
        frame.to_numpy(dtype='S2')
    with pytest.raises(errors.InvalidCastValueError) as ei:
        frame.to_numpy(dtype='S2', na_value=b'')
    assert isinstance(ei.value, ValueError)
    with pytest.raises(TypeError, match='cannot convert a string column'):
        frame.to_numpy(dtype='?')
    with pytest.raises(TypeError):
        frame.to_numpy(dtype='unknown-dtype')


@pytest.mark.parametrize(('dtype', 'fill'), [('U3', 'none'), ('S3', b'none')])
def test_flexible_text_write_keeps_mask_and_noncontiguous_row_order(dtype, fill):
    frame = DataFrame({'text': ['a', 'unused', None, 'skip', 'long']})
    rows = [4, 2, 0]
    selected = frame.iloc[rows]
    expected = np.asarray(['long', fill, 'a'], dtype=object).astype(dtype)
    series = selected['text'].to_numpy(dtype=dtype, na_value=fill)
    matrix = selected.to_numpy(dtype=dtype, na_value=fill)
    assert series.shape == (3,)
    assert matrix.shape == (3, 1)
    np.testing.assert_array_equal(series, expected)
    np.testing.assert_array_equal(matrix[:, 0], expected)


def test_subarray_dtype_export_enforces_base_kind_checks():
    df_int = DataFrame({'x': [2**24 + 1]})
    with pytest.raises(errors.PrecisionLossError):
        df_int['x'].to_numpy(dtype='(2,)f4')
    with pytest.raises(errors.PrecisionLossError):
        df_int.to_numpy(dtype='(2,)f4')
    with pytest.raises(errors.PrecisionLossError):
        df_int.exec('x', dtype='(2,)f4')

    with pytest.raises(errors.OutOfBoundsError):
        DataFrame({'x': [1e300]})['x'].to_numpy(dtype='(2,)f4')

    with pytest.raises(errors.InvalidCastValueError):
        DataFrame({'s': ['café']})['s'].to_numpy(dtype='(2,)S4')

    with pytest.raises(errors.PrecisionLossError):
        DataFrame({'x': [1.5]})['x'].to_numpy(dtype='(2,)i8')

    with pytest.raises(errors.DTypeError):
        DataFrame({'s': ['a']})['s'].to_numpy(dtype='(2,)f4')

    with pytest.raises(errors.DTypeError):
        DataFrame({'x': [1, None]})['x'].to_numpy(dtype='(2,)i4')

    with pytest.raises(errors.DTypeError):
        DataFrame({'x': [1.0, None]})['x'].to_numpy(dtype='(2,)f4', na_value='bad')

    with pytest.raises(errors.InvalidCastValueError):
        DataFrame({'s': ['a', None]})['s'].to_numpy(dtype='(2,)S4', na_value='café')

    with pytest.raises(errors.PrecisionLossError):
        DataFrame({'t': to_datetime(['2024-01-01 00:00:00.5'])})['t'].to_numpy(dtype='(2,)M8[s]')


def test_subarray_dtype_export_valid_values_and_fills():
    out_f4 = DataFrame({'x': [1.0, None]})['x'].to_numpy(dtype='(2,)f4')
    assert out_f4.shape == (2, 2) and out_f4.dtype == np.float32
    assert out_f4[0, 0] == 1.0 and out_f4[0, 1] == 1.0
    assert np.isnan(out_f4[1]).all()

    out_i4 = DataFrame({'x': [1, None]})['x'].to_numpy(dtype='(2,)i4', na_value=-1)
    assert out_i4.shape == (2, 2) and out_i4.dtype == np.int32
    np.testing.assert_array_equal(out_i4, np.array([[1, 1], [-1, -1]], dtype=np.int32))

    out_s4 = DataFrame({'s': ['ok', None]})['s'].to_numpy(dtype='(2,)S4', na_value='no')
    assert out_s4.shape == (2, 2) and out_s4.dtype == np.dtype('S4')
    np.testing.assert_array_equal(out_s4, np.array([[b'ok', b'ok'], [b'no', b'no']], dtype='S4'))

    out_obj = DataFrame({'x': [1, None]})['x'].to_numpy(dtype='(2,)O')
    assert out_obj.shape == (2, 2) and out_obj.dtype == object
    assert out_obj[0, 0] == 1 and out_obj[0, 1] == 1
    assert out_obj[1, 0] is volas.NA and out_obj[1, 1] is volas.NA

    out_dt = DataFrame({'t': to_datetime(['2024-01-01 00:00:01', None])})['t'].to_numpy(dtype='(2,)M8[s]')
    assert out_dt.shape == (2, 2) and out_dt.dtype == np.dtype('datetime64[s]')
    assert out_dt[0, 0] == np.datetime64('2024-01-01T00:00:01', 's')
    assert np.isnat(out_dt[1]).all()


@pytest.mark.parametrize('dtype', ['f4,f4', 'i4,f8', 'S4,S4', '(2,)f4,f4'])
def test_structured_void_dtype_export_raises_unsupported(dtype):
    df = DataFrame({'x': [1.0, 2.0], 's': ['ok', 'hi']})
    s = df['x']
    row = df.iloc[0]
    with pytest.raises(errors.UnsupportedDTypeError):
        s.to_numpy(dtype=dtype)
    with pytest.raises(errors.UnsupportedDTypeError):
        df.to_numpy(dtype=dtype)
    with pytest.raises(errors.UnsupportedDTypeError):
        row.to_numpy(dtype=dtype)
    with pytest.raises(errors.UnsupportedDTypeError):
        np.asarray(s, dtype=dtype)
    with pytest.raises(errors.UnsupportedDTypeError):
        np.asarray(df, dtype=dtype)
    with pytest.raises(errors.UnsupportedDTypeError):
        np.asarray(row, dtype=dtype)
    with pytest.raises(errors.UnsupportedDTypeError):
        df.exec('x', dtype=dtype)
    out = np.empty((2, 1), dtype=dtype)
    with pytest.raises(errors.UnsupportedDTypeError):
        df.fill_into(out, columns=['x'])
    with pytest.raises(errors.UnsupportedDTypeError):
        df.fill_into(out, columns=['s'])


def test_export_na_value_matrix_never_panics():
    df_f = DataFrame({'x': [1.0, None]})
    df_i = DataFrame({'x': [1, None]})
    df_s = DataFrame({'x': ['a', None]})
    targets = [
        '?', 'i1', 'i4', 'i8', 'u1', 'u8',
        'f2', 'f4', 'f8', 'longdouble',
        'c8', 'c16', 'clongdouble',
        'datetime64[ns]', 'timedelta64[ns]', 'U4', 'S4', 'T', 'O', 'V0', np.dtype((np.void, 4)), 'f4,f4',
    ]
    na_values = [
        0, 2**65, 0.0, float('nan'), float('inf'), 'x', 'é', True, None,
        np.datetime64('NaT'), np.timedelta64('NaT'),
        np.int64(0), np.float64(1.5), np.bool_(False), np.complex128(1 + 2j), np.bytes_(b'a'),
    ]
    allowed = (errors.VolasError, TypeError, ValueError, OverflowError)
    for frame in (df_f, df_i, df_s):
        series = frame['x']
        for target in targets:
            for na_value in na_values:
                try:
                    series.to_numpy(dtype=target, na_value=na_value)
                except allowed:
                    pass
                try:
                    frame.to_numpy(dtype=target, na_value=na_value)
                except allowed:
                    pass
    for out_dtype in ('f4', 'f8', 'i4', 'f4,f4', 'longdouble'):
        out = np.empty((2, 1), dtype=out_dtype)
        for na_value in na_values:
            try:
                df_f.fill_into(out, na_value=na_value)
            except allowed:
                pass
