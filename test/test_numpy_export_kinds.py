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


@pytest.mark.parametrize('dtype', ['V0', 'V8', '?'])
def test_void_and_bool_export_keep_numpy_conversion(dtype):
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
