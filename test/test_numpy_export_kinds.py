"""NumPy descriptor classification and the fixed-width text export path."""

import re
from pathlib import Path

import numpy as np
import pytest

from volas import DataFrame


SOURCE = Path(__file__).resolve().parents[1] / 'crates' / 'volas-python' / 'src'
EXPORT_CONSUMERS = (
    'export_plan/alloc.rs', 'export_target.rs', 'export_target/flexible.rs',
    'numpy_export.rs', 'pandas_export.rs',
)


def raw_descriptor_dispatches(paths):
    """Find descriptor kind reads in production, excluding IndexKind reads."""
    kind_read = re.compile(r'\.\s*(?:kind\s*\(\s*\)|getattr(?:_opt)?\s*\(\s*"kind"\s*\))')
    index_receiver = re.compile(r'\bindex\s*$')
    violations = []
    for name in paths:
        source = (SOURCE / name).read_text().split('#[cfg(test)]\nmod tests', 1)[0]
        lines = [line.split('//', 1)[0] for line in source.splitlines()]
        code = '\n'.join(lines)
        for read in kind_read.finditer(code):
            if not index_receiver.search(code, 0, read.start()):
                line = code.count('\n', 0, read.start())
                violations.append(f'{name}:{line + 1}: {lines[line].strip()}')
    return violations


def test_export_descriptors_share_the_dtype_classifier():
    assert not raw_descriptor_dispatches(EXPORT_CONSUMERS)
    for name in ('export_plan/alloc.rs', 'export_target.rs', 'export_target/flexible.rs'):
        assert 'NumpyKind::of_dtype(' in (SOURCE / name).read_text(), name


def test_flexible_text_write_precedes_view_creation():
    source = (SOURCE / 'numpy_export.rs').read_text()
    body = source.split("fn converted_to_numpy<'py>(", 1)[1].split('\n///', 1)[0]
    writes = [match.start() for match in re.finditer(r'\.write\(\s*&output\b', body)]
    views = [match.start() for match in re.finditer(r'\boutput\.(?:get_item|clone)\(', body)]
    assert writes and views and max(writes) < min(views), body


@pytest.mark.parametrize('dtype', ['U0', '<U2', '>U2', 'S0', 'S2', 'T', 'O'])
def test_text_export_preserves_numpy_descriptor_and_cells(dtype):
    requested = np.dtype(dtype)
    long = DataFrame({'text': ['abc', None, 'xy']})
    long_fill = b'missing' if dtype.startswith('S') else 'missing'
    if dtype.endswith('2'):
        fill = b'na' if dtype.startswith('S') else 'na'
        for obj in (long['text'], long):
            with pytest.raises(OverflowError, match='a value does not fit'):
                obj.to_numpy(dtype=dtype, na_value=fill)
        first = 'ab'
        frame = DataFrame({'text': [first, None, 'xy']})
        for obj in (frame['text'], frame):
            with pytest.raises(OverflowError, match='na_value is not exactly representable'):
                obj.to_numpy(dtype=dtype, na_value=long_fill)
    else:
        first = 'abc'
        frame = long
        fill = long_fill
    expected = np.asarray([first, fill, 'xy'], dtype=object).astype(requested)
    for result in (frame['text'].to_numpy(dtype=dtype, na_value=fill),
                   frame.to_numpy(dtype=dtype, na_value=fill)[:, 0]):
        assert result.dtype == expected.dtype
        assert result.dtype.str == expected.dtype.str
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('dtype', ['V0', 'V8', '?'])
def test_void_and_bool_export_keep_numpy_conversion(dtype):
    cells = np.array([257, 0, -1], dtype=np.int64)
    frame = DataFrame({'value': cells})
    if dtype == '?':
        for obj in (frame['value'], frame):
            with pytest.raises(OverflowError, match='outside the range of bool'):
                obj.to_numpy(dtype=dtype)
        cells = np.array([1, 0, 1], dtype=np.int64)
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
    with pytest.raises(UnicodeEncodeError):
        frame.to_numpy(dtype='S2', na_value=b'')
    with pytest.raises(TypeError, match='cannot convert a string column'):
        frame.to_numpy(dtype='?')
    with pytest.raises(TypeError):
        frame.to_numpy(dtype='unknown-dtype')


@pytest.mark.parametrize(('dtype', 'fill'), [('U3', 'none'), ('S3', b'none')])
def test_flexible_text_write_keeps_mask_and_noncontiguous_row_order(dtype, fill):
    frame = DataFrame({'text': ['a', 'unused', None, 'skip', 'long']})
    rows = [4, 2, 0]
    selected = frame.iloc[rows]
    for obj in (selected['text'], selected):
        with pytest.raises(OverflowError, match='na_value is not exactly representable'):
            obj.to_numpy(dtype=dtype, na_value=fill)
    dtype = dtype[0] + '4'
    expected = np.asarray(['long', fill, 'a'], dtype=object).astype(dtype)
    series = selected['text'].to_numpy(dtype=dtype, na_value=fill)
    matrix = selected.to_numpy(dtype=dtype, na_value=fill)
    assert series.shape == (3,)
    assert matrix.shape == (3, 1)
    np.testing.assert_array_equal(series, expected)
    np.testing.assert_array_equal(matrix[:, 0], expected)
