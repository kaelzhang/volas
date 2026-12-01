"""Inputs at the Python boundary a caller can hand over by mistake: NumPy buffers Rust
cannot see as values, read-only destinations, empty frames, re-entrant calls, arrays
holding themselves, malformed Arrow data, and extreme integers. Each is read exactly
or refused with an ordinary exception — never a wrong value, a panic or a crash."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import volas
from volas import DataFrame

I64_MIN = -(2**63)
I64_MAX = 2**63 - 1


def _strided(dtype: str, values, extra: int = 1) -> np.ndarray:
    """`values` in an array whose stride is `extra` bytes past its item size."""
    size = np.dtype(dtype).itemsize
    a = np.ndarray((len(values),), dtype=dtype, buffer=bytearray((size + extra) * len(values) + 8),
                   strides=(size + extra,))
    a[:] = np.array(values).astype(dtype)
    return a


def _unaligned(dtype: str, values) -> np.ndarray:
    """`values` in a contiguous array starting one byte off its alignment."""
    size = np.dtype(dtype).itemsize
    a = np.ndarray((len(values),), dtype=dtype, buffer=bytearray(size * len(values) + 8), offset=1)
    a[:] = np.array(values).astype(dtype)
    return a


# --- NumPy inputs: alignment and byte strides ------------------------------------

@pytest.mark.parametrize('dtype', ['float64', 'float32', 'int64', 'int32', 'uint64'])
@pytest.mark.parametrize('build', [_strided, _unaligned])
def test_irregular_numpy_inputs_are_read_exactly(dtype, build):
    a = build(dtype, [1, 2, 3])
    assert a.tolist() == [1, 2, 3]
    assert DataFrame({'x': a})['x'].to_list() == [1, 2, 3]


@pytest.mark.parametrize('build', [_strided, _unaligned])
def test_irregular_datetime_inputs_are_read_exactly(build):
    stamps = np.array(['2026-01-01', '2026-01-02', '2026-01-03'], dtype='datetime64[ns]')
    a = build('datetime64[ns]', stamps)
    assert a.tolist() == stamps.tolist()
    assert DataFrame({'x': a})['x'].to_list() == DataFrame({'x': stamps})['x'].to_list()


def test_irregular_inputs_reach_setitem_and_series():
    a = _strided('float64', [1.5, 2.5, 3.5])
    df = DataFrame({'x': [0.0, 0.0, 0.0]})
    df['y'] = a
    assert df['y'].to_list() == [1.5, 2.5, 3.5]
    df['z'] = _unaligned('int64', [7, 8, 9])
    assert df['z'].to_list() == [7, 8, 9]
    mask = DataFrame({'x': [1.0, 2.0, 3.0]})['x']
    assert mask[np.array([1, 0, 1, 0, 1], dtype=bool)[::2]].to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize('dtype', ['datetime64[ns]', 'uint64', 'uint8'])
def test_a_two_dimensional_array_is_not_column_values(dtype):
    with pytest.raises(TypeError, match='1-D'):
        DataFrame({'x': np.zeros((2, 2), dtype=dtype)})


# --- fill_into destinations ---------------------------------------------------

@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_fill_into_refuses_a_read_only_destination(dtype):
    df = DataFrame({'x': [1.0, 2.0, 3.0]})
    out = np.zeros((3, 1), dtype=dtype)
    out.flags.writeable = False
    with pytest.raises(ValueError, match='writeable'):
        df.fill_into(out)
    with pytest.raises(ValueError, match='writeable'):
        df.fill_into(np.broadcast_to(np.dtype(dtype).type(0), (3, 1)))
    assert out.tolist() == [[0.0]] * 3


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_fill_into_refuses_a_destination_rust_cannot_write(dtype):
    df = DataFrame({'x': [1.0, 2.0, 3.0]})
    size = np.dtype(dtype).itemsize
    odd_stride = np.ndarray((3, 1), dtype=dtype, buffer=bytearray(64), strides=(size + 1, size))
    unaligned = np.ndarray((3, 1), dtype=dtype, buffer=bytearray(64), offset=1)
    for out in (odd_stride, unaligned):
        with pytest.raises(ValueError, match='aligned'):
            df.fill_into(out)
        assert out.tolist() == [[0.0]] * 3


def test_fill_into_still_writes_regular_strided_destinations():
    df = DataFrame({'x': [1.0, 2.0, 3.0], 'y': [4.0, 5.0, 6.0]})
    wide = np.zeros((3, 4))
    df.fill_into(wide[:, ::2])
    assert wide.tolist() == [[1.0, 0.0, 4.0, 0.0], [2.0, 0.0, 5.0, 0.0], [3.0, 0.0, 6.0, 0.0]]
    fortran = np.zeros((3, 2), order='F', dtype='float32')
    df.fill_into(fortran)
    assert fortran.tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]


# --- a frame without columns ------------------------------------------------------

def test_loc_takes_every_column_of_a_frame_without_columns():
    assert DataFrame({}).loc[:, :].shape == (0, 0)
    empty = DataFrame({'a': [1, 2]})[[]]
    assert empty.loc[:, :].shape == (2, 0)
    assert empty.loc[0:1, :].shape == (2, 0)
    row = empty.loc[0, :]
    assert len(row.to_dict()) == 0


def test_loc_column_slices_keep_their_inclusive_ends():
    df = DataFrame({'a': [1], 'b': [2], 'c': [3]})
    assert df.loc[:, :].columns == ['a', 'b', 'c']
    assert df.loc[:, 'b':].columns == ['b', 'c']
    assert df.loc[:, :'b'].columns == ['a', 'b']
    assert df.loc[:, 'c':'a'].columns == []


# --- re-entrant calls --------------------------------------------------------------

READS = [
    lambda df: df.iat[0, 0],
    lambda df: df.at[0, 'a'],
    lambda df: df.iloc[0, 0],
    lambda df: df.loc[0, 'a'],
    lambda df: df.iloc[0],
    lambda df: df.loc[0],
]


def _set_iat(df):
    df.iat[0, 0] = 9.0


def _set_at(df):
    df.at[0, 'a'] = 9.0


def _set_iloc(df):
    df.iloc[0, 0] = 9.0


def _set_loc(df):
    df.loc[0, 'a'] = 9.0


WRITES = [_set_iat, _set_at, _set_iloc, _set_loc, lambda df: df.append({'a': 3.0}),
          lambda df: df.append(DataFrame({'a': [3.0]}))]


@pytest.mark.parametrize('touch', READS + WRITES)
def test_touching_a_frame_while_it_is_written_raises_runtime_error(touch):
    """A value converted during a write calls back into the frame being written: the
    inner call is refused with RuntimeError, and the write fails as an ordinary error."""
    df = DataFrame({'a': [1.0, 2.0]})
    seen = []

    class Reenter:
        def __float__(self):
            try:
                touch(df)
            except BaseException as error:
                seen.append(type(error))
                raise
            return 1.0

    with pytest.raises(Exception):
        df['b'] = [Reenter(), 2.0]
    assert seen and all(kind is RuntimeError for kind in seen), seen
    assert df.columns == ['a'] and df['a'].to_list() == [1.0, 2.0]


@pytest.mark.parametrize('self_mask', [False, True])
def test_reentrant_frame_setitem_raises_runtime_error(self_mask):
    df = DataFrame({'a': [1.0, 2.0]})
    key = df if self_mask else 'a'

    class Reenter:
        def __float__(self):
            df[key] = 9.0
            return 1.0

    message = 'Already mutably borrowed' if self_mask else 'Already borrowed'
    with pytest.raises(RuntimeError, match=f'^{message}$'):
        df['b'] = [Reenter(), 2.0]
    assert df.columns == ['a'] and df['a'].to_list() == [1.0, 2.0]
    df['b'] = [3.0, 4.0]
    assert df['b'].to_list() == [3.0, 4.0]


@pytest.mark.parametrize('self_mask', [False, True])
def test_reentrant_series_setitem_raises_runtime_error(self_mask):
    series = DataFrame({'a': [1.0, 2.0]})['a']
    key = series if self_mask else 1

    class Reenter:
        def __float__(self):
            series[key] = 9.0
            return 1.0

    message = 'Already mutably borrowed' if self_mask else 'Already borrowed'
    with pytest.raises(RuntimeError, match=f'^{message}$'):
        series[0] = Reenter()
    assert series.to_list() == [1.0, 2.0]
    series[0] = 3.0
    assert series.to_list() == [3.0, 2.0]


def test_an_indexer_is_not_a_frame_key():
    df = DataFrame({'a': [1.0, 2.0]})
    for indexer in (df.loc, df.iloc, df.at, df.iat):
        with pytest.raises(Exception):
            df[indexer]
        with pytest.raises(Exception):
            df[indexer] = 1.0
    assert df.columns == ['a']


# --- an object array holding itself ---------------------------------------------

def test_a_zero_dimensional_object_array_is_not_column_values():
    cell = np.empty((), dtype=object)
    cell[()] = [1.0, 2.0]
    with pytest.raises(TypeError, match='1-D'):
        DataFrame({'a': cell})


def test_an_object_array_holding_itself_raises_instead_of_overflowing_the_stack():
    code = (
        'import numpy as np, volas\n'
        'a = np.empty((), dtype=object); a[()] = a\n'
        'try:\n'
        '    volas.DataFrame({"a": a})\n'
        'except TypeError as e:\n'
        '    print("TypeError", e)\n'
    )
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, (done.returncode, done.stderr[-300:])
    assert done.stdout.startswith('TypeError') and '1-D' in done.stdout


# --- malformed Arrow streams -----------------------------------------------------

def test_a_stream_of_nullable_struct_rows_is_refused():
    pa = pytest.importorskip('pyarrow')
    rows = pa.chunked_array([pa.array([{'a': 1}, None, {'a': 3}])])
    with pytest.raises(ValueError, match='null rows'):
        DataFrame.from_arrow(rows)
    whole = pa.chunked_array([pa.array([{'a': 1}, {'a': 3}])])
    assert DataFrame.from_arrow(whole)['a'].to_list() == [1, 3]


class _Exported:
    """An Arrow array's capsule pair, its C struct edited as a faulty producer fills it."""

    def __init__(self, array, **fields):
        import ctypes
        self.pair = array.__arrow_c_array__()
        get = ctypes.pythonapi.PyCapsule_GetPointer
        get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
        head = ctypes.cast(get(self.pair[1], b'arrow_array'), ctypes.POINTER(ctypes.c_int64))
        for name, value in fields.items():   # length, null_count, offset: the first three int64s
            head[['length', 'null_count', 'offset'].index(name)] = value

    def __arrow_c_array__(self, requested_schema=None):
        return self.pair


@pytest.mark.parametrize('kind', ['string', 'large_string'])
def test_an_empty_string_array_is_checked_before_it_is_built(kind):
    pa = pytest.importorskip('pyarrow')
    dtype = getattr(pa, kind)()
    raw = pa.py_buffer(bytearray(32))
    misaligned = pa.Array.from_buffers(dtype, 0, [None, raw.slice(1, 16), pa.py_buffer(b'')])
    with pytest.raises(ValueError, match='not aligned'):
        volas.Series.from_arrow(misaligned)
    empty = pa.array([], type=dtype)
    for fields, message in (({'offset': 1 << 62}, 'out of range'), ({'offset': -1}, 'out of range'),
                            ({'null_count': 5}, 'a null count of 5 for 0 cells')):
        with pytest.raises(ValueError, match=message):
            volas.Series.from_arrow(_Exported(empty, **fields))
    assert volas.Series.from_arrow(_Exported(empty)).to_list() == []
    assert volas.Series.from_arrow(pa.array(['a', 'b'], type=dtype).slice(2)).to_list() == []


# --- dates at the end of the calendar -------------------------------------------

@pytest.mark.parametrize('text, fmt', [
    ('+25252734927768524-W53-7', '%G-W%V-%u'),
    ('-25252734927768524-W01-1', '%G-W%V-%u'),
    ('25252734927768524 53 6', '%Y %U %w'),
    ('25252734927768524 53 6', '%Y %W %w'),
])
def test_a_week_date_past_the_calendar_does_not_match(text, fmt):
    with pytest.raises(ValueError, match='does not match'):
        volas.to_datetime([text], format=fmt)
    assert volas.to_datetime(['2026-W53-7'], format='%G-W%V-%u').to_list()[0].year == 2027


# --- extreme integers --------------------------------------------------------------

@pytest.mark.parametrize('n', [I64_MIN, I64_MIN + 1, -6, -5, -1, 0, 1, 5, 6, I64_MAX])
def test_head_and_tail_clamp_every_count(n):
    values = [1, 2, 3, 4, 5]
    df = DataFrame({'a': values})
    assert df['a'].tail(n).to_list() == (values[-n:] if n else [])
    assert df['a'].head(n).to_list() == values[:n]
    assert df.tail(n)['a'].to_list() == (values[-n:] if n else [])
    assert df.head(n)['a'].to_list() == values[:n]


@pytest.mark.parametrize('n', [I64_MIN, I64_MIN + 1, I64_MAX])
@pytest.mark.parametrize('values', [[1.0, 2.0, 3.0], [1, 2, 3], [True, False, True], ['a', 'b', 'c']])
def test_shift_past_every_row_is_all_missing(n, values):
    df = DataFrame({'a': values})
    assert df['a'].shift(n).isna().to_list() == [True] * 3
    assert df.shift(n)['a'].isna().to_list() == [True] * 3


@pytest.mark.parametrize('n', [I64_MIN, I64_MIN + 1, I64_MAX])
@pytest.mark.parametrize('values', [[1.0, 2.0, 3.0], [1, 2, 3]])
def test_diff_past_every_row_is_all_missing(n, values):
    df = DataFrame({'a': values})
    assert df['a'].diff(n).isna().to_list() == [True] * 3
    assert df.diff(n)['a'].isna().to_list() == [True] * 3


def test_shift_and_diff_keep_their_values_at_ordinary_counts():
    df = DataFrame({'a': [1, 2, 4], 's': ['a', 'b', 'c']})
    assert df['a'].shift(-1).to_list()[:2] == [2, 4] and df['a'].shift(1).to_list()[1:] == [1, 2]
    assert df['s'].shift(-2).to_list()[0] == 'c' and df['s'].shift(2).to_list()[2] == 'a'
    assert df['a'].diff(-1).to_list()[:2] == [-1, -2] and df['a'].diff(1).to_list()[1:] == [1, 2]


# --- float_format precision --------------------------------------------------------

@pytest.mark.parametrize('spec', ['%.1075f', '%.65536f', '%.70000e', '%.2147483648g', '%.100000000000f',
                                  '%.18446744073709551616f'])
def test_float_format_precision_past_a_float64_is_refused(spec):
    df = DataFrame({'a': [10.0]})
    for render in (lambda: df.to_csv(float_format=spec), lambda: df.to_string(float_format=spec),
                   lambda: df['a'].to_string(float_format=spec)):
        with pytest.raises(ValueError, match='float_format'):
            render()


def test_float_format_writes_every_digit_a_float64_has():
    tiny = 5e-324
    for value in (tiny, 0.1, 1.0 / 3.0, 123456.789):
        text = DataFrame({'a': [value]}).to_csv(float_format='%.1074f', index=False)
        assert text.splitlines()[1] == '%.1074f' % value
    assert DataFrame({'a': [0.5]}).to_csv(float_format='%.3f', index=False).splitlines()[1] == '0.500'
