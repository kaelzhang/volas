"""One decision of what a column input materializes to, before and after construction.

`DataFrame(data, dtype=...)` refuses a cast from the dtypes alone, before it reads a
value, so the dtype it plans for an input must be the dtype that input reads as: then
casting on construction and casting the constructed frame (`astype`) are the same
cast. Checked exhaustively over every NumPy and pandas numeric width, in every container
volas reads them from, against every cast target; and an index refused by its dtype
names the dtype the labels read as.
"""

import numpy as np
import pandas as pd
import pytest

import volas

NUMPY_DTYPES = ['i1', 'i2', 'i4', 'i8', 'u1', 'u2', 'u4', 'u8', 'f2', 'f4', 'f8', '?']
NULLABLE_DTYPES = ['Int8', 'Int16', 'Int32', 'Int64', 'UInt8', 'UInt16', 'UInt32', 'UInt64',
                   'Float32', 'Float64', 'boolean']
TARGETS = ['float64', 'float32', 'int64', 'int32', 'bool', 'str',
           'datetime64[ns]', 'datetime64[us]', 'datetime64[ms]', 'datetime64[s]']


def _values(dtype, n):
    return np.array([True, False][:n] if dtype in ('?', 'boolean') else [1, 2][:n], dtype=dtype)


def _sources():
    """Every container of every width: a NumPy array, a masked array, a pandas Series
    and Index of a NumPy dtype, a pandas nullable Series — two values and none."""
    out = []
    for n in (2, 0):
        for dtype in NUMPY_DTYPES:
            out.append((f'ndarray-{dtype}-{n}', lambda d=dtype, n=n: _values(d, n)))
            out.append((f'masked-{dtype}-{n}', lambda d=dtype, n=n: np.ma.masked_array(_values(d, n))))
            out.append((f'series-{dtype}-{n}', lambda d=dtype, n=n: pd.Series(_values(d, n))))
            if dtype != 'f2':  # pandas has no float16 Index
                out.append((f'index-{dtype}-{n}', lambda d=dtype, n=n: pd.Index(_values(d, n))))
        for dtype in NULLABLE_DTYPES:
            out.append((f'nullable-{dtype}-{n}',
                        lambda d=dtype, n=n: pd.Series(pd.array(_values('?' if d == 'boolean' else 'i8', n), dtype=d))))
    return out


SOURCES = _sources()


def _outcome(make):
    try:
        column = make()['a']
    except Exception as exc:  # the refusal itself is the outcome compared
        return type(exc).__name__, str(exc)
    return column.dtype, repr(column.to_list())


@pytest.mark.parametrize('target', TARGETS)
@pytest.mark.parametrize('name, source', SOURCES, ids=[name for name, _ in SOURCES])
def test_casting_on_construction_is_casting_the_constructed_frame(name, source, target):
    on_construction = _outcome(lambda: volas.DataFrame({'a': source()}, dtype=target))
    afterwards = _outcome(lambda: volas.DataFrame({'a': source()}).astype({'a': target}))
    assert on_construction == afterwards


@pytest.mark.parametrize('name, source', SOURCES, ids=[name for name, _ in SOURCES])
def test_an_index_refused_by_its_dtype_names_the_dtype_its_labels_read_as(name, source):
    read_as = volas.DataFrame({'a': source()})['a'].dtype
    rows = len(source())
    try:
        frame = volas.DataFrame({'x': list(range(rows))}, index=source())
    except TypeError as exc:
        assert str(exc) == f'cannot use a {read_as} column as an index (only datetime / integer / string)'
        assert read_as in ('float64', 'float32', 'bool')
    else:
        assert read_as in ('int64', 'int32', 'str')
        assert list(frame.index) == volas.DataFrame({'a': source()})['a'].to_list()


@pytest.mark.parametrize(('source', 'dtype'), [
    (pd.Series([1, 2], dtype='int32'), 'int32'),
    (pd.Index(np.array([1, 2], 'int32')), 'int32'),
    (pd.Series([1.0, 2.0], dtype='float32'), 'float32'),
    (pd.Index(np.array([1.0, 2.0], 'float32')), 'float32'),
], ids=['series-int32', 'index-int32', 'series-float32', 'index-float32'])
def test_a_narrow_pandas_column_keeps_its_width_on_an_epoch_cast(source, dtype):
    # a pandas int32 / float32 column is read at its own width, as a NumPy array of it
    # is: an epoch cast refuses it naming that dtype
    assert volas.DataFrame({'a': source})['a'].dtype == dtype
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({'a': source}, dtype='datetime64[s]')
    assert str(refused.value) == f'cannot read a {dtype} column as an epoch timestamp (need int64)'


class _ArrayLike:
    """A 1-D sequence declaring a NumPy `dtype`, not a NumPy array or a pandas object."""

    ndim = 1

    def __init__(self, values, dtype):
        self.values, self.dtype = list(values), dtype

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)


class _SequenceArrayLike(_ArrayLike):
    def __getitem__(self, i):
        return self.values[i]


class _KindOnly:
    kind = 'i'


VALUE_ERROR = 'column values must be a 1-D numeric array, a list of numbers, or a list of strings'
BINARY_ERROR = 'NumPy byte-string and void values hold bytes, and bytes have no volas dtype'


@pytest.mark.parametrize('source, want', [
    # an integer, float or text dtype reads the items as that dtype
    (_SequenceArrayLike([1, 2], np.dtype('i8')), ('int64', [1, 2])),
    (_SequenceArrayLike([1.5, 2], np.dtype('f8')), ('float64', [1.5, 2.0])),
    (_SequenceArrayLike(['x', 'yz'], np.dtype('U2')), ('str', ['x', 'yz'])),
    # a dtype with no item size decides nothing: the values are read as any sequence's
    (_SequenceArrayLike([1, 2], _KindOnly()), ('int64', [1, 2])),
    # a declared byte-string dtype is refused by its kind, before any item is read
    (_SequenceArrayLike([b'a'], np.dtype('S1')), ('UnsupportedDTypeError', BINARY_ERROR)),
    # an array-like that is no sequence holds no column values
    (_ArrayLike([1, 2], np.dtype('i8')), ('TypeError', VALUE_ERROR)),
], ids=['int64', 'float64', 'text', 'kind-only', 'bytes', 'not-a-sequence'])
def test_another_array_like_reads_as_its_dtype_decides(source, want):
    def frame():
        return volas.DataFrame({'a': source})
    kind, value = want
    is_error = kind in ('TypeError', 'UnsupportedDTypeError')
    assert _outcome(frame) == (kind, value if is_error else repr(value))
    if not is_error:
        assert _outcome(lambda: volas.DataFrame({'a': source}, dtype='str')) == \
            _outcome(lambda: frame().astype({'a': 'str'}))


@pytest.mark.parametrize('values, message', [
    (pd.Series(np.zeros(2, 'c16')), 'complex values have no volas dtype'),
    (pd.Series(np.zeros(2, 'm8[ns]')), 'timedelta values have no volas dtype'),
], ids=['complex', 'timedelta'])
def test_assigning_a_pandas_column_with_no_volas_dtype_is_refused(values, message):
    frame = volas.DataFrame({'a': [1.0, 2.0]})
    with pytest.raises(TypeError, match=message):
        frame['b'] = values
    assert list(frame.columns) == ['a']
