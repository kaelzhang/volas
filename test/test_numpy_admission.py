"""Admission of NumPy arrays into Rust: one rule for every array a constructor, an
assignment or a pickle restore reads, and for every destination ``fill_into`` writes.

An array is read by its own layout — whatever its start, stride or byte order, and
whatever Python methods a subclass overrides (none of them is called) — and a bool
array by the value of each byte. A destination is refused unless Rust can write every
cell through exactly one index. Nothing reaches Rust as a misaligned reference, an
aliased mutable view or a ``bool`` byte other than 0 / 1.
"""

from __future__ import annotations

from fractions import Fraction
import pickle
import subprocess
import sys

import numpy as np
import pytest

import volas_rs
from volas import DataFrame, errors, to_datetime

CALLS: list[str] = []


class Overriding(np.ndarray):
    """An ndarray subclass whose Python-level methods hand back the array itself and
    record that they were called: admission must not depend on any of them."""

    def copy(self, *_args, **_kwargs):
        CALLS.append('copy')
        return self

    def astype(self, *_args, **_kwargs):
        CALLS.append('astype')
        return self

    def view(self, *_args, **_kwargs):
        CALLS.append('view')
        return self

    def __array__(self, *_args, **_kwargs):
        CALLS.append('__array__')
        return self


@pytest.fixture(autouse=True)
def _no_calls():
    CALLS.clear()
    yield
    CALLS.clear()


def laid_out(values, dtype, offset=0, stride=None) -> np.ndarray:
    """`values` as `dtype` in a buffer of its own, starting `offset` bytes in, one
    element every `stride` bytes (default: the item size)."""
    dtype = np.dtype(dtype)
    stride = dtype.itemsize if stride is None else stride
    buffer = bytearray(offset + stride * len(values) + dtype.itemsize + 8)
    array = np.ndarray((len(values),), dtype=dtype, buffer=buffer, offset=offset, strides=(stride,))
    array[:] = np.asarray(values).astype(dtype)
    return array


LAYOUTS = [(0, 9), (1, 9), (1, 8), (3, 16), (0, 16)]
NUMERIC = ['float64', 'float32', 'int64', 'int32', 'uint64']


def element(dtype, stride_over):
    return np.dtype(dtype).itemsize + stride_over


# --- the constructor ---------------------------------------------------------------

@pytest.mark.parametrize('dtype', NUMERIC)
@pytest.mark.parametrize('offset, over', [(0, 1), (1, 1), (1, 0), (3, 8), (0, 8)])
def test_a_subclass_cannot_defeat_the_constructor_layout_rule(dtype, offset, over):
    plain = laid_out([1, 2, 3], dtype, offset, element(dtype, over))
    built = DataFrame({'x': plain.view(Overriding)})
    assert built['x'].to_list() == [1, 2, 3]
    assert CALLS == []   # the admission reads the array itself, never its overrides
    expected = 'int64' if dtype == 'uint64' else dtype
    assert built.dtypes['x'] == expected


def test_a_subclass_cannot_defeat_the_constructor_layout_rule_for_datetimes():
    stamps = np.array(['2026-01-01', '2026-01-02', '2026-01-03'], dtype='datetime64[ns]')
    for offset, stride in LAYOUTS:
        array = laid_out(stamps, 'datetime64[ns]', offset, stride).view(Overriding)
        assert DataFrame({'x': array})['x'].to_list() == DataFrame({'x': stamps})['x'].to_list()


@pytest.mark.parametrize('offset, stride', [(0, 1), (1, 1), (0, 2), (1, 3)])
def test_a_bool_array_is_read_by_byte_value_without_its_overrides(offset, stride):
    raw = laid_out([0, 2, 255, 1], 'uint8', offset, stride)
    bits = raw.view(bool).view(Overriding) if stride == 1 else np.ndarray(
        (4,), dtype=bool, buffer=raw.base, offset=offset, strides=(stride,)).view(Overriding)
    s = DataFrame({'b': bits})['b']
    assert CALLS == []
    assert s.to_list() == [False, True, True, True]
    assert s.sum() == 3 and (~s).to_list() == [True, False, False, False]


@pytest.mark.parametrize('dtype', ['uint8', 'uint16', 'uint32'])
def test_a_small_unsigned_subclass_widens_without_its_overrides(dtype):
    # `astype` returning the array itself must not send the constructor round forever
    code = (
        'import numpy as np, volas\n'
        'class O(np.ndarray):\n'
        '    def astype(self, *a, **k): return self\n'
        '    def copy(self, *a, **k): return self\n'
        f'a = np.array([1, 2, 3], dtype="{dtype}").view(O)\n'
        'print(volas.DataFrame({"x": a})["x"].to_list(), volas.DataFrame({"x": a}).dtypes["x"])\n'
    )
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, (done.returncode, done.stderr[-400:])
    assert done.stdout.strip() == '[1, 2, 3] int64'


@pytest.mark.parametrize('dtype', ['uint8', 'uint16', 'uint32'])
def test_a_two_dimensional_small_unsigned_array_is_not_column_values(dtype):
    with pytest.raises(TypeError, match='1-D'):
        DataFrame({'x': np.zeros((2, 2), dtype=dtype).view(Overriding)})
    assert CALLS == []


@pytest.mark.parametrize('values', [
    np.zeros((0, 3), dtype='int64'),
    np.array([[2**53 + 1], [2**53 + 2]]),
    np.array([[True], [False]]),
    np.array(2),
    np.array([[1]], dtype=object),
    np.ma.array([[1]], mask=[[True]]),
])
def test_a_mapping_column_requires_a_one_dimensional_array(values):
    with pytest.raises(TypeError, match='column values must be a 1-D array'):
        DataFrame({'x': values})


@pytest.mark.parametrize('values', [
    [np.ulonglong(2**63)],
    [np.ulonglong(2**63), None],
    [np.array(2**63, dtype='uint64')],
])
def test_list_inference_rejects_unsigned_integer_overflow(values):
    with pytest.raises(OverflowError, match='does not fit int64'):
        DataFrame({'x': values})


@pytest.mark.parametrize('values', [
    [np.longlong(2**53 + 1), 1.5],
    [2**53 + 1, np.longdouble(1.5)],
    [2**53 + 1, Fraction(3, 2)],
    [2**53 + 1, np.array(1.5)],
    [np.array(2**53 + 1), 1.5],
])
def test_mixed_scalar_inference_never_rounds_a_large_integer(values):
    with pytest.raises(errors.PrecisionLossError, match='float64'):
        DataFrame({'x': values})


def test_a_masked_array_still_requires_one_dimensional_values():
    values = np.ma.array(np.array([[1.0], [2.0]]), mask=[[False], [False]])
    with pytest.raises(TypeError, match='column values must be a 1-D array'):
        DataFrame({'x': values})


def test_a_masked_object_array_checks_only_present_integers():
    values = np.array([2**53 + 1, 1.5], dtype=object)
    with pytest.raises(ValueError, match='not exactly representable as float64'):
        DataFrame({'x': np.ma.array(values, mask=[False, False])})
    masked = DataFrame({'x': np.ma.array(values, mask=[True, False])})['x']
    assert masked.dtype == 'float64' and masked.isna().to_list() == [True, False]
    assert masked.to_list()[1] == 1.5


def test_three_tuple_is_not_a_public_masked_column_channel():
    with pytest.raises(TypeError):
        DataFrame({'x': ([1, 2], [False, True], 'int64')})
    with pytest.raises(TypeError):
        DataFrame({'x': ([1.0, 2.0], [False, True], 'float64')})


@pytest.mark.parametrize('values', [[np.array([1.0]), np.array([2.0])], [None, np.array([1])]])
def test_a_list_cell_cannot_be_a_non_scalar_array(values):
    with pytest.raises(TypeError, match='column list elements must be scalars'):
        DataFrame({'x': values})


def test_a_zero_dimensional_duration_is_not_a_numeric_column_cell():
    with pytest.raises(TypeError, match='timedelta values have no volas dtype'):
        DataFrame({'x': [np.array(np.timedelta64(1, 'ns'))]})


def test_list_inference_preserves_each_masked_scalar_as_a_missing_cell():
    from volas import NA

    hidden = np.ma.array(np.ulonglong(2**63), mask=True)
    values = [1, hidden, 2, hidden, 3]
    assert DataFrame({'x': values})['x'].to_list() == [1, NA, 2, NA, 3]


@pytest.mark.parametrize('value', [np.complex64(1 + 2j), np.clongdouble(1 + 2j)])
def test_numpy_complex_scalars_cannot_drop_their_imaginary_part_in_a_column(value):
    with pytest.raises(TypeError, match='complex values have no volas dtype'):
        DataFrame({'x': [value]})


def test_integer_scalar_variants_and_exact_mixed_values_still_infer():
    assert DataFrame({'x': [np.longlong(2**53 + 1), np.array(2)]})['x'].to_list() == [2**53 + 1, 2]
    assert DataFrame({'x': [np.ulonglong(4), Fraction(3, 2)]})['x'].to_list() == [4.0, 1.5]


@pytest.mark.parametrize('tz', [None, 'America/New_York'])
def test_pandas_datetime_series_uses_its_native_utc_values(tz):
    pd = pytest.importorskip('pandas')
    stamps = pd.date_range('2024-07-01 12:00:00.000001', periods=2, tz=tz).as_unit('us')
    values = pd.Series([stamps[0], pd.NaT, stamps[1]], dtype=stamps.dtype)
    expected = values.values.astype('datetime64[ns]').view('int64')
    for result in (lambda: DataFrame({'t': values})['t'], lambda: to_datetime(values),
                   lambda: to_datetime(values.array)):
        column = result()
        assert column.dtype == 'datetime64[ns]'
        np.testing.assert_array_equal(column.to_numpy().view('int64'), expected)


def test_pandas_datetime_index_preserves_its_zone_and_native_utc_values():
    pd = pytest.importorskip('pandas')
    stamps = pd.date_range('2024-07-01 12:00:00.000001', periods=2, tz='America/New_York').as_unit('us')
    df = DataFrame({'x': [1, 2]}, index=stamps)
    assert df.tz == 'America/New_York'
    np.testing.assert_array_equal(df.index, stamps.values.astype('datetime64[ns]'))


def test_a_numpy_datetime_scalar_is_not_an_entire_column():
    with pytest.raises(TypeError, match='column values must be a 1-D array'):
        DataFrame({'t': np.datetime64('2024-01-01')})


def test_array_likes_other_than_ndarrays_convert_through_their_own_methods():
    pd = pytest.importorskip('pandas')
    assert DataFrame({'u': pd.Series([1, 2], dtype='uint8')}).dtypes['u'] == 'int64'
    assert DataFrame({'u': pd.Series([1, 2], dtype='uint8')})['u'].to_list() == [1, 2]
    assert DataFrame({'o': pd.Series(['a', 'b'], dtype=object)})['o'].to_list() == ['a', 'b']


# --- byte order ----------------------------------------------------------------------

SWAPPED = {'>f8': 'float64', '>f4': 'float32', '>i8': 'int64', '>i4': 'int32',
           '>u8': 'int64', '>u4': 'int64', '>u2': 'int64'}
if sys.byteorder == 'big':   # pragma: no cover - the non-native order is little-endian there
    SWAPPED = {'<' + k[1:]: v for k, v in SWAPPED.items()}


@pytest.mark.parametrize('source, dtype', list(SWAPPED.items()))
@pytest.mark.parametrize('offset, over', [(0, 0), (1, 1), (0, 8)])
def test_a_non_native_byte_order_keeps_its_dtype(source, dtype, offset, over):
    array = laid_out([1, 2, 3], source, offset, element(source, over))
    for values in (array, array.view(Overriding)):
        built = DataFrame({'x': values})
        assert built.dtypes['x'] == dtype
        assert built['x'].to_list() == [1, 2, 3]
    assert CALLS == []


def test_a_non_native_uint64_past_int64_raises_overflow():
    with pytest.raises(OverflowError, match='int64'):
        DataFrame({'x': np.array([2**63], dtype='>u8' if sys.byteorder == 'little' else '<u8')})


# --- fill_into destinations ---------------------------------------------------------

def strided(buffer, shape, strides):
    """A writeable view of `buffer` stepping `strides` elements, started where every
    element it reaches lies inside the buffer; returns the view and its start."""
    start = -sum(min(0, (n - 1) * s) for n, s in zip(shape, strides) if n)
    size = buffer.itemsize
    view = np.lib.stride_tricks.as_strided(buffer[start:], shape=shape, strides=tuple(s * size for s in strides),
                                           writeable=True)
    return view, start


def addresses(shape, strides, start):
    """The buffer index of each cell of a 2-D view."""
    rows, columns = (np.arange(n) * s for n, s in zip(shape, strides))
    return start + np.add.outer(rows, columns)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('strides', [(0, 1), (1, 1), (1, 0), (0, 0), (1, 2), (2, 4), (-1, 2), (1, -2), (-2, -4)])
def test_fill_into_refuses_a_destination_with_aliased_cells(dtype, strides):
    # each layout reaches one element through two indices (`(1, 2)`: cells (2, 0) and
    # (0, 1) are both element 2)
    df = DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
    buffer = np.zeros(16, dtype=dtype)
    out, start = strided(buffer, (3, 2), strides)
    assert len(set(addresses((3, 2), strides, start).ravel().tolist())) < 6
    with pytest.raises(ValueError, match='two indices'):
        df.fill_into(out)
    assert buffer.tolist() == [0.0] * 16


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('shape, strides', [
    ((3, 2), (2, 3)), ((2, 3), (3, 2)),                        # interleaved, and its transpose
    ((3, 2), (-2, 3)), ((3, 2), (2, -3)), ((3, 2), (-2, -3)),  # reversed axes
    ((2, 3), (-3, 2)), ((3, 2), (3, 2)), ((2, 3), (2, 3)), ((3, 3), (3, 4)),
])
def test_fill_into_writes_interleaved_destinations_that_hold_each_cell_once(dtype, shape, strides):
    # crossing address spans are not shared elements: `(3, 2)` stepping `(2, 3)`
    # reaches elements 0, 3, 2, 5, 4, 7 — each once
    rows, columns = shape
    df = DataFrame({f'c{k}': [float(10 * k + i + 1) for i in range(rows)] for k in range(columns)})
    expected = np.array([[10 * k + i + 1 for k in range(columns)] for i in range(rows)], dtype=dtype)
    buffer = np.full(32, -1.0, dtype=dtype)
    out, start = strided(buffer, shape, strides)
    reached = addresses(shape, strides, start)
    assert len(set(reached.ravel().tolist())) == rows * columns
    df.fill_into(out)
    assert out.tolist() == expected.tolist()
    written = np.full(32, -1.0, dtype=dtype)
    written[reached] = expected
    assert buffer.tolist() == written.tolist()  # every cell once, nothing else touched


def test_fill_into_admits_exactly_the_layouts_that_hold_each_cell_once():
    # brute force over small layouts: a destination is written iff its cells reach
    # distinct elements, and then each cell holds its own value and nothing else changes
    names = ['c0', 'c1', 'c2', 'c3']
    for rows in range(5):
        df = DataFrame({name: [float(10 * k + i + 1) for i in range(rows)] for k, name in enumerate(names)})
        for columns in range(5):
            expected = [[float(10 * k + i + 1) for k in range(columns)] for i in range(rows)]
            for a in range(-5, 6):
                for b in range(-5, 6):
                    case = (rows, columns, a, b)
                    buffer = np.zeros(48)
                    out, start = strided(buffer, (rows, columns), (a, b))
                    reached = addresses((rows, columns), (a, b), start).ravel().tolist()
                    if len(set(reached)) < len(reached):
                        with pytest.raises(ValueError, match='two indices'):
                            df.fill_into(out, columns=names[:columns])
                        assert not buffer.any(), case
                        continue
                    df.fill_into(out, columns=names[:columns])
                    assert out.tolist() == expected, case
                    assert np.count_nonzero(buffer) == rows * columns, case


def test_fill_into_writes_every_destination_without_aliased_cells():
    df = DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0]})
    expected = [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    reversed_rows = np.zeros((3, 2))[::-1]
    df.fill_into(reversed_rows)
    assert reversed_rows.tolist() == expected
    reversed_columns = np.zeros((3, 2), dtype='float32')[:, ::-1]
    df.fill_into(reversed_columns)
    assert reversed_columns.tolist() == expected
    interleaved = np.zeros(8)
    view = np.lib.stride_tricks.as_strided(interleaved, shape=(3, 2), strides=(16, 8), writeable=True)
    df.fill_into(view[:, :1], columns=['a'])
    assert interleaved.tolist() == [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0]
    # an axis of one cell may have any stride: no two indices reach one element
    one_row = np.lib.stride_tricks.as_strided(np.zeros(2), shape=(1, 2), strides=(0, 8), writeable=True)
    DataFrame({'a': [1.0], 'b': [2.0]}).fill_into(one_row)
    assert one_row.tolist() == [[1.0, 2.0]]
    one_column = np.lib.stride_tricks.as_strided(np.zeros(3), shape=(3, 1), strides=(8, 0), writeable=True)
    df.fill_into(one_column, columns=['b'])
    assert one_column.tolist() == [[4.0], [5.0], [6.0]]
    empty = np.lib.stride_tricks.as_strided(np.zeros(1), shape=(0, 2), strides=(0, 0), writeable=True)
    DataFrame({'a': [], 'b': []}).fill_into(empty)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_fill_into_checks_the_shape_before_seeing_a_destination_of_no_cell(dtype):
    # NumPy lays out `(3, 0)` with strides `(0, itemsize)`: no cell, nothing to write,
    # and the shape — not the layout — decides whether it is the right destination.
    df = DataFrame({'a': [1.0, 2.0, 3.0]})
    columns = np.empty((3, 0), dtype=dtype)
    assert columns.strides[0] == 0
    df.fill_into(columns, columns=[])
    with pytest.raises(ValueError, match=r'shape \[3, 0\] does not match'):
        df.fill_into(columns)
    rows = np.empty((0, 1), dtype=dtype)
    DataFrame({'a': []}).fill_into(rows)
    with pytest.raises(ValueError, match=r'shape \[0, 1\] does not match'):
        df.fill_into(rows)


def test_fill_into_writes_nothing_through_an_empty_destination_of_any_layout():
    # a reversed empty axis points past its allocation: there is no cell to reach
    reversed_rows = np.lib.stride_tricks.as_strided(np.zeros(2), shape=(0, 2), strides=(-16, 8), writeable=True)
    DataFrame({'a': [], 'b': []}).fill_into(reversed_rows)
    buffer = np.zeros(3)
    reversed_columns = np.lib.stride_tricks.as_strided(buffer, shape=(3, 0), strides=(8, -8), writeable=True)
    DataFrame({'a': [1.0, 2.0, 3.0]}).fill_into(reversed_columns, columns=[])
    assert buffer.tolist() == [0.0] * 3


# --- the pickle restore ---------------------------------------------------------------

def state_of(value):
    reader, (state,) = value.__reduce__()
    assert reader is volas_rs._unpickle
    return state


def restored_column(dtype, values, na=None):
    state = state_of(DataFrame({'x': [1.0, 2.0, 3.0]})['x'])
    state['column'] = (dtype, values, na)
    return volas_rs._unpickle(state)


@pytest.mark.parametrize('dtype', ['float64', 'float32', 'int64', 'int32'])
@pytest.mark.parametrize('offset, over', [(0, 1), (1, 1), (1, 0), (3, 8)])
def test_the_restore_reads_column_values_by_their_layout(dtype, offset, over):
    for values in (laid_out([1, 2, 3], dtype, offset, element(dtype, over)),):
        for array in (values, values.view(Overriding)):
            s = restored_column(dtype, array)
            assert s.to_list() == [1, 2, 3] and s.dtype == dtype
    assert CALLS == []


def test_the_restore_reads_datetime_values_and_index_labels_by_their_layout():
    ns = np.array([1_700_000_000_000_000_000, 1_700_000_060_000_000_000, 1_700_000_120_000_000_000])
    source = DataFrame({'x': [1.0, 2.0, 3.0], 't': ns.astype('datetime64[ns]')}, index=ns.astype('datetime64[ns]'))
    for offset, stride in LAYOUTS:
        state = state_of(source)
        labels = laid_out(ns, 'int64', offset, stride).view(Overriding)
        state['index'] = {**state['index'], 'labels': labels}
        state['columns'][1] = ('datetime64[ns]', laid_out(ns, 'int64', offset, stride), None)
        assert volas_rs._unpickle(state).equals(source)
        series_state = state_of(DataFrame({'x': [1.0, 2.0, 3.0]}, index=[5, 6, 7])['x'])
        series_state['index'] = {**series_state['index'], 'labels': laid_out([5, 6, 7], 'int64', offset, stride)}
        assert list(volas_rs._unpickle(series_state).index) == [5, 6, 7]
    assert CALLS == []


@pytest.mark.parametrize('offset, stride', [(0, 1), (1, 3)])
def test_the_restore_reads_bool_values_and_validity_by_byte_value(offset, stride):
    def bools(raw):
        backing = laid_out(raw, 'uint8', offset, stride)
        return np.ndarray((len(raw),), dtype=bool, buffer=backing.base, offset=offset, strides=(stride,))

    s = restored_column('bool', bools([0, 2, 255]))
    assert s.to_list() == [False, True, True]
    assert s.astype('int64').to_list() == [0, 1, 1]
    assert s.sum() == 2 and (~s).to_list() == [True, False, False]
    masked = restored_column('int64', laid_out([10, 20, 30], 'int64', 1, 9), bools([0, 128, 0]))
    assert masked.isna().to_list() == [False, True, False]
    assert masked.to_list()[0] == 10 and masked.to_list()[2] == 30


def test_the_restore_refuses_a_validity_of_another_length_or_dtype():
    with pytest.raises(ValueError, match='NA bitmap of 1 cells for 3 values'):
        restored_column('int64', np.array([10, 20, 30]), np.array([True]))
    with pytest.raises(ValueError, match='NA bitmap of 4 cells for 3 values'):
        restored_column('str', ['a', 'b', 'c'], np.ones(4, dtype=bool))
    for dtype, values in (('float64', np.array([1.0, 2.0, 3.0])), ('float32', np.ones(3, 'float32')),
                          ('datetime64[ns]', np.arange(3))):
        restored = restored_column(dtype, values, np.array([False, True, False]))
        assert restored.isna().to_list() == [False, True, False]
        assert str(restored.dtype) == dtype
        with pytest.raises(ValueError, match='a dense column must omit its NA bitmap'):
            restored_column(dtype, values, np.zeros(3, dtype=bool))
        with pytest.raises(ValueError, match='NA bitmap of 1 cells for 3 values'):
            restored_column(dtype, values, np.ones(1, dtype=bool))
    with pytest.raises(ValueError, match='NA bitmap is not a 1-D bool array'):
        restored_column('int64', np.array([10, 20, 30]), np.ones(3, dtype='uint8'))
    with pytest.raises(ValueError, match='int64 values are not a 1-D int64 array'):
        restored_column('int64', np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match='bool values are not a 1-D bool array'):
        restored_column('bool', np.array([0, 1, 1], dtype='uint8'))
    state = state_of(DataFrame({'x': [1.0]}, index=[4])['x'])
    state['index'] = {**state['index'], 'labels': np.array([4.0])}
    with pytest.raises(ValueError, match='the index labels are not a 1-D int64 array'):
        volas_rs._unpickle(state)


def bars(n, start=0):
    close = 100 + np.sin(np.arange(start, start + n) / 3.0) * 5
    return DataFrame({'open': close + 0.1, 'high': close + 1, 'low': close - 1, 'close': close,
                      'volume': np.arange(start, start + n) + 5.0})


def words_of(state):
    """Every continuation word array of a frame state, by where it sits."""
    found = {}
    for column in state['computed']:
        name = column['name']
        if column['state'] is not None:
            found[name, 'state'] = column['state']['words']
        if column['state_before_last'] is not None:
            found[name, 'state_before_last'] = column['state_before_last']['words']
        if column['checkpoint'] is not None and column['checkpoint']['state'] is not None:
            found[name, 'checkpoint'] = column['checkpoint']['state']
    return found


def relaid(state, offset, stride):
    """`state` with every continuation word array moved to the layout."""
    for column in state['computed']:
        at = column['state']
        if at is not None:
            at['words'] = laid_out(at['words'], 'float64', offset, stride).view(Overriding)
        previous = column['state_before_last']
        if previous is not None:
            previous['words'] = laid_out(previous['words'], 'float64', offset, stride)
        point = column['checkpoint']
        if point is not None and point['state'] is not None:
            point['state'] = laid_out(point['state'], 'float64', offset, stride).view(Overriding)
    return state


def continued():
    df = bars(400)
    df['ema:12']
    df['macd']
    return df


def windowed():
    df = DataFrame(bars(400), window=10, max_lookback=['ema:12', 'macd'])
    df.append(bars(300, 400))
    return df


@pytest.mark.parametrize('offset, stride', [(1, 9), (0, 9), (1, 8), (3, 16)])
def test_the_restore_reads_continuation_state_and_checkpoints_by_their_layout(offset, stride):
    kinds = set()
    for make in (continued, windowed):
        source = make()
        expected = words_of(state_of(source))
        kinds |= {kind for _, kind in expected}
        loaded = volas_rs._unpickle(relaid(state_of(source), offset, stride))
        read_back = words_of(state_of(loaded))
        assert read_back.keys() == expected.keys()
        for key, words in expected.items():
            assert read_back[key].tobytes() == np.asarray(words).tobytes(), key
    assert kinds == {'state', 'state_before_last', 'checkpoint'}
    assert CALLS == []


def test_protocol_five_buffers_delivered_at_an_odd_offset_are_read_by_their_layout():
    source = DataFrame({'x': [1.5, 2.5, 3.5], 'n': [1, None, 3], 'b': [True, False, True],
                        'f': np.array([1, 2, 3], dtype='float32')},
                       index=np.array([10, 20, 30]))
    buffers = []
    payload = pickle.dumps(source, protocol=5, buffer_callback=buffers.append)
    assert buffers
    shifted = [memoryview(bytearray(b'\0' + bytes(b.raw())))[1:] for b in buffers]
    assert all(np.frombuffer(m, dtype='uint8').ctypes.data % 2 == 1 for m in shifted)
    loaded = pickle.loads(payload, buffers=shifted)
    assert loaded.equals(source)
    assert loaded['b'].sum() == 2


def test_protocol_five_bool_buffers_holding_other_bytes_read_by_value():
    source = DataFrame({'b': [True, False, True], 'n': [1, None, 3]})
    buffers = []
    payload = pickle.dumps(source, protocol=5, buffer_callback=buffers.append)
    shifted = []
    for buffer in buffers:
        raw = bytearray(b'\0' + bytes(buffer.raw()))
        if raw[1:] in (b'\x01\x00\x01', b'\x00\x01\x00'):  # bool values and NA bitmap
            raw[1:] = bytes(2 * b for b in raw[1:])   # bytes 1 -> 2: still True
        shifted.append(memoryview(raw)[1:])
    loaded = pickle.loads(payload, buffers=shifted)
    s = loaded['b']
    assert s.to_list() == [True, False, True]
    assert s.sum() == 2 and (~s).to_list() == [False, True, False]
    assert (s == True).to_list() == [True, False, True]  # noqa: E712 - the comparison under test
    assert loaded['n'].isna().to_list() == [False, True, False]


class Cells:
    """A sequence by protocol alone (`__len__` / `__getitem__`, iterated through
    `__getitem__`) that is not registered as a `collections.abc.Sequence`."""

    def __init__(self, values):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, i):
        return self.values[i]


def test_an_array_like_dtype_kind_must_be_one_character():
    class ArrayLike(Cells):
        class dtype:
            kind = 'Masked'

    assert DataFrame({'a': ArrayLike([1.5, 2.0])})['a'].to_list() == [1.5, 2.0]


def test_a_protocol_sequence_follows_every_list_rule():
    from decimal import Decimal

    import volas

    hidden = np.ma.masked_array(99, mask=True)
    assert DataFrame({'a': Cells([1, hidden])})['a'].to_list() == DataFrame({'a': [1, hidden]})['a'].to_list() == [1, volas.NA]
    assert DataFrame({'a': Cells([1, volas.NA])})['a'].to_list() == [1, volas.NA]
    assert DataFrame({'a': Cells([1.5, 2])})['a'].to_list() == [1.5, 2.0]
    with pytest.raises(OverflowError, match='int64'):
        DataFrame({'a': Cells([2**63, 2**63 + 1])})
    with pytest.raises(errors.PrecisionLossError):
        DataFrame({'a': Cells([10**18 + 1, 1.5])})  # float64 holds no 10**18 + 1
    with pytest.raises(TypeError, match='Decimal'):
        DataFrame({'a': Cells([Decimal('1.5'), Decimal('2.5')])})


@pytest.mark.parametrize('data, hidden', [
    (np.array([1, 2**63], dtype=np.uint64), 'an integer past int64'),
    (np.array([2020 - 1970, 99999 - 1970], dtype='datetime64[Y]'), 'an instant past datetime64[ns]'),
    (np.array([1, 'garbage'], dtype=object), 'an object of no column dtype'),
])
def test_a_masked_cell_is_never_converted(data, hidden):
    import volas

    masked = np.ma.array(data, mask=[False, True])
    got = DataFrame({'a': masked})['a'].to_list()
    assert got[1] is volas.NA, hidden
    assert got[0] == DataFrame({'a': data[:1]})['a'].to_list()[0]
    df = DataFrame({'a': [1, 2]})
    df['a'] = np.ma.array(data[1], mask=True)  # one masked cell, broadcast
    assert df['a'].to_list() == [volas.NA, volas.NA]


def test_a_pandas_uint64_series_is_read_as_its_array():
    pd = pytest.importorskip('pandas')
    assert DataFrame({'a': pd.Series([1, 2], dtype='uint64')})['a'].to_list() == [1, 2]
    assert DataFrame({'a': pd.Series([1, 2], dtype='uint64')})['a'].dtype == 'int64'
    with pytest.raises(OverflowError, match='int64'):
        DataFrame({'a': pd.Series([2**63], dtype='uint64')})


# --- finite staged coercion: no unbounded Rust recursion -----------------------------


def _assert_subprocess_raises(code, exc_name):
    script = (
        "import sys, volas\n"
        "try:\n"
        + "\n".join(f"    {line}" for line in code.strip().splitlines())
        + f"\nexcept {exc_name}:\n"
        + "    print('OK')\n"
        + "else:\n"
        + "    sys.exit('expected exception')\n"
    )
    run = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, f"rc={run.returncode} stdout={run.stdout!r} stderr={run.stderr!r}"
    assert run.stdout.strip() == 'OK'


@pytest.mark.parametrize('entry', [
    "volas.DataFrame({'a': t})",
    "volas.DataFrame({'a': [1.0, 2.0, 3.0]}, index=t)",
    "df = volas.DataFrame({'a': [1.0, 2.0, 3.0]}); df['b'] = t",
    "df = volas.DataFrame({'a': [1.0, 2.0, 3.0]}); df.loc[:, 'a'] = t",
    "df = volas.DataFrame({'a': [1.0, 2.0, 3.0]}); df.iloc[:, 0] = t",
    "s = volas.DataFrame({'a': [1.0, 2.0, 3.0]})['a']; _ = s + t",
    "s = volas.DataFrame({'a': [1.0, 2.0, 3.0]})['a']; _ = s == t",
    "s = volas.DataFrame({'a': [1.0, 2.0, 3.0]})['a']; s.isin(t)",
    "volas.DataFrame({'a': [1.0, 2.0, 3.0]}).isin(t)",
    "volas.to_datetime(t)",
])
def test_deeply_nested_masked_tuple_raises_type_error_not_sigsegv(entry):
    # 7000 levels exceeds the 8 MiB native stack limit that previously triggered SIGSEGV (rc=-11).
    code = f"""
t = [1.0, 2.0, 3.0]
for _ in range(7000):
    t = (t, [False, False, False], 'float64')
{entry}
"""
    _assert_subprocess_raises(code, 'TypeError')


@pytest.mark.parametrize('via', ['dataframe', 'from_pandas_object', 'from_pandas_nullable', 'list_subclass'])
def test_object_array_like_tolist_returning_non_exact_list_raises_type_error(via):
    if via.startswith('from_pandas'):
        pytest.importorskip('pandas')
    cases = {
        'dataframe': """
import numpy as np
class LoopObj:
    ndim = 1
    dtype = np.dtype('O')
    def __len__(self): return 1
    def tolist(self): return self
volas.DataFrame({'a': LoopObj()})
""",
        'list_subclass': """
import numpy as np
class SubList(list):
    pass
class SubListObj:
    ndim = 1
    dtype = np.dtype('O')
    def __len__(self): return 1
    def tolist(self): return SubList([1.0])
volas.DataFrame({'a': SubListObj()})
""",
        'from_pandas_object': """
import numpy as np, pandas as pd
class LoopObj:
    ndim = 1
    dtype = np.dtype('O')
    def __len__(self): return 1
    def tolist(self): return self
class FakePDF:
    columns = ['a']
    index = pd.RangeIndex(1)
    def __getitem__(self, _): return LoopObj()
volas.DataFrame.from_pandas(FakePDF())
""",
        'from_pandas_nullable': """
import pandas as pd
class SubList(list):
    pass
class LoopNullable:
    dtype = pd.Int64Dtype()
    def __len__(self): return 1
    def isna(self): return pd.Series([False])
    def tolist(self): return SubList([1])
class FakePDF:
    columns = ['a']
    index = pd.RangeIndex(1)
    def __getitem__(self, _): return LoopNullable()
volas.DataFrame.from_pandas(FakePDF())
""",
    }
    _assert_subprocess_raises(cases[via], 'TypeError')


@pytest.mark.parametrize('dtype', ['uint8', 'uint16', 'uint32'])
def test_non_ndarray_unsigned_astype_returning_self_raises_type_error(dtype):
    code = f"""
import numpy as np
class LoopU:
    ndim = 1
    dtype = np.dtype({dtype!r})
    def __len__(self): return 1
    def astype(self, dt): return self
volas.DataFrame({{'a': LoopU()}})
"""
    _assert_subprocess_raises(code, 'TypeError')


def test_non_ndarray_unsigned_bad_rank_or_array_protocol_raises_type_error():
    class TwoDimU:
        ndim = 2
        dtype = np.dtype('uint8')

        def __len__(self):
            return 1

    class WrongKindU:
        ndim = 1
        dtype = np.dtype('uint8')

        def __len__(self):
            return 1

        def __array__(self, dtype=None, copy=None):
            return np.array([1.0], dtype='float64')

    class SelfArrayU:
        ndim = 1
        dtype = np.dtype('uint8')

        def __len__(self):
            return 1

        def __array__(self, dtype=None, copy=None):
            return self

    for bad in (TwoDimU(), WrongKindU()):
        with pytest.raises(TypeError):
            DataFrame({'a': bad})
    with pytest.raises((TypeError, ValueError)):
        DataFrame({'a': SelfArrayU()})


def test_stateful_list_elements_normalize_at_most_once():
    # A 4-element list whose 0-d MaskedArray elements flip mask on call 1, 2, 3, 4:
    # single-pass scalar normalization replaces only element 0 (previously all 4 in 4 recursions).
    calls = [0]

    class FlipMask(np.ma.MaskedArray):
        def __new__(cls, trigger):
            obj = np.ma.array(1.0, mask=False).view(cls)
            obj._trigger = trigger
            obj._count = 0
            return obj

        @property
        def _mask(self):
            c = getattr(self, '_count', None)
            if c is None:
                return np.bool_(False)
            self._count = c + 1
            calls[0] += 1
            return np.bool_(self._count >= self._trigger)

        @_mask.setter
        def _mask(self, v):
            pass

    # 6 elements with triggers 1..6: single-pass scalar normalization reads each
    # element's mask once — replacing item 0 with None and unwrapping items 1..5
    # into plain NumPy float64 scalars so their mask/conversion hooks never run again.
    df = DataFrame({'a': [FlipMask(i + 1) for i in range(6)]})
    assert df['a'].isna().to_list() == [True, False, False, False, False, False]
    assert calls[0] == 6

    # Subprocess regression: 2000 stateful elements + unconvertible tail raise TypeError
    # cleanly in linear time without re-entering pyany_to_column per element.
    code = """
import numpy as np
calls = [0]
class FlipMask(np.ma.MaskedArray):
    def __new__(cls, trigger):
        obj = np.ma.array(1.0, mask=False).view(cls)
        obj._trigger = trigger
        obj._count = 0
        return obj
    @property
    def _mask(self):
        c = getattr(self, '_count', None)
        if c is None:
            return np.bool_(False)
        self._count = c + 1
        calls[0] += 1
        return np.bool_(self._count >= self._trigger)
    @_mask.setter
    def _mask(self, v):
        pass
xs = [FlipMask(3 + 3 * i) for i in range(2000)] + [object()]
try:
    volas.DataFrame({'a': xs})
finally:
    # Single pass unwraps each 0-d MaskedArray once (2000 calls vs ~6M quadratic calls before).
    assert calls[0] == 2000, f'unexpected mask probe count: {calls[0]}'
"""
    _assert_subprocess_raises(code, 'TypeError')


def test_from_pandas_object_and_nullable_columns_build_directly():
    pd = pytest.importorskip('pandas')
    import volas

    pdf = pd.DataFrame({
        'obj': pd.Series(['x', 'y'], dtype=object),
        'i64': pd.array([1, pd.NA], dtype='Int64'),
        'i32': pd.array([pd.NA, 2], dtype='Int32'),
        'b': pd.array([True, pd.NA], dtype='boolean'),
        's': pd.array(['ok', pd.NA], dtype='string'),
    })
    df = DataFrame.from_pandas(pdf)
    assert df.dtypes == {'obj': 'str', 'i64': 'int64', 'i32': 'int32', 'b': 'bool', 's': 'str'}
    assert df['obj'].to_list() == ['x', 'y']
    assert df['i64'].to_list() == [1, volas.NA]
    assert df['i32'].to_list() == [volas.NA, 2]
    assert df['b'].to_list() == [True, volas.NA]
    assert df['s'].to_list() == ['ok', volas.NA]


def test_zero_dim_object_ndarray_scalars_classify_without_recursion():
    df = DataFrame({'f': [1.0, None], 'i': [1, None], 'b': [True, None], 's': ['a', None]})
    assert df['f'].fillna(np.array(2.5, dtype=object)).to_list() == [1.0, 2.5]
    assert df['i'].fillna(np.array(7, dtype=object)).to_list() == [1, 7]
    assert df['b'].fillna(np.array(False, dtype=object)).to_list() == [True, False]
    assert df['s'].fillna(np.array('z', dtype=object)).to_list() == ['a', 'z']


def test_complex_ndarray_is_rejected_at_stage_one():
    with pytest.raises(TypeError, match='complex values have no volas dtype'):
        DataFrame({'a': np.array([1 + 2j], dtype=np.complex128)})





def test_flexible_dtype_refusal_precedes_any_numpy_probe_with_visible_data_live(host_cap_library):
    import os
    from test.host_cap import run_capped

    status, _, stderr, _, killed = run_capped("""
        import numpy as np
        import pytest
        from unittest.mock import patch

        values = np.arange(5000, dtype=np.float64)
        values[33] = np.nan
        frame = volas.DataFrame({"x": values}, window=4968, max_lookback=32, nan_to_na=True)
        fill = "a" * 1800
        assert 4968 * 8 < cap < 4968 * 8 + 8 * (2 * 4 * len(fill))
        calls = []
        orig_empty, orig_result_type = np.empty, np.result_type

        def empty(*args, **kwargs):
            calls.append("empty")
            return orig_empty(*args, **kwargs)

        def result_type(*args, **kwargs):
            calls.append("result_type")
            return orig_result_type(*args, **kwargs)

        for run in (lambda: frame.to_numpy(dtype="U", na_value=fill),
                    lambda: frame.exec("x", dtype="U", na_value=fill),
                    lambda: frame._export_plan("exec_dtype", directive="x", dtype="U", na_value=fill)):
            calls.clear()
            with patch.object(np, "empty", empty), patch.object(np, "result_type", result_type):
                with pytest.raises(MemoryError, match="NumPy dtype probe"):
                    run()
            assert calls == []
    """, host_cap_library, pages=98_304 // os.sysconf("SC_PAGE_SIZE"))
    assert status == 0 and not killed, stderr
