"""NumPy arrays read through the layout NumPy describes, and dtype refusals before values.

Every array volas widens on import (unsigned integers, int8 / int16, datetime64 in any
unit) is read element by element where NumPy says its elements are — contiguous, zero
stride, reversed, every other element, in the other byte order — straight into the one
column it becomes. Each case pins the edge values of its dtype and must give exactly the
contiguous native array's values. A refusal that the dtype alone decides (a float or
bool index, a datetime cast to float) is raised before any value is read, with the
same message the value-level owner raises.
"""

import os
import re

import numpy as np
import pandas as pd
import pytest

import volas

from .common import BYTES_REFUSAL, COMPLEX_REFUSAL, TIMEDELTA_REFUSAL

# The extremes of every width volas widens to int64: both ends and the values next to
# zero, so a wrong sign extension, truncation or byte order shows up as a wrong number.
EDGES = {
    'u1': [0, 1, 254, 255],
    'u2': [0, 1, 0xFFFE, 0xFFFF],
    'u4': [0, 1, 0xFFFF_FFFE, 0xFFFF_FFFF],
    'u8': [0, 1, 0x0102_0304_0506_0708, 2**63 - 1],
    'i1': [-128, -1, 0, 127],
    'i2': [-32768, -1, 1, 32767],
}


def _layouts(values):
    """`values` contiguous, zero-stride, reversed, every other element and — for a
    width over one byte — byte-swapped forwards, reversed and zero-stride."""
    dt = values.dtype
    every_other = np.zeros(2 * len(values), dt)
    every_other[::2] = values
    out = {
        'contiguous': values,
        'zero-stride': np.broadcast_to(values[-1:], (3,)),
        'reversed': values[::-1],
        'every-other': every_other[::2],
    }
    if dt.itemsize > 1:
        swapped = values.astype(dt.newbyteorder('S'))
        assert not swapped.dtype.isnative
        out['swapped'] = swapped
        out['swapped-reversed'] = swapped[::-1]
        out['swapped-zero-stride'] = np.broadcast_to(swapped[-1:], (3,))
    return out


def _native(array):
    return np.ascontiguousarray(array).astype(array.dtype.newbyteorder('='))


INT_CASES = [
    (f'{code}-{layout}', array)
    for code, edges in EDGES.items()
    for layout, array in _layouts(np.array(edges, dtype=code)).items()
]


@pytest.mark.parametrize('case, array', INT_CASES, ids=[c for c, _ in INT_CASES])
def test_a_widened_integer_array_reads_its_own_values_in_any_layout(case, array):
    want = [int(v) for v in _native(array)]
    assert volas.DataFrame({'x': array})['x'].to_list() == want
    assert volas.DataFrame({'x': array}, dtype='str')['x'].to_list() == [str(v) for v in want]
    frame = volas.DataFrame({'x': np.zeros(len(want), 'int64')})
    frame['x'] = array
    assert frame['x'].to_list() == want
    frame.iloc[:, 0] = np.zeros(len(want), 'int64')
    frame.iloc[:, 0] = array
    assert frame['x'].to_list() == want
    frame.loc[:, 'x'] = np.zeros(len(want), 'int64')
    frame.loc[:, 'x'] = array
    assert frame['x'].to_list() == want
    assert volas.DataFrame({'x': [want[0], -5]}).isin(array)['x'].to_list() == [True, False]
    if len(set(want)) == len(want):
        assert list(volas.DataFrame({'y': np.ones(len(want))}, index=array).index) == want


@pytest.mark.parametrize('layout', ['contiguous', 'reversed', 'every-other', 'swapped', 'swapped-reversed'])
def test_a_uint64_past_int64_raises_in_any_layout(layout):
    array = _layouts(np.array([7, 2**63, 1], dtype='u8'))[layout]
    with pytest.raises(OverflowError, match='does not fit int64'):
        volas.DataFrame({'x': array})


# NaT, the epoch, a negative count and a large one: a wrong unit scale, a lost NaT or a
# swapped byte reads as a different instant.
STAMPS = ['NaT', '1970-01-01', '1969-12-31T23:59:59', '2262-04-11T23:47:16']


DATETIME_CASES = [
    (f'{unit}-{layout}', array)
    for unit in ['ns', 's']
    for layout, array in _layouts(np.array(STAMPS, dtype=f'datetime64[{unit}]')).items()
]


@pytest.mark.parametrize('case, array', DATETIME_CASES, ids=[c for c, _ in DATETIME_CASES])
def test_a_datetime64_array_reads_its_own_instants_in_any_layout(case, array):
    want = _native(array).astype('datetime64[ns]').view('int64').tolist()
    got = volas.DataFrame({'t': array})['t'].to_numpy().view('int64').tolist()
    assert got == want
    assert volas.to_datetime(array).to_numpy().view('int64').tolist() == want
    frame = volas.DataFrame({'t': np.zeros(len(want), 'datetime64[ns]')})
    frame['t'] = array
    assert frame['t'].to_numpy().view('int64').tolist() == want


@pytest.mark.parametrize('layout', ['contiguous', 'reversed', 'every-other', 'swapped', 'swapped-reversed'])
def test_a_datetime64_past_the_range_raises_in_any_layout(layout):
    # 2**62 seconds is far past the int64-nanosecond range
    array = _layouts(np.array([0, 2**62, 1], dtype='datetime64[s]'))[layout]
    with pytest.raises(OverflowError, match='outside the datetime64'):
        volas.DataFrame({'t': array})


@pytest.mark.parametrize('layout', ['reversed', 'every-other', 'swapped', 'swapped-reversed'])
def test_int64_positions_read_in_any_layout(layout):
    frame = volas.DataFrame({'x': [10.0, 20.0, 30.0]})
    # a negative position counts from the end; the rows are distinct either way
    positions = _layouts(np.array([-1, 0, 1], dtype='i8'))[layout]
    want = [[10.0, 20.0, 30.0][i] for i in _native(positions)]
    assert frame.iloc[positions]['x'].to_list() == want


@pytest.mark.parametrize('layout', ['reversed', 'every-other', 'swapped', 'swapped-reversed'])
def test_a_timestamp_compares_with_datetime64_counts_in_any_layout(layout):
    counts = _layouts(np.array(['1969-12-31T23:59:59', 'NaT', '1970-01-01T00:00:01'], dtype='datetime64[s]'))[layout]
    stamp = volas.Timestamp('1970-01-01')
    native = _native(counts)
    assert (stamp < counts).tolist() == (np.datetime64(0, 'ns') < native).tolist()
    assert (stamp == counts).tolist() == (np.datetime64(0, 'ns') == native).tolist()


# --- refusals the dtype alone decides ------------------------------------------------

INDEX_REFUSAL = 'cannot use a {} column as an index (only datetime / integer / string)'
FLOAT_CAST = "cannot cast a datetime column to float (lossy past 2^53 ns); use astype('int64') for the exact epoch nanoseconds"


@pytest.mark.parametrize('labels, name', [
    (np.array([1.0, 2.0]), 'float64'),
    (np.array([1.0, 2.0], 'f4'), 'float32'),
    (np.array([True, False]), 'bool'),
])
def test_a_float_or_bool_index_is_refused_before_any_column(labels, name):
    message = INDEX_REFUSAL.format(name)
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({}, index=labels)
    assert str(refused.value) == message
    # a column whose values would raise on their own is never read first
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({'x': np.array([2**63, 1], 'u8')}, index=labels)
    assert str(refused.value) == message
    with pytest.raises(TypeError) as refused:
        volas.DataFrame(volas.DataFrame({'x': [1, 2]}), index=labels)
    assert str(refused.value) == message
    with pytest.raises(TypeError) as refused:
        volas.DataFrame.from_pandas(pd.DataFrame({'x': [1, 2]}, index=pd.Index(labels)))
    assert str(refused.value) == message


def test_an_index_of_the_wrong_length_and_dtype_names_its_dtype():
    # the dtype refusal needs no value, so it comes before the length check
    with pytest.raises(TypeError, match='cannot use a float64 column as an index'):
        volas.DataFrame({'x': [1, 2, 3]}, index=np.array([1.0, 2.0]))


@pytest.mark.parametrize('columns, dtype, message', [
    ({'t': np.array([0], 'datetime64[ns]')}, 'float64', FLOAT_CAST),
    ({'t': np.array([0], 'datetime64[ns]')}, 'float32', FLOAT_CAST),
    ({'t': np.array([0], 'datetime64[ns]')}, 'int32',
     "cannot cast a datetime column to int32 (epoch nanoseconds do not fit); use astype('int64') for the exact epoch nanoseconds"),
    ({'t': np.array([0], 'datetime64[ns]')}, 'bool', 'cannot cast a datetime64[ns] column to bool'),
    ({'s': np.array(['x'])}, 'bool', 'cannot cast a str column to bool'),
    ({'i': np.array([0], 'i4')}, 'datetime64[s]', 'cannot read a int32 column as an epoch timestamp (need int64)'),
    ({'f': np.array([0.0], 'f4')}, 'datetime64[ms]', 'cannot read a float32 column as an epoch timestamp (need int64)'),
    ({'b': np.array([True])}, 'datetime64[ns]', 'cannot read a bool column as an epoch timestamp (need int64)'),
    ({'f': np.array([1.5], 'f8')}, 'datetime64[ms]', 'cannot read a float64 column as an epoch timestamp (need int64)'),
    # the second column's dtype refuses before the first column is read
    ({'u': np.array([2**63], 'u8'), 't': np.array([0], 'datetime64[ns]')}, 'float64', FLOAT_CAST),
])
def test_a_cast_the_dtype_refuses_is_refused_before_any_value(columns, dtype, message):
    with pytest.raises(TypeError) as refused:
        volas.DataFrame(columns, dtype=dtype)
    assert str(refused.value) == message


def test_a_frame_cast_refuses_by_dtype_before_casting_any_column():
    frame = volas.DataFrame({'a': [1, 2], 't': np.array([0, 1], 'datetime64[ns]')})
    for cast in (lambda: frame.astype({'a': 'float64', 't': 'float64'}), lambda: volas.DataFrame(frame, dtype='float64')):
        with pytest.raises(TypeError) as refused:
            cast()
        assert str(refused.value) == FLOAT_CAST


@pytest.mark.parametrize('values, dtype, want', [
    # every accepted dtype-level combination still converts by value
    (np.array([1, 2], 'i8'), 'datetime64[s]', [1_000_000_000, 2_000_000_000]),
    (np.array([1], 'i8'), 'datetime64[ms]', [1_000_000]),
    (np.array(['1970-01-01T00:00:01']), 'datetime64[ns]', [1_000_000_000]),
    (np.array([5], 'datetime64[ns]'), 'datetime64[s]', [5]),
    (np.array([5], 'datetime64[ns]'), 'int64', [5]),
])
def test_casts_the_dtype_accepts_still_convert(values, dtype, want):
    got = volas.DataFrame({'x': values}, dtype=dtype)['x'].to_numpy()
    assert got.view('int64').tolist() == want


def test_floating_epoch_milliseconds_use_explicit_datetime_ingestion():
    assert volas.to_datetime(np.array([1.5], 'f8'), unit='ms')[0].value == 1_500_000


def test_casting_to_the_same_dtype_or_a_column_with_no_known_dtype_is_unchanged():
    assert volas.DataFrame({'t': np.array([7], 'datetime64[ns]')}, dtype='datetime64[ns]')['t'].to_numpy().view('int64').tolist() == [7]
    # a list's dtype is known only once it is read; the value-level owner refuses it
    with pytest.raises(TypeError, match='cannot cast a str column to bool'):
        volas.DataFrame({'s': ['x']}, dtype='bool')
    with pytest.raises(TypeError, match='cannot use a float64 column as an index'):
        volas.DataFrame({}, index=[1.0, 2.0])


# A column no volas dtype holds (complex, timedelta64, byte strings, void records) is
# refused from its dtype too: an over-host column, or a column whose values would raise,
# ahead of it is never read first.
H = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')


@pytest.mark.parametrize('values, message', [
    (np.zeros(2, 'c16'), COMPLEX_REFUSAL),
    (np.zeros(2, 'm8[s]'), TIMEDELTA_REFUSAL),
    (np.zeros(2, 'S1'), BYTES_REFUSAL),
    (np.zeros(2, 'V4'), BYTES_REFUSAL),
    (np.ma.masked_array(np.zeros(2, 'S1')), BYTES_REFUSAL),
    (pd.Series(np.zeros(2, 'c16')), COMPLEX_REFUSAL),
    (pd.Series(np.zeros(2, 'm8[ns]')), TIMEDELTA_REFUSAL),
], ids=['complex', 'timedelta', 'bytes', 'void', 'masked-bytes', 'series-complex', 'series-timedelta'])
def test_a_column_with_no_volas_dtype_is_refused_before_any_column(values, message):
    over_host = np.broadcast_to(np.float64(1.0), (H // 8 + 1000,))
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({'a': over_host, 'b': values})
    assert re.fullmatch(message, str(refused.value))
    with pytest.raises(TypeError) as refused:
        volas.DataFrame({'u': np.array([2**63], 'u8'), 'b': values})
    assert re.fullmatch(message, str(refused.value))
    with pytest.raises(TypeError, match=message):
        volas.DataFrame({'a': over_host}, index=values)
    single = np.broadcast_to(values[:1], (H // 8 + 1000,)) if type(values) is np.ndarray else values
    with pytest.raises(TypeError, match=message):
        volas.to_datetime(single)
