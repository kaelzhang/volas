"""volas pandas-compatible indexing tests.

Ported from stock-pandas's ``test_indexing.py`` and pandas's indexing semantics.
This module exercises ``.iloc`` / ``.loc`` / ``.at`` / ``.iat`` / ``.index`` /
row ``.name`` / column-list selection over a DatetimeIndex and a RangeIndex;
the string-index (``set_index`` on a string column, ``.loc['b':]``) counterpart
lives in ``test_string_index.py``.
"""

from pathlib import Path

import numpy as np
import pytest

import volas
from volas import DataFrame, Series

TENCENT = str((Path(__file__).parent / 'data' / 'tencent.csv').resolve())


@pytest.fixture
def stock():
    return volas.read_csv(TENCENT, parse_dates=['time_key'], index_col='time_key')


# --- .iloc (positional) -----------------------------------------------------

def test_iloc_slice_returns_dataframe(stock):
    sub = stock.iloc[1:]
    assert isinstance(sub, DataFrame)
    assert len(sub) == len(stock) - 1


def test_iloc_int_row_label_round_trips(stock):
    row = stock.iloc[2]
    # the row's label resolves back to the same row through .loc
    assert stock.loc[row.name].name == row.name


def test_negative_iloc(stock):
    assert stock.iloc[-1].name == stock.iloc[len(stock) - 1].name


def test_iloc_out_of_range_raises(stock):
    with pytest.raises(IndexError):
        stock.iloc[len(stock)]


# --- row labels are typed (Timestamp on a DatetimeIndex) ----------------------

def test_row_name_is_typed_timestamp(stock):
    row = stock.iloc[-1]
    assert isinstance(row.name, volas.Timestamp)
    # the typed label round-trips through .loc / .at on the absolute instant
    assert stock.loc[row.name].name == row.name
    assert stock.at[row.name, 'close'] == row['close']
    # while the repr renders the readable wall-clock string, not the object form
    assert 'Name: 20' in repr(row)


def test_idxmax_idxmin_on_datetime_index_return_timestamp(stock):
    s = stock['close']
    assert isinstance(s.idxmax(), volas.Timestamp)
    assert isinstance(s.idxmin(), volas.Timestamp)
    assert s.loc[s.idxmax()] == s.max()


# --- .loc (label) -----------------------------------------------------------

def test_loc_slice_from_label(stock):
    # mirrors stock-pandas test_loc: take a row, slice .loc[row.name:]
    row = stock.iloc[1]
    sub = stock.loc[row.name:]
    assert isinstance(sub, DataFrame)
    assert sub.iloc[0].name == row.name
    assert len(sub) == len(stock) - 1


def test_loc_label_slice_is_inclusive(stock):
    lo = stock.iloc[1].name
    hi = stock.iloc[3].name
    sub = stock.loc[lo:hi]
    assert len(sub) == 3  # pandas .loc includes both endpoints


def test_loc_bad_label_raises(stock):
    with pytest.raises((KeyError, ValueError)):
        stock.loc['1900-01-01 00:00:00']


# --- .at / .iat (scalars) ---------------------------------------------------

def test_iat_scalar(stock):
    close = stock['close'].to_numpy()
    j = stock.columns.index('close')
    assert stock.iat[2, j] == close[2]
    assert stock.iat[-1, j] == close[-1]


def test_at_scalar(stock):
    close = stock['close'].to_numpy()
    label = stock.iloc[2].name
    assert stock.at[label, 'close'] == close[2]


# --- .index -----------------------------------------------------------------

def test_index_is_datetime(stock):
    assert str(stock.index.dtype) == 'datetime64[ns]'
    assert len(stock.index) == len(stock)


# --- column-list indexing (mirrors stock-pandas) ----------------------------

def test_indexing_with_column_list(stock):
    sub = stock[['close', 'open']]
    assert isinstance(sub, DataFrame)
    assert sub.columns == ['close', 'open']


# --- Series .iloc / .loc / .name --------------------------------------------

def test_series_iloc(stock):
    s = stock['close']
    close = s.to_numpy()
    assert s.iloc[-1] == close[-1]
    sub = s.iloc[1:3]
    assert isinstance(sub, Series)
    assert len(sub) == 2


def test_series_loc(stock):
    s = stock['close']
    close = s.to_numpy()
    label = stock.iloc[4].name
    assert s.loc[label] == close[4]


def test_series_name(stock):
    assert stock['close'].name == 'close'


# --- range (int) index ------------------------------------------------------

def test_range_index_iloc_and_iat():
    df = DataFrame({'a': [10.0, 20.0, 30.0], 'b': [1.0, 2.0, 3.0]})
    assert df.iloc[0].name == 0
    assert df.iloc[-1].name == 2
    assert df.iat[2, 0] == 30.0
    assert df.iat[-1, 1] == 3.0


# --- positions and steps past isize -----------------------------------------

HUGE = 10**30
ROWS = [slice(1, None, HUGE), slice(None, None, HUGE), slice(None, None, -HUGE),
        slice(2, 0, -HUGE), slice(1, 2, HUGE), slice(-HUGE, HUGE, HUGE)]


@pytest.mark.parametrize('key', ROWS, ids=[str(k) for k in ROWS])
def test_a_step_past_isize_selects_like_a_python_list(key):
    # Python clamps such a step to isize::MAX: the slice reaches its first position only
    df = DataFrame({'a': [1.0, 2.0, 3.0], 'b': [4.0, 5.0, 6.0], 'c': [7.0, 8.0, 9.0]})
    values, names = [1.0, 2.0, 3.0], ['a', 'b', 'c']
    assert df.iloc[key]['a'].to_list() == values[key]
    assert df[key]['a'].to_list() == values[key]
    assert df['a'][key].to_list() == values[key]
    assert df['a'].iloc[key].to_list() == values[key]
    assert df.iloc[key, 0].to_list() == values[key]
    assert df.iloc[:, key].columns == names[key]
    assert df.iloc[0:1, key].columns == names[key]
    df.iloc[key, 1] = 0.0
    assert df['b'].to_list() == [0.0 if i in range(3)[key] else v for i, v in enumerate([4.0, 5.0, 6.0])]


@pytest.mark.parametrize('select', [
    lambda df: df.iat[HUGE, 0], lambda df: df.iat[0, -HUGE], lambda df: df.iloc[HUGE],
    lambda df: df.iloc[-HUGE, 0], lambda df: df.iloc[0, HUGE], lambda df: df.iloc[[HUGE]],
    lambda df: df['a'][HUGE], lambda df: df['a'].iloc[-HUGE],
])
def test_a_position_past_isize_is_out_of_range(select):
    df = DataFrame({'a': [1.0, 2.0, 3.0]})
    with pytest.raises(IndexError):
        select(df)
    with pytest.raises(IndexError):
        df.iat[HUGE, 0] = 1.0
    assert df['a'].to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize('key', [slice(True, None), slice(None, np.bool_(True)),
                                 slice(None, None, np.bool_(True)), slice(None, None, True)])
def test_a_bool_is_no_positional_slice_bound(key):
    df = DataFrame({'a': [1.0, 2.0, 3.0]})
    for select in (lambda: df.iloc[key], lambda: df[key], lambda: df['a'][key],
                   lambda: df['a'].iloc[key], lambda: df.iloc[:, key]):
        with pytest.raises(TypeError, match='must be an integer, not a boolean'):
            select()


def test_drop_ignores_labels_no_row_can_carry():
    df = DataFrame({'a': [1.0, 2.0, 3.0]})
    assert df.drop([HUGE], errors='ignore')['a'].to_list() == [1.0, 2.0, 3.0]
    assert df.drop(['missing', 1], errors='ignore')['a'].to_list() == [1.0, 3.0]
    days = np.array(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]')
    dated = DataFrame({'a': [1.0, 2.0]}, index=days)
    assert dated.drop(['no date', days[1]], errors='ignore')['a'].to_list() == [1.0]
    named = DataFrame({'a': [1.0, 2.0]}, index=['x', 'y'])
    assert named.drop([5, 'y'], errors='ignore')['a'].to_list() == [1.0]
    for raising in (lambda: df.drop(['missing']), lambda: df.drop([HUGE]), lambda: dated.drop(['no date'])):
        with pytest.raises(KeyError):
            raising()


@pytest.mark.parametrize('label', ['1', 'x', 1.5, '1970-01-01 00:00:00.000000001',
                                   np.datetime64(1, 'ns'), HUGE])
def test_an_integer_index_holds_integer_labels_only(label):
    # text, a non-integral float or an instant is no label of an integer index (never an epoch count)
    df = DataFrame({'a': [1.0, 2.0, 3.0]})
    with pytest.raises(KeyError, match='not found') as raised:
        df.loc[label]
    assert 'invalid datetime label' not in str(raised.value)
    with pytest.raises(KeyError, match='not found'):
        df.drop([label])
    assert df.drop([label], errors='ignore')['a'].to_list() == [1.0, 2.0, 3.0]
    assert df.loc[np.int64(1)]['a'] == 2.0 and df.loc[1]['a'] == 2.0


class _RowId:
    """An object implementing ``__index__`` only — not equal to any int label."""

    def __init__(self, value=20):
        self.value = value

    def __index__(self):
        return self.value


class _Refuses(Exception):
    pass


class _BrokenId:
    def __index__(self):
        raise _Refuses('index')


class _NotAnInt:
    def __index__(self):
        return 20.0


class _FloatLike:
    """A number that is not an integer label: no ``__index__``."""

    def __float__(self):
        return 20.0


def _labelled():
    return DataFrame({'a': [1.0, 2.0, 3.0]}, index=[10, 20, 30])


LABEL_LOOKUP_SITES = {
    'loc row': lambda df, key: df.loc[key]['a'],
    'loc list': lambda df, key: df.loc[[key]]['a'].to_list(),
    'loc cell': lambda df, key: df.loc[key, 'a'],
    'at': lambda df, key: df.at[key, 'a'],
    'series loc': lambda df, key: df['a'].loc[key],
    'series loc list': lambda df, key: df['a'].loc[[key]].to_list(),
    'series at': lambda df, key: df['a'].at[key],
    'drop': lambda df, key: df.drop([key])['a'].to_list(),
}


@pytest.mark.parametrize('site', LABEL_LOOKUP_SITES)
@pytest.mark.parametrize('key', [20, np.int64(20), np.int32(20), np.uint64(20), np.array(20)],
                         ids=['int', 'int64', 'int32', 'uint64', '0d-array'])
def test_integer_labels_match_by_value_equality(site, key):
    df = _labelled()
    expected = {
        'loc row': 2.0, 'loc list': [2.0], 'loc cell': 2.0,
        'at': 2.0, 'series loc': 2.0, 'series loc list': [2.0],
        'series at': 2.0, 'drop': [1.0, 3.0],
    }
    assert LABEL_LOOKUP_SITES[site](df, key) == expected[site]
    assert df.loc[key:]['a'].to_list() == [2.0, 3.0]
    assert df['a'].loc[key:].to_list() == [2.0, 3.0]
    assert df.drop([key], errors='ignore')['a'].to_list() == [1.0, 3.0]


def test_integer_value_keys_write_the_cell_they_name():
    df = _labelled()
    df.at[np.int64(20), 'a'] = 5.0
    df.loc[np.array(20), 'a'] += 1.0
    assert df['a'].to_list() == [1.0, 6.0, 3.0]


@pytest.mark.parametrize('key', [_RowId(20), _BrokenId(), _NotAnInt(), _FloatLike(), object()],
                         ids=['row-id', 'broken-id', 'non-int-index', 'float-like', 'object'])
@pytest.mark.parametrize('site', LABEL_LOOKUP_SITES)
def test_label_lookup_never_calls_index_and_missing_keys_raise_keyerror(key, site):
    df = _labelled()
    with pytest.raises(KeyError, match='not found'):
        LABEL_LOOKUP_SITES[site](df, key)
    assert df.drop([key], errors='ignore')['a'].to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize('key', [_RowId(20), _BrokenId(), _NotAnInt()],
                         ids=['row-id', 'broken-id', 'non-int-index'])
def test_label_write_and_slice_never_call_index_protocol(key):
    df = _labelled()
    for write in (
        lambda: df.at.__setitem__((key, 'a'), 5.0),
        lambda: df.loc.__setitem__((key, 'a'), 5.0),
        lambda: df.loc.__setitem__(([key], 'a'), 5.0),
    ):
        with pytest.raises(KeyError, match='not found'):
            write()
    for read in (lambda: df.loc[key:], lambda: df['a'].loc[key:], lambda: df.loc[key:, 'a']):
        with pytest.raises(TypeError, match='cannot do slice indexing'):
            read()
    with pytest.raises(TypeError, match='cannot do slice indexing'):
        df.loc[key:, 'a'] = 5.0
    assert df['a'].to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize('index_kind', ['string', 'datetime'])
@pytest.mark.parametrize('key', [_RowId(0), _BrokenId()], ids=['row-id', 'broken-id'])
def test_non_integer_indexes_never_call_index_on_label_entries(index_kind, key):
    if index_kind == 'string':
        df = DataFrame({'a': [1.0, 2.0]}, index=['x', 'y'])
    else:
        df = DataFrame({'a': [1.0, 2.0]}, index=np.array(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]'))
    for site in LABEL_LOOKUP_SITES:
        with pytest.raises(KeyError):
            LABEL_LOOKUP_SITES[site](df, key)
    assert df.drop([key], errors='ignore')['a'].to_list() == [1.0, 2.0]
    for read in (lambda: df.loc[key:], lambda: df['a'].loc[key:]):
        with pytest.raises(TypeError, match='cannot do slice indexing'):
            read()
    if index_kind == 'string':
        with pytest.raises(TypeError, match='cannot do slice indexing'):
            df['x':key]
        with pytest.raises(TypeError, match='cannot do slice indexing'):
            df['x':1.5]


def test_position_entries_keep_the_integer_protocol():
    df = _labelled()
    one = _RowId(1)
    assert df.iloc[one]['a'] == 2.0
    assert df.iloc[[one]]['a'].to_list() == [2.0]
    assert df.iat[one, 0] == 2.0
    assert df['a'].iloc[one] == 2.0
    assert df['a'][one] == 2.0
    for op in (
        lambda: df.iloc[_BrokenId()],
        lambda: df.iloc[[_BrokenId()]],
        lambda: df.iat[_BrokenId(), 0],
        lambda: df['a'].iloc[_BrokenId()],
        lambda: df['a'][_BrokenId()],
        lambda: df.loc[10:30:_BrokenId()],
    ):
        with pytest.raises(_Refuses):
            op()


@pytest.mark.parametrize('key', [True, np.True_])
def test_bool_is_absent_from_an_integer_index(key):
    df = _labelled()
    for site in ('at', 'drop'):
        with pytest.raises(KeyError, match='not found'):
            LABEL_LOOKUP_SITES[site](df, key)
    assert df.drop([key], errors='ignore')['a'].to_list() == [1.0, 2.0, 3.0]


def test_out_of_int64_labels_are_absent_everywhere():
    df = _labelled()
    unsorted = DataFrame({'a': [2.0, 1.0, 3.0]}, index=[20, 10, 30])
    for key in (HUGE, 2**64, np.uint64(2**64 - 1)):
        for op in (
            lambda k=key: df.loc[k],
            lambda k=key: df.loc[[k]],
            lambda k=key: df.at[k, 'a'],
            lambda k=key: df['a'].loc[k],
            lambda k=key: df.drop([k]),
            lambda k=key: unsorted.loc[k:],
            lambda k=key: unsorted.loc[:k],
        ):
            with pytest.raises(KeyError):
                op()
        assert df.loc[key:]['a'].to_list() == []
        assert df.loc[:key]['a'].to_list() == [1.0, 2.0, 3.0]
        assert df.drop([key], errors='ignore')['a'].to_list() == [1.0, 2.0, 3.0]


# --- 1-D label sequences for .loc (read and write) --------------------------

def test_loc_accepts_one_dimensional_label_sequences_on_every_index():
    import pandas as pd

    df_s = DataFrame({'x': [10, 20, 30]}, index=['a', 'b', 'c'])
    df_i = DataFrame({'x': [10, 20, 30]}, index=[100, 200, 300])
    df_r = DataFrame({'x': [10, 20, 30]})
    days = np.array(['2020-01-01', '2020-01-02', '2020-01-03'], dtype='datetime64[ns]')
    df_t = DataFrame({'x': [10, 20, 30]}, index=days)

    # df.index (np.ndarray) selects all rows on every index kind
    for frame in (df_s, df_i, df_r, df_t):
        assert frame.loc[frame.index].equals(frame)
        assert frame['x'].loc[frame.index].equals(frame['x'])

    # list, ndarray, Series, pd.Index, tuple, range
    assert df_s.loc[np.array(['a', 'c'])]['x'].to_list() == [10, 30]
    assert df_s.loc[('a', 'c'), 'x'].to_list() == [10, 30]
    assert df_s.loc[('a',)]['x'].to_list() == [10]
    assert df_s.loc[('c', 'b', 'a')]['x'].to_list() == [30, 20, 10]
    assert df_s.loc[()]['x'].to_list() == []
    assert df_s.loc[(), 'x'].to_list() == []
    assert df_s['x'].loc[('a', 'c')].to_list() == [10, 30]
    assert df_s.loc[DataFrame({'k': ['c', 'a']})['k']]['x'].to_list() == [30, 10]
    assert df_s.loc[pd.Index(['b', 'c'])]['x'].to_list() == [20, 30]

    assert df_i.loc[np.array([300, 100], dtype=np.int32)]['x'].to_list() == [30, 10]
    assert df_i.loc[DataFrame({'k': [100, 300]})['k']]['x'].to_list() == [10, 30]
    assert df_i.loc[pd.Index([200, 300])]['x'].to_list() == [20, 30]
    assert df_i.loc[pd.Series([100, 300])]['x'].to_list() == [10, 30]
    assert df_i.loc[(100, 300), 'x'].to_list() == [10, 30]
    assert df_i['x'].loc[np.array([100, 300])].to_list() == [10, 30]

    assert df_r.loc[range(0, 3, 2)]['x'].to_list() == [10, 30]
    assert df_r.loc[np.array([], dtype=np.int64)]['x'].to_list() == []

    assert df_t.loc[pd.DatetimeIndex(['2020-01-01', '2020-01-03'])]['x'].to_list() == [10, 30]
    assert df_t.loc[DataFrame({'t': [days[0], days[2]]})['t']]['x'].to_list() == [10, 30]
    assert df_t.loc[(days[0], days[2]), 'x'].to_list() == [10, 30]


def test_loc_assignment_accepts_one_dimensional_label_sequences():
    import pandas as pd

    df_s = DataFrame({'x': [10, 20, 30]}, index=['a', 'b', 'c'])
    df_s.loc[df_s.index, 'x'] = 1
    assert df_s['x'].to_list() == [1, 1, 1]
    df_s.loc[('a', 'c'), 'x'] = [7, 9]
    assert df_s['x'].to_list() == [7, 1, 9]
    df_s.loc[DataFrame({'k': ['b']})['k'], 'x'] = 5
    assert df_s['x'].to_list() == [7, 5, 9]
    df_s.loc[(), 'x'] = 99
    assert df_s['x'].to_list() == [7, 5, 9]

    df_i = DataFrame({'x': [10, 20, 30]}, index=[100, 200, 300])
    df_i.loc[np.array([100, 300]), 'x'] = 0
    assert df_i['x'].to_list() == [0, 20, 0]
    df_i.loc[pd.Index([200]), 'x'] = 42
    assert df_i['x'].to_list() == [0, 42, 0]

    wf = DataFrame({'x': [1, 2, 3, 4]}, index=[10, 20, 30, 40], window=2, max_lookback=0)
    assert wf.loc[wf.index]['x'].to_list() == [3, 4]
    wf.loc[wf.index, 'x'] = [30, 40]
    assert wf['x'].to_list() == [30, 40]


def test_loc_excludes_bytes_mappings_and_non_1d_arrays_from_label_sequences():
    df = DataFrame({'x': list(range(100))})
    for bad in (b'a', bytearray(b'a'), {0: 1}):
        with pytest.raises(KeyError):
            df.loc[bad]
    with pytest.raises(TypeError, match='one-dimensional'):
        df.loc[np.array([[0]])]
    assert df.loc[np.array(5)]['x'] == 5
    assert df['x'].loc[np.array(5)] == 5
