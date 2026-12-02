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


@pytest.mark.parametrize('label', ['1', 'x', 1.0, '1970-01-01 00:00:00.000000001',
                                   np.datetime64(1, 'ns'), HUGE])
def test_an_integer_index_holds_integer_labels_only(label):
    # text, a float or an instant is no label of an integer index (never an epoch count)
    df = DataFrame({'a': [1.0, 2.0, 3.0]})
    with pytest.raises(KeyError, match='not found') as raised:
        df.loc[label]
    assert 'invalid datetime label' not in str(raised.value)
    with pytest.raises(KeyError, match='not found'):
        df.drop([label])
    assert df.drop([label], errors='ignore')['a'].to_list() == [1.0, 2.0, 3.0]
    assert df.loc[np.int64(1)]['a'] == 2.0 and df.loc[1]['a'] == 2.0


class _Twenty:
    """An integer-like key (Python's ``__index__`` protocol) naming label 20."""

    def __index__(self):
        return 20


class _Refuses(Exception):
    pass


class _Raising:
    def __index__(self):
        raise _Refuses('index')


class _FloatLike:
    """A number that is not integer-like: no ``__index__``."""

    def __float__(self):
        return 20.0


def _labelled():
    return DataFrame({'a': [1.0, 2.0, 3.0]}, index=[10, 20, 30])


LABEL_SITES = {
    'loc row': lambda df, key: df.loc[key]['a'],
    'loc list': lambda df, key: df.loc[[key]]['a'].to_list(),
    'loc cell': lambda df, key: df.loc[key, 'a'],
    'loc slice bound': lambda df, key: df.loc[key:]['a'].to_list(),
    'at': lambda df, key: df.at[key, 'a'],
    'series loc': lambda df, key: df['a'].loc[key],
    'drop': lambda df, key: df.drop([key])['a'].to_list(),
    'drop ignore': lambda df, key: df.drop([key], errors='ignore')['a'].to_list(),
}


@pytest.mark.parametrize('site', LABEL_SITES)
def test_an_integer_like_key_is_the_integer_label_it_converts_to(site):
    df = _labelled()
    expected = {'loc row': 2.0, 'loc list': [2.0], 'loc cell': 2.0, 'loc slice bound': [2.0, 3.0],
                'at': 2.0, 'series loc': 2.0, 'drop': [1.0, 3.0], 'drop ignore': [1.0, 3.0]}
    assert LABEL_SITES[site](df, _Twenty()) == expected[site]
    assert LABEL_SITES[site](df, np.array(20)) == expected[site]


def test_an_integer_like_key_writes_the_cell_it_names():
    df = _labelled()
    df.at[_Twenty(), 'a'] = 5.0
    df.loc[_Twenty(), 'a'] += 1.0
    assert df['a'].to_list() == [1.0, 6.0, 3.0]


@pytest.mark.parametrize('site', LABEL_SITES)
def test_an_error_an_integer_like_key_raises_propagates(site):
    df = _labelled()
    with pytest.raises(_Refuses):
        LABEL_SITES[site](df, _Raising())
    with pytest.raises(_Refuses):
        df.at[_Raising(), 'a'] = 5.0
    assert df['a'].to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize('key', [_FloatLike(), object(), True, np.True_])
def test_a_key_that_is_not_integer_like_is_absent_from_an_integer_index(key):
    # a bool is no label of an integer index; `loc` reads a bool key as a mask instead
    df = _labelled()
    sites = ('at', 'drop') if isinstance(key, (bool, np.bool_)) else ('loc row', 'loc list', 'at', 'series loc', 'drop')
    for site in sites:
        with pytest.raises(KeyError, match='not found'):
            LABEL_SITES[site](df, key)
    assert LABEL_SITES['drop ignore'](df, key) == [1.0, 2.0, 3.0]


class _Huge:
    def __index__(self):
        return HUGE


class _NotAnInt:
    def __index__(self):
        return 20.0


def test_an_integer_like_key_follows_python_s_integer_protocol():
    # past int64 no label can carry it (absent); an `__index__` returning a non-int
    # is the TypeError `operator.index` raises
    df = _labelled()
    for key in (_Huge(), np.uint64(2**64 - 1)):
        with pytest.raises(KeyError, match='not found'):
            df.loc[key]
        assert df.drop([key], errors='ignore')['a'].to_list() == [1.0, 2.0, 3.0]
    with pytest.raises(TypeError, match='returned non-int'):
        df.loc[_NotAnInt()]
    with pytest.raises(TypeError, match='returned non-int'):
        df.drop([_NotAnInt()], errors='ignore')
