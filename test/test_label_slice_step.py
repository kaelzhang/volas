"""``.loc`` label slices honour ``slice.step`` as pandas does: the (inclusive) bounds
select the rows or columns, the step then walks them — from the far end when it is
negative, where ``start`` is the upper bound. A zero step raises."""

import numpy as np
import pytest

from volas import DataFrame


@pytest.fixture
def df():
    return DataFrame({'a': [1, 2, 3, 4, 5], 'b': [10, 20, 30, 40, 50], 'c': [0, 0, 0, 0, 0]},
                     index=['v', 'w', 'x', 'y', 'z'])


ROWS = [
    (slice(None, None, 2), ['v', 'x', 'z']),
    (slice(None, None, -1), ['z', 'y', 'x', 'w', 'v']),
    (slice(None, None, -2), ['z', 'x', 'v']),
    (slice('w', 'y', 2), ['w', 'y']),
    (slice('y', 'w', -1), ['y', 'x', 'w']),
    (slice('y', None, -1), ['y', 'x', 'w', 'v']),
    (slice(None, 'x', -1), ['z', 'y', 'x']),
    (slice('z', 'v', -3), ['z', 'w']),
    (slice('w', 'y', -1), []),      # the bounds read from the far end select nothing
    (slice('y', 'w', 1), []),
    (slice('w', 'y', 1), ['w', 'x', 'y']),
    (slice(None, None, 7), ['v']),
]


@pytest.mark.parametrize('key, labels', ROWS, ids=[str(k) for k, _ in ROWS])
def test_row_slices_step_like_pandas(df, key, labels):
    pd = pytest.importorskip('pandas')
    assert list(df.to_pandas().loc[key].index) == labels   # the oracle agrees
    assert list(df.loc[key].index) == labels
    assert list(df.loc[key, 'a'].index) == labels
    assert list(df.loc[key, ['a', 'b']].index) == labels
    assert list(df['a'].loc[key].index) == labels
    assert df.loc[key, 'a'].to_list() == [df.at[label, 'a'] for label in labels]
    assert pd is not None


COLUMNS = [
    (slice(None, None, -1), ['c', 'b', 'a']),
    (slice(None, None, 2), ['a', 'c']),
    (slice('c', 'a', -1), ['c', 'b', 'a']),
    (slice('c', 'b', -1), ['c', 'b']),
    (slice('a', 'c', -1), []),
    (slice('a', 'c', 2), ['a', 'c']),
    (slice('b', None, -1), ['b', 'a']),
]


@pytest.mark.parametrize('key, names', COLUMNS, ids=[str(k) for k, _ in COLUMNS])
def test_column_slices_step_like_pandas(df, key, names):
    pytest.importorskip('pandas')
    assert list(df.to_pandas().loc[:, key].columns) == names
    assert df.loc[:, key].columns == names
    assert df.loc['w':'x', key].columns == names


def test_a_stepped_slice_assigns_the_rows_it_selects(df):
    df.loc[::2, 'a'] = 0
    assert df['a'].to_list() == [0, 2, 0, 4, 0]
    df.loc['z':'x':-1, 'b'] = [1, 2, 3]
    assert df['b'].to_list() == [10, 20, 3, 2, 1]


def test_the_bracket_label_slice_steps_too(df):
    assert list(df['v':'z':2].index) == ['v', 'x', 'z']
    assert list(df['z':'v':-2].index) == ['z', 'x', 'v']


@pytest.mark.parametrize('select', [
    lambda df: df.loc[::0], lambda df: df.loc[:, ::0], lambda df: df['a'].loc[::0],
    lambda df: df.loc['v':'z':0, 'a'], lambda df: df['v':'z':0],
])
def test_a_zero_step_raises(df, select):
    with pytest.raises(ValueError, match='slice step cannot be zero'):
        select(df)


@pytest.mark.parametrize('step', ['a', 1.5, True])
def test_a_non_integer_step_raises(df, step):
    with pytest.raises(TypeError, match='slice step must be an integer'):
        df.loc[::step]
    with pytest.raises(TypeError, match='slice step must be an integer'):
        df.loc[:, ::step]


def test_integer_and_datetime_indexes_step(df):
    ints = DataFrame({'a': [1, 2, 3, 4]}, index=[10, 20, 30, 40])
    assert list(ints.loc[40:20:-1].index) == [40, 30, 20] and list(ints.loc[::2].index) == [10, 30]
    days = np.array(['2024-01-01', '2024-01-02', '2024-02-01', '2024-02-02'], dtype='datetime64[ns]')
    dated = DataFrame({'a': [1, 2, 3, 4]}, index=days)
    assert dated.loc[::2]['a'].to_list() == [1, 3]
    assert dated.loc['2024-01':'2024-02':3]['a'].to_list() == [1, 4]
    assert dated['a'].loc['2024-01-02':'2024-02-02':2].to_list() == [2, 4]
    # one row is in order whatever the direction: the far-end bounds select it
    assert dated.loc['2024-02-01':'2024-02-01':-1]['a'].to_list() == [3]
    assert dated['a'].loc['2024-01'::-5].to_list() == [2]
    # datetime labels only increase, so a reversed selection of several rows raises —
    # the rule iloc[::-1] already follows
    for reverse in (lambda: dated.loc[::-1], lambda: dated.iloc[::-1],
                    lambda: dated.loc['2024-02':'2024-01':-1, 'a'],
                    lambda: dated['a'].loc['2024-02-01':'2024-01-02':-1]):
        with pytest.raises(ValueError, match='monotonic'):
            reverse()


def test_a_step_past_isize_walks_like_python(df):
    # Python clamps such a step to the largest `isize`: one row, from the near end
    assert list(df.loc[::10**30].index) == ['v']
    assert list(df.loc[::-10**30].index) == ['z']
    assert list(df.loc['w':'y':10**30].index) == ['w']
    assert df.loc[:, ::10**30].columns == ['a']
    assert df.loc[:, ::-10**30].columns == ['c']
    assert df['a'].loc[::10**30].to_list() == [1]


@pytest.mark.parametrize('step', [np.bool_(True), np.ma.masked_array(2, mask=True)],
                         ids=['numpy-bool', 'masked'])
def test_a_bool_or_masked_step_names_no_step(df, step):
    # a NumPy bool is a bool as Python's is, and a masked step has no value to read
    for select in (lambda: df.loc[::step], lambda: df.loc[:, ::step], lambda: df['a'].loc[::step],
                   lambda: df['v':'z':step], lambda: df.iloc[::step]):
        with pytest.raises(TypeError, match='slice step must be an integer|masked value'):
            select()


def test_a_period_key_writes_the_rows_it_reads():
    days = np.array(['2024-01-01', '2024-01-02', '2024-02-01'], dtype='datetime64[ns]')
    df = DataFrame({'x': [1.0, 2.0, 3.0], 'y': [0, 0, 0]}, index=days)
    assert df.loc['2024-01', 'x'].to_list() == [1.0, 2.0]
    assert df['x'].loc['2024-01'].to_list() == [1.0, 2.0]
    df.loc['2024-01', 'x'] = 9.0
    df.loc['2024', 'y'] = [7, 8, 9]
    assert df['x'].to_list() == [9.0, 9.0, 3.0] and df['y'].to_list() == [7, 8, 9]
    with pytest.raises(KeyError):
        df.loc['2023-01', 'x'] = 0.0
    assert df['x'].to_list() == [9.0, 9.0, 3.0]
    # a windowed frame writes its visible rows of the period, never its hidden margin
    bounded = DataFrame({'x': [1.0, 2.0, 3.0, 4.0]}, index=np.array(
        ['2024-01-01', '2024-01-02', '2024-01-03', '2024-02-01'], 'datetime64[ns]'), window=2, max_lookback=2)
    bounded.loc['2024-01', 'x'] = 0.0
    assert bounded['x'].to_list() == [0.0, 4.0]
