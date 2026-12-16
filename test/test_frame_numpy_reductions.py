"""A DataFrame under NumPy's reduction functions (``np.sum(df)`` …), which call the
method of the same name with ``axis=None``: pandas 3 reduces every cell of the frame
to one scalar for ``axis=None``, and the arguments NumPy passes (``dtype``, ``out``,
``keepdims``) are accepted at their defaults and refused otherwise — one rule with
the Series reductions."""

import numpy as np
import pytest

from volas import DataFrame, NA, Timestamp

pd = pytest.importorskip('pandas')

FRAMES = {
    'float': {'a': [1.0, None, 3.0], 'b': [4.0, 5.0, 6.0]},
    'int': {'a': [1, 2, 3], 'b': [4, 5, 6]},
    'int and bool': {'a': [1, 2, 3], 'b': [True, False, True]},
    'bool': {'a': [True, False, True], 'b': [True, True, True]},
    'float and int': {'a': [0.5, -2.0, 7.25], 'b': [3, 1, 2]},
}

# The reductions NumPy hands to the method (`np.<name>(df)` calls `df.<name>(axis=None, …)`).
NUMPY_REDUCTIONS = ['sum', 'prod', 'mean', 'min', 'max', 'any', 'all', 'std', 'var']
# The reductions pandas 3 defines for `axis=None` (every cell to one scalar).
WHOLE_FRAME = NUMPY_REDUCTIONS + ['median', 'sem', 'skew', 'kurt']
# The reductions pandas 3 refuses `axis=None` for.
PER_COLUMN_ONLY = ['count', 'nunique', 'idxmax', 'idxmin', 'quantile']


def pooled(data):
    """Every cell of the frame, column after column, as one Series."""
    cells = [value for column in data.values() for value in column]
    return DataFrame({'cells': cells})['cells']


@pytest.mark.parametrize('frame', FRAMES)
@pytest.mark.parametrize('name', NUMPY_REDUCTIONS)
def test_a_numpy_reduction_of_a_frame_reduces_every_cell(frame, name):
    data = FRAMES[frame]
    df = DataFrame(data)
    result = getattr(np, name)(df)
    ddof = {'ddof': 0} if name in ('std', 'var') else {}
    expected = getattr(pooled(data), name)(**ddof)
    assert result == pytest.approx(expected) and type(result) is type(expected)
    oracle = getattr(np, name)(pd.DataFrame(data))
    assert float(result) == pytest.approx(float(oracle))


@pytest.mark.parametrize('frame', FRAMES)
@pytest.mark.parametrize('name', WHOLE_FRAME)
def test_axis_none_is_the_reduction_of_every_cell(frame, name):
    data = FRAMES[frame]
    result = getattr(DataFrame(data), name)(axis=None)
    expected = getattr(pooled(data), name)()
    assert type(result) is type(expected)
    np.testing.assert_allclose(result, expected, rtol=1e-12)
    oracle = getattr(pd.DataFrame(data), name)(axis=None)
    np.testing.assert_allclose(result, oracle, rtol=1e-12)


@pytest.mark.parametrize('name', WHOLE_FRAME + PER_COLUMN_ONLY)
def test_axis_zero_is_the_per_column_reduction(name):
    df = DataFrame(FRAMES['float'])
    assert getattr(df, name)(axis=0).equals(getattr(df, name)())
    if name in NUMPY_REDUCTIONS:
        assert getattr(np, name)(df, axis=0).equals(getattr(df, name)(**({'ddof': 0} if name in ('std', 'var') else {})))


@pytest.mark.parametrize('name', PER_COLUMN_ONLY)
def test_axis_none_is_refused_where_pandas_refuses_it(name):
    with pytest.raises(ValueError, match='No axis named None for object type DataFrame'):
        getattr(DataFrame(FRAMES['float']), name)(axis=None)
    with pytest.raises(ValueError, match='No axis named None for object type DataFrame'):
        getattr(pd.DataFrame(FRAMES['float']), name)(axis=None)


@pytest.mark.parametrize('name', WHOLE_FRAME + PER_COLUMN_ONLY)
def test_an_axis_a_frame_cannot_reduce_over_raises(name):
    method = getattr(DataFrame(FRAMES['float']), name)
    with pytest.raises(ValueError, match=fr'DataFrame.{name}\(\) reduces each column \(axis=0\)'):
        method(axis=1)
    # Bool is a rejected scalar type under the integer-argument contract.
    with pytest.raises(TypeError, match="axis must be an integer"):
        method(axis=True)
    for axis in (2, -1, 'columns'):
        with pytest.raises(ValueError, match='No axis named .* for object type DataFrame'):
            method(axis=axis)


@pytest.mark.parametrize('name', NUMPY_REDUCTIONS)
def test_numpy_arguments_are_taken_at_their_defaults_only(name):
    df = DataFrame(FRAMES['float'])
    method = getattr(df, name)
    expected = method(axis=None)
    assert method(axis=None, out=None, keepdims=False) == expected
    assert getattr(np, name)(df, keepdims=False) == getattr(np, name)(df)
    with pytest.raises(ValueError, match=f"the 'out' parameter is not supported by DataFrame.{name}"):
        method(axis=None, out=np.empty(()))
    with pytest.raises(ValueError, match=f"the 'keepdims' parameter is not supported by DataFrame.{name}"):
        method(axis=None, keepdims=True)
    with pytest.raises(ValueError, match="the 'keepdims' parameter"):
        getattr(np, name)(df, keepdims=True)
    with pytest.raises(ValueError, match="the 'out' parameter"):
        getattr(np, name)(df, out=np.empty(()))
    if name not in ('any', 'all'):
        assert method(axis=None, dtype=None) == expected
        with pytest.raises(ValueError, match=f"the 'dtype' parameter is not supported by DataFrame.{name}"):
            method(axis=None, dtype='float32')
        if name not in ('min', 'max'):   # the functions that take dtype=
            with pytest.raises(ValueError, match="the 'dtype' parameter"):
                getattr(np, name)(df, dtype='float32')


@pytest.mark.parametrize('name', NUMPY_REDUCTIONS)
def test_series_reductions_take_keepdims_by_the_same_rule(name):
    s = DataFrame(FRAMES['float'])['a']
    assert getattr(np, name)(s, keepdims=False) == getattr(np, name)(s)
    with pytest.raises(ValueError, match=f"the 'keepdims' parameter is not supported by Series.{name}"):
        getattr(s, name)(keepdims=True)


def test_the_whole_frame_reduces_the_columns_a_per_column_reduction_reads():
    # text and datetime columns are skipped by every DataFrame reduction, axis=None too
    df = DataFrame({'a': [1.0, 2.0], 's': ['x', 'y'], 't': [Timestamp('2024-01-01')] * 2, 'b': [3, 4]})
    assert list(df.sum().index) == ['a', 'b']
    assert np.sum(df) == 10.0 and np.max(df) == 4.0 and np.mean(df) == 2.5


def test_whole_frame_integer_sums_stay_exact():
    big = 2 ** 53
    df = DataFrame({'a': [big, 1], 'b': [1, 1]})
    total = np.sum(df)
    assert type(total) is np.int64 and int(total) == big + 3
    with pytest.raises(OverflowError):
        np.sum(DataFrame({'a': [2 ** 62], 'b': [2 ** 62]}))


def test_a_frame_without_reducible_cells():
    for df in (DataFrame({'a': np.array([], dtype=float)}), DataFrame({'s': ['x']})):
        assert np.sum(df) is NA and np.prod(df) is NA
        assert df.sum(axis=None, min_count=0) == 0.0
        assert df.prod(axis=None, min_count=0) == 1.0
        assert np.mean(df) is NA and df.median(axis=None) is NA
        assert not np.any(df) and np.all(df)


def test_a_frame_reduction_counts_valid_nan_and_excludes_na():
    frame = DataFrame({'a': [3.0, NA, np.nan, 1.0]})
    assert frame.count().iloc[0] == 3
    assert np.isnan(np.sum(frame)) and np.isnan(np.prod(frame))
    assert frame.sum(axis=None, nan_policy='omit') == 4.0
    assert frame.mean(axis=None, nan_policy='omit') == 2.0
    empty = DataFrame({'a': [1.0, 2.0]}).where(DataFrame({'a': [False, False]}))
    assert empty.sum(axis=None) is NA and empty.prod(axis=None) is NA
