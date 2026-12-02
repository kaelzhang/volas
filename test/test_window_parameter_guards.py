import numpy as np
import pytest

from volas import DataFrame


@pytest.mark.parametrize('data', [[], [1., 3.]])
@pytest.mark.parametrize('center', [False, True])
def test_window_parameters_are_checked_when_no_window_can_emit(data, center):
    rolling = DataFrame({"x": np.asarray(data, dtype=float)})["x"].rolling(200, min_periods=200, center=center)
    with pytest.raises(ValueError, match='quantile q must be in'):
        rolling.quantile(float('inf'))
    with pytest.raises(ValueError, match='interpolation must be one of'):
        rolling.quantile(0.5, interpolation='bogus')
    with pytest.raises(ValueError, match='rank method must be'):
        rolling.rank(method='bogus')


@pytest.mark.parametrize('call', [
    lambda df: df['x'].std(ddof=-1), lambda df: df['x'].var(ddof=-1),
    lambda df: df.std(ddof=-1), lambda df: df.var(ddof=-1),
    lambda df: df.std(axis=None, ddof=-1), lambda df: df.var(axis=None, ddof=-1),
    lambda df: df.to_string(max_rows=-1), lambda df: df.to_string(min_rows=-1),
    lambda df: df['x'].to_string(max_rows=-1),
    lambda df: DataFrame({'x': [1.0]}, window=2, max_lookback=-1),
    lambda df: df['x'].rolling(2).std(ddof=-1), lambda df: df.nlargest(-1, 'x'),
    lambda df: df['x'].fillna(0.0, limit=-1), lambda df: df.expanding(min_periods=-1),
    lambda df: df.expanding().var(ddof=-1), lambda df: df.expanding().std(ddof=-1),
    lambda df: df.expanding().sem(ddof=-1), lambda df: df['x'].nlargest(-1),
    lambda df: df['x'].nsmallest(-1),
])
def test_a_negative_count_is_a_value_error(call):
    with pytest.raises(ValueError, match='must be >= 0'):
        call(DataFrame({'x': [1.0, 2.0, 3.0]}))


def test_a_count_of_zero_or_more_is_read():
    s = DataFrame({'x': [3.0, 1.0, 2.0]})['x']
    assert s.nlargest(1).to_list() == [3.0] and s.nsmallest(0).to_list() == []


def test_a_negative_window_is_no_window():
    with pytest.raises(ValueError, match='window must be a positive integer'):
        DataFrame({'x': [1.0]}, window=-1, max_lookback=0)
