import pickle

import numpy as np
import pytest

from volas import DataFrame, NA


@pytest.mark.parametrize('kind', ['plain', 'slice', 'window', 'time_frame'])
def test_drop_input_pickles_values_and_keeps_an_unrelated_cache_live(kind):
    # Three rows seed both EMAs at their mean; the next open of 8 advances 4 to 6.
    index = ['2024-01-01T00:00', '2024-01-01T00:01', '2024-01-01T00:02']
    index = np.array(index, dtype='datetime64[ns]') if kind == 'time_frame' else None
    df = DataFrame({'close': [10., 20., 30.], 'open': [2., 4., 6.]}, index=index)
    if kind == 'time_frame':
        df = DataFrame(df, time_frame='1m')
    elif kind == 'window':
        df = DataFrame(df, window=1, max_lookback=['ema:3', 'ema:3@open'])
    df['ema:3']
    df['ema:3@open']
    if kind == 'slice':
        df = df.tail(1)

    result = pickle.loads(pickle.dumps(df.drop(['close'], axis=1)))
    assert result.columns == ['open', 'ema:3', 'ema:3@open']
    assert result['ema:3'].iloc[-1] == 20.
    assert not result.is_computed('ema:3')
    assert result.is_computed('ema:3@open')
    if kind == 'time_frame':
        result.append(DataFrame({'open': [8.]}, index=np.array(['2024-01-01T00:03'], dtype='datetime64[ns]')))
    else:
        result.append({'open': 8.})
    result.fulfill()
    assert result['ema:3'].iloc[-1] is NA
    assert result['ema:3@open'].iloc[-1] == 6.
    assert df.is_computed('ema:3') and df['close'].iloc[-1] == 30.


def test_reinserting_a_dropped_input_cannot_resume_the_old_cache():
    df = DataFrame({'close': [10., 20., 30.]})
    df['ema:3']
    result = df.drop(['close'], axis=1)
    result['close'] = [100., 200., 300.]
    result.append({'close': 400.})
    result.fulfill()

    # The retained data column owns the name and receives a missing cell. Removing
    # it frees the name to compute with the replacement seed of 200 and new bar.
    assert result['ema:3'].iloc[-1] is NA
    assert np.isnan(result.exec('ema:3')[-1])
    assert result.drop(['ema:3'], axis=1).exec('ema:3')[-1] == 300.


@pytest.mark.parametrize(('directive', 'extra', 'label', 'values'), [
    ('obv', {'volume': [10., 30.]}, 'volume', [10., 40.]),
    ('-(EMA:02 + close)', {'EMA:02': [3., 5.]}, 'ema:2', [-4., -7.]),
])
def test_drop_checks_secondary_default_and_nested_bound_data_operands(directive, extra, label, values):
    df = DataFrame({'close': [1., 2.], **extra})
    name = df[directive].name

    # For the expression, drop resolves the alias to the physical operand label.
    result = pickle.loads(pickle.dumps(df.drop([label], axis=1)))
    assert result.columns == ['close', name]
    assert not result.is_computed(name)
    assert result[name].to_list() == values


def test_a_warming_slice_can_append_after_dropping_its_only_cache_input():
    df = DataFrame({'close': [10., 20.], 'open': [1., 2.]})
    df['ema:3']
    tail = df.tail(1)
    result = tail.drop(['close'], axis=1)
    result.append({'open': 3.})
    result.fulfill()
    assert result['open'].to_list() == [2., 3.]
    assert not result.is_computed('ema:3')
    assert np.isnan(result['ema:3'].to_numpy()).all()
    assert result._physical_height == len(result)
    state = result.__reduce__()[1][0]
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    roundtrip = pickle.loads(pickle.dumps(result))
    assert roundtrip._physical_height == len(roundtrip)
    assert roundtrip['open'].to_list() == [2., 3.]
