"""Publishing a live aggregate commits its frame and both checkpoints together."""

import pickle

import numpy as np
import pandas as pd
import pytest

from volas import DataFrame, errors
from test.harness.continuation import raw_checkpoint_for


def held_history(mode, order=('close', 'volume')):
    stamps = pd.date_range('2024-01-01', periods=4, freq='D')
    columns = {'close': np.arange(4, dtype=float),
               'volume': np.full(4, 2**63 - 1, dtype='int64')}
    source = DataFrame({name: columns[name] for name in order}, index=stamps,
                       time_frame='1d', cumulators={name: 'sum' for name in order})
    source['ma:2']
    live = source.iloc[3:]
    live['close'] = np.array([2**53], dtype='int64')
    live.fulfill()
    stamp = stamps[-1] + pd.Timedelta(minutes=1)
    if mode != 'refold':
        live.append(DataFrame({'close': np.array([0], dtype='int64'),
                               'volume': np.array([0], dtype='int64')}, index=[stamp]))
        live.fulfill()
        if mode == 'fold':
            stamp += pd.Timedelta(minutes=1)
    return live, stamp


def incoming(stamp, close, volume=0):
    return DataFrame({'close': np.array([close], dtype='int64'),
                      'volume': np.array([volume], dtype='int64')}, index=[stamp])


@pytest.mark.parametrize('mode', ['refold', 'fold', 'resend'])
def test_rejected_publish_then_identical_retry_keeps_checkpoints(mode):
    live, stamp = held_history(mode)
    before = live.copy()
    for _ in range(2):
        with pytest.raises(errors.PrecisionLossError, match='close'):
            live.append(incoming(stamp, 1))
        assert live['close'].to_list() == [2**53]
        assert live.equals(before)
    # A later legal correction must not include either rejected input.
    live.append(incoming(stamp, -1))
    assert live['close'].to_list() == [2**53 - 1]
    live.append(incoming(stamp, -2))
    assert live['close'].to_list() == [2**53 - 2]


@pytest.mark.parametrize('mode', ['refold', 'fold', 'resend'])
def test_rejected_publish_then_legal_correction_keeps_checkpoints(mode):
    live, stamp = held_history(mode)
    with pytest.raises(errors.PrecisionLossError, match='close'):
        live.append(incoming(stamp, 1))
    live.append(incoming(stamp, -1))
    assert live['close'].to_list() == [9007199254740991]
    live.append(incoming(stamp, -1))
    assert live['close'].to_list() == [9007199254740991]


@pytest.mark.parametrize('mode', ['refold', 'fold', 'resend'])
@pytest.mark.parametrize('order,error', [
    (('close', 'volume'), errors.PrecisionLossError), (('volume', 'close'), OverflowError),
])
def test_publish_validates_all_columns_in_destination_order(mode, order, error):
    live, stamp = held_history(mode, order)
    before = live.copy()
    for _ in range(2):
        with pytest.raises(error):
            live.append(incoming(stamp, 1, 1))
        assert live['close'].to_list() == [2**53]
        assert live.equals(before)
    live.append(incoming(stamp, -1))
    assert live['close'].to_list() == [2**53 - 1]
    assert live['volume'].to_list() == [2**63 - 1]


@pytest.mark.parametrize('mode', ['refold', 'fold', 'resend'])
def test_multibar_publish_validates_history_before_committing_any_bar(mode):
    live, stamp = held_history(mode)
    before = live.copy()
    stamps = [stamp, stamp + pd.Timedelta(minutes=1)]
    bars = DataFrame({'close': np.array([-2, 3], dtype='int64'),
                      'volume': np.array([0, 0], dtype='int64')}, index=stamps)
    for _ in range(2):
        with pytest.raises(errors.PrecisionLossError, match='close'):
            live.append(bars)
        assert live['close'].to_list() == [2**53]
        assert live.equals(before)
    live.append(incoming(stamp, -1))
    assert live['close'].to_list() == [2**53 - 1]



def test_failed_resend_does_not_become_the_next_prefix():
    live, stamp = held_history('resend')
    with pytest.raises(errors.PrecisionLossError, match='close'):
        live.append(incoming(stamp, 1))
    later = stamp + pd.Timedelta(minutes=1)
    live.append(incoming(later, -1))
    assert live['close'].to_list() == [2**53 - 1]
    live.append(incoming(later, -1))
    assert live['close'].to_list() == [2**53 - 1]

def test_multibar_position_overflow_keeps_the_open_period_and_cache():
    stamp = pd.Timestamp('2024-01-01')
    fine = incoming(stamp, 10)
    live = DataFrame(fine, time_frame='1d', cumulators={'close': 'sum'})
    restore, (state,) = live.__reduce__()
    origin = 2**53 - 2
    directory = [(start + origin, end + origin, generation) for start, end, generation in state['source_history']]
    live = restore({**state, 'origin': origin, 'source_history': directory})
    live['ma:2']
    before = pickle.dumps(live)
    bars = DataFrame({'close': [1, 20, 30], 'volume': [0, 0, 0]},
                     index=[stamp + pd.Timedelta(minutes=1),
                            stamp + pd.Timedelta(days=1),
                            stamp + pd.Timedelta(days=2)])
    with pytest.raises((ValueError, OverflowError)) as error:
        live.append(bars)
    assert pickle.dumps(live) == before
    assert isinstance(error.value, OverflowError)
    assert "float64-exact absolute row limit" in str(error.value)
    live.append(incoming(stamp + pd.Timedelta(minutes=2), 2))
    assert live['close'].to_list() == [12]


def test_multibar_fold_checks_each_intermediate_value_against_raw_history():
    stamp = pd.Timestamp('2024-01-01')
    source = DataFrame(
        {'close': [1, 2**53], 'volume': [0, 0]},
        index=[stamp - pd.Timedelta(days=1), stamp],
        time_frame='1d', cumulators={'close': 'sum'},
    )
    source['ema:2']
    live = source.iloc[1:]
    restore, (state,) = live.__reduce__()
    cache, = state['computed']
    checkpoint = raw_checkpoint_for(state, cache, 1, [
        ('close', ('int64', np.array([1], dtype=np.int64), None)),
    ])
    # The checkpoint matches the bound dtype. The lead records the earlier
    # floating representation and still makes every intermediate sum exact.
    live = restore({**state, 'lead': [('close', ('float64', np.array([1.0]), None))], 'computed': [
        {**cache, 'checkpoint': checkpoint, 'state': None, 'state_before_last': None},
    ]})
    before = pickle.dumps(live)
    bad_bars = DataFrame({'close': [0, 1], 'volume': [0, 0]},
                         index=pd.date_range(stamp + pd.Timedelta(minutes=1), periods=2, freq='min'))
    with pytest.raises(ValueError, match='9007199254740993 is not exactly representable as float64'):
        live.append(bad_bars)
    assert pickle.dumps(live) == before
    canceling = DataFrame({'close': [0, 1, -2], 'volume': [0, 0, 0]},
                          index=pd.date_range(stamp + pd.Timedelta(minutes=1), periods=3, freq='min'))
    live.append(canceling)
    assert live['close'].to_list() == [2**53 - 1]


@pytest.mark.parametrize('first_minute', [1, 24 * 60])
def test_multibar_commit_matches_single_bar_folds(first_minute):
    stamp = pd.Timestamp('2024-01-01')
    batch = DataFrame(incoming(stamp, 10), time_frame='1d', cumulators={'close': 'sum'})
    batch['ema:2']
    serial = batch.copy()
    stamps = [stamp + pd.Timedelta(minutes=m) for m in (first_minute, 24 * 60 + 1, 24 * 60 + 2)]
    bars = DataFrame({'close': [1, 20, 30], 'volume': [0, 0, 0]}, index=stamps)
    batch.append(bars)
    for i in range(len(bars)):
        serial.append(bars.iloc[i:i+1])
    for frame in (batch, serial):
        frame.fulfill()
        frame.append(incoming(stamp + pd.Timedelta(days=1, minutes=3), -1))
        frame.fulfill()
    def comparable_state(frame):
        _, (state,) = frame.__reduce__()
        generations = {}
        directory = []
        for start, end, source in state['source_history']:
            directory.append((start, end, generations.setdefault(source, len(generations))))
        state['source_history'] = directory
        for column in state['computed']:
            for field in ('state', 'state_before_last', 'checkpoint'):
                if point := column[field]:
                    binding = point['binding']
                    generation = generations[binding['source']]
                    at = binding['covered'][1] - 1
                    assert any(start <= at < end and source == generation for start, end, source in directory)
                    binding['source'] = generation
        return pickle.dumps(state)

    assert comparable_state(batch) == comparable_state(serial)


def test_integer_write_with_exact_integer_history_stays_exact():
    stamp = pd.Timestamp('2024-01-01')
    source = DataFrame(
        {'close': [1, 1], 'volume': [1, 3]},
        index=[stamp - pd.Timedelta(days=1), stamp], time_frame='1d',
    )
    source['ema:2@volume']
    live = source.iloc[1:]
    restore, (state,) = live.__reduce__()
    cache, = state['computed']
    history = [('volume', ('int64', np.array([1], dtype=np.int64), None))]
    checkpoint = raw_checkpoint_for(state, cache, 1, history)
    live = restore({**state, 'lead_rows': 1, 'lead': history, 'computed': [
        {**cache, 'checkpoint': checkpoint, 'state': None, 'state_before_last': None},
    ]})
    value = 2**53 + 1
    live.loc[live.index[-1], 'volume'] = value
    assert live['volume'].dtype == 'int64'
    assert live['volume'].to_list() == [value]
