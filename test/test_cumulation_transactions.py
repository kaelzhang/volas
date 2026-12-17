"""Publishing a live aggregate commits its frame and both checkpoints together."""

import pickle

import numpy as np
import pandas as pd
import pytest

from volas import DataFrame, errors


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
        with pytest.raises(errors.PrecisionLossError, match='9007199254740993 is not exactly representable as float64'):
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
    with pytest.raises(errors.PrecisionLossError, match='9007199254740993 is not exactly representable as float64'):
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
        with pytest.raises(errors.PrecisionLossError, match='9007199254740993 is not exactly representable as float64'):
            live.append(bars)
        assert live['close'].to_list() == [2**53]
        assert live.equals(before)
    live.append(incoming(stamp, -1))
    assert live['close'].to_list() == [2**53 - 1]



def test_failed_resend_does_not_become_the_next_prefix():
    live, stamp = held_history('resend')
    with pytest.raises(errors.PrecisionLossError, match='9007199254740993 is not exactly representable as float64'):
        live.append(incoming(stamp, 1))
    later = stamp + pd.Timedelta(minutes=1)
    live.append(incoming(later, -1))
    assert live['close'].to_list() == [2**53 - 1]
    live.append(incoming(later, -1))
    assert live['close'].to_list() == [2**53 - 1]

def test_time_frame_pickle_refuses_tampered_shell_and_preserves_open_period():
    # Forged origin = 2^53 - 2 position-overflow restore check is pinned in crates/volas-directive/tests/restore_invariants_coordinates.rs.
    stamp = pd.Timestamp('2024-01-01')
    fine = incoming(stamp, 10)
    live = DataFrame(fine, time_frame='1d', cumulators={'close': 'sum'})
    live['ma:2']
    restore, (state,) = live.__reduce__()
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    cont = state['continuation']
    for bad_cont in (cont[:-1], cont + b'\x00', cont[:-1] + bytes([cont[-1] ^ 0x01])):
        with pytest.raises(ValueError, match='invalid volas pickle: malformed live continuation record'):
            restore({**state, 'continuation': bad_cont})
    with pytest.raises(ValueError, match='format or schema version'):
        restore({**state, 'version': 8})
    (name, (dtype, vals, mask)), *others = state['columns']
    altered = vals.copy()
    altered[0] = 99
    with pytest.raises(ValueError, match='live continuation does not match the data'):
        restore({**state, 'columns': [(name, (dtype, altered, mask)), *others]})

    restored = pickle.loads(pickle.dumps(live))
    restored.append(incoming(stamp + pd.Timedelta(minutes=2), 2))
    assert restored['close'].to_list() == [12]
    live.append(incoming(stamp + pd.Timedelta(minutes=2), 2))
    assert live['close'].to_list() == [12]


def test_multibar_fold_checks_each_intermediate_value_against_lead_history():
    # Forged mixed-dtype raw checkpoint restore check is pinned in crates/volas-directive/tests/restore_invariants_cache_checkpoints.rs.
    stamp = pd.Timestamp('2024-01-01')
    source = DataFrame(
        {'close': [1.0, 2.0], 'volume': [0, 0]},
        index=[stamp - pd.Timedelta(days=1), stamp],
        time_frame='1d', cumulators={'close': 'sum'},
    )
    source['ma:2']
    live = source.iloc[1:]
    live['close'] = np.array([2**53], dtype='int64')
    live.fulfill()
    restore, (state,) = live.__reduce__()
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    with pytest.raises(ValueError, match='invalid volas pickle: malformed live continuation record'):
        restore({**state, 'continuation': state['continuation'][:-1]})
    live = pickle.loads(pickle.dumps(live))
    before = pickle.dumps(live)
    bad_bars = DataFrame({'close': [0, 1], 'volume': [0, 0]},
                         index=pd.date_range(stamp + pd.Timedelta(minutes=1), periods=2, freq='min'))
    with pytest.raises(errors.PrecisionLossError, match='9007199254740993 is not exactly representable as float64'):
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
    assert batch.equals(serial)
    assert batch.dtypes == serial.dtypes
    assert list(batch.index) == list(serial.index)
    assert batch.is_computed('ema:2') and serial.is_computed('ema:2')
    np.testing.assert_array_equal(
        batch['ema:2'].to_numpy().view(np.uint64),
        serial['ema:2'].to_numpy().view(np.uint64),
    )
    for frame in (batch, serial):
        state = frame.__reduce__()[1][0]
        assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    b_rt, s_rt = pickle.loads(pickle.dumps(batch)), pickle.loads(pickle.dumps(serial))
    for frame in (b_rt, s_rt):
        frame.append(incoming(stamp + pd.Timedelta(days=2), 5))
        frame.fulfill()
    assert b_rt.equals(s_rt)
    np.testing.assert_array_equal(
        b_rt['ema:2'].to_numpy().view(np.uint64),
        s_rt['ema:2'].to_numpy().view(np.uint64),
    )


def test_integer_write_with_exact_integer_history_stays_exact():
    # Forged lead/raw-checkpoint exact-int64 restore check is pinned in crates/volas-directive/tests/restore_invariants_cache_checkpoints.rs.
    stamp = pd.Timestamp('2024-01-01')
    source = DataFrame(
        {'close': [1, 1], 'volume': [1, 3]},
        index=[stamp - pd.Timedelta(days=1), stamp], time_frame='1d',
    )
    source['ema:2@volume']
    live = pickle.loads(pickle.dumps(source.iloc[1:]))
    restore, (state,) = live.__reduce__()
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    with pytest.raises(ValueError, match='invalid volas pickle: malformed live continuation record'):
        restore({**state, 'continuation': state['continuation'][:-1]})
    value = 2**53 + 1
    live.loc[live.index[-1], 'volume'] = value
    assert live['volume'].dtype == 'int64'
    assert live['volume'].to_list() == [value]
