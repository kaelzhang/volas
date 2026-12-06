"""Regressions for cached indicators, windowed frames and time-frame metadata."""

import pickle

import numpy as np
import pytest

from test.exact import same_exact
from volas import DataFrame


def _frame(low, high):
    close = np.arange(low, high, dtype=float) + 20
    return DataFrame({
        'close': close, 'high': close + 1, 'low': close - 1,
        'volume': np.arange(low, high, dtype=np.int64) + 1,
    })


def _timestamps(*minutes):
    return np.datetime64('2024-01-01T00:00') + np.array(minutes) * np.timedelta64(1, 'm')


@pytest.mark.parametrize('kind', ['plain', 'window', 'time_frame'])
@pytest.mark.parametrize('bad_input', ['overflow', 'str', 'datetime'])
def test_drop_can_remove_a_cached_column_that_cannot_refresh(kind, bad_input):
    data = {'close': np.arange(10, dtype=float), 'volume': np.arange(10, dtype=np.int64)}
    kwargs = {}
    incoming = {}
    if kind == 'window':
        kwargs = {'window': 5 if bad_input == 'overflow' else 10, 'max_lookback': ['obv', 'ema:2']}
    if kind == 'time_frame':
        kwargs = {'time_frame': '5m', 'index': _timestamps(*range(0, 50, 5)),
                  'cumulators': {'volume': 'last'}}
        incoming = {'index': _timestamps(50)}
    frame = DataFrame(data, **kwargs)
    frame['obv']
    frame['ema:2']
    if bad_input == 'overflow':
        frame.append(DataFrame({'close': [1.0], 'volume': np.array([2**53 + 1], dtype=np.int64)}, **incoming))
        closes = np.r_[data['close'], 1.0]
        error = OverflowError
    else:
        frame['volume'] = ['x'] * len(frame) if bad_input == 'str' else _timestamps(*range(len(frame)))
        closes = data['close']
        error = ValueError
    with pytest.raises(error):
        frame.fulfill()
    cleaned = frame.drop(['obv'], axis=1)
    with pytest.raises(ValueError, match=r'obv.*drop\(axis=1\)'):
        frame.tail(1)
    frame = cleaned
    expected = DataFrame({'close': closes}).exec('ema:2')
    assert same_exact(np.asarray(frame['ema:2']), np.asarray(expected)[-len(frame):])
    assert list(frame.columns) == ['close', 'volume', 'ema:2']


@pytest.mark.parametrize('directive', ['atr:14', 'ema:5@(hhv:20)', 'ma:20', 'hhv:20', 'cci:5'])
@pytest.mark.parametrize('batch', [1, 7])
@pytest.mark.parametrize('missing', [False, True])
def test_window_ready_advances_without_reading_any_column(directive, batch, missing):
    full = _frame(0, 48)
    if missing:
        full.iloc[1:4, 0] = np.nan
    expected = np.asarray(full.exec(directive))
    frame = DataFrame(full.iloc[:1], window=4, max_lookback=[directive])
    assert not frame.ready
    for start in range(1, len(full), batch):
        end = min(start + batch, len(full))
        frame.append(full.iloc[start:end])
        assert frame.ready == bool(np.isfinite(expected[max(0, end - 4)])), (directive, end)
    with pytest.raises(ValueError, match='stale computed'):
        frame.tail(1)


@pytest.mark.parametrize('directive', ['hhv:3@volume', 'ma:3@volume', 'sum:3@volume',
                                       'stddev:3@volume', 'wma:3@volume'])
def test_window_read_errors_expire_independently_of_compaction(directive):
    frames = [
        DataFrame(_frame(0, n), window=4, max_lookback=[directive])
        for n in [8, 11]
    ]
    retained = 4 + frames[0].__reduce__()[1][0]['window']['max_lookback']
    for frame in frames:
        frame[directive]
        frame.append(DataFrame({
            'close': [20.0], 'high': [21.0], 'low': [19.0],
            'volume': np.array([2**53 + 1], dtype=np.int64),
        }))
    for row in range(15):
        for frame in frames:
            frame.append(_frame(row, row + 1))
        outcomes = []
        for frame in frames:
            try:
                outcomes.append(frame[directive].to_list())
            except OverflowError:
                outcomes.append('overflow')
            if directive.startswith('hhv'):
                try:
                    outcomes.append(frame.exec(directive).tolist())
                except OverflowError:
                    outcomes.append('overflow')
        assert outcomes.count(outcomes[0]) == len(outcomes), (row, outcomes)
        if row + 1 >= retained:
            assert outcomes[0] != 'overflow', (directive, row, retained)


@pytest.mark.parametrize('where', ['window', 'slice'])
def test_adosc_one_resumes_across_a_missing_row(where):
    directive = 'adosc:1,1'
    data = _frame(0, 30)
    row = DataFrame({'high': [np.nan], 'low': [1.0], 'close': [1.0], 'volume': [1]})
    if where == 'window':
        frame = DataFrame(data, window=8, max_lookback=[directive])
    else:
        frame = DataFrame(data)
        frame[directive]
        frame = frame.iloc[-8:]
    frame[directive]
    frame.append(row)
    frame.fulfill()
    data.append(row)
    assert same_exact(np.asarray(frame[directive]), np.asarray(data.exec(directive))[-len(frame):])
    if where == 'window':
        frame.iloc[-2, 0] = 23.0
        data.iloc[-2, 0] = 23.0
        assert same_exact(np.asarray(frame[directive]), np.asarray(data.exec(directive))[-len(frame):])


@pytest.mark.parametrize('inner', ['wma', 'trima', 'hma'])
def test_period_one_chain_resumes_with_a_bounded_checkpoint(inner):
    directive = f'ema:3@({inner}:1)'
    data = _frame(0, 561)
    frame = DataFrame(data.iloc[:30], window=8, max_lookback=[directive])
    sliced = DataFrame(data.iloc[:30])
    sliced[directive]
    sliced = sliced.iloc[-8:]
    sliced.append(data.iloc[30:31])
    sliced.fulfill()
    assert same_exact(np.asarray(sliced[directive]), np.asarray(data.iloc[:31].exec(directive))[-len(sliced):])
    sizes = []
    for start, end in [(30, 61), (61, 311), (311, 561)]:
        # Single-row updates exercise both checkpoint compaction and live step.
        for row in range(start, end):
            frame.append(data.iloc[row:row + 1])
        frame.fulfill()
        assert same_exact(np.asarray(frame[directive]), np.asarray(data.iloc[:end].exec(directive))[-8:])
        sizes.append(len(pickle.dumps(frame)))
    assert max(sizes) - min(sizes) <= 128, sizes


@pytest.mark.parametrize('operation', ['rename', 'drop', 'project'])
def test_time_frame_aggregators_follow_column_membership(operation):
    frame = DataFrame({'a': [1., 2.], 'b': [3., 4.]}, index=_timestamps(0, 5),
                      time_frame='5m', cumulators={'a': 'sum'})
    if operation == 'rename':
        frame = frame.rename({'a': 'renamed'})
    elif operation == 'drop':
        frame = frame.drop(['a'], axis=1)
    else:
        frame = frame[['b']]
    frame['a'] = ['first', 'second']
    assert frame['a'].to_list() == ['first', 'second']
    cumulators = {'renamed': 'sum'} if operation == 'rename' else {}
    resampled = frame.cumulate('5m', cumulators=cumulators)
    assert resampled['a'].to_list() == ['first', 'second']
    if operation == 'rename':
        assert resampled['renamed'].to_list() == [1., 2.]


def test_time_frame_constructor_rejects_cached_cumulators():
    src = DataFrame({'close': [1., 2.]}, index=_timestamps(0, 5))
    src['ema:2']
    with pytest.raises(ValueError, match=r'cumulators.*ema:2'):
        DataFrame(src, time_frame='5m', cumulators={'ema:2': 'sum'})


@pytest.mark.parametrize('minutes', [(0, 1), (1, 5)])
def test_time_frame_constructor_rejects_labels_off_its_grid(minutes):
    src = DataFrame({'close': [1., 2.]}, index=_timestamps(*minutes))
    with pytest.raises(ValueError, match=r'00:01.*cumulate'):
        DataFrame(src, time_frame='5m')
    bars = src.cumulate('5m')
    rebuilt = DataFrame(bars, time_frame='5m')
    np.testing.assert_array_equal(rebuilt.index, bars.index)
    assert rebuilt['close'].to_list() == bars['close'].to_list()


def test_window_exec_respects_the_class_two_history_rule():
    frame = DataFrame(_frame(0, 15), window=4, max_lookback=['ma:3@volume'])
    with pytest.raises(ValueError, match='class-2 directive'):
        frame.exec('ma:3@volume')
    assert frame['ma:3@volume'].to_list() == [11., 12., 13., 14.]
