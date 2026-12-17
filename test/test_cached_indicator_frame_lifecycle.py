"""Regressions for cached indicators, windowed frames and time-frame metadata."""

import pickle
import re

import numpy as np
import pytest

from test.exact import same_exact
import volas
from volas import DataFrame, NA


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
        error = volas.errors.PrecisionLossError
    else:
        frame['volume'] = ['x'] * len(frame) if bad_input == 'str' else _timestamps(*range(len(frame)))
        closes = data['close']
        error = volas.errors.DTypeError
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
        full.iloc[1:4, 0] = NA
    expected = full.exec(directive, dtype='object')
    frame = DataFrame(full.iloc[:1], window=4, max_lookback=[directive])
    assert not frame.ready
    for start in range(1, len(full), batch):
        end = min(start + batch, len(full))
        frame.append(full.iloc[start:end])
        assert frame.ready == (expected[max(0, end - 4)] is not NA), (directive, end)
    with pytest.raises(ValueError, match='stale computed'):
        frame.tail(1)


@pytest.mark.parametrize('directive', ['hhv:3@volume', 'ma:3@volume', 'sum:3@volume',
                                       'stddev:3@volume', 'wma:3@volume'])
def test_window_read_errors_expire_independently_of_compaction(directive):
    frames = [
        DataFrame(_frame(0, n), window=4, max_lookback=[directive])
        for n in [8, 11]
    ]
    retained = 4 + volas.directive_lookback(directive)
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
            except volas.errors.PrecisionLossError:
                outcomes.append('overflow')
            if directive.startswith('hhv'):
                try:
                    outcomes.append(frame.exec(directive).tolist())
                except volas.errors.PrecisionLossError:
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


@pytest.mark.parametrize('operation', ['getitem', 'loc', 'iloc', 'constructor', 'drop', 'rename'])
@pytest.mark.parametrize(('name', 'values', 'expected'), [
    ('open', (10., 20.), 10.), ('high', (20., 10.), 20.),
    ('low', (10., 20.), 10.), ('close', (10., 20.), 20.),
    ('volume', (10., 20.), 30.),
])
@pytest.mark.parametrize('override', [False, True])
def test_reintroduced_ohlcv_columns_use_the_default_on_append(operation, name, values, expected, override):
    frame = DataFrame({'keep': [1.], name: [10.]}, index=_timestamps(0), time_frame='5m',
                      cumulators={name: 'first'} if override else None)
    if operation == 'getitem':
        frame = frame[['keep']]
    elif operation == 'loc':
        frame = frame.loc[:, ['keep']]
    elif operation == 'iloc':
        frame = frame.iloc[:, [0]]
    elif operation == 'constructor':
        frame = DataFrame(frame, columns=['keep'])
    elif operation == 'drop':
        frame = frame.drop([name], axis=1)
    else:
        frame = frame.rename({name: 'renamed'})
    frame[name] = [10.]
    for minute, value in zip((5, 6), values):
        bar = {'keep': [2.], name: [value]}
        if operation == 'rename':
            bar['renamed'] = [value]
        frame.append(DataFrame(bar, index=_timestamps(minute)))
    assert frame[name].to_list() == [10., expected]
    if operation == 'rename':
        assert frame['renamed'].to_list() == [10., values[0] if override else expected]


def test_time_frame_restore_refuses_missing_or_corrupt_continuation():
    # Time-frame header policy flag invariant is pinned in crates/volas-time/tests/forming_bar_restore_invariants.rs.
    source = DataFrame({'volume': [1.]}, index=_timestamps(0), time_frame='5m')
    restore, (state,) = source.__reduce__()
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    without_cont = {k: v for k, v in state.items() if k != 'continuation'}
    with pytest.raises(ValueError, match=r'invalid record fields'):
        restore(without_cont)
    with pytest.raises(ValueError, match=r'invalid volas pickle: malformed live continuation record'):
        restore({**state, 'continuation': state['continuation'][:-1]})
    with pytest.raises(ValueError, match=r'format or schema version'):
        restore({**state, 'version': 8})


def test_time_frame_snapshot_keeps_an_explicit_default_equal_override():
    source = DataFrame({'volume': [1.]}, index=_timestamps(0), time_frame='5m',
                       cumulators={'volume': 'sum'})
    restore, (state,) = source.__reduce__()
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    restored_explicit = restore(state)
    assert restored_explicit['volume'].to_list() == [1.0]
    restored_explicit.append(DataFrame({'volume': [2.]}, index=_timestamps(1)))
    assert restored_explicit['volume'].to_list() == [3.0]

    implicit = DataFrame({'volume': [1.]}, index=_timestamps(0), time_frame='5m')
    load_implicit, (implicit_state,) = implicit.__reduce__()
    assert implicit_state['version'] == 9 and isinstance(implicit_state['continuation'], bytes)
    restored = load_implicit(implicit_state)
    restored.append(DataFrame({'volume': [2.]}, index=_timestamps(1)))
    assert restored['volume'].to_list() == [3.0]


@pytest.mark.parametrize(('name', 'agg'), [('a', 'sum'), ('a', 'last'), ('volume', 'first'), ('volume', 'sum')])
def test_time_frame_restore_rejects_overrides_for_absent_columns(name, agg):
    source = DataFrame({'keep': [1.]}, index=_timestamps(0), time_frame='5m')
    restore, (state,) = source.__reduce__()
    with pytest.raises(ValueError, match=rf'cumulators: aggregation spec: column "{name}" is not in the input frame'):
        DataFrame({'keep': [1.]}, index=_timestamps(0), time_frame='5m', cumulators={name: agg})
    tampered = {**state, 'columns': [(name, state['columns'][0][1])]}
    with pytest.raises(ValueError, match='live continuation does not match the data'):
        restore(tampered)


def test_time_frame_restore_rejects_mismatched_columns_and_absent_override():
    # Literal-policy absent baseline name restore check is pinned in crates/volas-time/tests/forming_bar_restore_invariants.rs.
    source = DataFrame({'keep': [1.]}, index=_timestamps(0), time_frame='5m')
    restore, (state,) = source.__reduce__()
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    with pytest.raises(ValueError, match=r'aggregation spec: column "volume" is not in the input frame'):
        DataFrame({'keep': [1.]}, index=_timestamps(0), time_frame='5m', cumulators={'volume': 'sum'})
    tampered = {**state, 'columns': [*state['columns'], ('volume', state['columns'][0][1])]}
    with pytest.raises(ValueError, match=r'live continuation does not match the data'):
        restore(tampered)


def test_time_frame_restore_preserves_explicit_volume_last_until_renamed():
    source = DataFrame({'volume': [1.], 'amount': [1.]}, index=_timestamps(0), time_frame='5m',
                       cumulators={'volume': 'last', 'amount': 'sum'})
    frame = pickle.loads(pickle.dumps(source)).rename({'volume': 'renamed'})
    frame['volume'] = [1.]
    frame['a'] = [1.]
    for minute, value in [(5, 10.), (6, 20.)]:
        frame.append(DataFrame({name: [value] for name in frame.columns}, index=_timestamps(minute)))
    assert frame['volume'].to_list() == [1., 30.]
    assert frame['renamed'].to_list() == [1., 20.]
    assert frame['a'].to_list() == [1., 20.]
    assert frame['amount'].to_list() == [1., 30.]


@pytest.mark.parametrize('dtype', [None, 'float64'])
@pytest.mark.parametrize('with_index', [False, True])
def test_constructor_projection_reseeds_without_removed_column_overrides(dtype, with_index):
    index = _timestamps(0, 5)
    source = DataFrame({'a': [1., 2.], 'b': [3., 4.]}, index=index,
                       time_frame='5m', cumulators={'a': 'sum', 'b': 'first'})
    frame = DataFrame(source, columns=['b'], dtype=dtype, index=index if with_index else None)
    labels = frame.copy()
    frame['a'] = [10., 20.]
    frame.append(DataFrame({'a': [100.], 'b': [10.]}, index=_timestamps(10)))
    frame.append(DataFrame({'a': [5.], 'b': [20.]}, index=_timestamps(11)))
    assert frame['a'].to_list() == [10., 20., 5.]
    assert frame['b'].to_list() == [3., 4., 10.]
    labels['a'] = ['one', 'two']
    assert labels['a'].to_list() == ['one', 'two']


def test_moving_a_column_into_the_index_discards_its_aggregator_override():
    index = _timestamps(0, 5)
    source = DataFrame({'a': index, 'b': [1., 2.]}, index=index, time_frame='5m',
                       cumulators={'a': 'first'})
    frame = source.set_index('a')
    frame['a'] = [10., 20.]
    frame.append(DataFrame({'a': [100.], 'b': [3.]}, index=_timestamps(10)))
    frame.append(DataFrame({'a': [5.], 'b': [4.]}, index=_timestamps(11)))
    assert frame['a'].to_list() == [10., 20., 5.]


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


@pytest.mark.parametrize('minutes', [(0, 1), (1, 5)])
def test_time_frame_restore_rejects_any_label_off_its_grid(minutes):
    source = DataFrame({'close': [1., 2.]}, index=_timestamps(0, 5), time_frame='5m')
    restore, (state,) = source.__reduce__()
    bad_index = {**state['index'], 'labels': _timestamps(*minutes).astype('datetime64[ns]').astype('int64')}
    with pytest.raises(ValueError, match=r'00:01.*cumulate'):
        restore({**state, 'index': bad_index})


def test_window_exec_respects_the_class_two_history_rule():
    frame = DataFrame(_frame(0, 15), window=4, max_lookback=['ma:3@volume'])
    with pytest.raises(ValueError, match='class-2 directive'):
        frame.exec('ma:3@volume')
    assert frame['ma:3@volume'].to_list() == [11., 12., 13., 14.]



def test_pickle_rejects_an_invalid_cache_extent_and_preserves_stale_provenance():
    import volas_rs
    from volas import DataFrame

    close = np.full(2_000, 3.0)
    source = DataFrame({"close": close})
    name = "ema:2"
    _ = source[name]
    source["close"] = np.full(2_000, 7, dtype=np.int64)
    _, (stale,) = source.__reduce__()
    assert stale["version"] == 9 and isinstance(stale["continuation"], bytes)
    with pytest.raises(ValueError, match="after a column write"):
        source.to_numpy()
    corrupt = dict(stale, continuation=stale["continuation"][:-1])
    with pytest.raises(ValueError, match=re.escape("invalid volas pickle: malformed live continuation record")):
        volas_rs._unpickle(corrupt)

    restored = volas_rs._unpickle(stale)
    with pytest.raises(ValueError, match="after a column write"):
        restored.to_numpy()
    restored.fulfill()
    assert restored[name].iloc[-1] == 7.0
    assert restored["close"].iloc[0] == 7
