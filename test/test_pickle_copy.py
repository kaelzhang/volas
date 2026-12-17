"""pickle / copy.copy / copy.deepcopy of DataFrame, Series, Row, Timestamp,
TimeFrame and NA.

A pickled frame comes back as ``df.copy()`` does: the same data, dtypes, index and
zone, its cached directive columns still cached, its time-frame and window state —
so appending the same bars to both gives the same values, bit for bit. ``NA`` and a
``TimeFrame`` come back as the very same object.
"""

import copy
import datetime
import multiprocessing
import pickle
import re
import zoneinfo

import numpy as np
import pytest

import volas
import volas_rs
from volas import NA, DataFrame, TimeFrame, Timestamp

from .harness.inventory import executable_lines, fixture_periods

N = 1400
RNG = np.random.default_rng(7)
CLOSE = 100 + np.cumsum(RNG.standard_normal(N))
STAMPS = (np.arange(N) * 60_000_000_000 + 1_700_000_000_000_000_000).astype('datetime64[ns]')
# one directive per history class and resume form: a window, a running sum, recursions
# (their own state, a chain of them), a boolean expression, a cumulative line, a count
DIRECTIVES = ['ma:5', 'ema:12', 'macd', 'rsi:14', 'atr:14', 'boll.upper', 'kdj.j',
              'close > ma:5', 'obv', 'increase:3@close']


def bars(start, stop):
    c = CLOSE[start:stop]
    return DataFrame(
        {'open': c + 0.1, 'high': c + 1, 'low': c - 1, 'close': c,
         'volume': np.arange(start, stop) * 1.0 + 5},
        index=STAMPS[start:stop],
    )


def cells(series):
    """A column's cells, exactly: float bits, anything else as it reads."""
    if series.dtype in ('float64', 'float32'):
        return series.to_numpy().tobytes()
    return repr(series.to_list())


def assert_same(a, b):
    assert type(a) is type(b) is DataFrame
    assert a.columns == b.columns and a.dtypes == b.dtypes and a.shape == b.shape
    assert list(a.index) == list(b.index) and a.tz == b.tz
    for name in a.columns:
        assert a.is_computed(name) == b.is_computed(name), name
        assert cells(a[name]) == cells(b[name]), name


def plain():
    df = bars(0, 1000)
    for d in DIRECTIVES:
        df[d]
    return df


def contiguous_slice():
    return plain().iloc[400:1000]


def stale():
    df = bars(0, 999)
    for d in DIRECTIVES:
        df[d]
    df.append(bars(999, 1000))
    return df


def windowed():
    df = DataFrame(bars(0, 400), window=50, max_lookback=DIRECTIVES)
    df.append(bars(400, 1000))   # past the drop bound: the head is dropped
    return df


def time_frame():
    df = bars(0, 1000).cumulate('15m')
    for d in DIRECTIVES:
        df[d]
    return df


def windowed_time_frame():
    df = DataFrame(bars(0, 400).cumulate('5m'), window=20, max_lookback=['ema:12', 'atr:14', 'ma:5'])
    df.append(bars(400, 1000))
    return df


FRAMES = [plain, contiguous_slice, stale, windowed, time_frame, windowed_time_frame]


@pytest.mark.parametrize('make', FRAMES, ids=lambda f: f.__name__)
@pytest.mark.parametrize('protocol', [2, pickle.HIGHEST_PROTOCOL])
def test_a_pickled_frame_continues_like_its_copy(make, protocol):
    source = make()
    loaded = pickle.loads(pickle.dumps(source, protocol=protocol))
    twin = source.copy()
    assert loaded.shape == twin.shape and loaded.ready == twin.ready
    if make is stale:   # the stale cursor is carried: a bulk read still refuses
        with pytest.raises(ValueError, match='stale computed'):
            loaded.to_numpy()
    for frame in (loaded, twin):
        frame.fulfill()
    assert_same(loaded, twin)
    # the same later bars, one at a time: the cached columns stay equal bit for bit
    for k in range(1000, 1100):
        for frame in (loaded, twin):
            frame.append(bars(k, k + 1))
            if k % 9 == 0:
                frame.fulfill()
    for frame in (loaded, twin):
        frame.fulfill()
    assert_same(loaded, twin)
    for d in DIRECTIVES:
        results = []
        for frame in (loaded, twin):
            try:
                results.append(cells(frame[d]))
            except Exception as error:   # a late request a window refuses, alike
                results.append((type(error), str(error)))
        assert results[0] == results[1], d


# Every output line of the directive language (the harness inventory), each cached
# alone so that no other column's history can stand in for a missing piece of its own.
LINES = [line.form + line.series_suffix for line in executable_lines()]
LINES = [d for d in LINES if volas.directive_lookback(d) <= 30]


def small(start, stop, scale=1.0):
    c = CLOSE[start:stop] * scale
    return DataFrame({'open': c + 0.1, 'high': c + 1, 'low': c - 1, 'close': c,
                      'volume': np.arange(start, stop) * 1.0 + 5,
                      'periods': fixture_periods(stop - start, start)}, index=list(range(start, stop)))


@pytest.mark.parametrize('d', LINES)
def test_every_directive_continues_after_a_pickle_as_after_a_copy(d):
    df = small(0, 60)
    df[d]
    name = volas.directive_stringify(d)
    # a middle selection: the rows before it are history the column carries (its
    # position in the series, the rows it still reads, its states or checkpoint)
    for part in (df, df.iloc[20:60], df.iloc[45:60]):
        loaded, twin = pickle.loads(pickle.dumps(part)), part.copy()
        assert loaded.is_computed(name) and cells(loaded[name]) == cells(twin[name])
        for frame in (loaded, twin):
            for k in range(60, 64):
                frame.append(small(k, k + 1))
            frame.fulfill()
            frame.append(small(63, 64, scale=1.01))   # the last row sent again
        assert cells(loaded[name]) == cells(twin[name]), part.shape
        # and the copy itself agrees with the frame that was never copied
        whole = small(0, 60)
        whole[d]
        for k in range(60, 64):
            whole.append(small(k, k + 1))
        whole.append(small(63, 64, scale=1.01))
        assert cells(whole[name].iloc[-len(twin):]) == cells(twin[name]), part.shape


@pytest.mark.parametrize('directive', [
    'ma:5', 'rsi:14', 'boll.upper:20', 't3:5', 'mama', 'kst', 'crsi:3,2,100',
    'dkx.ma', 'ht_trendline',
])
@pytest.mark.parametrize('offset', [-1, 0, 1], ids=['before-warmup', 'at-warmup', 'past-warmup'])
@pytest.mark.parametrize('selection', ['head', 'iloc', 'copy'])
def test_a_pickled_prefix_continues_bit_for_bit_through_warmup(directive, offset, selection):
    end = 160
    whole = bars(0, end)
    values = whole[directive]
    name = values.name
    first = int(np.flatnonzero(np.isfinite(values.to_numpy()))[0])
    k = first + offset
    assert 0 < k < end - 1

    if selection == 'iloc':
        prefix = whole.iloc[:k]
    else:
        prefix = whole.head(k)
        if selection == 'copy':
            prefix = prefix.copy()
    loaded = pickle.loads(pickle.dumps(prefix))
    assert loaded.is_computed(name)
    assert cells(loaded[name]) == cells(values.iloc[:k])

    loaded.append(bars(k, k + 1))
    assert cells(loaded[name]) == cells(values.iloc[:k + 1])
    loaded.append(bars(k + 1, end))
    assert_same(loaded, whole)


def typed():
    return DataFrame({
        'f64': [1.5, float('nan'), -0.0],
        'f32': np.array([1.5, np.nan, 3.0], dtype='float32'),
        'i64': [2**62, None, -1],
        'i32': DataFrame({'x': np.array([1, 2, 3], dtype='int32')})['x'].where(
            DataFrame({'m': [True, False, True]})['m']),
        'flag': [True, None, False],
        'text': ['a', None, ''],
        'when': [Timestamp('2024-01-02'), None, Timestamp('1969-12-31 23:59:59.999999999')],
    })


INDEXES = {
    'range': None,
    'int64': [5, 3, 9],
    'str': ['x', 'y', 'z'],
    'naive': np.array(['2024-01-01', '2024-01-02', '2024-01-03'], dtype='datetime64[ns]'),
}


@pytest.mark.parametrize('kind', INDEXES)
def test_data_dtypes_missing_values_and_index_round_trip(kind):
    df = typed() if INDEXES[kind] is None else DataFrame(typed(), index=INDEXES[kind])
    loaded = pickle.loads(pickle.dumps(df))
    assert_same(loaded, df)
    assert loaded.equals(df)
    assert np.signbit(loaded['f64'].to_numpy()[2])
    assert loaded['i64'].to_list() == [2**62, NA, -1] and loaded['i32'].to_list() == [1, NA, 3]
    assert loaded['text'].to_list() == ['a', NA, ''] and loaded['flag'].to_list() == [True, NA, False]


def test_reverse_stride_gathers_values_and_validity_together():
    df = typed()
    df.append(typed())
    assert_same(df.loc[::-2], df.iloc[[5, 3, 1]])


@pytest.mark.parametrize('zone', ['UTC', '+08:00', 'America/New_York'])
def test_the_index_zone_and_name_round_trip(zone):
    source = typed()
    source['t'] = INDEXES['naive']
    df = source.set_index('t').tz_localize(zone)
    loaded = pickle.loads(pickle.dumps(df))
    assert loaded.tz == df.tz == zone
    assert loaded.reset_index().columns[0] == 't'   # the index name
    assert list(loaded.index) == list(df.index) and loaded.equals(df)


def test_empty_and_column_less_frames_round_trip():
    for df in (DataFrame({}), DataFrame({'a': []}), DataFrame({}, index=[1, 2, 3]), bars(0, 5)[[]]):
        loaded = pickle.loads(pickle.dumps(df))
        assert loaded.shape == df.shape and loaded.columns == df.columns
        assert list(loaded.index) == list(df.index)
    forming = pickle.loads(pickle.dumps(bars(0, 0).cumulate('5m')))
    forming.append(bars(0, 7))   # still a 5-minute frame: seven 1-minute bars fold into two
    assert forming.equals(bars(0, 7).cumulate('5m')) and len(forming) == 2


def test_series_row_and_timestamp_round_trip():
    df = DataFrame(typed(), index=INDEXES['naive']).tz_localize('Asia/Shanghai')
    for name in df.columns:
        loaded = pickle.loads(pickle.dumps(df[name]))
        assert loaded.equals(df[name]) and loaded.name == name and loaded.tz == 'Asia/Shanghai'
        assert cells(loaded) == cells(df[name]) and loaded.dtype == df[name].dtype
    unnamed = pickle.loads(pickle.dumps(df['i64'].rename(None)))
    assert unnamed.name is None and unnamed.to_list() == [2**62, NA, -1]
    row = pickle.loads(pickle.dumps(df.iloc[1]))
    assert type(row) is volas.Row and row.name == df.iloc[1].name
    assert repr(row) == repr(df.iloc[1])
    for stamp in (Timestamp('2024-01-01 09:30', tz='America/New_York'), Timestamp('2024-01-01'),
                  Timestamp(1, tz='UTC'), Timestamp('2024-01-01', tz='+05:30')):
        loaded = pickle.loads(pickle.dumps(stamp))
        assert loaded == stamp and repr(loaded) == repr(stamp) and loaded.tz == stamp.tz


def test_na_and_time_frames_are_the_same_object_through_all_three():
    for value in (NA, TimeFrame.D1, TimeFrame.m15, TimeFrame.s1, TimeFrame.M1, TimeFrame.Y1):
        assert pickle.loads(pickle.dumps(value)) is value
        assert copy.copy(value) is value and copy.deepcopy(value) is value
    cells_ = DataFrame({'a': [1, None]})['a'].to_list()
    assert copy.deepcopy(cells_)[1] is NA and pickle.loads(pickle.dumps(cells_))[1] is NA
    names = ['s1', 'm1', 'm3', 'm5', 'm15', 'm30', 'H1', 'H2', 'H4', 'H6', 'H8', 'H12',
             'D1', 'D3', 'W1', 'M1', 'Y1']
    for name in names:
        frame = getattr(TimeFrame, name)
        assert repr(frame) == f'TimeFrame.{name}' and eval(repr(frame), {'TimeFrame': TimeFrame}) is frame
        assert pickle.loads(pickle.dumps(frame)) is frame


@pytest.mark.parametrize('duplicate', [copy.copy, copy.deepcopy])
def test_copy_and_deepcopy_are_independent_copies(duplicate):
    df = windowed()
    twin = duplicate(df)
    assert_same(twin, df)
    assert twin.ready == df.ready
    twin.append(bars(1000, 1001))
    assert len(twin) == len(df) and list(twin.index)[-1] != list(df.index)[-1]
    series = df['close']
    other = duplicate(series)
    other[0] = -1.0
    assert series[0] != -1.0 and other[0] == -1.0
    row = df.iloc[0]
    assert duplicate(row).to_dict() == row.to_dict() and type(duplicate(row)) is volas.Row
    stamp = Timestamp('2024-01-01', tz='UTC')
    assert duplicate(stamp) == stamp and type(duplicate(stamp)) is Timestamp
    nested = duplicate({'frame': df, 'cells': [NA, stamp]})
    assert nested['cells'][0] is NA and nested['frame'].equals(df)


def test_every_class_names_the_volas_rs_module():
    classes = [value for value in vars(volas_rs).values() if isinstance(value, type)]
    assert len(classes) >= 20
    for cls in classes:
        assert cls.__module__ == 'volas_rs', cls
        assert pickle.loads(pickle.dumps(cls)) is cls
    assert 'volas_rs.DataFrame' in repr(DataFrame)
    with pytest.raises(TypeError, match=r"volas_rs\.DataFrameILoc"):
        pickle.dumps(DataFrame({'a': [1]}).iloc)


def _column_mean(frame):
    return float(frame['ma:5'].mean()), frame.is_computed('ma:5')


def test_a_frame_crosses_a_process_boundary():
    df = plain()
    with multiprocessing.get_context('spawn').Pool(1) as pool:
        mean, cached = pool.apply(_column_mean, (df,))
    assert cached and mean == float(df['ma:5'].mean())


# --- the wire format ----------------------------------------------------------

def state_of(value):
    reader, (state,) = value.__reduce__()
    assert reader is volas_rs._unpickle and reader.__module__ == 'volas_rs'
    return state


def test_the_state_states_its_format_and_type():
    df = windowed_time_frame()
    df.fulfill()
    state = state_of(df)
    assert state['type'] == 'DataFrame'
    assert (state['format'], state['version']) == ('volas', 9)
    assert set(state) == {'format', 'version', 'type', 'index', 'columns', 'continuation'}
    assert isinstance(state['continuation'], bytes) and len(state['continuation']) > 0
    assert [c for c in df.columns if df.is_computed(c)] == ['ema:12', 'atr:14', 'ma:5']
    assert df._physical_height < 200   # rows were dropped: bounded history is carried
    assert {state_of(v)['type'] for v in (df['close'], df.iloc[0], Timestamp(0))} == {
        'Series', 'Row', 'Timestamp'}
    restored = volas_rs._unpickle(state)
    assert restored.equals(df)
    assert restored.ready
    # The last five-minute bucket contains minutes 997 through 999 of the input.
    assert restored['volume'].iloc[-1] == sum(range(1_002, 1_005))
    # Window and 5m time-frame continuation survive round-trip.
    restored.append(bars(1000, 1005))
    restored.fulfill()
    assert len(restored) == 20 and restored.ready


def test_a_history_checkpoint_and_the_rows_before_the_frame_are_carried():
    # a recursion whose history starts before the rows the frame keeps
    df = DataFrame(bars(0, 400), window=10, max_lookback=['ema:12', 'obv'])
    df.append(bars(400, 700))
    state = state_of(df)
    assert state['version'] == 9 and isinstance(state['continuation'], bytes)
    assert df._physical_height < 700
    assert df.is_computed('ema:12') and df.is_computed('obv')
    restored_w = volas_rs._unpickle(state)
    restored_w.fulfill()
    df.fulfill()
    assert restored_w.equals(df)
    sliced_df = plain().iloc[300:900]
    sliced = state_of(sliced_df)
    assert sliced['version'] == 9 and isinstance(sliced['continuation'], bytes)
    restored_s = volas_rs._unpickle(sliced)
    assert restored_s.equals(sliced_df)
    # Origin 300 is carried across the slice and pickle round-trip.
    assert restored_s.exec('maxindex:2@close')[1] >= 300.0


def test_a_write_stale_frame_keeps_its_cause():
    df = plain()
    df['close'] = df['close'] * 2
    loaded = pickle.loads(pickle.dumps(df))
    with pytest.raises(ValueError, match='after a column write'):
        loaded.to_numpy()
    loaded.fulfill()
    df.fulfill()
    assert_same(loaded, df)


@pytest.mark.parametrize('write_cells', [False, True], ids=['column', 'cells'])
def test_pickle_after_assigning_a_cached_column_as_data(write_cells):
    source = DataFrame({'close': [2.0, 4.0, 6.0]})
    source['ma:2']
    sliced = source.iloc[1:]
    if write_cells:
        sliced.iloc[:, 1] = [20.0, 30.0]
    else:
        sliced['ma:2'] = [20.0, 30.0]

    loaded = pickle.loads(pickle.dumps(sliced))
    assert loaded.columns == ['close', 'ma:2']
    assert not loaded.is_computed('ma:2')
    assert loaded['ma:2'].to_list() == [20.0, 30.0]
    assert state_of(loaded)['version'] == 9
    assert loaded._physical_height == 2


def test_pickle_after_dropping_a_directive_and_reusing_its_name_as_data():
    source = DataFrame({'close': [2.0, 4.0, 6.0]})
    source['ma:2']
    sliced = source.iloc[1:].drop(['ma:2'], axis=1)
    sliced['ma:2'] = [20.0, 30.0]

    loaded = pickle.loads(pickle.dumps(sliced))
    assert loaded.columns == ['close', 'ma:2']
    assert not loaded.is_computed('ma:2')
    assert loaded['close'].to_list() == [4.0, 6.0]
    assert loaded['ma:2'].to_list() == [20.0, 30.0]


def test_pickle_after_renaming_data_to_a_retired_directive_name():
    source = DataFrame({'close': [2.0, 4.0, 6.0]})
    source['ma:2']
    renamed = source.iloc[1:].rename(columns={'close': 'ma:2'})

    loaded = pickle.loads(pickle.dumps(renamed))
    assert loaded.columns == ['ma:2']
    assert not loaded.is_computed('ma:2')
    assert loaded['ma:2'].to_list() == [4.0, 6.0]
    assert np.array_equal(loaded.exec('maxindex:2@(ma:2)'), [np.nan, 1.0], equal_nan=True)


def altered(value, **changes):
    state = dict(state_of(value))
    state.update(changes)
    return state


@pytest.mark.parametrize('derive', [
    pytest.param(lambda df: df.iloc[-2:], id='iloc'),
    pytest.param(lambda df: df.loc[(1 << 53) + 1:], id='loc'),
    pytest.param(lambda df: DataFrame(df, window=2, max_lookback=0), id='window'),
])
def test_data_only_origin_round_trips_past_the_float_state_limit(derive):
    import pandas as pd

    start = (1 << 53) + 1
    df = DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(start + 2)))
    result = derive(df)
    assert state_of(result)['version'] == 9 and isinstance(state_of(result)['continuation'], bytes)
    restored = pickle.loads(pickle.dumps(result))
    assert_same(restored, result)
    assert list(restored.index) == [start, start + 1]


def test_pickle_refuses_unrepresentable_range_index_and_tampered_continuation():
    # Forged usize::MAX origin overflow check is pinned in crates/volas-directive/tests/restore_invariants_coordinates.rs.
    df = bars(0, 2)
    state = state_of(df)
    with pytest.raises(volas.errors.OutOfBoundsError, match='range index labels overflow int64'):
        volas_rs._unpickle(altered(df, index={'kind': 'range', 'name': None, 'start': (1 << 63) - 1, 'len': 2}))
    with pytest.raises(ValueError, match='a frame holds at most'):
        volas_rs._unpickle(altered(df, index={'kind': 'range', 'name': None, 'start': 0, 'len': 1 << 60}))
    with pytest.raises(ValueError, match=re.escape('invalid volas pickle: malformed live continuation record')):
        volas_rs._unpickle(altered(df, continuation=state['continuation'][:-1]))


def test_other_formats_types_and_versions_are_refused():
    df = plain()
    for old_format in range(1, 6):
        with pytest.raises(ValueError, match=re.escape('invalid volas pickle: format or schema version does not match')):
            volas_rs._unpickle(altered(df, format=old_format))
    with pytest.raises(ValueError, match='format or schema version'):
        volas_rs._unpickle(altered(df, format='other'))
    with pytest.raises(ValueError, match='type "Panel"'):
        volas_rs._unpickle(altered(df, type='Panel'))
    with pytest.raises(ValueError, match='invalid record fields'):
        volas_rs._unpickle({k: v for k, v in state_of(df).items() if k != 'index'})
    for change in (-1, 1):
        with pytest.raises(ValueError, match='format or schema version'):
            volas_rs._unpickle(altered(df, version=state_of(df)['version'] + change))


def test_outdated_envelope_is_refused_with_or_without_cached_columns():
    df = bars(0, 50)
    df['ma:5']
    df['ema:3']
    without = df.drop(['ma:5', 'ema:3'], axis=1)
    for value in (df, without):
        with pytest.raises(ValueError, match='format or schema version'):
            volas_rs._unpickle(altered(value, version=state_of(value)['version'] - 1))
    loaded = volas_rs._unpickle(state_of(without))
    assert loaded.equals(without)
    assert loaded['ma:5'].equals(df['ma:5'])


def test_a_state_that_is_not_a_frames_own_is_refused():
    df = windowed_time_frame()
    df.fulfill()
    state = state_of(df)
    with pytest.raises(ValueError, match='unknown index kind'):
        volas_rs._unpickle(altered(df, index={**state['index'], 'kind': 'float'}))
    renamed_cols = [('EMA:12' if n == 'ema:12' else n, col) for n, col in state['columns']]
    with pytest.raises(ValueError, match='live continuation does not match the data'):
        volas_rs._unpickle(altered(df, columns=renamed_cols))
    with pytest.raises(ValueError, match=re.escape('invalid volas pickle: unsupported live continuation format')):
        volas_rs._unpickle(altered(df, continuation=b'BADMAGIC' + state['continuation'][8:]))
    with pytest.raises(ValueError, match=re.escape('invalid volas pickle: malformed live continuation record')):
        volas_rs._unpickle(altered(df, continuation=state['continuation'][:-1]))
    flipped = bytearray(state['continuation'])
    flipped[-1] ^= 0xFF
    with pytest.raises(ValueError, match=re.escape('invalid volas pickle: malformed live continuation record')):
        volas_rs._unpickle(altered(df, continuation=bytes(flipped)))
    dup_cols = [('close', col) for _, col in state['columns']]
    with pytest.raises(ValueError, match='duplicate column name'):
        volas_rs._unpickle(altered(df, columns=dup_cols))
    row = df.iloc[0]
    two = state_of(df.iloc[:2][['close']])
    two_names = [n for n, _ in two['columns']]
    two_cols = [c for _, c in two['columns']]
    with pytest.raises(ValueError, match='a Row of other than one row'):
        volas_rs._unpickle(altered(row, names=two_names, columns=two_cols, index=two['index']))
    with pytest.raises(OverflowError):   # the missing-instant sentinel is no Timestamp
        volas_rs._unpickle(altered(Timestamp(0), ns=-2**63))
    with pytest.raises(ValueError, match="unknown timezone 'Mars/Olympus'"):
        volas_rs._unpickle(altered(Timestamp(0), tz='Mars/Olympus'))


def test_a_lost_history_reads_back_with_its_reason():
    # a recursion whose history could not be checkpointed keeps the reason: it is
    # carried as written, through every later pickle
    d = 'ema:2@v'
    df = DataFrame({'v': [1, 2, 3, 4]}, window=2, max_lookback=[d])
    for k in range(20):
        df.append(DataFrame({'v': [2**60 if k == 3 else k]}))
    with pytest.raises(volas.errors.PrecisionLossError, match=r'2\^53'):
        df[d]
    loaded = pickle.loads(pickle.dumps(df))
    with pytest.raises(volas.errors.PrecisionLossError, match=r'2\^53'):
        loaded[d]
    again = pickle.loads(pickle.dumps(loaded))
    with pytest.raises(volas.errors.PrecisionLossError, match=r'2\^53'):
        again[d]


def test_a_window_without_the_history_to_refresh_is_not_ready():
    d = 'ema:2@v'
    df = DataFrame({'v': [1, 2, 3, 4]}, window=2, max_lookback=[d])
    for k in range(20):
        df.append(DataFrame({'v': [2**60 if k == 3 else k]}))
    loaded = pickle.loads(pickle.dumps(df))
    with pytest.raises(volas.errors.PrecisionLossError, match=r'2\^53'):
        loaded[d]
    assert not loaded.ready


def test_python_values_inside_a_frame_state_stay_plain():
    state = state_of(DataFrame(typed(), index=INDEXES['str']))
    for name, (dtype, values, valid) in state['columns']:
        assert isinstance(name, str)
        assert isinstance(dtype, str)
        assert isinstance(values, (np.ndarray, list))
        assert valid is None or (isinstance(valid, np.ndarray) and valid.dtype == bool)
    assert state['index'] == {'name': None, 'kind': 'str', 'labels': ['x', 'y', 'z']}
    stamp = state_of(Timestamp('2024-01-01', tz=zoneinfo.ZoneInfo('Asia/Tokyo')))
    assert set(stamp) == {'format', 'version', 'type', 'ns', 'tz'}
    assert (stamp['type'], stamp['ns'], stamp['tz']) == ('Timestamp', 1704034800000000000, 'Asia/Tokyo')
    assert state_of(Timestamp(datetime.datetime(2024, 1, 1)))['tz'] is None


def test_fulfill_after_rewriting_the_first_row_of_a_slice_roundtrips():
    source = DataFrame({'close': [10., 20., 30., 40.]})
    source['1+1']
    sliced = pickle.loads(pickle.dumps(source.iloc[2:].drop(['close'], axis=1)))
    sliced['x'] = [1., 2.]
    sliced['x'] = [3., 4.]
    sliced.fulfill()
    restored = pickle.loads(pickle.dumps(sliced))
    assert restored['1+1'].to_list() == [2, 2]
