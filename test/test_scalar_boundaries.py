"""Scalar and argument boundaries of the Python API: what a bool, a duration, a
bytes object, a tzinfo, an instant or a missing value means where a position, a
count, a column value, a zone or a cell is expected — and the frame / series edges
that share those boundaries."""

import builtins
import datetime
import operator
import zoneinfo

import numpy as np
import pytest

import volas
from volas import NA, DataFrame, DirectiveValueError, TimeFrame, Timestamp

UTC = Timestamp('2024-01-01', tz='UTC')
NAIVE = Timestamp('2024-01-01')
HOUR = 3_600_000_000_000


def series(values, **kwargs):
    return DataFrame({'a': values}, **kwargs)['a']


# --- Timestamp arithmetic and construction ------------------------------------

@pytest.mark.parametrize('delta', [
    datetime.timedelta(hours=1), np.timedelta64(1, 'h'), HOUR, np.int64(HOUR),
])
def test_timestamp_adds_a_duration_from_either_side(delta):
    later = Timestamp('2024-01-01 01:00', tz='UTC')
    assert UTC + delta == later and delta + UTC == later
    assert later - delta == UTC and (UTC + delta).tz == 'UTC'


def test_a_pandas_timedelta_keeps_its_nanoseconds():
    pd = pytest.importorskip('pandas')
    delta = pd.Timedelta(days=1, nanoseconds=7)
    assert (NAIVE + delta).value == NAIVE.value + 86_400 * 10**9 + 7
    assert (delta + NAIVE) - delta == NAIVE
    assert NAIVE + datetime.timedelta(days=-1, microseconds=5) == Timestamp('2023-12-31 00:00:00.000005')


def test_timestamp_arithmetic_accepts_the_minimum_pandas_timedelta():
    pd = pytest.importorskip('pandas')
    delta = pd.Timedelta.min
    epoch = Timestamp(0, tz='UTC')
    latest = Timestamp(2**63 - 1, tz='UTC')
    assert latest + delta == epoch
    assert delta + latest == epoch
    assert epoch - delta == latest
    assert (latest + delta).tz == 'UTC'
    assert latest + np.timedelta64(delta.value, 'ns') == epoch


def test_a_duration_past_the_range_overflows():
    with pytest.raises(OverflowError, match='outside the int64 nanosecond range'):
        NAIVE + datetime.timedelta(days=999_999_999)
    with pytest.raises(OverflowError):
        NAIVE + datetime.timedelta(days=106_751)


@pytest.mark.parametrize('operation, delta', [
    (operator.add, 2**63),
    (operator.sub, -2**63 - 1),
    (operator.add, np.uint64(2**63)),
    (operator.add, np.ulonglong(2**63)),
])
def test_timestamp_integer_nanoseconds_outside_int64_overflow(operation, delta):
    with pytest.raises(OverflowError):
        operation(UTC, delta)


@pytest.mark.parametrize('operand', [True, False, np.bool_(True), 1.5, 'x', None])
def test_a_bool_or_non_duration_operand_raises(operand):
    for operate in (lambda: UTC + operand, lambda: UTC - operand, lambda: operand + UTC):
        with pytest.raises(TypeError):
            operate()


def test_naive_and_aware_timestamps_have_no_difference():
    for left, right in ((UTC, NAIVE), (NAIVE, UTC)):
        with pytest.raises(TypeError, match='Cannot subtract tz-naive and tz-aware timestamps'):
            left - right
        with pytest.raises(TypeError):
            left < right
    assert UTC - Timestamp('2023-12-31 23:00', tz='+08:00') == np.timedelta64(9 * HOUR, 'ns')
    assert NAIVE - NAIVE == np.timedelta64(0, 'ns')


@pytest.mark.parametrize('value', [True, False, np.bool_(True)])
def test_a_bool_is_not_an_epoch(value):
    with pytest.raises(TypeError, match='cannot convert bool'):
        Timestamp(value)
    with pytest.raises(TypeError, match='expected a bool|cannot convert bool'):
        series([NAIVE])[0:1].to_frame().iat.__setitem__((0, 0), value)


@pytest.mark.parametrize('value', [10**20, -10**20, 2**63])
def test_an_epoch_past_int64_overflows(value):
    with pytest.raises(OverflowError, match='outside the datetime64\\[ns\\] range'):
        Timestamp(value)
    assert Timestamp(2**63 - 1).value == 2**63 - 1


def test_an_integer_label_past_int64_is_simply_absent():
    df = DataFrame({'a': [1, 2]}, index=[10, 20])
    for lookup in (lambda: df.loc[10**20], lambda: df.at[10**20, 'a'], lambda: df.drop([10**20])):
        with pytest.raises(KeyError):
            lookup()
    # `s[i]` reads an integer as a position, so one past int64 is out of range, as every
    # position past the length is
    with pytest.raises(IndexError):
        df['a'][10**20]


# --- a bool is not a position --------------------------------------------------

@pytest.mark.parametrize('flag', [True, False, np.bool_(True)])
def test_a_bool_is_not_a_row_position(flag):
    s = series([10, 20])
    df = DataFrame({'a': [10, 20], 'b': [1, 2]})
    reads = [lambda: s[flag], lambda: s.iloc[flag], lambda: s.iat[flag],
             lambda: df.iat[flag, 0]]
    for read in reads:
        with pytest.raises(TypeError, match='a boolean is not a row position'):
            read()
    with pytest.raises(TypeError, match='a boolean is not a column position'):
        df.iat[0, flag]
    with pytest.raises(TypeError, match='a boolean is not a row position'):
        s[flag] = 5
    with pytest.raises(TypeError, match='a boolean is not a row position'):
        df.iat[flag, 0] = 5
    assert s.to_list() == [10, 20] and df['a'].to_list() == [10, 20]


def test_integer_positions_still_work():
    s = series([10, 20])
    df = DataFrame({'a': [10, 20], 'b': [1, 2]})
    assert s[1] == s.iloc[np.int64(1)] == s.iat[-1] == df.iat[1, 0] == 20
    df.iat[np.int64(0), 1] = 7
    assert df.iat[0, 1] == 7
    with pytest.raises(TypeError, match='a position must be an integer, got str'):
        df.iat['x', 0]
    with pytest.raises(TypeError, match='iloc row selector'):
        s.iloc['x']


# --- values with no volas dtype -------------------------------------------------

DURATIONS = [
    np.array([1, 2], dtype='timedelta64[ns]'), np.array([1, 'NaT'], dtype='timedelta64[s]'),
    [np.timedelta64(1, 'ns')], [datetime.timedelta(seconds=1)], [1.5, np.timedelta64(1, 's')],
    np.ma.masked_array(np.array([1, 2], dtype='timedelta64[ms]'), mask=[False, True]),
]


@pytest.mark.parametrize('values', DURATIONS, ids=range(len(DURATIONS)))
def test_durations_are_not_column_values(values):
    with pytest.raises(TypeError, match='timedelta values have no volas dtype'):
        DataFrame({'t': values})
    df = DataFrame({'a': [1, 2][:len(values)]})
    with pytest.raises(TypeError, match='timedelta values have no volas dtype'):
        df['t'] = values
    assert df.columns == ['a']


def test_a_duration_scalar_is_not_a_column_or_a_number():
    pd = pytest.importorskip('pandas')
    df = DataFrame({'a': [1.0, 2.0]})
    for value in (np.timedelta64(1, 's'), pd.Timedelta(1, 's')):
        with pytest.raises(TypeError):
            df['t'] = value
        with pytest.raises(TypeError):
            df['a'] + value
        with pytest.raises(TypeError):
            df['a'].isin([value])
    with pytest.raises(TypeError, match='timedelta values have no volas dtype'):
        df['t'] = np.timedelta64(1, 's')
    with pytest.raises(TypeError, match='timedelta values have no volas dtype'):
        volas.to_datetime(np.array([1], dtype='timedelta64[s]'))


@pytest.mark.parametrize('value', [b'abc', bytearray(b'abc')])
def test_bytes_are_not_a_sequence_of_cells(value):
    with pytest.raises(TypeError, match='bytes have no volas dtype'):
        DataFrame({'a': value})
    df = DataFrame({'x': [1, 2, 3]})
    with pytest.raises(TypeError, match='bytes have no volas dtype'):
        df['a'] = value
    assert DataFrame({'a': list(b'abc')})['a'].to_list() == [97, 98, 99]


# --- a scalar assigned to a whole column -----------------------------------------

def test_an_instant_broadcasts_to_a_datetime_column():
    stamp = Timestamp('2024-01-01 08:00', tz='Asia/Shanghai')
    for value in (stamp, datetime.datetime(2024, 1, 1), datetime.date(2024, 1, 1),
                  np.datetime64('2024-01-01')):
        df = DataFrame({'a': [1, 2]})
        df['t'] = value
        assert df.dtypes['t'] == 'datetime64[ns]'
        assert df['t'].to_list() == [Timestamp('2024-01-01', tz='UTC')] * 2


@pytest.mark.parametrize('value', [None, NA])
def test_a_missing_value_broadcasts_to_a_float_column(value):
    df = DataFrame({'a': [1, 2]})
    df['x'] = value
    assert df.dtypes == {'a': 'int64', 'x': 'float64'} and df['x'].isna().to_list() == [True, True]
    empty = DataFrame({'a': []})
    empty['x'] = value
    assert empty.shape == (0, 2)


def test_fillna_takes_any_instant():
    s = series([Timestamp('2024-01-01'), None])
    expected = [Timestamp('2024-01-01', tz='UTC'), Timestamp('2024-01-02', tz='UTC')]
    for fill in (datetime.datetime(2024, 1, 2), datetime.date(2024, 1, 2), np.datetime64('2024-01-02'),
                 Timestamp('2024-01-02'), '2024-01-02'):
        assert s.fillna(fill).to_list() == expected
        assert s.to_frame().fillna(fill)['a'].to_list() == expected
    for fill in (5, 1.5, True):
        with pytest.raises(TypeError, match='must be a Timestamp, a datetime or a datetime string'):
            s.fillna(fill)


# --- zones -----------------------------------------------------------------------

ZONE = zoneinfo.ZoneInfo('Asia/Shanghai')
FIXED = datetime.timezone(datetime.timedelta(hours=8))


def dated():
    days = np.array(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]')
    return DataFrame({'x': [1, 2]}, index=days)


@pytest.mark.parametrize('zone, name', [(ZONE, 'Asia/Shanghai'), (FIXED, '+08:00'),
                                        (datetime.timezone.utc, 'UTC'), ('Asia/Shanghai', 'Asia/Shanghai')])
def test_frames_and_series_take_a_tzinfo_like_timestamp_does(zone, name):
    df = dated()
    localized = df.tz_localize(zone)
    assert localized.tz == name and localized.equals(df.tz_localize(name))
    assert df.tz_localize('UTC').tz_convert(zone).tz == name
    assert df['x'].tz_localize(zone).tz == name
    assert df['x'].tz_localize('UTC').tz_convert(zone).tz == name
    assert NAIVE.tz_localize(zone).tz == name


@pytest.mark.parametrize('zone', [8, 8.0, None, object()])
def test_a_non_zone_argument_raises(zone):
    for call in (dated().tz_localize, dated().tz_localize('UTC').tz_convert,
                 dated()['x'].tz_localize, dated()['x'].tz_localize('UTC').tz_convert):
        with pytest.raises(TypeError, match='tz must be a timezone string'):
            call(zone)


@pytest.mark.parametrize('key', ['America', 'Asia', '__init__.py', 'America/__init__.py',
                                 'tzdata.zi', 'zone.tab', 'America/Nowhere', 'UTC/x', '.'])
def test_a_name_that_is_no_zone_is_an_unknown_timezone(key):
    for resolve in (lambda: Timestamp('2024-01-01', tz=key), lambda: dated().tz_localize(key),
                    lambda: volas.tz_database(key)):
        with pytest.raises(ValueError, match='unknown timezone') as info:
            resolve()
        assert not isinstance(info.value, OSError) and 'site-packages' not in str(info.value)


def test_zone_names_are_read_trimmed_everywhere():
    assert volas.tz_database(' UTC ') == volas.tz_database('UTC')
    assert dated().tz_localize(' Asia/Shanghai ').tz == 'Asia/Shanghai'


def test_the_tzdata_package_resolves_zones_when_no_system_file_does(monkeypatch):
    from volas import _timezone
    monkeypatch.setattr(_timezone.zoneinfo, 'TZPATH', ())
    data, source, version = _timezone._resolve('Asia/Tokyo')
    assert data[:4] == b'TZif' and source == 'tzdata' and version
    for key in ('America', '__init__.py', 'Asia/__init__.py', 'America/Nowhere', 'Nowhere/Tokyo'):
        with pytest.raises(ValueError, match='unknown timezone'):
            _timezone._resolve(key)


def test_a_non_zone_file_on_the_search_path_is_no_zone(tmp_path, monkeypatch):
    from volas import _timezone
    (tmp_path / 'notes.txt').write_bytes(b'not a zone file')
    monkeypatch.setattr(_timezone.zoneinfo, 'TZPATH', (str(tmp_path),))
    with pytest.raises(ValueError, match="unknown timezone 'notes.txt'"):
        _timezone._resolve('notes.txt')


@pytest.mark.parametrize('key', ['America\\New_York', 'America/New_York\x00'])
def test_a_timezone_key_has_no_backslash_or_nul(key):
    with pytest.raises(ValueError, match='unknown timezone'):
        volas.tz_database(key)


def test_an_unreadable_timezone_file_reports_the_key(tmp_path, monkeypatch):
    from volas import _timezone

    key = 'Unreadable_Test_Zone'
    zone_path = str(tmp_path / key)
    (tmp_path / key).touch()
    monkeypatch.setattr(_timezone.zoneinfo, 'TZPATH', (str(tmp_path),))

    def open_file(path, *args, **kwargs):
        if path == zone_path:
            raise PermissionError(13, 'Permission denied', path)
        return builtins.open(path, *args, **kwargs)

    monkeypatch.setattr(_timezone, 'open', open_file, raising=False)
    with pytest.raises(ValueError, match=f"unknown timezone '{key}'") as info:
        volas.tz_database(key)
    assert zone_path not in str(info.value)


def test_a_time_frame_repr_is_its_class_attribute():
    assert repr(TimeFrame.D1) == 'TimeFrame.D1' and str(TimeFrame.D1) == '1d'
    assert repr(TimeFrame.m15) == 'TimeFrame.m15' and repr(TimeFrame.M1) == 'TimeFrame.M1'


# --- frames ----------------------------------------------------------------------

def test_self_mask_assignment():
    df = DataFrame({'a': [True, False], 'b': [False, True]})
    df[df] = False
    assert df['a'].to_list() == df['b'].to_list() == [False, False]
    s = series([True, False, True])
    s[s] = False
    assert s.to_list() == [False, False, False]
    numbers = series([1, 2])
    with pytest.raises(TypeError, match='Series assignment takes a boolean mask or an integer position'):
        numbers[numbers] = 0
    frame = DataFrame({'a': [1, 2]})
    with pytest.raises(TypeError):
        frame[frame] = 0
    assert frame['a'].to_list() == [1, 2] and numbers.to_list() == [1, 2]


def test_drop_validates_its_axis():
    df = DataFrame({'a': [1, 2], 'b': [3, 4]})
    for axis in (2, -1, 7):
        with pytest.raises(ValueError, match=f'No axis named {axis} for object type DataFrame'):
            df.drop([0], axis=axis)
    assert len(df.drop([0], axis=0)) == 1 and df.drop(['a'], axis=1).columns == ['b']


def test_a_column_less_frame_keeps_its_rows_and_labels():
    days = np.array(['2024-01-01', '2024-01-02', '2024-01-03'], dtype='datetime64[ns]')
    empty = DataFrame({'x': [1, 2, 3]}, index=days)[[]]
    with pytest.raises(ValueError, match='has length 1 but frame height is 3'):
        empty['a'] = [99]
    assert empty.shape == (3, 0)
    empty['a'] = [7, 8, 9]
    assert empty.shape == (3, 1) and list(empty.index) == list(DataFrame({'x': [1, 2, 3]}, index=days).index)
    # a frame with neither rows nor columns still takes its first column's length
    blank = DataFrame({})
    blank['a'] = [1, 2]
    assert blank.shape == (2, 1) and list(blank.index) == [0, 1]
    nothing = DataFrame({})
    nothing['a'] = []
    assert nothing.shape == (0, 1)


@pytest.mark.parametrize('index', [[1, 2, 3], ['x', 'y', 'z'],
                                   np.array(['2024-01-01', '2024-01-02', '2024-01-03'], dtype='datetime64[ns]')])
def test_a_frame_of_no_columns_is_as_tall_as_its_index(index):
    df = DataFrame({}, index=index)
    assert df.shape == (3, 0) and df.columns == [] and len(df.index) == 3
    df['a'] = [1.0, 2.0, 3.0]
    assert df.shape == (3, 1)
    assert DataFrame(DataFrame({}), index=index).shape == (3, 0)
    with pytest.raises(ValueError, match='index length 3 != frame height 2'):
        DataFrame({'a': [1, 2]}, index=index)


def test_replace_matches_a_column_only_by_a_value_of_its_kind():
    df = DataFrame({'t': [Timestamp('1970-01-01'), Timestamp('2024-01-01')],
                    'x': [0.0, 1.5], 'n': [0, 1], 's': ['0', 'a']})
    numbers = df.replace(0, 9)
    assert numbers['t'].to_list() == df['t'].to_list() and numbers['s'].to_list() == ['0', 'a']
    assert numbers['x'].to_list() == [9.0, 1.5] and numbers['n'].to_list() == [9, 1]
    assert df.replace(1.5, 2.0)['x'].to_list() == [0.0, 2.0]
    text = df.replace('a', 'b')
    assert text['s'].to_list() == ['0', 'b'] and text['t'].to_list() == df['t'].to_list()
    moved = df.replace(Timestamp('2024-01-01'), Timestamp('2025-01-01'))
    assert moved['t'].to_list()[1] == Timestamp('2025-01-01', tz='UTC') and moved['n'].to_list() == [0, 1]
    # text that reads as a datetime matches a datetime column, as in pandas
    assert df['t'].replace('2024-01-01', '2025-01-01').to_list()[1] == Timestamp('2025-01-01', tz='UTC')
    assert df['t'].replace(np.datetime64('1970-01-01'), datetime.datetime(2000, 1, 1)).to_list()[0] == \
        Timestamp('2000-01-01', tz='UTC')
    assert df['t'].replace('nonsense', '2025-01-01').to_list() == df['t'].to_list()
    assert df['n'].replace(Timestamp('2024-01-01'), 5).to_list() == [0, 1]


def test_the_pandas_oracle_agrees_on_replace_over_a_datetime_column():
    pd = pytest.importorskip('pandas')
    oracle = pd.DataFrame({'t': pd.to_datetime(['1970-01-01']), 'x': [0]})
    assert oracle.replace(0, 1)['t'].tolist() == [pd.Timestamp('1970-01-01')]
    ours = DataFrame({'t': [Timestamp('1970-01-01')], 'x': [0]}).replace(0, 1)
    assert ours['t'].to_list() == [Timestamp('1970-01-01', tz='UTC')] and ours['x'].to_list() == [1]


# --- series statistics and conversions ---------------------------------------------

def test_mode_lists_ties_in_ascending_order():
    assert series([3, 1, 2]).mode().to_list() == [1, 2, 3]
    assert series([3.0, 1.0, 3.0, 1.0, 2.0]).mode().to_list() == [1.0, 3.0]
    assert series(['b', 'a']).mode().to_list() == ['a', 'b']
    assert series([True, False]).mode().to_list() == [False, True]
    assert series([2, 2, 1]).mode().to_list() == [2]


def test_value_counts_of_instants_is_labelled_in_the_column_zone():
    stamps = series([Timestamp('2024-01-01', tz='UTC')] * 2, index=['x', 'y'])
    counts = stamps.value_counts()
    assert counts.tz == 'UTC' and counts.to_list() == [2]
    assert list(counts.index) == [np.datetime64('2024-01-01')]
    days = np.array(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]')
    zoned = DataFrame({'t': [Timestamp('2024-01-01')] * 2}, index=days).tz_localize('Asia/Tokyo')
    assert zoned['t'].value_counts().tz == 'UTC'


@pytest.mark.parametrize('sort, ascending', [(True, False), (True, True), (False, False)])
def test_datetime_value_counts_names_incompatible_label_order(sort, ascending):
    s = series(np.array(['2024-01-02', '2024-01-01'], dtype='datetime64[ns]'))
    with pytest.raises(TypeError) as raised:
        s.value_counts(sort=sort, ascending=ascending)
    assert str(raised.value) == (
        'datetime value_counts requires increasing timestamp labels. '
        'Use Series.value_counts(sort=False) when distinct timestamps first appear in time order.'
    )


def test_datetime_counts_preserve_chronological_results_and_frame_shares_the_error():
    days = np.array(['2024-01-01', '2024-01-02', '2024-01-02'], dtype='datetime64[ns]')
    s = series(days)
    for counts in (s.value_counts(sort=False), s.value_counts(ascending=True)):
        assert counts.tz == 'UTC'
        assert counts.to_list() == [1, 2]
        np.testing.assert_array_equal(counts.index, days[:2])
    with pytest.raises(TypeError, match='datetime value_counts requires increasing timestamp labels'):
        s.to_frame().value_counts()


def test_a_datetime_series_used_as_index_does_not_lend_its_row_zone():
    stamps = np.array(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]')
    source = DataFrame({'t': stamps, 'x': [1, 2]}, index=stamps).tz_localize('Asia/Tokyo')
    result = DataFrame({'x': [1, 2]}, index=source['t'])
    assert source['t'].tz == 'Asia/Tokyo'
    assert result.tz is source.set_index('t').tz is None
    np.testing.assert_array_equal(result.index, stamps)


@pytest.mark.parametrize('key', [np.array(1.5), np.array([0]), np.array([[0]]), np.array(True)])
def test_an_array_without_an_integer_scalar_label_is_absent(key):
    df = DataFrame({'a': [3, 4]})
    if key.dtype.kind != 'b':
        if key.ndim == 1:
            assert df.loc[key]['a'].to_list() == [3]
        elif key.ndim >= 2:
            with pytest.raises(TypeError, match='one-dimensional'):
                df.loc[key]
        else:
            with pytest.raises(KeyError, match='label .* not found'):
                df.loc[key]
    with pytest.raises(KeyError, match='label .* not found'):
        df.loc[[key]]
    with pytest.raises(KeyError, match='label .* not found'):
        df.at[key, 'a']
    assert df.drop([key], errors='ignore').equals(df)


def test_drop_ignores_objects_implementing_index_without_calling_it():
    error = KeyError('caller conversion')

    class BrokenIndex:
        def __index__(self):
            raise error

    df = DataFrame({'a': [3, 4]})
    assert df.drop([BrokenIndex()], errors='ignore').equals(df)
    with pytest.raises(KeyError, match='not found') as raised:
        df.drop([BrokenIndex()])
    assert raised.value is not error


def test_drop_only_ignores_missing_labels_on_a_datetime_index():
    df = dated()
    assert df.drop(['not a date'], errors='ignore').equals(df)
    with pytest.raises(ValueError, match='None is not a valid timestamp'):
        df.drop([None], errors='ignore')


def test_zero_dimensional_integer_arrays_are_scalar_labels():
    df = DataFrame({'a': [3, 4]}, index=[10, 20])
    assert df.loc[np.array(20)]['a'] == 4
    assert df.at[np.array(20), 'a'] == 4
    assert df.drop([np.array(20)])['a'].to_list() == [3]


class _TwoPlaces:
    def __index__(self):
        return 2


@pytest.mark.parametrize('decimals', [np.int64(2), np.array(2), _TwoPlaces()])
def test_round_takes_integer_protocol_counts(decimals):
    s = series([1.23456])
    assert s.round(decimals).to_list() == [1.23]
    assert s.to_frame().round(decimals)['a'].to_list() == [1.23]


@pytest.mark.parametrize('decimals', [
    True, np.bool_(True), np.array(True), np.array([2]), np.array(2.0), np.ma.array(2, mask=True),
])
def test_round_rejects_non_integer_counts(decimals):
    s = series([1.23456])
    with pytest.raises(TypeError, match='decimals must be an integer'):
        s.round(decimals)
    with pytest.raises(TypeError, match='decimals must be an integer'):
        s.to_frame().round(decimals)


def test_clip_keeps_float32_only_within_its_range():
    narrow = series(np.array([1.0, np.nan, 5.0], dtype='float32'))
    wide = narrow.clip(lower=1e40)
    assert wide.dtype == 'float64' and wide.to_list()[0] == 1e40 and np.isnan(wide.to_list()[1])
    assert narrow.clip(upper=-1e40).to_list()[2] == -1e40
    kept = narrow.clip(lower=2.0, upper=4.0)
    assert kept.dtype == 'float32' and kept.to_list()[::2] == [2.0, 4.0]
    assert narrow.clip(lower=float('inf')).dtype == 'float32'
    assert narrow.to_frame().clip(lower=1e40).dtypes == {'a': 'float64'}


def test_a_nan_clip_bound_is_no_bound():
    nan = float('nan')
    assert series([False, True]).clip(lower=nan).to_list() == [False, True]
    assert series([False, True]).clip(upper=nan).to_list() == [False, True]
    assert series([False, True]).clip(lower=1).to_list() == [True, True]
    ints = series([1, 5]).clip(lower=nan, upper=3)
    assert ints.dtype == 'int64' and ints.to_list() == [1, 3]
    assert series([1.0, 5.0]).clip(lower=nan, upper=nan).to_list() == [1.0, 5.0]


def test_text_to_float32_guards_the_range_and_names_its_target():
    assert series(['1.5', ' 2 ', None, 'inf']).astype('float32').to_list()[:2] == [1.5, 2.0]
    for cell in ('1e40', '-1e40'):
        with pytest.raises(volas.errors.OutOfBoundsError, match=f'string "{cell}" is out of the float32 range') as ei:
            series([cell]).astype('float32')
        assert isinstance(ei.value, OverflowError)
    with pytest.raises(volas.errors.InvalidCastValueError, match='cannot convert string "x" to float32') as ei:
        series(['x']).astype('float32')
    assert isinstance(ei.value, ValueError)
    with pytest.raises(volas.errors.InvalidCastValueError, match='cannot convert string "x" to float64') as ei:
        series(['x']).astype('float64')
    assert isinstance(ei.value, ValueError)
    assert series(['1e40']).astype('float64').to_list() == [1e40]


@pytest.mark.parametrize('cell', ['1e400', '-1e400'])
def test_text_that_overflows_float64_is_also_out_of_range_for_float32(cell):
    with pytest.raises(volas.errors.OutOfBoundsError, match=f'string "{cell}" is out of the float32 range') as ei:
        series([cell]).astype('float32')
    assert isinstance(ei.value, OverflowError)


def test_text_is_rounded_directly_to_float32_and_keeps_explicit_infinity():
    values = series(['1.000000059604644785', '+Inf', '-INFINITY', 'NaN', '', None])
    bits = values.astype('float32').to_numpy().view('uint32')
    assert list(bits[:3]) == [0x3F800001, 0x7F800000, 0xFF800000]
    assert np.isnan(bits[3:].view('float32')).all()


# --- an unknown name -----------------------------------------------------------------

@pytest.mark.parametrize('name', ['foo', 'Close', 'CLOSE_', 'notACommand'])
def test_a_name_that_is_neither_a_column_nor_a_command_keeps_its_spelling(name):
    df = DataFrame({'close': [1.0, 2.0, 3.0]})
    missing_column = f'column "{name}" not found'
    unknown_directive = f'"{name}" is neither a column nor a built-in command'
    for read, message in (
        (lambda: df[name], missing_column), (lambda: df[[name]], missing_column),
        (lambda: df.exec(name), unknown_directive), (lambda: df[f'{name} > 1'], missing_column),
        (lambda: df[f'ma:2@{name}'], missing_column),
    ):
        with pytest.raises(DirectiveValueError) as info:
            read()
        assert str(info.value) == message
        assert isinstance(info.value, ValueError) and not isinstance(info.value, KeyError)
    assert df.columns == ['close']


def test_known_names_still_resolve():
    df = DataFrame({'close': [1.0, 2.0, 3.0], 'Close': [9.0, 9.0, 9.0]})
    assert df['Close'].to_list() == [9.0] * 3 and df['close'].to_list() == [1.0, 2.0, 3.0]
    assert df['MA:2'].name == 'ma:2'
    with pytest.raises(DirectiveValueError, match='unknown command "foo"'):
        df['Foo:5']
