"""Edge inputs that must never yield a plausible wrong number or instant.

Fraction parsing, non-native and wide-unit ``datetime64`` input, date text with an
offset, day-and-longer periods across a midnight fall-back, and window statistics
whose sums leave the ``f64`` range or whose inputs are missing.
"""

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import volas
from test.test_dst_time_frames import _fold, _minute_bars

NAN = float('nan')
INF = float('inf')


def _same(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        if w is volas.NA:
            assert g is volas.NA, (got, want)
        elif math.isnan(w):
            assert g is not volas.NA and math.isnan(g), (got, want)
        else:
            assert g == w, (got, want)


def _var(values, ddof=1):
    """The variance of the doubles `values`, exact."""
    exact = [Fraction(v) for v in values]
    mean = sum(exact) / len(exact)
    return sum((v - mean) ** 2 for v in exact) / (len(exact) - ddof)


def _root(exact):
    """The correctly rounded square root of an exact value beyond the float range."""
    return math.sqrt(exact / Fraction(2) ** 1000) * 2.0 ** 500


# --- `%f` -------------------------------------------------------------------------

@pytest.mark.parametrize('digits, nanos', [
    ('5', 500_000_000), ('123', 123_000_000), ('123456', 123_456_000), ('123456789', 123_456_789),
    ('000001', 1_000), ('000000001', 1),
])
def test_plain_percent_f_reads_a_left_aligned_fraction(digits, nanos):
    got = volas.to_datetime([f'2024-01-01 00:00:00.{digits}'], format='%Y-%m-%d %H:%M:%S.%f')[0]
    assert got.value == volas.Timestamp('2024-01-01').value + nanos
    assert got.value == pd.to_datetime(f'2024-01-01 00:00:00.{digits}', format='%Y-%m-%d %H:%M:%S.%f').value


@pytest.mark.parametrize('fmt', ['%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M:%S %0f', '%Y-%m-%d %H:%M:%S %-f',
                                 '%Y-%m-%d %H:%M:%S %_f', '%Y-%m-%d %H:%M:%S%.f', '%Y-%m-%d %H:%M:%S.%6f'])
def test_strftime_text_parses_back_to_the_same_instant(fmt):
    stamp = volas.Timestamp('2024-01-01 00:00:00.123456')
    assert volas.to_datetime([stamp.strftime(fmt)], format=fmt)[0].value == stamp.value


def test_plain_percent_f_rejects_nonzero_sub_nanosecond_and_accepts_trailing_zeros():
    assert volas.to_datetime(
        ['2024-01-01 00:00:00.1234567890'], format='%Y-%m-%d %H:%M:%S.%f'
    )[0].value == volas.Timestamp('2024-01-01 00:00:00.123456789').value
    with pytest.raises(volas.PrecisionLossError):
        volas.to_datetime(['2024-01-01 00:00:00.1234567891'], format='%Y-%m-%d %H:%M:%S.%f')


# --- date text ----------------------------------------------------------------------

@pytest.mark.parametrize('text, utc', [
    ('2024-01-01+08:00', '2023-12-31 16:00'), ('2024-01-01-08:00', '2024-01-01 08:00'),
    ('2024-1-1+08:00', '2023-12-31 16:00'), ('2024-01-01 +08:00', '2023-12-31 16:00'),
    ('2024-01-01Z', '2024-01-01'), ('2024/01/01-05', '2024-01-01 05:00'),
    ('2024-01-01', '2024-01-01'), ('2024-01-01 10:00-03:30', '2024-01-01 13:30'),
])
def test_an_offset_directly_after_a_date_is_read(text, utc):
    assert volas.to_datetime([text])[0] == volas.Timestamp(utc, tz='UTC')


def test_a_fourth_dashed_date_field_names_no_period():
    df = volas.DataFrame({'a': [1, 2, 3]}, index=volas.to_datetime(
        ['2024-01-02 02:00', '2024-01-02 03:30', '2024-01-02 04:00']))
    # not the hour 03:00-04:00 of 2024-01-02: the text is the instant 2024-01-02T00:00-03:00
    assert df.loc['2024-01-02-03':'2024-01-02-03'].shape[0] == 0
    assert df.loc['2024-01-02 03':'2024-01-02 03']['a'].to_list() == [2]
    assert df.loc['2024-01-02-02':'2024-01-02-03']['a'].to_list() == [1]


# --- datetime64 input -----------------------------------------------------------------

@pytest.mark.parametrize('unit', ['ns', 'us', 'ms', 's', 'm', 'h', 'D', '7D', 'M', 'Y'])
def test_non_native_byte_order_datetime64_keeps_its_instants(unit):
    native = np.array(['2024-01-01', '2026-03-01', 'NaT', '1999-12-27'], dtype=f'datetime64[{unit}]')
    for values in (native, native[::-1], native[::2]):
        swapped = values.astype(values.dtype.newbyteorder('S'))
        assert swapped.dtype.byteorder not in ('=', '|') and not swapped.dtype.isnative
        got = volas.DataFrame({'t': swapped})['t'].to_numpy()
        assert got.tolist() == volas.DataFrame({'t': np.ascontiguousarray(values)})['t'].to_numpy().tolist()
        assert got.tolist() == values.astype('datetime64[ns]').tolist()
        assert volas.to_datetime(swapped).to_numpy().tolist() == got.tolist()


def test_non_native_byte_order_datetime64_index():
    native = np.array(['2024-01-01', '2024-01-02'], dtype='datetime64[ns]')
    swapped = native.astype(native.dtype.newbyteorder('S'))
    assert list(volas.DataFrame({'a': [1, 2]}, index=swapped).index) == list(native)


@pytest.mark.parametrize('value, unit', [
    (8037430197594752760, '70002W'), (2**63 - 1, '1000000W'), (-(2**63) + 1, '1000000W'),
    (2**62, '1000000Y'), (2**63 - 1, '999999999Y'), (2**62, '1000000M'), (2**40, 'D'),
])
def test_a_datetime64_past_the_range_raises_in_every_unit(value, unit):
    with pytest.raises(OverflowError, match='outside the datetime64'):
        volas.to_datetime(np.array([value], dtype=f'datetime64[{unit}]'))


def test_a_timedelta64_past_the_range_raises():
    stamp = volas.Timestamp('2024-01-01')
    with pytest.raises(OverflowError):
        stamp + np.timedelta64(2**62, '1000000W')
    assert (stamp + np.timedelta64(1, '2W')) == volas.Timestamp('2024-01-15')


# --- day-and-longer periods across a midnight fall-back -------------------------------

MIDNIGHT_FALL_BACKS = [
    # zone, the UTC day the wall clock is set back across local midnight
    ('America/St_Johns', '2009-11-01'), ('America/Goose_Bay', '2009-11-01'),
    ('America/Moncton', '2005-10-30'), ('America/New_York', '2026-11-01'),
    ('Australia/Lord_Howe', '2026-04-04'), ('Asia/Kolkata', '2026-01-01'),
]


def test_a_midnight_fall_back_does_not_reopen_the_day_before():
    # St John's left 2009-11-01 00:01 NDT for 2009-10-31 23:01 NST (02:31Z)
    index = volas.to_datetime(['2009-11-01T02:00:30Z', '2009-11-01T02:30:30Z', '2009-11-01T02:31:30Z',
                               '2009-11-01T03:30:30Z'])
    price = [9.0, 10.0, 11.0, 12.0]
    df = volas.DataFrame({'open': price, 'high': price, 'low': price, 'close': price,
                          'volume': [1.0, 2.0, 3.0, 4.0]}, index=index)
    df = df.tz_localize('UTC').tz_convert('America/St_Johns')
    oct31, nov1 = np.datetime64('2009-10-31T02:30', 'ns'), np.datetime64('2009-11-01T02:30', 'ns')
    daily = df.cumulate('1D')
    assert list(daily.index) == [oct31, nov1]
    assert daily['volume'].to_list() == [1.0, 9.0]
    assert daily['open'].to_list() == [9.0, 10.0] and daily['close'].to_list() == [9.0, 12.0]
    assert list(df.iloc[1:3].cumulate('1D').index) == [nov1]
    monthly = df.cumulate('1M')
    assert list(monthly.index) == [np.datetime64('2009-10-01T02:30', 'ns'), nov1]
    assert monthly['volume'].to_list() == [1.0, 9.0]


@pytest.mark.parametrize('zone, day', MIDNIGHT_FALL_BACKS)
@pytest.mark.parametrize('tf', ['1d', '3d', '1w', '1M', '1y'])
def test_day_and_longer_periods_never_step_back(zone, day, tf):
    # every minute of the hours around the transition, every 13th of the days around it
    start = pd.Timestamp(day) - pd.Timedelta(days=2)
    pdf = _minute_bars(start, start + pd.Timedelta(days=4), zone)
    near = (pdf.index >= pd.Timestamp(day, tz='UTC')) & (pdf.index < pd.Timestamp(day, tz='UTC') + pd.Timedelta(hours=8))
    pdf = pdf[near | (np.arange(len(pdf)) % 13 == 0)]
    fine = volas.DataFrame.from_pandas(pdf)
    coarse = fine.cumulate(tf)
    labels = coarse.index.to_numpy() if hasattr(coarse.index, 'to_numpy') else np.array(list(coarse.index))
    assert (np.diff(labels.astype('int64')) > 0).all()
    assert coarse['volume'].sum() == pdf['volume'].sum()
    # every bar falls at or after its period's start, and one bar at a time agrees
    assert labels[0].astype('int64') <= pdf.index[0].value
    assert _fold(pdf, tf).equals(coarse)


# --- window statistics beyond the f64 range ------------------------------------------

def test_window_spread_of_huge_values_is_never_zero():
    values = [1e154, 2e154, 3e154]
    close = volas.DataFrame({'close': values})
    pairs = [values[:2], values[1:]]
    assert 4.9e307 < float(_var(pairs[0])) < 5.1e307
    _same(close['close'].rolling(2).var().to_list(), [volas.NA] + [float(_var(p)) for p in pairs])
    assert close['close'].rolling(2).std().to_list()[1:] == pytest.approx([_root(_var(p)) for p in pairs], rel=4e-16)
    for sem in (close['sem:2'].to_list(), close['close'].rolling(2).sem().to_list()):
        assert sem[0] is volas.NA and sem[1:] == pytest.approx([_root(_var(p) / 2) for p in pairs], rel=4e-16)
    values = [1e160, 2e160, 3e160, 4e160]
    huge = volas.DataFrame({'close': values})['close']
    _same(huge.rolling(3).var().to_list(), [volas.NA, volas.NA, INF, INF])  # 1e320 is past the range
    assert huge.rolling(3).std().to_list()[2:] == pytest.approx([_root(_var(values[:3])), _root(_var(values[1:]))], rel=4e-16)
    _same(huge.expanding().var().to_list(), [volas.NA, INF, INF, INF])
    got = huge.expanding().std().to_list()
    assert got[0] is volas.NA and got[1:] == pytest.approx([_root(_var(values[:n])) for n in (2, 3, 4)], rel=4e-16)
    assert huge.rolling(3).sem().to_list()[2:] == pytest.approx(
        [_root(_var(values[:3]) / 3), _root(_var(values[1:]) / 3)], rel=4e-16)
    # one row past the range does not disturb the windows that do not hold it
    mixed = volas.DataFrame({'close': [1.0, 2.0, 4.0, 1e200, 3.0, 5.0, 9.0]})['close']
    plain = volas.DataFrame({'close': [3.0, 5.0, 9.0]})['close']
    assert mixed.rolling(2).var().to_list()[1:3] == [0.5, 2.0]
    assert mixed.rolling(2).var().to_list()[5:] == plain.rolling(2).var().to_list()[1:]


def test_window_mean_of_an_overflowing_sum_is_the_mean():
    values = [1e308, 1e308, 1.5e308, -1e308]
    top = volas.DataFrame({'close': values})['close']
    mean = lambda rows: float(sum(Fraction(v) for v in rows) / len(rows))  # noqa: E731
    _same(top.rolling(2).mean().to_list(), [volas.NA, 1e308, mean(values[1:3]), mean(values[2:])])
    _same(top.expanding().mean().to_list(), [mean(values[:n]) for n in (1, 2, 3, 4)])
    _same(top.rolling(2).sum().to_list(), [volas.NA, INF, INF, 5e307])


def test_correlation_does_not_depend_on_scale():
    base = volas.DataFrame({'x': [1.0, 2.0, 3.0, 5.0], 'y': [1.0, 3.0, 2.0, 5.0]})
    want = base['x'].corr(base['y'])
    assert 0.5 < want < 1.0
    for sx, sy in [(1e100, 1e100), (1e-100, 1e-100), (1e160, 1e160), (1e-170, 1e-170), (1e100, 1e160),
                   (1e160, 1e-160), (1e300, 1.0)]:
        df = volas.DataFrame({'x': [v * sx for v in (1.0, 2.0, 3.0, 5.0)], 'y': [v * sy for v in (1.0, 3.0, 2.0, 5.0)]})
        assert df['x'].corr(df['y']) == pytest.approx(want, rel=1e-14), (sx, sy)
        assert df['x'].corr(df['x']) == 1.0
        rolled = df['x'].rolling(4).corr(df['y']).to_list()
        assert rolled[3] == pytest.approx(want, rel=1e-14), (sx, sy)
        if max(sx, sy) < 1e200 and min(sx, sy) > 1e-150:
            ewm = df['x'].ewm(span=3).corr(df['y']).to_list()
            small = base['x'].ewm(span=3).corr(base['y']).to_list()
            assert ewm[1:] == pytest.approx(small[1:], rel=1e-12), (sx, sy)
    flat = volas.DataFrame({'x': [1e-200] * 4, 'y': [1.0, 3.0, 2.0, 5.0]})
    assert math.isnan(flat['x'].corr(flat['y']))
    assert math.isnan(flat['x'].rolling(4).corr(flat['y']).to_list()[3])


def test_window_correlations_stay_within_one():
    df = volas.DataFrame({'x': [1e100, 2e100, 3e100], 'y': [1e100, 2e100, 3e100],
                          'u': [1e-100, 2e-100, 3e-100], 'v': [1e-100, 3e-100, 2e-100]})
    assert df['x'].corr(df['y']) == 1.0
    assert df['u'].corr(df['v']) == 0.5
    _same(df['x'].rolling(3).corr(df['y']).to_list(), [volas.NA, volas.NA, 1.0])
    assert df['u'].ewm(span=3).corr(df['u']).to_list()[1:] == [1.0, 1.0]
    rng = np.random.default_rng(7)
    for _ in range(200):
        a = rng.normal(size=12) * 10.0 ** rng.integers(-120, 120)
        b = a * rng.choice([-1.0, 1.0]) * 10.0 ** rng.integers(-120, 120) + rng.normal(size=12) * 1e-9
        f = volas.DataFrame({'a': a, 'b': b})
        for got, warmup in ((f['a'].rolling(5).corr(f['b']), 4), (f['a'].ewm(span=4).corr(f['b']), 1)):
            assert got.isna().to_list() == [True] * warmup + [False] * (len(a) - warmup)
            assert all(math.isnan(r) or -1.0 <= r <= 1.0 for r in got.to_list()[warmup:])


# --- missing inputs --------------------------------------------------------------------

@pytest.mark.parametrize('bad', [volas.NA, NAN, INF, -INF])
def test_correl_and_beta_windows_distinguish_missing_rows_from_ieee_values(bad):
    unavailable = volas.NA if bad is volas.NA else NAN
    options = {'window_basis': 'rows'}
    first = volas.DataFrame({'x': [1.0] * 4, 'y': [1.0, bad, 2.0, 3.0]})
    _same(first.exec('correl:2@x,y', dtype='object', **options),
          [volas.NA, unavailable, unavailable, 0.0])
    if bad is volas.NA:
        _same(first.exec('correl:2@x,y', dtype='object'), [volas.NA, volas.NA, 0.0, 0.0])
    second = volas.DataFrame({'x': [1.0, bad, 2.0, 3.0], 'y': [1.0] * 4})
    _same(second.exec('correl:2@x,y', dtype='object', **options),
          [volas.NA, unavailable, unavailable, 0.0])
    third = volas.DataFrame({'x': [1.0] * 6, 'y': [1.0, 2.0, bad, 3.0, 4.0, 5.0]})
    _same(third.exec('beta:2@x,y', dtype='object', **options),
          [volas.NA, volas.NA, unavailable, unavailable, unavailable, 0.0])
    # a return after a zero price is 0 only when the price it leads to is present
    data = {'x': [10.0, 20.0, 0.0, bad, 5.0, 6.0, 9.0], 'y': [10.0, 20.0, 30.0, 40.0, 50.0, 70.0, 80.0]}
    got = volas.DataFrame(data)
    directive = 'beta:2@x,y'
    full = got.exec(directive, dtype='object', **options).tolist()
    assert full[:2] == [volas.NA, volas.NA]
    assert math.isfinite(full[2]) and math.isfinite(full[6])
    _same(full[3:6], [unavailable] * 3)
    live = volas.DataFrame({name: values[:3] for name, values in data.items()})
    position_live = volas.DataFrame(live, window=len(data['x']), max_lookback=[directive], **options)
    live[directive]
    for x, y in zip(data['x'][3:], data['y'][3:]):
        live.append({'x': x, 'y': y})
        position_live.append({'x': x, 'y': y})
    _same(position_live[directive].to_list(), full)
    _same(live[directive].to_list(), got.exec(directive, dtype='object'))


def test_dpo_carries_an_infinite_displaced_price_into_ieee_arithmetic():
    def expected(cells, period):
        shift = period // 2 + 1
        return [
            volas.NA if row < max(shift, period - 1)
            else cells[row - shift] - sum(cells[row + 1 - period:row + 1]) / period
            for row in range(len(cells))
        ]

    for n in (1, 2, 3, 4):
        for first in (INF, -INF, NAN):
            cells = [first, 10.0, 20.0, 30.0, 40.0, 50.0]
            data = volas.DataFrame({'close': cells})
            _same(data.exec(f'dpo:{n}', dtype='object').tolist(), expected(cells, n))
            _same(data[f'dpo:{n}'].to_list(), expected(cells, n))
    live = volas.DataFrame({'close': [10.0, 20.0]})
    live['dpo:2']
    cells = [10.0, 20.0, INF, 30.0, 40.0, 50.0]
    for close in cells[2:]:
        live.append({'close': close})
    _same(live['dpo:2'].to_list(), expected(cells, 2))
    _same(live['dpo:2'].to_list(), volas.DataFrame({'close': cells})['dpo:2'].to_list())


def test_asi_has_no_swing_on_a_bar_without_range():
    flat = {'open': [100.0, 100.0, 100.0, 100.0], 'high': [100.0, 100.0, 105.0, 106.0],
            'low': [100.0, 100.0, 99.0, 101.0], 'close': [100.0, 100.0, 104.0, 105.0]}
    got = volas.DataFrame(flat)['asi'].to_list()
    assert got[:2] == [0.0, 0.0] and all(math.isfinite(v) for v in got) and got[2] != 0.0
    # the bars after the flat one carry exactly the swings they have without it
    tail = volas.DataFrame({k: v[1:] for k, v in flat.items()})['asi'].to_list()
    assert got[1:] == tail
    live = volas.DataFrame({k: v[:1] for k, v in flat.items()})
    live['asi']
    for i in range(1, 4):
        live.append({k: v[i] for k, v in flat.items()})
    assert live['asi'].to_list() == got
