"""TR and its smoothers on non-finite prices, against TA-Lib 0.6.4.

TA-Lib comparisons remove true NA rows or mask physical slots as appropriate.
IEEE inputs exercise the same schedules with their payloads intact. NATR(1) retains
volas's documented normalization, and DI(1) its documented percentage scale.
"""

from itertools import combinations, product

import numpy as np
import pytest
import talib

import volas
from test import oracle_reference as native
from test.test_directional_talib_order import _adx_reference, _CONTRACTS

from test.exact import assert_exact


def _bits(got, want):
    assert_exact(got, want)


_VALUES = [0.0, -0.0, 3.0, -2.0, np.inf, -np.inf, np.nan]


@pytest.mark.parametrize('high,low,prev_close', product(_VALUES, repeat=3))
def test_tr_uses_talibs_ordered_comparisons(high, low, prev_close):
    h, l, c = np.array([5., high]), np.array([1., low]), np.array([prev_close, 2.])
    data = {'high': h, 'low': l, 'close': c}
    actual = _frame(data)['tr']
    assert actual.isna().to_list() == [True, False]
    if (~np.isfinite([high, low, prev_close])).any():
        missing = _frame(_missing_prices(data)).exec('tr', dtype='object', window_basis='rows')
        assert missing.tolist() == [volas.NA, volas.NA]
        want = high - low
        for gap in (abs(prev_close - high), abs(prev_close - low)):
            if gap > want:
                want = gap
        if any(np.isnan(x) for x in (high, low, prev_close)):
            want = np.nan
        _bits(actual.to_numpy(), np.array([np.nan, want]))
    else:
        _bits(actual.to_numpy(), talib.TRANGE(h, l, c))


_COLUMNS = [cols for n in (1, 2, 3) for cols in combinations(('high', 'low', 'close'), n)]


def _data(columns, value, row, n=80):
    rng = np.random.default_rng(231)
    c = 100. + np.cumsum(rng.normal(size=n))
    d = {'high': c + rng.random(n), 'low': c - rng.random(n), 'close': c}
    for col in columns:
        d[col][row:row + 2] = value
    return d


def _frame(d, start=0, end=None):
    return volas.DataFrame({k: v[start:end] for k, v in d.items()},
                           index=np.arange(len(d['close']))[start:end])


def _missing_prices(data):
    return {name: np.ma.array(values, mask=~np.isfinite(values)) for name, values in data.items()}


def _complete_oracle(d, fn):
    keep = np.logical_and.reduce([np.isfinite(v) for v in d.values()])
    out = np.full(len(keep), np.nan)
    with np.errstate(all='ignore'):
        out[keep] = fn(*(d[k][keep] for k in ('high', 'low', 'close')))
    return out


def _atr_oracle(d, period, normalized):
    def run(h, l, c):
        if not normalized:
            return talib.ATR(h, l, c, period)
        if period > 1:
            return talib.NATR(h, l, c, period)
        # NATR's documented percentage scale, including at period 1.
        return talib.NATR(h, l, c, 1) / c * 100.
    return _complete_oracle(d, run)


def _live_paths(d, directive, want, want_na=None, *, window_basis=None):
    def seed():
        live = _frame(d, 0, 1)
        if window_basis is not None:
            live = volas.DataFrame(live, window=len(want), max_lookback=[directive], window_basis=window_basis)
        live[directive]
        return live

    def compare(live, end):
        out = live[directive]
        _bits(out, want[:end])
        if want_na is not None:
            assert out.isna().to_list() == want_na[:end]

    # Multi-row resume, starting before warm-up and crossing both the seed and bad rows.
    live = seed()
    for start, end in ((1, 4), (4, 12), (12, 40), (40, len(want))):
        live.append(_frame(d, start, end))
        compare(live, end)
    # The allocation-free single-row path, with a same-label re-send of each bar.
    live = seed()
    for row in range(1, len(want)):
        bar = _frame(d, row, row + 1)
        live.append(bar)
        compare(live, row + 1)
        live.append(bar)
        compare(live, row + 1)


def _atr_ieee_oracle(d, period, normalized):
    """Independent row-by-row IEEE 754 oracle for ATR / NATR (preserving ±inf and NaN)."""
    h, l, c = d['high'], d['low'], d['close']
    n = len(c)
    out = [volas.NA] * n
    tr = [0.0] * n
    with np.errstate(all='ignore'):
        for i in range(1, n):
            hi, lo, pc = float(h[i]), float(l[i]), float(c[i - 1])
            if np.isnan(hi) or np.isnan(lo) or np.isnan(pc):
                tr[i] = float('nan')
            else:
                val = hi - lo
                for gap in (abs(pc - hi), abs(pc - lo)):
                    if gap > val:
                        val = gap
                tr[i] = val
        if period == 1:
            for i in range(1, n):
                out[i] = (tr[i] / float(c[i])) * 100.0 if normalized else tr[i]
            return out
        if n <= period:
            return out
        prev = sum(tr[1:period + 1]) / float(period)
        out[period] = (prev / float(c[period])) * 100.0 if normalized else prev
        for i in range(period + 1, n):
            prev = (prev * float(period - 1) + tr[i]) / float(period)
            out[i] = (prev / float(c[i])) * 100.0 if normalized else prev
    return out


def _assert_ieee_oracle(actual, expected):
    assert len(actual) == len(expected)
    for row, (got, want) in enumerate(zip(actual, expected)):
        if want is volas.NA:
            assert got is volas.NA, f'row {row}: expected NA, got {got!r}'
            continue
        assert got is not volas.NA, f'row {row}: expected {want!r}, got NA'
        g, w = float(got), float(want)
        if np.isnan(w):
            assert np.isnan(g), f'row {row}: expected NaN, got {g!r}'
        elif np.isposinf(w):
            assert np.isposinf(g), f'row {row}: expected +inf, got {g!r}'
        elif np.isneginf(w):
            assert np.isneginf(g), f'row {row}: expected -inf, got {g!r}'
        else:
            np.testing.assert_allclose(g, w, rtol=1e-12, atol=1e-12)


def _compare_missing_and_ieee(data, directive, oracle, ieee_oracle=None):
    missing = _missing_prices(data)
    expected = oracle(data)
    _bits(_frame(missing).exec(directive, dtype='float64'), expected)
    _live_paths(missing, directive, expected)
    original = _frame(data)
    full = original.exec(directive, dtype='object')
    if ieee_oracle is not None:
        _assert_ieee_oracle(full, ieee_oracle(data))
    _live_paths(data, directive, full, [value is volas.NA for value in full])


@pytest.mark.parametrize('columns', _COLUMNS)
@pytest.mark.parametrize('value', [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize('row', [0, 1, 5, 35])
@pytest.mark.parametrize('period', [1, 2, 7])
@pytest.mark.parametrize('name', ['atr', 'natr'])
def test_atr_full_and_live_match_talib(columns, value, row, period, name):
    d = _data(columns, value, row)
    directive = f'{name}:{period}'
    _compare_missing_and_ieee(
        d,
        directive,
        lambda data: _atr_oracle(data, period, name == 'natr'),
        ieee_oracle=lambda data: _atr_ieee_oracle(data, period, name == 'natr'),
    )


@pytest.mark.parametrize('period', [1, 2, 7])
@pytest.mark.parametrize('name', ['atr', 'natr'])
def test_atr_with_opposite_infinities_in_the_same_bar(name, period):
    d = _data((), np.inf, 35)
    d['high'][35:39] = [np.inf, -np.inf, np.inf, -np.inf]
    d['low'][35:39] = [-np.inf, np.inf, np.inf, -np.inf]
    d['close'][35:39] = [np.inf, -np.inf, -np.inf, np.inf]
    directive = f'{name}:{period}'
    _compare_missing_and_ieee(
        d,
        directive,
        lambda data: _atr_oracle(data, period, name == 'natr'),
        ieee_oracle=lambda data: _atr_ieee_oracle(data, period, name == 'natr'),
    )


@pytest.mark.parametrize('period', [1, 7])
@pytest.mark.parametrize('name', ['atr', 'natr'])
@pytest.mark.parametrize('windowed', [False, True])
def test_atr_forming_and_window_checkpoints_preserve_nonfinite_state(name, period, windowed):
    d = _data(('high', 'low'), np.inf, 35)
    for v in d.values():
        v[45] = np.nan
    directive = f'{name}:{period}'
    want = _atr_oracle(d, period, name == 'natr')
    index = np.datetime64('2024-01-01', 'ns') + np.arange(len(want)) * np.timedelta64(1, 'm')

    def frame(data, start, end, **kwargs):
        return volas.DataFrame({k: v[start:end] for k, v in data.items()},
                               index=index[start:end], **kwargs)

    options = {'window': 8, 'max_lookback': [directive]} if windowed else {}
    ieee = _frame(d).exec(directive, dtype='object')
    for data, expected in ((_missing_prices(d), want), (d, ieee)):
        live = frame(data, 0, 20, time_frame='1m', **options)
        live[directive]
        for row in range(20, len(expected)):
            bar = frame(data, row, row + 1)
            for _ in range(2):  # rollover, then replacement of the forming bar
                live.append(bar)
                start = max(0, row + 1 - 8) if windowed else 0
                out = live[directive]
                _bits(out, expected[start:row + 1])
                if data is d:
                    assert out.isna().to_list() == [cell is volas.NA for cell in expected[start:row + 1]]


@pytest.mark.parametrize('name', ['plus_dm', 'minus_dm', 'plus_di', 'minus_di', 'dx', 'adx', 'adxr'])
@pytest.mark.parametrize('period', [2, 7])
@pytest.mark.parametrize('columns', _COLUMNS)
@pytest.mark.parametrize('value', [np.inf, -np.inf, np.nan])
def test_directional_ranges_match_talib(name, period, columns, value):
    d = _data(columns, value, 35)
    if name.endswith('_dm'):
        # DM does not read close, so a missing close does not delete that row.
        d['close'] = np.full(len(d['close']), 100.)
        fn = lambda h, l, c: getattr(talib, name.upper())(h, l, period)
    elif name in ('adx', 'adxr') and _CONTRACTS:
        fn = lambda h, l, c: _adx_reference(h, l, c, period, name == 'adxr')
        installed = _complete_oracle(d, lambda h, l, c: getattr(talib, name.upper())(h, l, c, period))
        np.testing.assert_allclose(_complete_oracle(d, fn), installed,
                                   rtol=1e-12, atol=1e-12, equal_nan=True)
    else:
        fn = lambda h, l, c: getattr(talib, name.upper())(h, l, c, period)
    directive = f'{name}:{period}'
    _compare_missing_and_ieee(d, directive, lambda data: _complete_oracle(data, fn))


@pytest.mark.parametrize('name', ['plus_dm', 'minus_dm', 'plus_di', 'minus_di'])
@pytest.mark.parametrize('value', [np.inf, -np.inf, np.nan])
def test_directional_period_one_has_no_smoothing(name, value):
    d = _data(('high', 'low'), value, 35)
    def fn(h, l, c):
        if name.endswith('_dm'):
            return getattr(talib, name.upper())(h, l, 1)
        return getattr(talib, name.upper())(h, l, c, 1) * 100.
    directive = f'{name}:1'
    _compare_missing_and_ieee(d, directive, lambda data: _complete_oracle(data, fn))


@pytest.mark.parametrize('first', [1., -0., np.inf, -np.inf, np.nan])
def test_smma_period_one_distinguishes_missing_and_nonfinite_inputs(first):
    c = np.array([first, np.inf, 2., np.nan, -np.inf, -0., 3., 0.])
    d = {'close': c}
    no_na = [False] * len(c)
    masked = _missing_prices(d)
    nan_or_inf = ~np.isfinite(c)
    for data, want, missing in ((d, c, no_na), (masked, np.where(nan_or_inf, np.nan, c), nan_or_inf.tolist())):
        _bits(_frame(data).exec('smma:1'), want)
        live = _frame(data, 0, 2)
        live['smma:1']
        for row in range(2, len(c)):
            live.append(_frame(data, row, row + 1))
            out = live['smma:1']
            _bits(out, want[:row + 1])
            assert out.isna().to_list() == missing[:row + 1]


@pytest.mark.parametrize('name', ['sar', 'sarext'])
@pytest.mark.parametrize('columns', [('high',), ('low',), ('high', 'low')])
@pytest.mark.parametrize('value', [np.inf, -np.inf, np.nan])
def test_sar_range_limits_do_not_discard_arithmetic_nan(name, columns, value):
    # Binary-exact factors and integer prices avoid the installed build's FMA
    # differences: this tests the C comparison sequence, including its NaN mask.
    c = 100. + np.arange(80) % 9
    d = {'high': c + 2., 'low': c - 1., 'close': c}
    for col in columns:
        d[col][35:37] = value
    if name == 'sar':
        directive = 'sar:0.5,0.5'
        fn = lambda h, l, c: talib.SAR(h, l, .5, .5)
    else:
        directive = 'sarext:0,0,0.5,0.5,0.5,0.5,0.5,0.5'
        fn = lambda h, l, c: talib.SAREXT(h, l, 0, 0, .5, .5, .5, .5, .5, .5)
    _compare_missing_and_ieee(d, directive, lambda data: _complete_oracle(data, fn))


@pytest.mark.parametrize('period', [1, 7])
@pytest.mark.parametrize('row', [1, 35])
@pytest.mark.parametrize('value', [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize('line', ['keltner.upper', 'keltner.lower', 'kcw',
                                  'supertrend', 'supertrend.direction'])
def test_native_atr_consumers_share_the_range_and_identity(line, value, row, period):
    d = _data(('high', 'low'), value, row)
    if line.startswith('supertrend'):
        directive = f'{line}:{period},2'
        with np.errstate(all='ignore'):
            want = _complete_oracle(d, lambda h, l, c: native.supertrend(
                c, h, l, c, c, period, 2.,
                'direction' if line.endswith('direction') else 'line'))
    else:
        directive = f'{line}:5,{period},2'
        def fn(h, l, c):
            a, e = talib.ATR(h, l, c, period), native._ema(c, 5).to_numpy()
            if line == 'kcw':
                return 4. * a / e
            return e + (2. if line.endswith('upper') else -2.) * a
        want = _complete_oracle(d, fn)
    missing = _missing_prices(d)
    got = _frame(missing).exec(directive, dtype='float64')
    # Native EMA reference uses a mathematically equivalent expression; compare
    # rounding within 1e-12, but always compare every NaN and infinity too.
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12, equal_nan=True)
    _live_paths(missing, directive, got)
    ieee = _frame(d).exec(directive, dtype='object')
    _live_paths(d, directive, ieee, [cell is volas.NA for cell in ieee])


def _ultosc_oracle(high, low, close, periods):
    n, width = len(close), max(periods)
    want = np.full(n, np.nan)
    for row in range(width, n):
        h, l, c = (prices[row - width:row + 1].copy() for prices in (high, low, close))
        # Only the prior close is read on the extra bar; avoid the Python
        # wrapper treating an irrelevant missing high/low as a leading gap.
        h[0], l[0] = 1., 0.
        if any((~np.isfinite(x)).any() for x in (h, l, c)):
            continue
        if width == 1:
            # TA_ULTOSC_Lookback(1,1,1) is SMA_Lookback(1)+1 == 0:
            # SMA rejects 1, so that build reads close[-1] at its first bar.
            # Use its TRANGE term and the defined one-bar C formula instead.
            with np.errstate(all='ignore'):
                tr = talib.TRANGE(h, l, c)[-1]
                ratio = (c[-1] - min(l[-1], c[-2])) / tr
                want[row] = 0. if abs(tr) < 1e-14 else 100. * ((4. * ratio + 2. * ratio + ratio) / 7.)
        else:
            want[row] = talib.ULTOSC(h, l, c, *periods)[-1]
    return want


def _ultosc_ieee_oracle(high, low, close, periods):
    n, width = len(close), max(periods)
    bp = np.full(n, np.nan)
    tr = np.full(n, np.nan)
    with np.errstate(all='ignore'):
        for i in range(1, n):
            h, l, c, prev = high[i], low[i], close[i], close[i - 1]
            if np.isnan(c) or np.isnan(l) or np.isnan(prev):
                bp[i] = np.nan
            else:
                bp[i] = c - min(l, prev)
            if np.isnan(h) or np.isnan(l) or np.isnan(prev):
                tr[i] = np.nan
            else:
                r = h - l
                hg = abs(prev - h)
                if hg > r:
                    r = hg
                lg = abs(prev - l)
                if lg > r:
                    r = lg
                tr[i] = r
        want = np.full(n, np.nan)
        for row in range(width, n):
            total = 0.0
            for p, weight in zip(periods, (4.0, 2.0, 1.0)):
                a = float(np.sum(bp[row - p + 1:row + 1]))
                b = float(np.sum(tr[row - p + 1:row + 1]))
                if b != 0.0 or not np.isfinite(a):
                    total += weight * (a / b)
            want[row] = 100.0 * total / 7.0
    return want


@pytest.mark.parametrize('periods', [(1, 1, 1), (2, 3, 7)])
@pytest.mark.parametrize('columns', _COLUMNS)
@pytest.mark.parametrize('value', [np.inf, -np.inf, np.nan])
def test_ultosc_uses_talib_terms_with_window_local_sums(periods, columns, value):
    d = _data(columns, value, 35)
    directive = 'ultosc:' + ','.join(map(str, periods))
    missing = _missing_prices(d)
    want_observations = _complete_oracle(d, lambda h, l, c: _ultosc_oracle(h, l, c, periods))
    want_rows = _ultosc_oracle(d['high'], d['low'], d['close'], periods)
    frame = _frame(missing)
    for options, want in (({}, want_observations), ({'window_basis': 'rows'}, want_rows)):
        got = frame.exec(directive, dtype='float64', **options)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12, equal_nan=True)
        want_na = np.isnan(want).tolist()
        cells = frame.exec(directive, dtype='object', **options)
        assert [cell is volas.NA for cell in cells] == want_na
        _live_paths(missing, directive, got, want_na, **options)
    want_ieee = _ultosc_ieee_oracle(d['high'], d['low'], d['close'], periods)
    ieee_f64 = _frame(d).exec(directive, dtype='float64')
    np.testing.assert_allclose(ieee_f64, want_ieee, rtol=1e-12, atol=1e-12, equal_nan=True)
    ieee = _frame(d).exec(directive, dtype='object')
    want_ieee_na = [i < max(periods) for i in range(len(want_ieee))]
    assert [cell is volas.NA for cell in ieee] == want_ieee_na
    _live_paths(d, directive, ieee, want_ieee_na)


@pytest.mark.parametrize('directive', ['chop:7', 'vortex.plus:7', 'vortex.minus:7',
                                      'ttm_squeeze.on:7'])
@pytest.mark.parametrize('value', [np.inf, -np.inf, np.nan])
def test_finite_range_consumers_recover_after_a_bad_window(directive, value):
    d = _data(('high', 'low'), value, 35)
    missing = _missing_prices(d)
    got = _frame(missing).exec(directive, dtype='object', window_basis='rows')
    assert all(value is volas.NA for value in got[35:43])
    clean = _data((), value, 35)
    recovered = 43
    if directive.startswith('vortex'):
        # VM also reads the prior high/low: its last affected term is bar 37,
        # one later than TR's. At bar 43 the TR sum is finite but VM is not.
        assert got[43] is volas.NA
        recovered = 44
    _bits(got[recovered:], _frame(clean).exec(directive, dtype='object', window_basis='rows')[recovered:])
    ieee = _frame(d).exec(directive, dtype='object')
    _bits(ieee[recovered:], _frame(clean).exec(directive, dtype='object')[recovered:])
    _live_paths(d, directive, ieee, [cell is volas.NA for cell in ieee])
