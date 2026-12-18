"""Windowed (bounded rolling-window) DataFrame tests.

A windowed frame (``DataFrame(data, window=M, max_lookback=L)``, where ``L`` is an
int or a list of directives to derive it from) keeps only the last ``M``
rows visible while physically retaining ``M + L`` rows of margin so cached indicators
stay bit-exact across the
periodic front-drop. Every row-facing surface presents the logical ``M`` view; the
hidden margin is never observable, and memory stays bounded under unbounded appends.
"""

import numpy as np
import pytest

from volas import DataFrame, errors

from test.exact import same_exact


def _ts(n, start=0):
    base = np.datetime64('2020-01-01T00:00:00')
    return (base + (start + np.arange(n)) * np.timedelta64(1, 's')).astype('datetime64[ns]')


def _ohlcv(n, seed=0):
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.standard_normal(n))
    high = close + np.abs(rng.standard_normal(n))
    low = close - np.abs(rng.standard_normal(n))
    openp = close + rng.standard_normal(n) * 0.1
    vol = rng.integers(1, 1000, n).astype(float)
    return dict(open=openp, high=high, low=low, close=close, volume=vol)


def _full(data, n):
    return DataFrame({k: v[:n] for k, v in data.items()}, index=_ts(n))


def _incremental(data, n0, n, directive):
    """An *unbounded* frame built by the same append+refresh sequence (no window,
    so no compaction) — the reference for "compaction adds zero error"."""
    uf = DataFrame({k: v[:n0] for k, v in data.items()}, index=_ts(n0))
    _feed(uf, data, n0, n, refresh=directive)
    return uf


def _windowed(data, n0, **kw):
    return DataFrame({k: v[:n0] for k, v in data.items()}, index=_ts(n0), **kw)


def _feed(wf, data, n0, n, refresh=None):
    """Append rows ``[n0, n)`` one at a time (the live single-bar path)."""
    for k in range(n0, n):
        one = DataFrame({c: [data[c][k]] for c in data}, index=np.array([_ts(1, start=k)[0]]))
        wf.append(one)
        if refresh is not None:
            _ = wf[refresh]
        else:
            wf.fulfill()


# --------------------------------------------------------------------------- #
# Construction validation                                                      #
# --------------------------------------------------------------------------- #

def test_window_zero_rejected():
    with pytest.raises(ValueError, match="window must be a positive"):
        DataFrame({'a': [1.0, 2.0]}, window=0, max_lookback=1)


def test_max_lookback_without_window_rejected():
    with pytest.raises(ValueError, match="only applies to a windowed frame"):
        DataFrame({'a': [1.0, 2.0]}, max_lookback=3)


def test_max_lookback_list_without_window_rejected():
    with pytest.raises(ValueError, match="only applies to a windowed frame"):
        DataFrame({'a': [1.0, 2.0]}, max_lookback=['ma:3'])


def test_window_without_lookback_rejected():
    with pytest.raises(ValueError, match="needs its lookback bound"):
        DataFrame({'a': [1.0, 2.0]}, window=5)


def test_max_lookback_int_and_list_equivalent():
    # max_lookback=N and a directive list with maximum lookback N retain the same
    # lookback margin: both evaluate a lookback-14 directive identically and refuse lookback 15.
    data = _ohlcv(100)
    by_int = _windowed(data, 100, window=30, max_lookback=14)
    by_list = _windowed(data, 100, window=30, max_lookback=['atr:14'])
    assert len(by_int) == len(by_list) == 30
    expected = _full(data, 100).exec('mom:14')[-30:]
    assert same_exact(by_int.exec('mom:14'), expected)
    assert same_exact(by_list.exec('mom:14'), expected)
    with pytest.raises(ValueError):
        by_int.exec('mom:15')
    with pytest.raises(ValueError):
        by_list.exec('mom:15')


@pytest.mark.parametrize("bad", ["ma5", "atr14", "kdj"])
def test_max_lookback_rejects_unknown_or_incomplete_directive(bad):
    # A typo'd directive (missing colon: `ma5` for `ma:5`) or a
    # bare sub-requiring command must RAISE at construction — never derive a silent
    # 0-row margin that under-sizes the window and breaks cached-indicator
    # bit-exactness. (Same rejection `df.exec`/`df[...]` give the directive.)
    with pytest.raises((ValueError, Exception)):
        DataFrame(_ohlcv(40), window=3, max_lookback=[bad])


def test_max_lookback_accepts_bare_command_indicator():
    # a bare no-arg command (e.g. `obv`) IS an indicator and is accepted.
    data = _ohlcv(40)
    wf = DataFrame(data, window=5, max_lookback=['obv'])
    assert len(wf) == 5
    assert wf.ready
    assert wf.is_computed('obv')
    assert same_exact(wf['obv'].to_numpy(), DataFrame(data)['obv'].to_numpy()[-5:])


# --------------------------------------------------------------------------- #
# Logical-M presentation                                                       #
# --------------------------------------------------------------------------- #

def test_initial_data_bounded_to_capacity():
    # 100 rows, window=5, max_lookback=3 -> visible 5, margin 3: lookback-3 works, lookback-4 refused.
    data = _ohlcv(100)
    wf = _windowed(data, 100, window=5, max_lookback=3)
    assert len(wf) == 5
    assert same_exact(wf.index, _ts(5, start=95))
    assert same_exact(wf.exec('mom:3'), _full(data, 100).exec('mom:3')[-5:])
    with pytest.raises(ValueError):
        wf.exec('mom:4')


def test_len_shape_index_are_logical():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    assert len(wf) == 5
    assert wf.shape == (5, 5)
    assert len(wf.index) == 5
    # the visible labels are the last five timestamps
    assert same_exact(wf.index, _ts(5, start=55))


def test_column_access_is_logical():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    full = _full(data, 60)
    assert same_exact(wf['close'].to_numpy(), full['close'].to_numpy()[-5:])
    # list projection is also logical-M
    proj = wf[['close', 'high']]
    assert len(proj) == 5
    assert same_exact(proj['high'].to_numpy(), full['high'].to_numpy()[-5:])


def test_to_numpy_only_window():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    full = _full(data, 60)
    arr = wf.to_numpy()
    assert arr.shape == (5, 5)
    assert np.allclose(arr, full.to_numpy()[-5:])


def test_to_csv_only_window():
    # The user-emphasized invariant: to_csv carries exactly M rows, never the margin.
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    csv = wf.to_csv()
    body = csv.strip().splitlines()
    assert len(body) - 1 == 5  # minus the header
    full = _full(data, 60)
    assert wf.to_csv() == full.iloc[-5:].to_csv() == _expected_tail_csv(full)


def _expected_tail_csv(full):
    return full.iloc[-5:].to_csv()


def test_to_pandas_only_window():
    pytest.importorskip("pandas")
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    pdf = wf.to_pandas()
    assert len(pdf) == 5
    full = _full(data, 60)
    assert np.allclose(pdf['close'].to_numpy(), full['close'].to_numpy()[-5:])


def test_repr_and_to_string_only_window():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    # 5 data rows + header line -> the repr body has the window rows only.
    assert repr(wf) == wf.to_string()
    # The margin timestamps must not appear in the rendering.
    margin_ts = str(_ts(1, start=40)[0])[:19]
    assert margin_ts not in wf.to_string()


def test_head_tail_within_window():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    full = _full(data, 60)
    assert same_exact(wf.head(2)['close'].to_numpy(), full['close'].to_numpy()[-5:-3])
    assert same_exact(wf.tail(2)['close'].to_numpy(), full['close'].to_numpy()[-2:])


def test_iloc_iat_loc_at_are_logical():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    full = _full(data, 60)
    # iloc positional -> last-M
    assert wf.iloc[0]['close'] == full.iloc[-5]['close']
    assert wf.iloc[-1]['close'] == full.iloc[-1]['close']
    assert len(wf.iloc[1:3]) == 2
    # iat scalar
    j = wf.columns.index('close')
    assert wf.iat[0, j] == full.iat[len(full) - 5, j]
    # loc / at by the visible label
    label = _ts(1, start=55)[0]
    assert wf.loc[label]['close'] == full.loc[label]['close']
    assert wf.at[label, 'close'] == full.at[label, 'close']
    # a margin label is not addressable
    with pytest.raises(KeyError):
        _ = wf.loc[_ts(1, start=40)[0]]


def test_reductions_over_window_only():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    full = _full(data, 60)
    tail = full.iloc[-5:]
    assert np.allclose(wf.mean().to_numpy(), tail.mean().to_numpy())
    assert np.allclose(wf.sum().to_numpy(), tail.sum().to_numpy())
    assert np.allclose(wf.std().to_numpy(), tail.std().to_numpy())
    assert np.allclose(wf.min().to_numpy(), tail.min().to_numpy())
    assert np.allclose(wf.max().to_numpy(), tail.max().to_numpy())


# --------------------------------------------------------------------------- #
# fill_into — export into a preallocated array                                 #
# --------------------------------------------------------------------------- #

def test_fill_into_matches_to_numpy():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    cols = ['open', 'high', 'low', 'close', 'volume']
    for dt in (np.float32, np.float64):
        out = np.empty((5, len(cols)), dtype=dt)
        wf.fill_into(out, columns=cols)
        ref = wf[cols].to_numpy(dtype=dt.__name__)
        assert same_exact(out, ref)
    out32 = np.empty((5, len(cols)), dtype=np.float32)
    data32 = {name: values.astype(np.float32) for name, values in data.items()}
    wf32 = _windowed(data32, 10, window=5, max_lookback=3)
    _feed(wf32, data32, 10, 60)
    wf32.fill_into(out32, columns=cols)
    assert same_exact(out32, wf32[cols].to_numpy(dtype='float32'))


def test_fill_into_default_columns():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    out = np.empty((5, 5), dtype=np.float32)
    wf.fill_into(out)
    assert np.allclose(out, wf.to_numpy(dtype='float32'))
    data32 = {name: values.astype(np.float32) for name, values in data.items()}
    wf32 = _windowed(data32, 10, window=5, max_lookback=3)
    _feed(wf32, data32, 10, 60)
    wf32.fill_into(out)
    assert np.allclose(out, wf32.to_numpy(dtype='float32'))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fill_into_reuses_buffer_across_appends(dtype):
    # The live loop: one preallocated buffer, refilled each round (zero per-bar alloc).
    data = _ohlcv(200, seed=2)
    cols = ['close', 'high']
    wf = _windowed(data, 30, window=30, max_lookback=['atr:14'])
    out = np.empty((30, len(cols)), dtype=dtype)
    for k in range(30, 200):
        one = DataFrame({c: [data[c][k]] for c in data}, index=np.array([_ts(1, start=k)[0]]))
        wf.append(one)
        _ = wf['atr:14']
        wf.fill_into(out, columns=cols)
    full = _full(data, 200)
    assert np.allclose(out[:, 0], full['close'].to_numpy()[-30:].astype(dtype))


def test_fill_into_shape_mismatch_raises():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    with pytest.raises(ValueError, match="does not match"):
        wf.fill_into(np.empty((4, 5), dtype=np.float32))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fill_into_string_column_rejected(dtype):
    df = DataFrame({'a': [1.0, 2.0], 's': ['x', 'y']}, window=2, max_lookback=0)
    out = np.full((2, 2), -1, dtype=dtype)
    with pytest.raises(TypeError, match="string column"):
        df.fill_into(out)
    assert np.all(out == -1)


def test_fill_into_bad_dtype_rejected():
    data = _ohlcv(20)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    with pytest.raises(TypeError, match="float32 or float64"):
        wf.fill_into(np.empty((5, 5), dtype=np.int64))


def test_fill_into_unknown_column_rejected():
    data = _ohlcv(20)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    with pytest.raises(KeyError, match="not found"):
        wf.fill_into(np.empty((5, 1), dtype=np.float32), columns=['nope'])


def test_fill_into_unbounded_frame():
    # fill_into works on a plain (unbounded) frame too — logical view is the whole frame.
    data = _ohlcv(8)
    df = _full(data, 8)
    out = np.empty((8, 1), dtype=np.float64)
    df.fill_into(out, columns=['close'])
    assert same_exact(out[:, 0], data['close'])


@pytest.mark.parametrize('source', [
    'float64', 'float32', 'int64', 'int64-outside-domain', 'int32', 'bool',
    'datetime64[ns]', 'datetime64[ns]-outside-domain',
])
@pytest.mark.parametrize('dest, bits', [(np.float32, np.uint32), (np.float64, np.uint64)])
@pytest.mark.parametrize('missing', [False, True])
@pytest.mark.parametrize('window', [None, 3])
def test_fill_into_native_values_match_float64_export(source, dest, bits, missing, window):
    values = {
        'float64': [10., -0., 1.5, -2.5],
        'float32': [10., -0., 1.5, -2.5],
        'int64': [10, -(2**53), 2**52 + 2**28 + 1, 2**53],
        'int64-outside-domain': [10, -(2**63), 2**62 + 2**38 + 1, 2**63 - 1],
        'int32': [10, -(2**31), 2**24 + 1, 2**31 - 1],
        'bool': [False, True, False, True],
        'datetime64[ns]': [10, -(2**53), 2**52 + 2**28 + 1, 2**53],
        'datetime64[ns]-outside-domain': [10, -1, 2**62 + 2**38 + 1, 2**63 - 1],
    }[source]
    dtype = source.removesuffix('-outside-domain')
    if dtype == 'datetime64[ns]':
        values = np.array(values, dtype=dtype)
        if missing:
            values[2] = np.datetime64('NaT', 'ns')
    elif missing:
        values[2] = None
    df = DataFrame({'x': values, 'y': values}, dtype=dtype, window=window,
                   max_lookback=1 if window else None)
    assert df['x'].dtype == dtype
    out = np.full(df.shape, -1, dtype=dest, order='F')[::-1, ::-1]
    inexact_for_dest = source.endswith('-outside-domain') or (
        dest is np.float32
        and dtype in ('int64', 'int32', 'datetime64[ns]')
        and (not missing or dtype == 'int32')
    )
    if inexact_for_dest:
        with pytest.raises(errors.PrecisionLossError, match=r'^column "x": -?\d+ is not exactly representable as float(32|64)$'):
            df.fill_into(out)
        np.testing.assert_array_equal(out, -1)
        return

    # Compare the float32 narrowing bit for bit to the allocated float64 export.
    expected = df.to_numpy(dtype='float64').astype(dest)
    df.fill_into(out)
    np.testing.assert_array_equal(out.view(bits), expected.view(bits))


@pytest.mark.parametrize('selection', [list, tuple, np.array])
def test_fill_into_keeps_named_order_duplicates_and_atomic_errors(selection):
    df = DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6], 's': ['x', 'y', 'z']})
    wide = np.full((3, 6), -1., dtype=np.float32)
    out = wide[:, ::2]
    df.fill_into(out, columns=selection(['b', 'a', 'b']))
    np.testing.assert_array_equal(wide, [[4, -1, 1, -1, 4, -1],
                                         [5, -1, 2, -1, 5, -1],
                                         [6, -1, 3, -1, 6, -1]])
    before = wide.copy()
    with pytest.raises(KeyError, match='missing'):
        df.fill_into(out, columns=selection(['a', 's', 'missing']))
    with pytest.raises(TypeError, match='string column'):
        df.fill_into(out, columns=selection(['a', 'b', 's']))
    np.testing.assert_array_equal(wide, before)


@pytest.mark.parametrize('dest, bits', [(np.float32, np.uint32), (np.float64, np.uint64)])
def test_fill_into_preserves_float32_conversion_bits(dest, bits):
    values = np.array([0x7f800123, 0xffc00123, 0x80000000, 0x7f800000], dtype=np.uint32).view(np.float32)
    df = DataFrame({'x': values})
    out = np.empty(df.shape, dtype=dest)
    with np.errstate(invalid='ignore'):
        expected = df.to_numpy(dtype='float64').astype(dest)
    df.fill_into(out)
    np.testing.assert_array_equal(out.view(bits), expected.view(bits))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fill_into_rejects_string_column_with_value_error_and_leaves_buffer_untouched(dtype):
    df = DataFrame({'a': [1.0, 2.0], 's': ['x', 'y']})
    out = np.full((2, 2), -7.5, dtype=dtype)
    before = out.copy()
    with pytest.raises(TypeError, match='column "s" is a string column'):
        df.fill_into(out)
    np.testing.assert_array_equal(out, before)
    with pytest.raises(TypeError, match='column "s" is a string column'):
        df.fill_into(out, columns=['a', 's'])
    np.testing.assert_array_equal(out, before)


def test_fill_into_float32_quiets_signaling_nan_matching_float64_conversion():
    values = np.array([0x7f800123, 0xffc00123, 0x80000000, 0x7f800000], dtype=np.uint32).view(np.float32)
    df = DataFrame({'x': values})
    out = np.empty((4, 1), dtype=np.float32)
    df.fill_into(out)
    expected_bits = np.array([[0x7fc00123], [0xffc00123], [0x80000000], [0x7f800000]], dtype=np.uint32)
    np.testing.assert_array_equal(out.view(np.uint32), expected_bits)


# --------------------------------------------------------------------------- #
# Bit-exactness across compactions                                            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("directive", ['atr:14', 'rsi:14', 'ema:20', 'ma:10', 'macd.macd'])
def test_indicator_bit_exact_across_compactions(directive):
    # The windowing invariant: the periodic compaction (front-drop via slice) adds
    # ZERO error vs the SAME incremental computation without a window. (Comparing to
    # a one-shot batch recompute would fold in the append-resume's own ~1e-14 FP
    # path difference, which windowing does not introduce.)
    data = _ohlcv(300, seed=7)
    wf = _windowed(data, 30, window=30, max_lookback=[directive])
    _feed(wf, data, 30, 300, refresh=directive)
    uf = _incremental(data, 30, 300, directive)
    got = wf[directive].to_numpy()
    want = uf[directive].to_numpy()[-30:]
    assert same_exact(np.isnan(got), np.isnan(want))
    m = ~np.isnan(got)
    assert same_exact(got[m], want[m]), f"{directive}: {got[m][-1]!r} vs {want[m][-1]!r}"


def test_margin_keeps_indicator_history():
    # The visible window's earliest indicator value must reflect the *margin* history,
    # not restart from the window's own first row (that is the whole point of margin).
    data = _ohlcv(300, seed=3)
    wf = _windowed(data, 30, window=30, max_lookback=['ma:10'])
    _feed(wf, data, 30, 300, refresh='ma:10')
    got = wf['ma:10'].to_numpy()
    # ma:10 needs 9 rows of history; with a 10-row margin every visible row is valid.
    assert not np.isnan(got).any()


def test_tf_fold_fast_path_matches_batch_aggregate():
    # The in-place incremental tf-fold (numeric columns) must be bit-exact with the
    # batch-aggregate path. We build the SAME tf frame two ways: all-numeric (the
    # fast path) vs. with an extra string column that opts the bar out of the fast
    # path into the batch aggregate. The shared OHLCV must match exactly.
    def _mins(k):
        base = np.datetime64('2020-01-01T00:00:00')
        return (base + np.arange(k) * np.timedelta64(1, 'm')).astype('datetime64[ns]')

    n = 400
    data = _ohlcv(n, seed=9)
    ts = _mins(n)

    def build(with_str):
        seed = {k: v[:1] for k, v in data.items()}
        if with_str:
            seed['sym'] = ['X']
        f = DataFrame(seed, index=ts[:1], time_frame='15m')
        for k in range(1, n):
            bar = {c: [data[c][k]] for c in data}
            if with_str:
                bar['sym'] = ['X']
            f.append(DataFrame(bar, index=np.array([ts[k]])))
        return f

    fast = build(False)   # all numeric -> in-place fast fold
    slow = build(True)    # a str column -> batch-aggregate fallback
    cols = ['open', 'high', 'low', 'close', 'volume']
    assert same_exact(fast[cols].to_numpy(), slow[cols].to_numpy())
    assert same_exact(np.asarray(fast.index), np.asarray(slow.index))


# --------------------------------------------------------------------------- #
# Memory bound                                                                 #
# --------------------------------------------------------------------------- #

def test_memory_bounded_under_unbounded_appends():
    data = _ohlcv(2000, seed=1)
    wf = _windowed(data, 30, window=30, max_lookback=['atr:14'])
    for k in range(30, 2000):
        one = DataFrame({c: [data[c][k]] for c in data}, index=np.array([_ts(1, start=k)[0]]))
        wf.append(one)
        _ = wf['atr:14']
    assert len(wf) == 30
    assert same_exact(wf['atr:14'].to_numpy(), _full(data, 2000)['atr:14'].to_numpy()[-30:])
    with pytest.raises(KeyError):
        _ = wf.loc[_ts(1, start=0)[0]]


def test_ready_property():
    data = _ohlcv(100)
    # ready once every declared directive is past its warm-up on every visible row: ma:4's
    # first value is row 3, the first visible row of 8 rows in a window of 5
    wf = _windowed(data, 3, window=5, max_lookback=['ma:4'])
    assert not wf.ready
    _feed(wf, data, 3, 7)
    wf.fulfill()
    assert not wf.ready  # 7 rows: the first visible row is row 2
    _feed(wf, data, 7, 8)
    wf.fulfill()
    assert wf.ready
    # a frame declaring nothing has no directive to warm up
    assert _windowed(data, 3, window=5, max_lookback=3).ready
    # unbounded frames are always "ready"
    assert _full(data, 10).ready


# --------------------------------------------------------------------------- #
# In-place assignment maps to the logical window                              #
# --------------------------------------------------------------------------- #

def test_iloc_setitem_maps_to_window():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    j = wf.columns.index('close')
    wf.iloc[0, j] = -1.0
    assert wf.iloc[0]['close'] == -1.0
    assert wf['close'].to_numpy()[0] == -1.0


def test_iat_setitem_maps_to_window():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    j = wf.columns.index('close')
    wf.iat[-1, j] = -2.0
    assert wf.iat[-1, j] == -2.0


def test_new_column_assignment_is_logical():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    wf['signal'] = np.arange(5, dtype=float)
    assert same_exact(wf['signal'].to_numpy(), np.arange(5, dtype=float))
    # a scalar broadcasts across the visible window
    wf['flag'] = 1.0
    assert same_exact(wf['flag'].to_numpy(), np.ones(5))


def test_boolean_mask_assignment_is_logical():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    wf[wf['close'] > wf['close'].to_numpy()[2]] = 0.0
    # rows where the mask was true are zeroed; the frame still shows M rows.
    assert len(wf) == 5


def test_cell_mask_assignment_is_logical():
    # df[bool_frame] = v on a windowed frame writes only the visible cells in place
    # (the margin is preserved, not rebuilt).
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    wf[wf == wf] = -1.0          # an all-True cell mask -> every visible cell set
    assert len(wf) == 5
    assert np.all(wf.to_numpy() == -1.0)


def test_new_column_wrong_length_rejected():
    data = _ohlcv(60)
    wf = _windowed(data, 10, window=5, max_lookback=3)
    _feed(wf, data, 10, 60)
    with pytest.raises(ValueError, match="window length"):
        wf['signal'] = np.arange(4, dtype=float)   # 4 != window 5


# --------------------------------------------------------------------------- #
# tf + windowed composition                                                   #
# --------------------------------------------------------------------------- #

def test_tf_windowed_compose():
    # A windowed, tf-aware frame: fine (1-minute) bars fold into forming 15-minute
    # periods and the visible window stays bounded.
    def _min(n, start=0):
        base = np.datetime64('2020-01-01T00:00:00')
        return (base + (start + np.arange(n)) * np.timedelta64(1, 'm')).astype('datetime64[ns]')

    n = 1500
    data = _ohlcv(n, seed=5)
    # seed the frame with 15-minute-spaced final bars, then fold 1-minute bars.
    seed_n = 40
    seed_idx = (np.datetime64('2020-01-01T00:00:00')
                + np.arange(seed_n) * np.timedelta64(15, 'm')).astype('datetime64[ns]')
    wf = DataFrame(
        {k: v[:seed_n] for k, v in data.items()},
        index=seed_idx,
        time_frame='15m',
        window=10,
        max_lookback=5,
    )
    start_min = seed_n * 15
    for k in range(seed_n, n):
        ts = _min(1, start=start_min + (k - seed_n))[0]
        one = DataFrame({c: [data[c][k]] for c in data}, index=np.array([ts]))
        wf.append(one)
    assert len(wf) <= 10


# --------------------------------------------------------------------------- #
# Unbounded frames are unaffected (regression)                                #
# --------------------------------------------------------------------------- #

def test_unbounded_frame_unchanged():
    data = _ohlcv(50)
    df = _full(data, 50)
    assert len(df) == 50
    assert df.shape == (50, 5)
    # window is None -> the full frame is the logical view
    assert same_exact(df['close'].to_numpy(), data['close'])


def test_windowed_new_column_over_host_memory_raises_memory_error():
    """Adding a column to a large zero-column windowed frame refuses before allocating the hidden margin."""
    from test.test_pickle_budget import _run_under_rss_cap

    script = """
import os, resource, sys
import pandas as pd
import volas

host = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGESIZE')
cases = [
    (1 << 52, 'a', [1.0]),
    (1 << 52, 's', ['x']),
    (1 << 52, 'i', [1]),
    (1 << 52, 'b', [True]),
    (host // 8 + 3, 'a', [1.0]),
    (host // 8 + 3, 's', ['x']),
    (host // 8 + 3, 'i', [1]),
    (host + 3, 'b', [True]),
]
for n_rows, name, vals in cases:
    base = volas.DataFrame.from_pandas(pd.DataFrame(index=pd.RangeIndex(n_rows)))
    wdf = volas.DataFrame(base, window=1, max_lookback=n_rows)
    try:
        wdf[name] = vals
    except MemoryError as exc:
        assert 'physical memory' in str(exc), str(exc)
    else:
        raise AssertionError(f'expected MemoryError for {name} at n_rows={n_rows}')
    assert wdf.columns == []
    assert wdf.shape == (1, 0)
ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_mib = ru / (1024.0 * 1024.0) if sys.platform == 'darwin' else ru / 1024.0
print(f'OK PEAK_MIB={peak_mib:.1f}')
"""
    rc, stdout, stderr, peak, killed = _run_under_rss_cap(script, cap_mib=220)
    assert not killed, f'killed for exceeding RSS cap (peak={peak:.1f} MiB)'
    assert rc == 0, f'rc={rc}, stdout={stdout!r}, stderr={stderr[-500:]!r}'
    assert 'OK PEAK_MIB=' in stdout, stdout
    assert peak < 220.0, f'peak RSS {peak:.1f} MiB exceeded guard'
