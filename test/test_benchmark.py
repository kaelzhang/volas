"""Multi-library performance comparison for OHLCV technical-indicator computation.

Five report sections (the order they render in, ``CATEGORY_ORDER``):

  1. ``windowed`` — the flagship live loop: fold a new 1-minute bar into a 15-minute
     series and refresh ``atr:14`` over a bounded 30-bar window, per bar, for 20 000
     bars. ``volas`` does this natively (a windowed, tf-aware frame that auto-compacts,
     so memory stays ``O(window + lookback)``); the other libraries get a hand-written
     non-lazy ring equivalent. Times are **per bar**, amortized over the stream (so
     volas's periodic compaction is included).
  2. ``append`` — a new bar arrives → produce the updated indicator. ``volas`` and
     ``stock_pandas`` refresh their cached column incrementally (``O(lookback)``);
     pandas / polars / talib have no indicator cache, so a new bar means
     recomputing the series (``O(n)`` — the honest cost for them). Every candidate
     is measured through ``pedantic`` with the **same** round count, so the
     ``rounds`` column is comparable (see ``APPEND_ROUNDS``).
  3. ``api`` — the core DataFrame plumbing a live system runs around every indicator
     call (construct / column access / row slice / boolean mask / assign / copy, and
     the trailing and middle selections of a long history carrying cached indicators),
     timed against pandas / polars. Not indicator math; the surrounding APIs.
  4. ``calc`` — compute the indicator over the whole series (batch), all libraries.
  5. ``coverage`` — every indicator **both volas and TA-Lib implement** (the set the
     parity suite aligns), timed **volas vs TA-Lib only**. An indicator only one of
     them has is omitted.

Candidates: ``pandas`` (idiomatic), ``pandas_ta`` (the ``.ta`` accessor),
``stock_pandas`` (StockDataFrame), ``polars`` (rolling / ewm), ``talib`` (the C
library), ``volas`` (the directive kernel). A candidate that cannot express a
given indicator is dropped from the registry (probed once at build time) and
simply shows no bar for it.

Run::

    make benchmark                   # console table + benchmark-report.html (installs the dev + benchmark groups)
    make benchmark SECTION=windowed  # one report section only, stdout only (fast iteration)
    make benchmark INDICATOR=roc:10  # one coverage row, stdout only (not archived)

pandas / stock_pandas / talib live in the ``dev`` extra (the parity tests use them
as oracles); polars and pandas-ta live in the ``benchmark`` extra.
"""

import os
from math import ceil
from pathlib import Path

import numpy as np
from test.bench_workloads import generated_ohlcv as _generated_ohlcv
import pandas as pd
import pytest

from stock_pandas import StockDataFrame
from volas import DataFrame as VolasDataFrame

from . import bench_long
from .bench_history import test_api_history_derive, test_api_history_continue  # noqa: F401
from .bench_series import test_api_series  # noqa: F401
from .bench_interop import OPS as INTEROP_OPS
from .bench_first_cache import FIRST_CACHE_IDS, FIRST_CACHE_ROUNDS, build as build_first_cache
from .bench_pandas import PANDAS_CALC
from .bench_tf_live import TF_LIVE_INDICATORS, TF_LIVE_PHASES, build as build_tf_live

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None
try:
    import talib
except ImportError:  # pragma: no cover
    talib = None
try:
    import pandas_ta  # noqa: F401  (registers the `.ta` DataFrame accessor)
    _HAVE_PANDAS_TA = True
except ImportError:  # pragma: no cover
    _HAVE_PANDAS_TA = False

DATA = Path(__file__).parent / 'data' / 'tencent_full.csv'
COLUMNS = ['open', 'high', 'low', 'close', 'volume']

_CSV = pd.read_csv(DATA)
ARR = {c: _CSV[c].to_numpy(dtype=float) for c in COLUMNS}
N = len(_CSV)

INDICATORS = [
    'ma:20', 'ema:12', 'macd', 'macd.signal', 'boll.upper',
    'willr:14', 'rsi:14', 'atr:14', 'llv:10', 'hhv:10',
]
# The append section omits the rolling extrema (llv / hhv): their incremental refresh
# is a trivial running min/max and not an informative cross-library append comparison
# (they remain in the batch `calc` section and in coverage's MIN/MAX-derived family).
APPEND_INDICATORS = [i for i in INDICATORS if i not in ('llv:10', 'hhv:10')]
CANDIDATES = ['pandas', 'pandas_ta', 'stock_pandas', 'polars', 'talib', 'volas']

# A varying per-row period (2..30) for MAVP (TA-Lib's variable-period MA), supplied to
# volas as a `periods` column and to TA-Lib as the periods array.
PERIODS = (np.arange(N, dtype=float) % 29.0) + 2.0

# Extended coverage is opt-in by directive: these families have already shown
# length-sensitive behavior where the 1999-row Tencent fixture can hide fixed-cost
# vs streaming tradeoffs. The default full-coverage row stays one row per
# TA-Lib-backed indicator; these generated lengths become extra report columns.
EXTENDED_COVERAGE_LENGTHS = {
    directive: (100, 250, 20_000)
    for directive in [
        'hhv:10',
        'aroon.up:14',
        'aroon.down:14',
        'aroonosc:14',
        'stoch.d',
        'stochf.d',
        'stochrsi.d',
        'mfi:14',
        'roc:10',
        'mama',
        'ht_dcperiod',
        # Long-data candle candidates that still need TA-Lib comparisons outside
        # the historical Tencent fixture.
        'cdl.3linestrike',
        'cdl.breakaway',
        'cdl.hikkake',
        'cdl.tristar',
    ]
}
EXTENDED_LENGTHS = sorted({n for lengths in EXTENDED_COVERAGE_LENGTHS.values() for n in lengths})

HAVE = {
    'pandas': True,
    'pandas_ta': _HAVE_PANDAS_TA,
    'stock_pandas': True,
    'polars': pl is not None,
    'talib': talib is not None,
    'volas': True,
}



# Every append candidate is measured through `pedantic` with this fixed round count
# (volas / stock_pandas need fresh per-round state, so they cannot use the
# auto-calibrated `benchmark()` the recompute candidates would otherwise get —
# that asymmetry is exactly why the rounds used to be 50 vs ~30k). A uniform count
# keeps the timings comparable and stable.
# Paired A/B spreads the original 500-round budget across independent pairs.
APPEND_ROUNDS = max(5, ceil(500 / int(os.environ.get('VOLAS_BENCHMARK_PAIRS', '1'))))

# Bumped whenever the measurement protocol changes meaning (not when indicators
# are added): leader comparisons across different methodologies are flagged in
# the leader report instead of read as code-driven movement.
#   v2: the append sections measure the STEADY-STATE per-bar cost (the setup
#       performs one warm-up append, so the one-time Vec capacity-doubling
#       memcpy of a fresh frame is no longer charged to every measured round).
#   v3: long selections retain their result past the timer, with fixed samples.
METHODOLOGY = "append-steady-state-selection-v3"


# --- pandas-ta (the `.ta` DataFrame accessor) ------------------------------
# Each call returns a Series (single-output) or a DataFrame (macd / bbands);
# for the multi-output ones the band is selected by column-name prefix so the
# mapping survives pandas-ta's version-dependent column suffixes
# (e.g. `BBU_20_2.0_2.0`). pandas-ta has no rolling-min-of-low / rolling-max-of-
# high study, so llv / hhv are intentionally absent (skipped per candidate).

def _pta_band(result, prefix):
    for col in result.columns:
        if col.startswith(prefix):
            return result[col]
    raise KeyError(prefix)  # pragma: no cover - guards a pandas-ta rename


def _pta_calc(indicator):
    table = {
        'ma:20': lambda d: d.ta.sma(length=20),
        'ema:12': lambda d: d.ta.ema(length=12),
        'macd': lambda d: _pta_band(d.ta.macd(fast=12, slow=26, signal=9), 'MACD_'),
        'macd.signal': lambda d: _pta_band(d.ta.macd(fast=12, slow=26, signal=9), 'MACDs'),
        'boll.upper': lambda d: _pta_band(d.ta.bbands(length=20, std=2), 'BBU'),
        'willr:14': lambda d: d.ta.willr(length=14),
        'rsi:14': lambda d: d.ta.rsi(length=14),
        'atr:14': lambda d: d.ta.atr(length=14),
    }
    return table.get(indicator)


# --- polars (rolling / ewm expressions) ------------------------------------

def _pl_expr(indicator):
    if pl is None:
        return None
    c = pl.col('close')
    fast = c.ewm_mean(span=12, adjust=True)
    slow = c.ewm_mean(span=26, adjust=True)
    macd = fast - slow
    delta = c.diff()
    ag = pl.when(delta > 0).then(delta).otherwise(0.0).ewm_mean(alpha=1.0 / 14, adjust=True)
    al = pl.when(delta < 0).then(-delta).otherwise(0.0).ewm_mean(alpha=1.0 / 14, adjust=True)
    h, lo, pc = pl.col('high'), pl.col('low'), c.shift(1)
    tr = pl.max_horizontal(h - lo, (h - pc).abs(), (lo - pc).abs())
    hh, ll = h.rolling_max(14), lo.rolling_min(14)
    return {
        'ma:20': c.rolling_mean(20),
        'ema:12': c.ewm_mean(span=12, adjust=True),
        'macd': macd,
        'macd.signal': macd.ewm_mean(span=9, adjust=True),
        'boll.upper': c.rolling_mean(20) + 2.0 * c.rolling_std(20, ddof=0),
        'willr:14': -100.0 * (hh - c) / (hh - ll),
        'rsi:14': 100.0 - 100.0 / (1.0 + ag / al),
        'atr:14': tr.rolling_mean(14),
        'llv:10': pl.col('low').rolling_min(10),
        'hhv:10': pl.col('high').rolling_max(10),
    }[indicator]


def _pl_calc(indicator):
    expr = _pl_expr(indicator)
    return lambda pf: pf.select(expr)


# --- TA-Lib (the C library): the core 10 -----------------------------------

def _talib_calc(indicator):
    if talib is None:
        return None

    def run(a):
        c, h, lo = a['close'], a['high'], a['low']
        return {
            'ma:20': lambda: talib.SMA(c, 20),
            'ema:12': lambda: talib.EMA(c, 12),
            'macd': lambda: talib.MACD(c, 12, 26, 9)[0],
            'macd.signal': lambda: talib.MACD(c, 12, 26, 9)[1],
            'boll.upper': lambda: talib.BBANDS(c, 20, 2.0, 2.0)[0],
            'willr:14': lambda: talib.WILLR(h, lo, c, 14),
            'rsi:14': lambda: talib.RSI(c, 14),
            'atr:14': lambda: talib.ATR(h, lo, c, 14),
            'llv:10': lambda: talib.MIN(lo, 10),
            'hhv:10': lambda: talib.MAX(h, 10),
        }[indicator]()

    return run


# --- the calc registry: CALC[candidate][indicator] = fn --------------------
#
# A candidate only keeps an indicator it can ACTUALLY express: the registry
# probes every (candidate, indicator) fn once against a small synthetic frame at
# build time and drops the ones that raise. So a library missing a study
# (stock_pandas has no `willr`; pandas-ta has no rolling extrema) simply shows no
# bar for it — the same per-library gap polars/talib already get from a `None`
# entry — instead of failing the benchmark at run time.

def _probe_state(candidate):
    n = 60
    a = {c: v for c, v in _generated_ohlcv(n).items() if c in COLUMNS}
    if candidate in ('pandas', 'pandas_ta'):
        return pd.DataFrame(a)
    if candidate == 'stock_pandas':
        return StockDataFrame(pd.DataFrame(a))
    if candidate == 'polars':
        return pl.DataFrame(a) if pl else None
    if candidate == 'talib':
        return a
    return VolasDataFrame({**a, 'periods': PERIODS[:n]})  # volas


def _calc_registry():
    reg = {
        'pandas': dict(PANDAS_CALC),
        'pandas_ta': {k: _pta_calc(k) for k in INDICATORS} if _HAVE_PANDAS_TA else {},
        'stock_pandas': {k: (lambda spd, d=k: spd.exec(d, create_column=False)) for k in INDICATORS},
        'polars': {k: _pl_calc(k) for k in INDICATORS} if pl else {},
        'talib': {k: _talib_calc(k) for k in INDICATORS} if talib else {},
        'volas': {k: (lambda v, d=k: v.exec(d)) for k in INDICATORS},
    }
    out = {}
    for cand, m in reg.items():
        probe = _probe_state(cand) if HAVE.get(cand) else None
        kept = {}
        for k, fn in m.items():
            if fn is None:
                continue
            if probe is None:
                kept[k] = fn          # library absent — HAVE gate skips it at run time
                continue
            try:
                fn(probe)
            except Exception:
                continue              # candidate cannot express this indicator
            kept[k] = fn
        out[cand] = kept
    return out


CALC = _calc_registry()


# --- coverage: every indicator BOTH volas and TA-Lib implement -------------
#
# (directive, TA-Lib call) pairs drawn from the TA-Lib parity suite — the
# authoritative volas∩TA-Lib set. Includes the core indicators also charted in the
# append / calc sections, so Full Coverage is the complete set. Timed volas-vs-TA-Lib
# only. A multi-output TA-Lib function indexes the output the directive selects, and
# every band of a multi-band indicator is listed as its own row.

# Pattern-recognition function names, fetched once; the candle directives map to them.
_PATTERN_NAMES = talib.get_function_groups()['Pattern Recognition'] if talib is not None else []


def _coverage_pairs(arr):
    if talib is None:
        return []
    c, h, lo, o, v = (arr['close'], arr['high'], arr['low'], arr['open'], arr['volume'])
    periods = arr['periods']
    pairs = [
        # core indicators — also shown across libraries in the append / calc charts,
        # listed here too so Full Coverage is the complete volas-vs-TA-Lib set. Each
        # multi-band indicator is timed band-by-band (request: every band separately).
        ('ma:20', lambda: talib.MA(c, 20, 0)),
        ('ema:12', lambda: talib.EMA(c, 12)),
        ('rsi:14', lambda: talib.RSI(c, 14)),
        ('atr:14', lambda: talib.ATR(h, lo, c, 14)),
        ('llv:10', lambda: talib.MIN(lo, 10)),
        ('hhv:10', lambda: talib.MAX(h, 10)),
        # MACD bands. volas's line is the clean EMA(fast)-EMA(slow); TA-Lib's own MACD
        # (its internally-inconsistent quirk) is the natural speed reference.
        ('macd', lambda: talib.MACD(c, 12, 26, 9)[0]),
        ('macd.signal', lambda: talib.MACD(c, 12, 26, 9)[1]),
        ('macd.histogram', lambda: talib.MACD(c, 12, 26, 9)[2]),
        # Bollinger bands (upper / middle / lower). bbw (band-width) has no native
        # TA-Lib function, so it is neither a coverage row nor a cross-library
        # calc/append chart indicator (willr took its slot there); its correctness
        # is still checked in the parity suite.
        ('boll.upper', lambda: talib.BBANDS(c, 20, 2.0, 2.0, 0)[0]),
        ('boll.middle', lambda: talib.BBANDS(c, 20, 2.0, 2.0, 0)[1]),
        ('boll.lower', lambda: talib.BBANDS(c, 20, 2.0, 2.0, 0)[2]),
        # price transforms
        ('avgprice', lambda: talib.AVGPRICE(o, h, lo, c)),
        ('medprice', lambda: talib.MEDPRICE(h, lo)),
        ('typprice', lambda: talib.TYPPRICE(h, lo, c)),
        ('wclprice', lambda: talib.WCLPRICE(h, lo, c)),
        # overlap moving averages
        ('wma:30', lambda: talib.WMA(c, 30)),
        ('dema:30', lambda: talib.DEMA(c, 30)),
        ('tema:30', lambda: talib.TEMA(c, 30)),
        ('trima:30', lambda: talib.TRIMA(c, 30)),
        ('t3:5', lambda: talib.T3(c, 5)),
        ('kama:30', lambda: talib.KAMA(c, 30)),
        ('sar', lambda: talib.SAR(h, lo)),
        # linear regression family
        ('linearreg:14', lambda: talib.LINEARREG(c, 14)),
        ('linearreg_slope:14', lambda: talib.LINEARREG_SLOPE(c, 14)),
        ('linearreg_intercept:14', lambda: talib.LINEARREG_INTERCEPT(c, 14)),
        ('linearreg_angle:14', lambda: talib.LINEARREG_ANGLE(c, 14)),
        ('tsf:14', lambda: talib.TSF(c, 14)),
        # volume
        ('obv', lambda: talib.OBV(c, v)),
        ('ad', lambda: talib.AD(h, lo, c, v)),
        ('adosc', lambda: talib.ADOSC(h, lo, c, v)),
        # variance / stddev
        ('var:5', lambda: talib.VAR(c, 5)),
        ('stddev:5', lambda: talib.STDDEV(c, 5)),
        # math operators
        ('sum:30', lambda: talib.SUM(c, 30)),
        ('maxindex:30', lambda: talib.MAXINDEX(c, 30)),
        ('minindex:30', lambda: talib.MININDEX(c, 30)),
        ('minmax.min:30', lambda: talib.MINMAX(c, 30)[0]),
        ('minmax.max:30', lambda: talib.MINMAX(c, 30)[1]),
        # aroon
        ('aroon.up:14', lambda: talib.AROON(h, lo, 14)[1]),
        ('aroon.down:14', lambda: talib.AROON(h, lo, 14)[0]),
        ('aroonosc:14', lambda: talib.AROONOSC(h, lo, 14)),
        # price oscillators
        ('apo', lambda: talib.APO(c, 12, 26, 0)),
        ('ppo', lambda: talib.PPO(c, 12, 26, 0)),
        # stochastics
        ('stoch.k', lambda: talib.STOCH(h, lo, c)[0]),
        ('stoch.d', lambda: talib.STOCH(h, lo, c)[1]),
        ('stochf.k', lambda: talib.STOCHF(h, lo, c)[0]),
        ('stochf.d', lambda: talib.STOCHF(h, lo, c)[1]),
        ('stochrsi.k', lambda: talib.STOCHRSI(c)[0]),
        ('stochrsi.d', lambda: talib.STOCHRSI(c)[1]),
        # correlation / beta
        ('correl:30@high,low', lambda: talib.CORREL(h, lo, 30)),
        ('beta:5@high,low', lambda: talib.BETA(h, lo, 5)),
        # directional movement
        ('plus_dm:14', lambda: talib.PLUS_DM(h, lo, 14)),
        ('minus_dm:14', lambda: talib.MINUS_DM(h, lo, 14)),
        ('plus_di:14', lambda: talib.PLUS_DI(h, lo, c, 14)),
        ('minus_di:14', lambda: talib.MINUS_DI(h, lo, c, 14)),
        ('dx:14', lambda: talib.DX(h, lo, c, 14)),
        ('adx:14', lambda: talib.ADX(h, lo, c, 14)),
        ('adxr:14', lambda: talib.ADXR(h, lo, c, 14)),
        # acceleration bands
        ('accbands.upper:20', lambda: talib.ACCBANDS(h, lo, c, 20)[0]),
        ('accbands:20', lambda: talib.ACCBANDS(h, lo, c, 20)[1]),
        ('accbands.lower:20', lambda: talib.ACCBANDS(h, lo, c, 20)[2]),
        # other oscillators
        ('cci:14', lambda: talib.CCI(h, lo, c, 14)),
        ('mfi:14', lambda: talib.MFI(h, lo, c, v, 14)),
        ('trix:30', lambda: talib.TRIX(c, 30)),
        ('ultosc', lambda: talib.ULTOSC(h, lo, c)),
        ('bop', lambda: talib.BOP(o, h, lo, c)),
        ('cmo:14', lambda: talib.CMO(c, 14)),
        ('natr:14', lambda: talib.NATR(h, lo, c, 14)),
        # range based
        ('midpoint:14', lambda: talib.MIDPOINT(c, 14)),
        ('midprice:14', lambda: talib.MIDPRICE(h, lo, 14)),
        ('willr:14', lambda: talib.WILLR(h, lo, c, 14)),
        # momentum
        ('mom:10', lambda: talib.MOM(c, 10)),
        ('roc:10', lambda: talib.ROC(c, 10)),
        ('rocp:10', lambda: talib.ROCP(c, 10)),
        ('rocr:10', lambda: talib.ROCR(c, 10)),
        ('rocr100:10', lambda: talib.ROCR100(c, 10)),
        # volatility
        ('tr', lambda: talib.TRANGE(h, lo, c)),
        # extended MACD variants (every band timed separately)
        ('macdext', lambda: talib.MACDEXT(c)[0]),
        ('macdext.signal', lambda: talib.MACDEXT(c)[1]),
        ('macdext.histogram', lambda: talib.MACDEXT(c)[2]),
        ('macdfix', lambda: talib.MACDFIX(c)[0]),
        ('macdfix.signal', lambda: talib.MACDFIX(c)[1]),
        ('macdfix.histogram', lambda: talib.MACDFIX(c)[2]),
        # adaptive / extended overlap studies
        ('mama', lambda: talib.MAMA(c)[0]),
        ('mama.fama', lambda: talib.MAMA(c)[1]),
        ('mavp:2,30@close,periods', lambda: talib.MAVP(c, periods, 2, 30, 0)),
        ('sarext', lambda: talib.SAREXT(h, lo)),
        # extended math-operator index pair
        ('minmaxindex.min:30', lambda: talib.MINMAXINDEX(c, 30)[0]),
        ('minmaxindex.max:30', lambda: talib.MINMAXINDEX(c, 30)[1]),
        # Hilbert-transform cycle family
        ('ht_trendline', lambda: talib.HT_TRENDLINE(c)),
        ('ht_dcperiod', lambda: talib.HT_DCPERIOD(c)),
        ('ht_dcphase', lambda: talib.HT_DCPHASE(c)),
        ('ht_phasor.inphase', lambda: talib.HT_PHASOR(c)[0]),
        ('ht_phasor.quadrature', lambda: talib.HT_PHASOR(c)[1]),
        ('ht_sine.sine', lambda: talib.HT_SINE(c)[0]),
        ('ht_sine.leadsine', lambda: talib.HT_SINE(c)[1]),
        ('ht_trendmode', lambda: talib.HT_TRENDMODE(c)),
    ]
    # Candlestick patterns: every TA-Lib CDL* maps to a volas `cdl.<name>` directive
    # (name = the CDL-stripped function name, lower-cased: CDL2CROWS -> cdl.2crows).
    # Auto-generated from TA-Lib's group so the full 61-pattern set stays in sync;
    # penetration patterns use TA-Lib's default. Both compute -100/0/100 over OHLC.
    for fn_name in _PATTERN_NAMES:
        talib_fn = getattr(talib, fn_name)
        pairs.append((
            f'cdl.{fn_name[3:].lower()}',
            lambda fn=talib_fn: fn(o, h, lo, c),
        ))
    return pairs


COVERAGE = dict(_coverage_pairs({**ARR, 'periods': PERIODS}))
COVERAGE_IDS = list(COVERAGE)


def talib_expected(directive, data):
    """The TA-Lib reference array for `directive`, computed on `data` (an OHLCV+`periods`
    dict). The single source of the directive->TA-Lib mapping, shared with the
    mutation-parity TA-Lib oracle (test_mutation_talib): `data` must carry every column
    the directive reads (open/high/low/close/volume, plus `periods` for MAVP)."""
    return np.asarray(dict(_coverage_pairs(data))[directive](), dtype=float)


# --- per-candidate state ----------------------------------------------------

@pytest.fixture(scope='module')
def states():
    st = {
        'pandas': _CSV,
        'stock_pandas': StockDataFrame(_CSV.copy()),
        # `periods` rides alongside OHLCV so coverage can exercise MAVP; every other
        # directive ignores the extra column.
        'volas': VolasDataFrame({**{c: ARR[c] for c in COLUMNS}, 'periods': PERIODS}),
    }
    if _HAVE_PANDAS_TA:
        st['pandas_ta'] = _CSV.copy()   # the `.ta` accessor reads OHLCV by column name
    if pl is not None:
        st['polars'] = pl.DataFrame({c: ARR[c] for c in COLUMNS})
    if talib is not None:
        st['talib'] = ARR
    return st


# --- section 0: windowed live stream (1m bars -> 15m, bounded window) -------
#
# The flagship live-loop benchmark: a bounded rolling-window, tf-aware frame that
# folds 1-minute bars into 15-minute bars and refreshes ``atr:14`` over the visible
# window every bar, for 20 000 bars. volas does this natively (the windowed frame
# auto-compacts, so memory is O(window + lookback)); the other libraries have no
# such primitive, so each one is given a hand-written equivalent: a bounded ring of
# the last ``window + max_lookback`` 15-minute bars, folded the same way and re-run
# through that library's ATR each bar. The manual impls are deliberately NOT lazy —
# they keep a trimmed buffer (never an O(n) recompute over all history) so the
# comparison is fair: every candidate pays only the bounded-window cost per bar.
#
# Indicator values need not match across libraries here (each uses its own ATR
# spelling) — the section measures the per-bar *flow* cost, not parity.

SAMPLE1M = pd.read_csv(Path(__file__).parent / 'data' / 'sample_1m_20k.csv')
STREAM_BARS = len(SAMPLE1M)              # 20 000 real 1-minute OHLCV bars
W_WINDOW = 30                            # output window M (15m bars)
W_TF_MS = 15 * 60 * 1000                 # 15-minute period in ms
W_ATR = 14                               # atr:14 lookback
W_CAP = W_WINDOW + W_ATR                 # bounded retention (M + max_lookback)

_W_OT = SAMPLE1M['open_time'].to_numpy()
_W_O = SAMPLE1M['open'].to_numpy(dtype=float)
_W_H = SAMPLE1M['high'].to_numpy(dtype=float)
_W_L = SAMPLE1M['low'].to_numpy(dtype=float)
_W_C = SAMPLE1M['close'].to_numpy(dtype=float)
_W_V = SAMPLE1M['volume'].to_numpy(dtype=float)
_W_TS = (_W_OT * 1_000_000).astype('datetime64[ns]')   # ms epoch -> ns datetime
WINDOWED_CANDIDATES = ['pandas', 'polars', 'talib', 'volas']


class _Fold15m:
    """A bounded 1m→15m OHLC aggregator: a ring of the last ``cap`` completed
    15-minute bars plus the forming one. ``append`` is O(1) (deque eviction); the
    buffer never grows past ``cap`` — the manual non-lazy equivalent of the windowed
    frame's retention. ``arrays()`` returns ``(high, low, close)`` over the ring +
    forming bar for an ATR refresh."""

    __slots__ = ('cap', 'h', 'l', 'c', 'cur_p', 'fh', 'fl', 'fc')

    def __init__(self, cap):
        from collections import deque
        self.cap = cap
        self.h = deque(maxlen=cap)
        self.l = deque(maxlen=cap)
        self.c = deque(maxlen=cap)
        self.cur_p = None
        self.fh = self.fl = self.fc = 0.0

    def add(self, p, h, l, c):
        if self.cur_p is None or p == self.cur_p:
            if self.cur_p is None:
                self.cur_p, self.fh, self.fl, self.fc = p, h, l, c
            else:
                if h > self.fh:
                    self.fh = h
                if l < self.fl:
                    self.fl = l
                self.fc = c
        else:
            self.h.append(self.fh)
            self.l.append(self.fl)
            self.c.append(self.fc)
            self.cur_p, self.fh, self.fl, self.fc = p, h, l, c

    def arrays(self):
        n = len(self.h)
        H = np.empty(n + 1); L = np.empty(n + 1); C = np.empty(n + 1)
        H[:n] = self.h; L[:n] = self.l; C[:n] = self.c
        H[n], L[n], C[n] = self.fh, self.fl, self.fc
        return H, L, C


def _np_atr(H, L, C, period):
    """A vectorised Wilder-style ATR over a (small, bounded) buffer — the shared
    numpy core for the pandas / polars manual flows (each wraps it in its own
    smoother below; here the TR is the shared, honest, non-lazy compute)."""
    prev_c = C[:-1]
    tr = np.empty(len(C))
    tr[0] = H[0] - L[0]
    tr[1:] = np.maximum.reduce([
        H[1:] - L[1:],
        np.abs(H[1:] - prev_c),
        np.abs(L[1:] - prev_c),
    ])
    return tr


def _volas_windowed():
    # Pre-build the 1-row bar frames (bar arrival is not the cost under test); the
    # windowed, tf-aware frame folds + refreshes + auto-compacts on each append.
    bars = [
        VolasDataFrame(
            {'open': _W_O[i:i + 1], 'high': _W_H[i:i + 1], 'low': _W_L[i:i + 1],
             'close': _W_C[i:i + 1], 'volume': _W_V[i:i + 1]},
            index=_W_TS[i:i + 1],
        )
        for i in range(1, STREAM_BARS)
    ]

    def setup():
        wf = VolasDataFrame(
            {'open': _W_O[:1], 'high': _W_H[:1], 'low': _W_L[:1],
             'close': _W_C[:1], 'volume': _W_V[:1]},
            index=_W_TS[:1],
            time_frame='15m',
            window=W_WINDOW,
            max_lookback=['atr:14'],
        )
        wf['atr:14']               # materialize the cached column so each fulfill
        return (wf,), {}           # actually refreshes it (the work under test)

    def run(wf):
        for bar in bars:
            wf.append(bar)
            wf.fulfill()           # refresh the cached atr:14 tail (O(lookback))
    return run, setup


def _manual_windowed(atr_fn):
    """A manual bounded-buffer replay parameterised by the per-round ATR compute."""
    periods = (_W_OT // W_TF_MS)

    def setup():
        return (_Fold15m(W_CAP),), {}

    def run(fold):
        for i in range(STREAM_BARS):
            fold.add(periods[i], _W_H[i], _W_L[i], _W_C[i])
            H, L, C = fold.arrays()
            atr_fn(H, L, C)
    return run, setup


def _talib_atr(H, L, C):
    talib.ATR(H, L, C, timeperiod=W_ATR)


def _pandas_atr(H, L, C):
    tr = _np_atr(H, L, C, W_ATR)
    # Wilder smoothing via pandas' ewm (the idiomatic pandas ATR).
    pd.Series(tr).ewm(alpha=1.0 / W_ATR, adjust=False).mean().to_numpy()


def _polars_atr(H, L, C):
    tr = _np_atr(H, L, C, W_ATR)
    pl.Series(tr).ewm_mean(alpha=1.0 / W_ATR, adjust=False).to_numpy()


@pytest.mark.parametrize('candidate', WINDOWED_CANDIDATES)
@pytest.mark.parametrize('indicator', ['atr:14'])
def test_windowed_stream(benchmark, indicator, candidate):
    if not HAVE[candidate]:
        pytest.skip(f'{candidate} not installed')
    if candidate == 'volas':
        run, setup = _volas_windowed()
    elif candidate == 'talib':
        run, setup = _manual_windowed(_talib_atr)
    elif candidate == 'pandas':
        run, setup = _manual_windowed(_pandas_atr)
    elif candidate == 'polars':
        run, setup = _manual_windowed(_polars_atr)
    # Each measured call replays the whole 20 000-bar stream; the report divides by
    # `stream_bars` to show the amortized per-bar cost (which, for volas, folds in
    # the periodic compaction).
    benchmark.extra_info['stream_bars'] = STREAM_BARS
    benchmark.pedantic(run, setup=setup, rounds=3, iterations=1, warmup_rounds=1)


# --- section 1: append one new bar -> updated indicator --------------------

def _volas_append(indicator):
    from test.bench_workloads import append
    return append({c: ARR[c] for c in COLUMNS}, indicator)


def _stock_pandas_append(indicator):
    """stock_pandas: append a bar and read the directive (its live path)."""
    bar = pd.DataFrame({c: ARR[c][-1:] for c in COLUMNS})

    def setup():
        sdf = StockDataFrame(pd.DataFrame({c: ARR[c][:-1] for c in COLUMNS}))
        _ = sdf[indicator]                     # cache over the first n-1 bars
        return (sdf,), {}

    def run(sdf):
        nxt = sdf.append(bar)
        _ = nxt[indicator]
    return run, setup


@pytest.mark.parametrize('candidate', CANDIDATES)
@pytest.mark.parametrize('indicator', APPEND_INDICATORS)
def test_append(benchmark, states, indicator, candidate):
    if not HAVE[candidate]:
        pytest.skip(f'{candidate} not installed')
    if CALC[candidate].get(indicator) is None:
        pytest.skip(f'{candidate} cannot express {indicator}')

    if candidate == 'volas':
        run, setup = _volas_append(indicator)
    elif candidate == 'stock_pandas':
        run, setup = _stock_pandas_append(indicator)
    else:
        # No incremental indicator cache: a new bar means recomputing the series
        # (the honest O(n) cost). Wrapped in pedantic with the same rounds as the
        # incremental candidates so the `rounds` column is comparable.
        fn, state = CALC[candidate][indicator], states[candidate]

        def run(_fn=fn, _state=state):
            _fn(_state)

        def setup():
            return (), {}
    benchmark.pedantic(run, setup=setup, rounds=APPEND_ROUNDS, iterations=1, warmup_rounds=10)


# --- the live tf path: one 1m bar into a cached 15m frame, by phase ---------
# volas only (no other candidate folds a forming bar); not a report section — the
# perf gate and the single-indicator report read these rows.

@pytest.mark.parametrize('phase', TF_LIVE_PHASES)
@pytest.mark.parametrize('indicator', TF_LIVE_INDICATORS)
def test_tf_live(benchmark, indicator, phase):
    run, setup = build_tf_live(ARR, COLUMNS, indicator, phase)
    benchmark.pedantic(run, setup=setup, rounds=APPEND_ROUNDS, iterations=1, warmup_rounds=10)


# --- the first materialization: one directive cached on a fresh frame -------
# volas only, with its resume states; not a report section (perf gate rows).

@pytest.mark.parametrize('indicator', FIRST_CACHE_IDS)
def test_first_cache(benchmark, indicator):
    run, setup = build_first_cache(indicator)
    benchmark.pedantic(run, setup=setup, rounds=FIRST_CACHE_ROUNDS, iterations=1, warmup_rounds=1)


# --- window moments (volas-only performance gate rows) ----------------------

def _moment_columns(length):
    rng = np.random.default_rng(20261013)
    frame = VolasDataFrame({'a': rng.normal(size=length), 'b': rng.normal(size=length)})
    return frame['a'], frame['b']


@pytest.mark.parametrize('mode', ['rolling', 'expanding'], ids=lambda mode: f'{mode}-volas')
def test_window_covariance(benchmark, mode):
    left, right = _moment_columns(100_000 if mode == 'rolling' else 2_500)
    window = left.rolling(20) if mode == 'rolling' else left.expanding()
    benchmark(window.cov, right)


@pytest.mark.parametrize('mode', ['std', 'var', 'cov', 'corr', 'mean'], ids=lambda mode: f'{mode}-volas')
def test_ewm_moment(benchmark, mode):
    left, right = _moment_columns(100_000)
    method = getattr(left.ewm(span=20), mode)
    benchmark(method, *([right] if mode in {'cov', 'corr'} else []))


# --- section 2: batch indicator computation --------------------------------

@pytest.mark.parametrize('candidate', CANDIDATES)
@pytest.mark.parametrize('indicator', INDICATORS)
def test_calc(benchmark, states, indicator, candidate):
    if not HAVE[candidate]:
        pytest.skip(f'{candidate} not installed')
    fn = CALC[candidate].get(indicator)
    if fn is None:
        pytest.skip(f'{candidate} cannot express {indicator}')
    benchmark(fn, states[candidate])


# --- section 3: full coverage, volas vs TA-Lib only ------------------------

@pytest.mark.parametrize('candidate', ['talib', 'volas'])
@pytest.mark.parametrize('indicator', COVERAGE_IDS)
def test_coverage(benchmark, states, indicator, candidate):
    if talib is None:
        pytest.skip('talib not installed')
    if candidate == 'talib':
        benchmark(COVERAGE[indicator])
    else:
        v = states['volas']
        try:
            v.exec(indicator)  # confirm volas implements it before timing
        except Exception:
            pytest.skip(f'volas cannot express {indicator}')
        benchmark(lambda d=indicator: v.exec(d))


@pytest.fixture(scope='module')
def length_states():
    return {
        n: {
            'data': (data := _generated_ohlcv(n)),
            'volas': VolasDataFrame(data),
        }
        for n in EXTENDED_LENGTHS
    }


_EXTENDED_COVERAGE_PARAMS = [
    pytest.param(directive, directive, n, id=f'{directive}@n={n}')
    for directive, lengths in EXTENDED_COVERAGE_LENGTHS.items()
    for n in lengths
]


@pytest.mark.parametrize('candidate', ['talib', 'volas'])
@pytest.mark.parametrize('indicator,directive,length', _EXTENDED_COVERAGE_PARAMS)
def test_coverage_extended(benchmark, length_states, indicator, directive, length, candidate):
    """Representative volas-vs-TA-Lib coverage across data lengths.

    The full coverage table keeps the historical Tencent fixture as the primary row;
    this opt-in matrix catches length-sensitive regressions and becomes additional
    columns in the HTML report.
    """
    if talib is None:
        pytest.skip('talib not installed')
    state = length_states[length]
    if candidate == 'talib':
        benchmark(dict(_coverage_pairs(state['data']))[directive])
    else:
        v = state['volas']
        try:
            v.exec(directive)
        except Exception:
            pytest.skip(f'volas cannot express {directive}')
        benchmark(lambda d=directive: v.exec(d))


def _volas_coverage_after_append(indicator):
    from test.bench_workloads import append
    return append({**{c: ARR[c] for c in COLUMNS}, 'periods': PERIODS}, indicator)


def _talib_coverage_after_append(indicator):
    def run():
        COVERAGE[indicator]()

    def setup():
        return (), {}

    return run, setup


@pytest.mark.parametrize('candidate', ['talib', 'volas'])
@pytest.mark.parametrize('indicator', COVERAGE_IDS)
def test_coverage_after_append(benchmark, indicator, candidate):
    """volas cached append+fulfill vs TA-Lib full recompute after one appended bar."""
    if talib is None:
        pytest.skip('talib not installed')
    if candidate == 'talib':
        run, setup = _talib_coverage_after_append(indicator)
    else:
        try:
            VolasDataFrame({**{c: ARR[c][:-1] for c in COLUMNS}, 'periods': PERIODS[:-1]})[indicator]
        except Exception:
            pytest.skip(f'volas cannot express {indicator}')
        run, setup = _volas_coverage_after_append(indicator)
    benchmark.pedantic(run, setup=setup, rounds=APPEND_ROUNDS, iterations=1, warmup_rounds=10)


# --- section 4: core DataFrame API (the data-handling flows, not indicators) -
#
# The plumbing a live system runs around every indicator call — frame
# construction, column access, row slicing, boolean masking, column assignment, a
# single-cell write, copy — timed volas vs pandas / polars. These are the core APIs whose overhead
# the user wants tracked alongside the kernels.

_API_THRESH = float(_CSV['close'].median())
_API_CELL = (len(_CSV) // 2, COLUMNS.index('volume'))  # a middle cell: `setcell` writes it



def _api_registry():
    """candidate -> {op: thunk}. `construct` rebuilds each call; the rest run over
    a prebuilt per-candidate frame; `setitem` overwrites a scratch column and
    `setcell` one cell (so both stay idempotent under repeated timing)."""

    def cols():
        return {c: ARR[c] for c in COLUMNS}

    reg = {
        'pandas': (lambda pdf: {
            'construct': lambda: pd.DataFrame(cols()),
            'getcol': lambda: pdf['close'],
            'slice': lambda: pdf[100:1900],
            'mask': lambda: pdf[pdf['close'] > _API_THRESH],
            'setitem': lambda: pdf.__setitem__('scratch', ARR['close']),
            'setcell': lambda: pdf.iat.__setitem__(_API_CELL, 1.5),
            'copy': lambda: pdf.copy(),
        })(pd.DataFrame(cols())),
        'volas': (lambda vdf: {
            'construct': lambda: VolasDataFrame(cols()),
            'getcol': lambda: vdf['close'],
            'slice': lambda: vdf[100:1900],
            'mask': lambda: vdf[vdf['close'] > _API_THRESH],
            'setitem': lambda: vdf.__setitem__('scratch', ARR['close']),
            'setcell': lambda: vdf.iat.__setitem__(_API_CELL, 1.5),
            'copy': lambda: vdf.copy(),
        })(VolasDataFrame(cols())),
    }
    if pl is not None:
        ldf = pl.DataFrame(cols())
        reg['polars'] = {
            'construct': lambda: pl.DataFrame(cols()),
            'getcol': lambda: ldf['close'],
            'slice': lambda: ldf[100:1900],
            'mask': lambda: ldf.filter(pl.col('close') > _API_THRESH),
            # polars frames are immutable; the idiomatic "add a column" is with_columns
            # (and there is no in-place cell write: no `setcell`).
            'setitem': lambda: ldf.with_columns(pl.Series('scratch', ARR['close'])),
            'copy': lambda: ldf.clone(),
        }
    return reg


API_REG = _api_registry()
for _cand, _ops in bench_long.ops().items():  # `tails` / `middle` over a long history
    API_REG[_cand].update(_ops)
API_OPS = ['construct', 'getcol', 'slice', 'mask', 'setitem', 'setcell', 'copy', *bench_long.OPERATIONS]
API_CANDIDATES = ['pandas', 'polars', 'volas']


@pytest.mark.parametrize('candidate', API_CANDIDATES)
# The op is exposed under the `indicator` param name so it shares the report grouping
# and the `--benchmark-group-by=param:indicator` console grouping with the other sections.
@pytest.mark.parametrize('indicator', API_OPS)
def test_api(benchmark, indicator, candidate):
    if candidate == 'polars' and pl is None:
        pytest.skip('polars not installed')
    fn = API_REG.get(candidate, {}).get(indicator)
    if fn is None:
        pytest.skip(f'{candidate} has no {indicator}')
    if indicator in bench_long.OPERATIONS:
        # A single call retains its result beyond the timer. Automatic loops
        # discard it inside the timer and calibrate against allocator cold starts.
        benchmark.pedantic(fn, rounds=APPEND_ROUNDS, iterations=1, warmup_rounds=10)
    else:
        benchmark(fn)


@pytest.mark.parametrize('candidate', ['volas'])
@pytest.mark.parametrize('indicator', ['equals', 'loc_step_desc', 'dropna', 'reset_index',
                                      'append_unlabelled:1', 'append_unlabelled:256',
                                      'append_range:1', 'append_range:256'])
def test_api_rows(benchmark, indicator, candidate):
    if indicator.startswith('append_'):
        kind, size = indicator.split(':')
        length = int(size)
        def blank(n):
            return VolasDataFrame({'unused': np.arange(n)}).drop(['unused'], axis=1)

        rows = blank(length) if kind == 'append_unlabelled' else blank(length + 1).tail(-1)
        target = VolasDataFrame({'unused': np.zeros(100_001)},
                               index=np.arange(-100_002, -1)).drop(['unused'], axis=1)
        benchmark.pedantic(
            lambda frame: frame.append(rows), setup=lambda: ((target.copy(),), {}),
            rounds=APPEND_ROUNDS,
        )
        return
    rng = np.random.default_rng(7)
    frame = VolasDataFrame({name: rng.normal(size=50_000) for name in COLUMNS})
    other = frame.copy()
    calls = {
        'equals': lambda: frame.equals(other),
        'loc_step_desc': lambda: frame.loc[::-2],
        'dropna': frame.dropna,
        'reset_index': frame.reset_index,
    }
    benchmark(calls[indicator])


@pytest.fixture(scope='module', params=[N, 1_000_000], ids=['api-length', 'million'])
def interop_registry(request):
    from .bench_interop import build
    return request.param, build(request.param, pl)


@pytest.mark.parametrize('candidate', API_CANDIDATES)
@pytest.mark.parametrize('indicator', INTEROP_OPS)
def test_api_interop(benchmark, indicator, candidate, interop_registry):
    length, registry = interop_registry
    fn = registry.get(candidate, {}).get(indicator)
    if fn is None:
        pytest.skip(f'{candidate} has no {indicator}')
    benchmark.extra_info['length'] = length
    benchmark(fn)


@pytest.mark.parametrize('candidate', ['volas'])
@pytest.mark.parametrize('entry', ['frame', 'series'])
@pytest.mark.parametrize(('target', 'source'), [
    ('float64', 'float64'),
    ('float64', 'datetime64[ns]'),
    ('datetime64[ns]', 'int64'),
    ('datetime64[ns]', 'datetime64[ns]'),
    ('object', 'float64'),
    ('object', 'datetime64[ns]'),
])
@pytest.mark.parametrize('missing', [False, True], ids=['complete', 'missing'])
@pytest.mark.parametrize('filled', [False, True], ids=['default', 'fill'])
def test_explicit_export(benchmark, candidate, entry, source, target, missing, filled):
    from .bench_explicit_export import LENGTH, build
    benchmark.extra_info['length'] = LENGTH
    benchmark(build(entry, source, target, missing, filled))
