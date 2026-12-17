[![ci](https://github.com/kaelzhang/volas/actions/workflows/ci.yml/badge.svg)](https://github.com/kaelzhang/volas/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/kaelzhang/volas/branch/main/graph/badge.svg)](https://codecov.io/gh/kaelzhang/volas)
[![PyPI version](https://img.shields.io/pypi/v/volas.svg)](https://pypi.org/project/volas/)
[![Python versions](https://img.shields.io/pypi/pyversions/volas.svg)](https://pypi.org/project/volas/)

# [![volas](https://raw.githubusercontent.com/kaelzhang/volas/main/docs/social.png)](https://github.com/kaelzhang/volas)

English | [简体中文](https://github.com/kaelzhang/volas/blob/main/README.zh-CN.md)

> High-performance, Rust-backed columnar kernel for stock / candlestick (OHLCV) time-series data.

**volas** is a Rust-backed, pandas-shaped `DataFrame` for live OHLCV pipelines: [**254** trading-indicators](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md), incremental O(lookback) refresh, and NumPy/Torch-ready output.

It is **not** a general-purpose pandas replacement. It is a narrow, fast DataFrame for candlestick / OHLCV workflows: append a new bar, keep indicator columns cached, and refresh only the stale tail.

A rejected multi-bar append or a same-period append that raises `MemoryError` leaves the `time_frame` frame and its open period unchanged. [Live cumulation](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md#live-cumulation-api)

**volas** is also a Rust [crate](https://github.com/kaelzhang/volas/blob/main/crates/volas/README.md). Its guide covers the data model, checked writes, the directive engine, generic rolling and EWM windows, memory budgets, CSV I/O, and time-frame cumulation. See the [Rust indicator rules](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#rust-indicator-continuations) for directive validation and carried-state semantics, and the [migration guide](https://github.com/kaelzhang/volas/blob/main/docs/migration-3-to-4.md#rust-api-and-carried-state) for 3.x-to-4.x changes.

<!-- doc-example: setup
bars = DataFrame({name: df[name].to_numpy() for name in df.columns})
bars.to_csv("aapl_1m.csv", index=False)
new_bar = DataFrame({"open": [101.0], "high": [101.6], "low": [100.7], "close": [101.2], "volume": [1500.0]})
-->
```python
from volas import read_csv

df = read_csv("aapl_1m.csv")

# Cache indicator directives as DataFrame columns.
df["rsi:14"]
df[["macd", "macd.signal", "atr:14"]]

# In a live loop:
df.append(new_bar)     # one-row OHLCV frame
df["rsi:14"]           # refreshes only the affected tail, O(lookback)
df.fulfill()           # refreshes every other cached indicator before a bulk read
features = df.to_numpy()
```

- **254** built-in indicators and TA-Lib-compatible directives
- Command and sub-command names use ASCII case-insensitive spelling. Frames with cached directives require `origin + height <= 2**53`. [Directive syntax and refresh](https://github.com/kaelzhang/volas/blob/main/docs/directives.md)
- Negated comparison directives keep their nullable `int64` dtype after an append. [Directive syntax and refresh](https://github.com/kaelzhang/volas/blob/main/docs/directives.md)
- `change` subtracts prices before dividing to retain small changes. EMV retains subnormal midpoint differences through box division. [Indicator arithmetic](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md)
- Extreme finite inputs keep representable channel midpoints, weighted prices, money-flow ratios, ATR-based widths, and directional and range-based indicators. EFI, EMV, ASI, WAD, Acceleration Bands, SAR and SAREXT recover representable results after oversized intermediate terms. EMV also preserves subnormal volume scaling, and Keltner width can use a finite multiplier whose doubling would overflow. WVAD and the AD close-location indicators retain subnormal price differences ([indicator arithmetic](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)).
- Candlestick patterns preserve their signals when finite prices overflow an intermediate body, shadow, or range.
- Whole-column variance and covariance recover representable results when intermediate moments leave the float range. Covariance retains small cross products when much larger terms cancel. [Centred moments](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#centred-moments)
- Weighted prices and money-flow ratios recover when products underflow. Window sums and means, WMA (including MA and MAVP type 2), Bollinger means, linear-regression directives, CORREL, BETA and window skewness retain small terms when recovering from intermediate overflow. CMF, Relative Vigor, SWMA and DKX also recover small terms exposed by cancellation. WVAD retains the exponent of an underflowing quotient until it applies volume. Centred moments, window covariance, and exponentially weighted dispersion retain representable results at extreme scales. Window and whole-column correlations recover underflowed cross products even when both variances are normal. Exponentially weighted sums recover when decay or cancellation brings an overflowing subtotal back into range, and exponentially weighted moments retain the contribution of very small new weights. [Indicator input and arithmetic rules](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md)
- BOP, CHOP, MIKE and BBI preserve subnormal price contributions. CHOP can take the logarithm of a quotient outside float64 range, and KST averages oversized rates of change before rounding. VR, Vortex, BRAR and Relative Vigor recover ratios when just one side rounds to zero. Bollinger bands, ULTOSC, ALMA and multiplied standard deviations recover representable values at extreme scales. [Indicator arithmetic](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)
- BETA recovers representable slopes from overflowing returns or cancellation in the cross moment. KST and Coppock recover representable results from overflowing rates of change. The Relative Vigor signal does the same for overflowing internal ratios. [Indicator arithmetic](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)
- Linear-regression directives project from exact window sums and use wide recovery when needed. CORREL retains ordinary rounding when lossless power-of-two scaling resolves the result. Wide CORREL recovery uses the common variance directly for equal variances. [Centred moments](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#centred-moments)
- ALMA retains relative weights at extreme sigma values and individual Gaussian weight contributions through multiplication, and SWMA, T3, ADOSC and KDJ preserve subnormal weighted values. RSI and CMO keep their gain/loss ratios through tiny seeds and long flat runs. PPO and BIAS recover representable percentages after an overflowing difference, and NVI and PVI retain growth after steep price drops. [Indicator arithmetic](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)
- RSI, CMO, Connors RSI, StochRSI, TSI, SMI, Relative Vigor, BRAR and beta recover representable results from overflowing differences between finite prices. BRAR preserves subnormal remainders after cancellation. TSI and Mass Index start both EMA stages after the leading NaN warm-up even when a price difference overflows. RSI, IMI, ±DI and ULTOSC retain tiny percentages. AD close-location flows and EMA seeds retain small terms exposed by cancellation. Connors RSI preserves the ordering of extreme returns, and period-one EMA and EFI follow the current observation.
- ATR retains its decaying value through long flat runs. Keltner uses its active EMA and ATR to form each rail before rounding. Supertrend reads the active ATR when forming its trailing bands. Stochastic momentum, TSI, TRIX, Mass Index, Keltner width, recursive PPO and NATR retain representable ratios through long decays. [Indicator arithmetic](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)
- Incremental refresh after `append`: **O(lookback)**, not O(n) — also while earlier
  Series or Arrow / DLPack exports of the frame are still held
  ([snapshot contract](https://github.com/kaelzhang/volas/blob/main/docs/interop.md#arrow--dlpack-interop-zero-copy)). `df.fulfill()` publishes all stale columns together.
- Bounded frames retain the rows that declared chains need for exact continuation after batch appends. `ready` requires recoverable history for every declaration and reads each declaration's recorded first value, never depending on when you read the column. [Bounded rolling window](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#bounded-rolling-window)
- Rust kernels, no pandas runtime dependency
- pandas-shaped indexing: `.loc` / `.iloc` / `.at` / `read_csv` / `to_numpy`
  - `read_csv` reserves original headers when suffixing duplicates, so `a,a,a.1` reads as `a,a.2,a.1`. An index selected from a blank CSV header stays unnamed.
  - A missing `index_col` raises `KeyError`, including in files with only a header.
- NumPy / Torch-ready output

```sh
pip install volas
```

On our reproducible benchmark suite, **volas** is faster than pandas, polars, stock-pandas and TA-Lib on most live-update indicator workloads.

## Why volas

- **pandas-shaped API.** The same `.loc` / `.iloc` / `.at`, `read_csv`,
  `to_numpy` and resampling — for OHLCV workflows, change the import and keep
  your code. It is **not** a general-purpose pandas replacement. (See
  [what's not covered](https://github.com/kaelzhang/volas/blob/main/pandas-differences/indexing-and-assignment.md#index-limitations))
- **Fast on live OHLCV indicator workloads**, with reproducible benchmarks —
  see the always-current [live benchmark report](https://volas.ost.ai).
  - On the current published report, volas beats TA-Lib on **139 / 157**
    covered indicators by the default ratio — reproducible via `make benchmark`.
  - On incremental update (each new bar), volas is the fastest of **every**
    library across **all** indicators — **~5×** faster than TA-Lib, and up to
    **~360×** faster than pandas.
- **Built for the live tick.** A new bar touches only the affected tail
  (`O(lookback)`, not `O(n)`); indicators refresh in microseconds, never a full
  recompute.
- **Rust inside, NumPy / Torch out.** Compiled kernels — hot paths tuned down to the
  **assembly-instruction level** — zero pandas at runtime; `to_numpy()` feeds NumPy and
  `torch.Tensor` pipelines.

![How volas refreshes only the stale tail after append](https://volas.ost.ai/animated_gif/after-append-indicator-en.gif)

### Why I built volas

I've spent years building quantitative trading-signal systems, and for most of
that time `pandas` was just the tax I paid to get any work done. Loading a single
CSV of a few hundred thousand candlesticks, computing a handful of indicators,
cleaning them up, normalizing — that one data-processing pass routinely took 10
to 20 minutes before any real research could even begin.

Backtesting made it worse. To honestly simulate live trading you feed history in
one bar at a time — usually fine-grained bars, say 1-minute candles — appending
each new bar to the `DataFrame` and recomputing every indicator across the whole
frame again, bar after bar, to mimic the OHLCV stream a live system actually sees.
So much of that was pure waste — the same columns rebuilt from scratch on every
step — and across a few years of 1-minute data that redundant work alone could
drag a single backtest out by **hours**. Every idea I wanted to try, every parameter
I wanted to sweep, paid that tax again. **The tooling, not the thinking, was setting
the pace of my research.**

So I stopped patching around it and rebuilt the whole data layer from the ground
up, `pandas` thrown out entirely. The bet paid off: the data-processing pass that
used to take 10–20 minutes now finishes in seconds, and the per-bar recomputation
that used to drag those runs out collapsed to near nothing. A backtest still has
real work to do — strategy logic, fills, accounting — but the data layer stopped
being the thing I sit and wait on. **volas** is that layer: hundreds of times
faster where it counts, and finally fast enough to get out of the way.

### When to reach for volas

volas is **not** a general-purpose pandas replacement — for plain dataframe
analysis, keep pandas or polars. It is a narrow, fast DataFrame for the case
where a **new OHLCV bar arrives and indicators must refresh now**:

| | pandas | polars | TA-Lib | volas |
| --- | :---: | :---: | :---: | :---: |
| pandas-shaped indexing (`.loc` / `.iloc` / `.at`) | ✅ | ❌ | ❌ | ✅ |
| OHLCV-native indicator directives (`df['rsi:14']`) | ❌ | ❌ | ✅ | ✅ |
| Indicator cache owned by the frame | ❌ | ❌ | ❌ | ✅ |
| Incremental `O(lookback)` refresh on a new bar | ❌ | ❌ | ❌ | ✅ |
| Rust-backed kernels, no pandas at runtime | ❌ | ✅ | C | ✅ |
| NumPy / Torch export | ✅ | ✅ | arrays | ✅ |

Directive evaluation and replay raise `MemoryError` when their required buffers cannot be reserved.

## Table of Content

The reference sections live in focused guides under [`docs/`](https://github.com/kaelzhang/volas/blob/main/docs/index.md); each
entry below links into its guide.

- [Installation](https://github.com/kaelzhang/volas#installation)
- [Quick start](https://github.com/kaelzhang/volas#quick-start)
- [Usage](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#usage)
- [Bounded rolling window](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#bounded-rolling-window)
- [Copying and pickling](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#copying-and-pickling)
- [Top-level functions (`read_csv`, `to_datetime`, `tz_database`, …)](https://github.com/kaelzhang/volas/blob/main/docs/functions.md)
- [Cumulation and DatetimeIndex](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md#cumulation-and-datetimeindex)
- [TimeFrame](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md#timeframe)
- [Syntax of directive](https://github.com/kaelzhang/volas/blob/main/docs/directives.md#syntax-of-directive)
- [Recursive MAVP checkpoints and refresh cost](https://github.com/kaelzhang/volas/blob/main/docs/directives.md#refresh-cost)
- [Indexing & selection](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#indexing--selection)
- [Derived frames](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#derived-frames) explains column projections and how `drop(axis=1)` keeps a cached directive as plain data when it removes one of its inputs.
- [Writing & assignment, including cached directive overrides](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#writing--assignment)
- [Timezones](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md#timezones)
- [Reproducible timezone deployment](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md#reproducible-timezone-deployment)
- [Missing values (`volas.NA`)](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#missing-values-volasna)
- [pandas interop](https://github.com/kaelzhang/volas/blob/main/docs/interop.md#pandas-interop)
  - [Datetime columns are UTC instants](https://github.com/kaelzhang/volas/blob/main/docs/interop.md#datetime-columns-are-utc-instants)
- [Arrow & DLPack interop (zero-copy)](https://github.com/kaelzhang/volas/blob/main/docs/interop.md#arrow--dlpack-interop-zero-copy)
- [Error handling](https://github.com/kaelzhang/volas/blob/main/docs/directives.md#error-handling)
- [Built-in Indicators](https://github.com/kaelzhang/volas#built-in-indicators)
- [License](https://github.com/kaelzhang/volas#license)
- [For Developers](https://github.com/kaelzhang/volas#for-developers)

## Installation

```sh
pip install volas
```

Upgrading from volas 3? See the [volas 4 migration guide](https://github.com/kaelzhang/volas/blob/main/docs/migration-3-to-4.md).

Requires CPython 3.11 through 3.15. Wheels are published for Linux (x86_64 / aarch64),
macOS (x86_64 / arm64) and Windows (x86_64). For a local build from source, see
[For Developers](https://github.com/kaelzhang/volas#for-developers).

Verify the install in 30 seconds, then see the [`examples/`](https://github.com/kaelzhang/volas/tree/main/examples) — each
is self-contained and prints an `OK:` line:

[![Try the quickstart in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaelzhang/volas/blob/main/examples/notebooks/volas_quickstart.ipynb)
[![Open notebook in GitHub Codespaces](https://img.shields.io/badge/Codespaces-Open%20notebook-181717?logo=githubcodespaces&logoColor=white)](https://codespaces.new/kaelzhang/volas)

```sh
pip install volas
python examples/00_install_check.py
python examples/03_live_ohlcv_append.py   # append a bar, refresh only the stale tail
```

More docs: [TA-Lib migration](https://github.com/kaelzhang/volas/blob/main/docs/migration-talib.md),
[pandas migration](https://github.com/kaelzhang/volas/blob/main/docs/migration-pandas.md),
[directive cheat sheet](https://github.com/kaelzhang/volas/blob/main/docs/directive-cheatsheet.md), and
[when not to use volas](https://github.com/kaelzhang/volas/blob/main/docs/when-not-to-use.md).

## Quick start

```py
from volas import DataFrame

df = DataFrame({
    'open':   [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    'high':   [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
    'low':    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    'close':  [3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    'volume': [100, 200, 300, 400, 500, 600],
})

# A plain column -> Series
df['close']
# 0    3.0
# 1    4.0
# 2    5.0
# 3    6.0
# 4    7.0
# 5    8.0
# Name: close, dtype: float64

# An indicator directive -> Series (2-period SMA of `close`)
df['ma:2']
# 0   <NA>
# 1    3.5
# 2    4.5
# 3    5.5
# 4    6.5
# 5    7.5
# Name: ma:2, dtype: float64

# A boolean directive -> bool Series, usable as a row mask
bullish = df['close > open']
df[bullish]                      # DataFrame of the rows where close > open

# Several directives at once -> DataFrame
df[['ma:2', 'ma:3', 'close > open']]

# Export to NumPy (and, zero-copy, to Arrow / DLPack — see the interop section)
df['close'].to_numpy()           # 1-D ndarray
df.to_numpy()                    # 2-D ndarray (rows x columns)
```

`np.asarray(df, dtype=...)` follows the same dtype and missing-value rules as
`df.to_numpy()`. The NumPy export allocates, so `copy=False` raises `ValueError`.
A bare export of nullable int or bool raises `DTypeError` (a `TypeError`). An ordinary float
array merges NA and valid NaN. `to_masked_array()` preserves the two states.
[Import and export rules](https://github.com/kaelzhang/volas/blob/main/docs/interop.md#na-and-nan-at-import-and-export)
Homogeneous non-string matrices keep their native dtype, and mixed columns export as
`object` (an empty frame exports as `float64`). An explicit float export (`float64`, `float32`, `float16`) accepts an integer or
datetime value only if the target holds it exactly: every integer within `±2**53`
(`float64`), `±2**24` (`float32`), or `±2**11` (`float16`) is exact; within the
target's finite range, values needing more than 53 / 24 / 11 significant bits
raise `PrecisionLossError` (a `ValueError`) unless the target holds them exactly
(for example, `2**60` fits `float64`, while `2**53 + 1` raises), whereas an
integer exceeding the `float16` finite range (`±65504`) or a finite float past
the `float32` or `float16` range raises `OutOfBoundsError` (an `OverflowError`);
in-range floats round to the nearest representable value. Use `dtype='int64'` or
`dtype='object'` to keep large integers exact.

Floating-point `sum` and `cumsum` round exact totals to the result dtype.
`prod` and `cumprod` retain the binary exponent across overflowing or
underflowing prefixes. [Series API](https://github.com/kaelzhang/volas/blob/main/docs/series-api.md#floating-point-sums-and-products)

Use `df.fill_into(out, columns=names)` to write native column values into a
preallocated float32 or float64 array, with no temporary storage that grows
with the frame's rows or columns. With exact labels in a built-in list or tuple,
the only export allocation registers the writable NumPy borrow. Equivalent
directive spellings can allocate during parsing, and other supported sequences
are snapshotted once. Every integer or datetime epoch nanosecond count within
`±2**53` (`float64`) or `±2**24` (`float32`) is exact; outside that range, a value
raises `PrecisionLossError` (a `ValueError`) unless the destination holds it exactly,
before `fill_into` writes any cell. A finite float written to `float32` rounds to the
nearest representable value, or raises `OutOfBoundsError` (an `OverflowError`) if it
exceeds the `float32` range. See the [DataFrame API](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#fill_intoout-columnsnone--write-into-a-preallocated-array).

[Cumulation](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md) accepts empty datetime frames and applies the
requested aggregation rules. At the same time frame, an identical effective spec
copies the frame's data and open fine bars; a different spec raises. Cumulation
and live rollovers raise `MemoryError` when their buffers cannot be reserved.
Window declarations
also accept raw columns (`max_lookback=['close']`, lookback zero). A physical data
column owns every equivalent directive spelling; schemas reject two labels for
one identity (for example, `ema:2` and `EMA:02`). Column projections preserve
labels and values and start a new computation series. See
[derived frames](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#derived-frames). NumPy bool masks on either
indexing axis respect positive and negative strides.
DatetimeIndex partial-date selections raise `OverflowError` if either period
endpoint is outside the nanosecond range. A slice bound in a skipped or
repeated local hour reports the DST reason. See [date label slicing](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#indexing--selection).
`to_datetime` accepts 32- and 64-bit numeric epochs and explicit formats with
omitted calendar fields, fractions with omitted seconds, or signed epoch seconds. See [datetime conversion](https://github.com/kaelzhang/volas/blob/main/docs/functions.md#to_datetimeobj-unitns-formatnone--errorsraise-nan_to_nanone---series).
Zero-column frames retain their row count. Range-based slicing keeps labels implicit,
and operations that require row storage raise `MemoryError` if it cannot be reserved.
A length an input declares without memory behind it — a `range`, a zero-stride NumPy
array, a class's `__len__`, a pickle state — is never reserved on trust: storage past
the host's physical memory raises `MemoryError` naming its bytes before anything is
allocated. This holds for what Python or NumPy would expand on volas's behalf too (a
sequence listed as cells, an `object` array's values, a masked array's mask), and a
string is charged with the text it holds.

Volas uses pickle state version 9. Load pickles from trusted sources because
Python executes the pickle protocol before Volas validates its state.
[Copying and pickling](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#copying-and-pickling)

Arrow imports borrow matching buffers by default (`copy=False`) when they can
borrow the input as one chunk. Multi-batch tables and layouts that require
conversion are copied. Keep borrowed Arrow data and all its aliases immutable
while imported objects or views survive. Use `copy=True` for an owned snapshot.
An import that would materialize more than `max_bytes` (at most, and by default, the
host's physical memory) raises `ValueError` before it allocates.
Arrow exports share repacked bitmaps for aliased columns and raise `MemoryError`
if the export's new storage exceeds the host's physical memory.

<!-- doc-example: setup
import pyarrow as pa
pa_array = pa.array([1.0, 2.0, 3.0])
-->
```py
Series.from_arrow(pa_array, name='close')              # borrows matching buffers
Series.from_arrow(pa_array, name='close', copy=True)   # owned snapshot
Series.from_arrow(pa.chunked_array([pa_array]))       # accepts a pyarrow.ChunkedArray
Series.from_arrow(pa_array, max_bytes=1 << 30)          # materialize at most 1 GiB
```

Arrow arrays passed as values in a constructor dict are copied into columns.
Direct NumPy imports copy. Each NumPy array that supplies a single column must
be one-dimensional. See the
[interop contract](https://github.com/kaelzhang/volas/blob/main/docs/interop.md#arrow--dlpack-interop-zero-copy).


Python selection preserves boolean Series labels and NumPy masked-array validity.
Whole-column assignment broadcasts a zero-dimensional NumPy masked array with
its dtype and mask intact. Masked cells and arithmetic operands are missing
values. A masked scalar supplies a missing cell in an admitted comparison. It raises
when used as a position or timestamp, or wherever its kind has no volas dtype (complex,
`timedelta64`, byte strings or void), as an unmasked one does.
With integer operands, Series floor division (`//`) keeps the integer supertype
unless a present dividend has a present zero divisor. That pair promotes the
result to `float64`. A missing dividend paired with zero stays missing.
Floating-point floor division follows NumPy at rounded integer boundaries, for
example `1.0 // 0.1` yields `9.0`.
Integer counts, sizes and axes use Python's `__index__` protocol. Python and NumPy
bools and masked NumPy scalars raise `TypeError`. [Integer arguments](https://github.com/kaelzhang/volas/blob/main/pandas-differences/construction-and-dtypes.md#integer-arguments)
An empty time-frame frame needs indexed rows via `append`. A first column that
populates a range-indexed windowed frame compacts its history immediately.
Datetime cells take datetime values or datetime text. Comparisons and writes
reject bare numbers for datetime cells. Cell operands reject `Decimal`, complex
values and durations before numeric conversion. [Numeric precision](https://github.com/kaelzhang/volas/blob/main/docs/pandas-numeric-precision.md#conversions-are-lossless-or-raise)
A naive `Timestamp` compares with NumPy datetime64 scalars and arrays by exact
instant, even beyond the datetime64[ns] storage range. A NaT scalar (`pd.NaT`,
`np.datetime64('NaT')`) is a datetime-typed missing value: it is missing on
datetime columns (and assigning NaT to a whole column or listing only NaT
infers a datetime column), while on non-datetime columns it raises `DTypeError`
(a `TypeError`) across cell writes, `append`, mixed lists, `fillna`, `where` /
`mask`, `replace`, `isin`, arithmetic, bitwise operations, and comparisons.
Datetime cell text accepts `NaT` without regard to case.
See [Series bitwise operators](https://github.com/kaelzhang/volas/blob/main/docs/series-api.md#bitwise-operators).
`isin` uses distinct keys for NA and valid NaN and treats bool as `0` or `1`.
[Missing values](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#missing-values-volasna)
For equality and hashing, a whole-microsecond aware `Timestamp` uses its UTC `datetime` equivalent. Both folds of an ambiguous local datetime compare unequal. [Timestamp comparison](https://github.com/kaelzhang/volas/blob/main/pandas-differences/time-and-time-zones.md#datetime-is-i64-utc-epoch-nanoseconds)
`Timestamp` rounds in its own timezone and raises `ValueError` for a skipped or
repeated local result. Datetime columns round in UTC. [Datetime rounding](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#datetime-rounding)
Equality compares labels and rejects naive / aware datetime pairs. Constructor
`columns=` shares directive projection with `df[[...]]`. If an `index=` callback
writes to the source, the constructor preserves those writes. [Constructor arguments](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#usage)

Series indexers support assignment and read the current Series after mutation. A
Series assigned through `.loc` or `.iloc` must have the same labels as the selected
rows, in order. Single-row selection yields a typed, read-only mapping.

Explicit NumPy `na_value` fills use the requested dtype, with each source column retaining its time unit
and native representation until the common target is resolved; temporal targets admit only matching
timestamp or duration `na_value` types scaled exactly (refusing `str`/`int` fills, `datetime` →
`timedelta64` exports, and `float`/`bool` → `datetime64`/`timedelta64` exports with `DTypeError`). See [selection](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#indexing--selection)
and [interop](https://github.com/kaelzhang/volas/blob/main/docs/interop.md).

Whole-column means retain small terms exposed by cancellation after a finite sum
overflows. Rolling, expanding and whole-column medians average the middle pair
when the count is even.
`DataFrame.describe()` includes bool columns as `0` and `1`.
EWM means and unbiased moments hold their last result across missing rows.
When `ignore_na=False`, the next observation uses the decayed weights even
if the weights alone fall below float64 range. Whole-column
correlation checks the scale of each side before forming its ratio, and quantiles
retain infinite endpoints. `clip` compares bool values as `0` and `1` and returns
float64 for bounds outside that pair. See [pandas compatibility](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#window-operations-rolling--expanding--ewm--compatibility-only).

Real parameters to `quantile`, `ewm` and `clip` use the stored scalar in a zero-dimensional NumPy array. Boolean `clip` bounds require boolean columns. [Scalar parameter rules](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#indexing--selection)

## Built-in Indicators

The complete directive reference lives in [INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md). It
covers Volas-exclusive indicators, built-in statistical commands, and
TA-Lib-compatible directives.

`relative_vigor` recovers ratios when either weighted mean cancels to zero during batch calculation or append. `iii` retains representable money flow when its intermediate quotient underflows. [Indicator arithmetic](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way)

Central statistics (including EWM moments) and the `dev` and `cci` directives retain the mean's residual when observations differ by as little as one float64 step. [Centred moments](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#centred-moments)

# Contributing & feedback

Issues, indicator requests, benchmark challenges, and PRs are welcome — see
[CONTRIBUTING.md](https://github.com/kaelzhang/volas/blob/main/CONTRIBUTING.md) and open an
[issue](https://github.com/kaelzhang/volas/issues/new/choose). The most useful feedback
is on the API surface and the [benchmark methodology](https://github.com/kaelzhang/volas/blob/main/docs/benchmark-faq.md).

If you build live OHLCV / technical-indicator pipelines in Python, star the repo
to follow new indicators, benchmark results, and releases.

# License

[MIT](https://github.com/kaelzhang/volas/blob/main/LICENSE)

# For Developers

Developer notes, local build commands, dependency groups, and benchmark report
guidance live in [DEVELOPMENT.md](https://github.com/kaelzhang/volas/blob/main/DEVELOPMENT.md).
