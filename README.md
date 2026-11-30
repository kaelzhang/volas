[![ci](https://github.com/kaelzhang/volas/actions/workflows/ci.yml/badge.svg)](https://github.com/kaelzhang/volas/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/kaelzhang/volas/branch/main/graph/badge.svg)](https://codecov.io/gh/kaelzhang/volas)
[![PyPI version](https://img.shields.io/pypi/v/volas.svg)](https://pypi.org/project/volas/)
[![Python versions](https://img.shields.io/pypi/pyversions/volas.svg)](https://pypi.org/project/volas/)

# [![volas](https://raw.githubusercontent.com/kaelzhang/volas/main/docs/social.png)](https://github.com/kaelzhang/volas)

English | [简体中文](https://github.com/kaelzhang/volas/blob/main/README.zh-CN.md)

> High-performance, Rust-backed columnar kernel for stock / candlestick (OHLCV) time-series data.

**volas** is a Rust-backed, pandas-shaped `DataFrame` for live OHLCV pipelines: [**254** trading-indicators](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md), incremental O(lookback) refresh, and NumPy/Torch-ready output.

It is **not** a general-purpose pandas replacement. It is a narrow, fast DataFrame for candlestick / OHLCV workflows: append a new bar, keep indicator columns cached, and refresh only the stale tail.

**volas** is also a Rust [crate](https://github.com/kaelzhang/volas/blob/main/crates/volas/README.md).

Indexes are checked at construction and after row selection: datetime labels must
strictly increase and cannot contain NaT; integer and string labels must be unique.
`DataFrame::series(name)` and `series_at(position)` carry the frame's checked
shape into a Series. `series_rows(name, start, end)` extracts only the final,
clamped row extent, without first cloning the full index. `series_at` panics for
an invalid column position, like indexing `columns()`. Arbitrary independent
parts still use checked `Series::new`.

The Rust data model exposes checked constructors and read-only Column / Series
accessors; see the [Rust data-model guide](https://github.com/kaelzhang/volas/blob/main/crates/volas/README.md#the-data-model).

Rust writes validate the complete selection before publication: `Column::scatter`
checks positions and value counts, and `DataFrame::append` checks schema, values
and one index admission plan before committing. `OpenPeriod::push` uses that same
checked append. Reduced rows use `check_folded_row(...).land()`; raw append and
fold publication helpers are private. `Series::from_column` and
`DataFrame::from_columns` build checked positional indexes from the admitted shape.
NumPy and DLPack exports dispatch the storage type once inside the Column owner.
Composed live folds use opaque `FoldLayout`, `AdmittedBars`, `TimedBar`
and `OpenBar` proofs: schema, positions and floating-fold infallibility are admitted once, a grid key is computed once,
and downstream folds consume the proof. Schema changes retire existing layouts;
independent checked write entries remain available. Scalar replacements consume
a zero-growth proof; Range continuation uses one checked constant-time step. DLPack tensors own shape and keepalive in the
same allocation. `Series::from_column` inherits the representable length
of physical column storage; arbitrary positional lengths remain checked. Source
caches enter as plain values when those columns belong to the target data.
`DataFrame::set_computed_column` installs values and computed identity together.
`FoldLayout::admit_cached` selects and admits a cached schema once;
`AdmittedBar::prepare_append_cached` and `prepare_checkpoint` return plans holding
exclusive destination borrows through commit. Column storage and bitmap growth
are prepared before labels, replacement values or cache cursors are published.
Reduction admissions retain an immutable positions slice or an owned range.
`RowGroups::new` and `RowGroups::from_offsets` validate group counts, nonempty
groups and every position once; their immutable proof can reduce any column of
the admitted height via `reduce` or `reduce_with_spare`. Arbitrary iterators
cannot supply either admission proof.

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
- Incremental refresh after `append`: **O(lookback)**, not O(n) — also while earlier
  Series or Arrow / DLPack exports of the frame are still held
  ([snapshot contract](https://github.com/kaelzhang/volas/blob/main/docs/interop.md#arrow--dlpack-interop-zero-copy))
- Rust kernels, no pandas runtime dependency
- pandas-shaped indexing: `.loc` / `.iloc` / `.at` / `read_csv` / `to_numpy`
- NumPy / Torch-ready output

```sh
pip install volas
```

On our reproducible benchmark suite, **volas** is faster than pandas, polars, stock-pandas and TA-Lib on most live-update indicator workloads.

## Why volas

- **pandas-shaped API.** The same `.loc` / `.iloc` / `.at`, `read_csv`,
  `to_numpy` and resampling — for OHLCV workflows, change the import and keep
  your code. It is **not** a general-purpose pandas replacement. (See
  [what's not covered](https://github.com/kaelzhang/volas/blob/main/PANDAS-DIFFERENCES.md#index-limitations))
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

## Table of Content

The reference sections live in focused guides under [`docs/`](https://github.com/kaelzhang/volas/blob/main/docs/index.md); each
entry below links into its guide.

- [Installation](https://github.com/kaelzhang/volas#installation)
- [Quick start](https://github.com/kaelzhang/volas#quick-start)
- [Usage](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#usage)
- [Bounded rolling window](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#bounded-rolling-window)
- [Copying and pickling](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#copying-and-pickling)
- [Top-level functions (`read_csv`, `to_datetime`, …)](https://github.com/kaelzhang/volas/blob/main/docs/functions.md)
- [Cumulation and DatetimeIndex](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md#cumulation-and-datetimeindex)
- [TimeFrame](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md#timeframe)
- [Syntax of directive](https://github.com/kaelzhang/volas/blob/main/docs/directives.md#syntax-of-directive)
- [Indexing & selection](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#indexing--selection)
- [Writing & assignment](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#writing--assignment)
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

Requires Python >= 3.11. Wheels are published for Linux (x86_64 / aarch64),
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

[Cumulation](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md) accepts empty datetime frames and applies the
requested aggregation rules. At the same time frame, an identical effective spec
copies the frame's data and open fine bars; a different spec raises. Window declarations
also accept raw columns (`max_lookback=['close']`, lookback zero). A physical data
column owns every equivalent directive spelling; schemas reject two labels for
one identity (for example, `ema:2` and `EMA:02`). Column projections preserve
labels and values and start a new computation series. See
[derived frames](https://github.com/kaelzhang/volas/blob/main/docs/dataframe-api.md#derived-frames). NumPy bool masks on either
indexing axis respect positive and negative strides.

Arrow imports borrow matching buffers by default (`copy=False`). Arrow data is
immutable: the producer and every alias must never write borrowed memory while
imported objects or views survive. `copy=True` takes an owned snapshot; conversion
layouts still copy. For example:

<!-- doc-example: setup
import pyarrow as pa
pa_array = pa.array([1.0, 2.0, 3.0])
-->
```py
Series.from_arrow(pa_array, name='close')              # borrows matching buffers
Series.from_arrow(pa_array, name='close', copy=True)   # owned snapshot
```

Direct NumPy imports copy. See the
[interop contract](https://github.com/kaelzhang/volas/blob/main/docs/interop.md#arrow--dlpack-interop-zero-copy).


Python selection preserves boolean Series labels and NumPy masked-array validity.
Equality compares labels and rejects naive / aware datetime pairs. Constructor
`columns=` shares directive projection with `df[[...]]`; explicit NumPy `na_value`
fills use the requested dtype, with each source column retaining its time unit
and native representation until the common target is resolved. See [selection](https://github.com/kaelzhang/volas/blob/main/docs/pandas-compatibility.md#indexing--selection)
and [interop](https://github.com/kaelzhang/volas/blob/main/docs/interop.md).

## Built-in Indicators

The complete directive reference lives in [INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md). It
covers Volas-exclusive indicators, built-in statistical commands, and
TA-Lib-compatible directives.

Rust callers obtain a validated, opaque `volas_directive::Ast` through `parse` or
`bind_frame`. Inspect it through `node()` and `continuation()`; command arguments
expose read-only `values()`, `spec()`, and `bare()` accessors. Execution, lookback,
and continuation APIs accept `&Ast`. The binder prepares the continuation plan
once, including any stateful subtrees and their hidden input columns. `stringify`
accepts `&Ast` or a lenient `&Form` using the same canonical renderer.

Rust `compute::window` helpers return typed `WindowError` results for invalid
window, decay, quantile, rank, or input-shape parameters; see the
[compute crate guide](https://github.com/kaelzhang/volas/blob/main/crates/volas-compute/README.md). `time::Agg::reduce` rejects
empty or out-of-range selections. `time::aggregate_period` requires non-empty,
strictly increasing, NaT-free datetime bars within one period; consecutive raw
re-sends enter through `time::RawFineInput` before checked frame construction.
Low-level grouped reductions first construct immutable `RowGroups`, bound to
the source height, then reuse `reduce` / `reduce_with_spare` across its columns.
Dense selections reuse finite-input facts; sparse selections inspect only their
selected values.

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

Raw missing-placeholder growth is internal to admitted frame writes; public column extension uses `Column::append` with a typed missing column.
