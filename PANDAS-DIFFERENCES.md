# volas vs pandas — the type system

volas uses pandas-style `DataFrame` and `Series` methods and indexing with its
own type system.

1. [Why volas's type system is built this way](pandas-differences/construction-and-dtypes.md#1-why-volass-type-system-is-built-this-way)
2. [Where pandas's type system breaks today](pandas-differences/pandas-type-system.md#2-where-pandass-type-system-breaks-today)
3. [The differences in practice — examples and gotchas](#3-the-differences-in-practice)
4. [When to use pandas instead](#4-when-to-use-pandas-instead)

## At a glance

| | pandas | volas |
|---|---|---|
| An `int` column gains one missing value | silently becomes `float64` | stays `int64`, the cell is `volas.NA` |
| Integer precision past 2⁵³ after a missing | lost (`float64`) | exact (dtype never changes) |
| A mixed-type row (`iterrows`) | an `object` Series | a typed `Row` record (each cell keeps its column dtype) |
| `Series([...]).unique()` | `ndarray` (nullable int → `float64`+`NaN`) | a `Series` (keeps dtype + `volas.NA`) |
| A numeric op on a `str` column | mixed: `sum` concatenates, `mean` raises, … | always raises (a `str` is not numeric) |
| `x > y` where `x` is missing | three-valued `<NA>` (nullable) or `False` (numpy) | `False`, a non-nullable bool mask |
| Catch-all `object` dtype | yes (and it is everywhere) | **never** — no `object` dtype exists |
| Missing → dtype change | implicit and silent | never internal; only at an explicit export boundary |
| Datetime storage | `datetime64[ns]` (`i64`) | `i64` UTC epoch-ns (never funneled through `f64`) |
| `df[name]` for a name that is no column | `KeyError` | a directive is tried: neither a column nor a built-in command raises `DirectiveValueError` (a `ValueError`) |
| Cached negated comparison directive, e.g. `-(ema:3 > ema:5)` | no directive cache | nullable `int64` in both the first result and refresh after append |
| Relative Vigor Index | no built-in indicator | batch calculation and append recover the ratio when cancellation rounds either mean to zero. Its signal recovers representable averages after an internal ratio overflows. [Relative Vigor Index](docs/indicators-volas.md#user-content-indicator-relative_vigor) |
| BETA and Coppock | no built-in indicators | recover representable outputs after overflowing internal returns. BETA also recovers small cross moments exposed by cancellation. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| Keltner rails | no built-in indicators | form the rails from the active EMA and ATR, then round to float64. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| Stochastic momentum, TSI, TRIX, Mass Index, Keltner width, recursive PPO and NATR | no built-in indicators | keep recurrence terms in binary units through long decays so representable ratios survive. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| ALMA, SWMA, T3, ADOSC, KDJ, RSI, CMO, PPO, BIAS, NVI and PVI | no built-in indicators | preserve representable weighted values, percentages and volume-index growth across extreme input scales. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| KST and CHOP | no built-in indicators | preserve representable results when a rate of change exceeds float64 before averaging or when CHOP's quotient leaves the normal range before taking its logarithm. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| Linear `interpolate()` with a trailing gap | fills the gap with the last value | keeps the gap missing on Series and DataFrame. Chain `.ffill()` for pandas' default trailing fill |
| `Series[int]` on an integer index | reads or writes by label | reads or writes by position. Use `s.loc[k]` for a label |
| A `timedelta64` array as a column | a `timedelta64[ns]` column | raises `TypeError` — there is no timedelta dtype |

In volas, Series `&`, `|` and `^` require an explicit cast when mixing booleans
and integers. A Python `int` scalar uses the Series' integer width and raises
`OverflowError` if it is out of range. See
[Series bitwise operators](docs/series-api.md#bitwise-operators).

---

## 3. The differences in practice

Each subsection below is a behaviour volas deliberately changed, with the pandas
contrast and the gotcha to keep in mind. These are the same divergences summarised in
the pandas-compatible API guide's [Known pandas divergences](docs/pandas-compatibility.md#known-pandas-divergences-the-volasna-model).

Choose a guide below for the behavior you need to check.

- [Construction and dtypes](pandas-differences/construction-and-dtypes.md) covers missing values, return types, dtype conversions and integer arguments.
- [Indexing and assignment](pandas-differences/indexing-and-assignment.md) covers labels, selections, append, retention and writes to cached directives.
- [Time and time zones](pandas-differences/time-and-time-zones.md) covers datetime storage, time zones, comparisons and rounding.
- [I/O and rendering](pandas-differences/io-and-rendering.md) covers NumPy and pandas exports, missing-value representation and preallocated output.
- [Operators and aggregation](pandas-differences/operators-and-aggregation.md) covers comparisons, bitwise operators, reductions, windows and numeric precision.
- [Indicators and cumulation](pandas-differences/indicators-and-cumulation.md) covers percentage change, resampling across DST and missing inputs.

---

## 4. When to use pandas instead

volas targets the single-level, OHLCV-shaped, dtype-honest frame that candlestick /
market data uses, and it is intentionally narrow. Reach for pandas when your workflow
genuinely needs what volas leaves out:

- hierarchical (`MultiIndex`) rows or columns;
- float / categorical / interval / period / timedelta / `object` indexes, or
  duplicate index labels;
- index algebra — reindexing, union / intersection, automatic alignment-on-label;
- the long tail of general-purpose analytics APIs (pivot, melt, groupby-apply,
  rolling-apply with arbitrary Python, etc.) that are out of volas's scope.

For everything on the numeric / trading hot path, volas's promise is the one pandas
cannot make: **the dtype you see is the dtype you get, missing values are lossless,
and anything lossy is an exception — never a silent wrong number.**
