# volas documentation

volas is a Rust-backed, pandas-shaped DataFrame for stock OHLCV pipelines,
with 254 built-in indicators and incremental refresh after appending new bars.

Start with the [project README](https://github.com/kaelzhang/volas#readme) for
installation and the quickstart. Use these guides for the API reference, live
cumulation and time frames, interop, migration, indicator directives, benchmark
methodology, and supported pandas behavior.

| Goal | Read |
| --- | --- |
| Look up the `DataFrame` / `Series` / `Row` API and the top-level functions | [DataFrame API](dataframe-api.md), [Series API](series-api.md), [Top-level functions](functions.md) |
| Look up the exception taxonomy and `volas.errors` classes | [Errors](functions.md#errors) |
| See what building a frame refuses, and when | [How a frame admits its inputs](frame-input-admission.md) |
| Copy a frame, pickle it or send it to another process | [Copying and pickling](dataframe-api.md#copying-and-pickling) |
| Cumulate bars, stream a live time frame, handle timezones | [Cumulation, time frames and timezones](cumulation.md) |
| Write indicator directives and handle directive errors | [Directives](directives.md) |
| Index, write and work with missing values | [pandas-compatible API](pandas-compatibility.md) |
| Check exact arithmetic, rounding and dtype conversion | [Numeric precision and conversions](pandas-numeric-precision.md) |
| Choose import or export behavior for NA and NaN | [Interop](interop.md#na-and-nan-at-import-and-export), [中文](https://github.com/kaelzhang/volas/blob/main/docs/zh-CN/interop.md) |
| Check benchmark claims and methodology | [Benchmark FAQ](benchmark-faq.md) |
| Move TA-Lib calls into volas directives | [TA-Lib migration](migration-talib.md) |
| Move a pandas OHLCV pipeline into volas | [pandas migration](migration-pandas.md) |
| Upgrade code written for volas 3.0.4 | [Upgrading from 3.0.4 to 4.0.0](migration-3-to-4.md) |
| Find output names for multi-output indicators | [Directive cheat sheet](directive-cheatsheet.md) |
| See how indicators treat missing and infinite inputs, keep window sums exact and take variances | [Missing values and exact window sums](indicator-inputs.md) |
| Look up a Volas-exclusive indicator | [Volas-exclusive indicators](indicators-volas.md) |
| Look up a rolling statistics or candle-condition command | [Built-in commands for statistics](indicators-statistics.md) |
| Look up a TradingView Pine `ta.*` directive | [TradingView-compatible directives](indicators-tradingview.md) |
| Look up a directive that corresponds to a TA-Lib function | [TA-Lib-compatible directives](indicators-talib.md) |
| Decide whether volas is the wrong tool | [When not to use volas](when-not-to-use.md) |

The complete indicator index and pandas-subset contract remain in
[INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md) and
[PANDAS-DIFFERENCES.md](https://github.com/kaelzhang/volas/blob/main/PANDAS-DIFFERENCES.md).

```{toctree}
:hidden:
:maxdepth: 2

dataframe-api
frame-input-admission
series-api
functions
cumulation
directives
pandas-compatibility
pandas-numeric-precision
interop
benchmark-faq
migration-talib
migration-pandas
migration-3-to-4
directive-cheatsheet
indicator-inputs
indicators-volas
indicators-statistics
indicators-tradingview
indicators-talib
when-not-to-use
```
