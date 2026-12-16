# Built-in commands for statistics

The full indicator index is [INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md); the input rules every indicator follows are [Missing values and exact window sums](indicator-inputs.md). Argument notation is the same as on the [TA-Lib-compatible](indicators-talib.md) page: `<name=value>` is an optional argument with its default; a `<name>` **without an equals sign is required**.

## <a id="indicator-change"></a>`change`, Percentage Change

```
change:<period>@<on>
```

Percentage change between the current and a prior element on a series. The
formula is `(current - prior) / prior`. By default, the prior value is the
immediately previous element. When the difference between two finite prices
overflows, both prices and the divisor are halved before the calculation.

- **period?** `int=2` `2` means the start value and the end value of a two-period
  window are compared. A start value of exactly zero gives NaN; any other start value,
  however small, gives its change.
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
# Percentage change of the close column
df['change']

# Percentage change with a custom period
df['change:5@close']

# Percentage change of a nested directive
df['change@(ma:20)']
```

## <a id="indicator-increase"></a>`increase`, Consecutive Increase or Decrease

```
increase:<repeat>,<direction>@<on>
```

Gets a `bool` series where each item is `True` if the value of `on` increases in
the last `repeat` steps. Use `direction=-1` to detect repeated decreases.
Follows `nan_policy` and `window_basis`: under the default observation clock,
`NA` rows are skipped for pairing and output `NA`; under the positional clock
(`window_basis="rows"`), consecutive row positions are paired and combined with
Kleene AND; `nan_policy="raise"` raises on a participating NaN and `"omit"`
treats NaN as a gap. Direct int64 inputs are ordered exactly. For example,
`increase:1@close` on `[2**53, 2**53 + 1]` gives `[NA, True]` in batch or
cached execution.

- **repeat?** `int=1`
- **direction?** `int=1` `1` means increasing; `-1` means decreasing.
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
# Whether the 20-period moving average has increased repeatedly for 3 bars
df['increase:3@(ma:20@close)']

# Whether close has decreased repeatedly for 5 bars
df['increase:5,-1@close']
```

## <a id="indicator-style"></a>`style`, Candle Color

```
style.<style>@<open>,<close>
```

Gets a `bool` series indicating whether the candlestick of a period is of the
given style. This native form is for candle color only; TA-Lib candlestick
patterns use `cdl.<pattern>`. See the [TA-Lib pattern table](https://github.com/kaelzhang/volas/blob/main/docs/indicators-talib.md#user-content-indicator-cdl-2crows).

- **style** `'bullish'` or `'bearish'` (required)
- **open?** `str='open'` The column name for open prices.
- **close?** `str='close'` The column name for close prices.

```py
# Uses default open and close columns
df['style.bullish']
df['style.bearish']

# Specify custom columns
df['style.bearish@open,close']
```

## <a id="indicator-repeat"></a>`repeat`, Consecutive Boolean Condition

```
repeat:<repeat>@<bool_directive>
```

The `repeat` command first gets the result of `bool_directive`, then detects
whether `True` repeats for `repeat` consecutive periods.

- **repeat?** `int=1` Must be larger than `0`.
- **bool_directive** `str | (Directive)` A column name or a directive wrapped in
  parentheses.

```py
# Whether bullish candlesticks repeat for 3 periods
df['repeat:3@(style.bullish)']

# Repeat check on a directive expression
df['repeat:5@(close > ma:20)']
```

## <a id="indicator-median"></a>`median`, Rolling Median

```
median:<period>@<series>
```

The median of the last `period` observations by default. Gap rows and
rows before the first full window yield NA.

- **period** `int` (required) Must be `>= 2`.
- **series?** `str='close'` Which column or directive the calculation is based on.

```py
df['median:20']            # 20-bar rolling median of close
df['median:50@volume']     # on another column
```

## <a id="indicator-quantile"></a>`quantile`, Rolling Quantile

```
quantile:<period>,<q>@<series>
```

The `q`-quantile (linear interpolation) of the trailing `period` values — a
percentile channel in one directive.

- **period** `int` (required) Must be `>= 2`.
- **q?** `float=0.5` The quantile level, in `[0, 1]`.
- **series?** `str='close'` Which column or directive the calculation is based on.

```py
df['quantile:20,0.9']      # the 90th percentile of the last 20 closes
df['quantile:20,0.1']      # the 10th percentile (lower channel edge)
```

## <a id="indicator-rank"></a>`rank`, Rolling Percent Rank

```
rank:<period>@<series>
```

The percent rank of the **current** bar within its trailing window, in `(0, 1]`.
The directive uses the highest rank among ties, so a current bar tied for the
window's highest value has percent rank `1.0`. Follows `nan_policy` and
`window_basis`: under the default `"propagate"`, a NaN row emits valid `NaN`
and non-NaN rows are ranked among the window's orderable values; `"omit"`
treats NaN as a gap (NaN rows emit `NA`); `"raise"` raises `ValueError` on a
participating NaN.

- **period** `int` (required) Must be `>= 2`.
- **series?** `str='close'` Which column or directive the calculation is based on.

```py
df['rank:254']             # percentile of today's close within the last year
df['rank:20 > 0.95']       # near the top of its 20-bar range (bool signal)
```

## <a id="indicator-skew"></a>`skew`, Rolling Skewness

```
skew:<period>@<series>
```

The bias-corrected sample skewness of the trailing `period` values. The center
retains its residual even when the spread is only one float64 step.

- **period** `int` (required) Must be `>= 3` (skewness is undefined below 3 samples).
- **series?** `str='close'` Which column or directive the calculation is based on.

```py
df['skew:60@(change)']     # skew of returns over the last 60 bars
```

## <a id="indicator-kurt"></a>`kurt`, Rolling Kurtosis

```
kurt:<period>@<series>
```

The bias-corrected **excess** kurtosis of the trailing `period` values.
Short windows retain the mean's residual in their deviations. Long windows
update exact power sums and center them before rounding.

- **period** `int` (required) Must be `>= 4` (kurtosis is undefined below 4 samples).
- **series?** `str='close'` Which column or directive the calculation is based on.

```py
df['kurt:60@(change)']     # tail-heaviness of recent returns
```

## <a id="indicator-sem"></a>`sem`, Rolling Standard Error of the Mean

```
sem:<period>@<series>
```

The standard error of the mean (`std / sqrt(count)`, sample `ddof=1`) of the
trailing `period` values.

- **period** `int` (required) Must be `>= 2`.
- **series?** `str='close'` Which column or directive the calculation is based on.

```py
df['sem:20']               # uncertainty of the 20-bar mean
```
