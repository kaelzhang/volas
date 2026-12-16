# Volas-exclusive indicators

The full indicator index is [INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md); the input rules every indicator follows are [Missing values and exact window sums](indicator-inputs.md). Argument notation is the same as on the [TA-Lib-compatible](indicators-talib.md) page: `<name=value>` is an optional argument with its default; a `<name>` **without an equals sign is required**.

These directives are implemented by Volas itself. Many of them follow the
stock-pandas directive vocabulary, with the examples adapted to `volas.DataFrame`.

## <a id="indicator-smma"></a>`smma`, Smoothed Moving Average

```
smma:<period>@<on>
```

Gets the `period`-period smoothed moving average on column or directive `on`.
`SMA` is often confused between simple moving average and smoothed moving
average, so Volas uses `ma` for simple moving average and `smma` for smoothed
moving average.

- **period** `int` (required)
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
# Equivalent to df['smma:5@close']
df['smma:5']

df['smma:10@open']
```

## <a id="indicator-bbi"></a>`bbi`, Bull and Bear Index (多空指标)

```
bbi:<a>,<b>,<c>,<d>@<on>
```

Calculates BBI (Bull and Bear Index), which is the average of `ma:3`, `ma:6`,
`ma:12`, and `ma:24` by default. Its first value is the longest average's, at row
`max(a, b, c, d) − 1` (its lookback).

- **a?** `int=3`
- **b?** `int=6`
- **c?** `int=12`
- **d?** `int=24`
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
# Uses default parameters
df['bbi']

# Custom parameters
df['bbi:5,10,20,30@close']
```

## <a id="indicator-bbw"></a>`bbw`, Bollinger Band Width

```
bbw:<period>@<on>
```

Gets Bollinger Band Width for a series.

- **period?** `int=20`
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
# Bollinger band width
df['bbw']

# Equivalent definition
(df['boll.upper'] - df['boll.lower']) / df['boll']

# Or as a directive expression
df['(boll.upper - boll.lower) / boll']
```

## <a id="indicator-rsv"></a>`rsv`, Raw Stochastic Value (未成熟随机值)

```
rsv:<period>@<high>,<low>,<close>
```

Calculates the raw stochastic value, which is often used to calculate KDJ:
`100·(close − LLV(low, period)) / (HHV(high, period) − LLV(low, period))`, `0` for a flat
range. The rows before the first full window are NA (warm-up).

- **period** `int` (required)
- **high?** `str='high'` The column name for high prices.
- **low?** `str='low'` The column name for low prices.
- **close?** `str='close'` The column name for close prices.

```py
# Uses default columns: high, low, close
df['rsv:9']

# Specify custom columns
df['rsv:9@high,low,close']
```

## <a id="indicator-kdj"></a>`kdj`, A Variety of Stochastic Oscillator (随机指标)

KDJ is a variety of the [Stochastic Oscillator](https://en.wikipedia.org/wiki/Stochastic_oscillator)
indicator created by [Dr. George Lane](https://en.wikipedia.org/wiki/George_Lane_(technical_analyst)),
which follows the formula:

```
RSV = rsv(period_rsv)
%K = ewma(RSV, period_k, init_value)
%D = ewma(%K, period_d, init_value)
%J = 3 * %K - 2 * %D
```

The EWMA here is seeded by `init_value`. Trading software from different vendors
usually uses one of `0.0`, `50.0`, or `100.0` as the initial value; Volas defaults
to `50.0`.

Before the first full `period_rsv` window, KDJ's RSV covers the bars available so far
(the 通达信 convention: `LLV` / `HHV` of fewer bars than the period reduce what there is),
so on complete input %K, %D, and %J can publish from the very first bar.
The lookback used for bounded retention is `3 * period_rsv` rows (27 by
default), independent of the first published row. Stock-pandas feeds an RSV
of `0` into the first `period_rsv − 1` bars.

```
kdj.k:<period_rsv>,<period_k>,<init_value>@<high>,<low>,<close>
kdj.d:<period_rsv>,<period_k>,<period_d>,<init_value>@<high>,<low>,<close>
kdj.j:<period_rsv>,<period_k>,<period_d>,<init_value>@<high>,<low>,<close>
```

- **period_rsv?** `int=9` The period for calculating RSV.
- **period_k?** `int=3` The period for smoothing RSV into %K.
- **period_d?** `int=3` The period for smoothing %K into %D.
- **init_value?** `float=50.0` The initial value for smoothing.
- **high?** `str='high'` The column name for high prices.
- **low?** `str='low'` The column name for low prices.
- **close?** `str='close'` The column name for close prices.

```py
# The %D series of KDJ
df['kdj.d']

# Equivalent to default parameters and columns
df['kdj.d:9,3,3,50@high,low,close']

# KDJ lines with custom periods
df[['kdj.k:9,9,50', 'kdj.d:9,9,9,50', 'kdj.j:9,9,9,50']]
```

## <a id="indicator-llv"></a>`llv`, Lowest of Low Values

```
llv:<period>@<on>
```

Gets the lowest value in N periods. By default, it reads the `low` column.

- **period** `int` (required)
- **on?** `str='low'` Which column or directive the calculation is based on.

```py
# The 10-period lowest low prices
df['llv:10']

# The 10-period lowest close prices
df['llv:10@close']
```

## <a id="indicator-hhv"></a>`hhv`, Highest of High Values

```
hhv:<period>@<on>
```

Gets the highest value in N periods. By default, it reads the `high` column.

- **period** `int` (required)
- **on?** `str='high'` Which column or directive the calculation is based on.

```py
# The 10-period highest high prices
df['hhv:10']

# The 10-period highest close prices
df['hhv:10@close']
```

## <a id="indicator-donchian"></a>`donchian`, Donchian Channels

```
donchian:<period>@<high>,<low>
donchian.upper:<period>@<high>
donchian.lower:<period>@<low>
```

Gets Donchian channels, the historical view of price volatility by charting a
security's highest and lowest prices over a set period.

- **period** `int` (required)
- **high?** `str='high'` The column to calculate highest high values.
- **low?** `str='low'` The column to calculate lowest low values.

```py
# Donchian middle channel with default columns
df['donchian:20']

# Donchian upper and lower channels
df['donchian.upper:20']
df['donchian.lower:20']

# Short aliases
df['donchian.u:20']
df['donchian.l:20']
```

## <a id="indicator-hv"></a>`hv`, Historical Volatility

```
hv:<period>,<time_frame>,<trading_days>,<session_minutes>@<on>
```

Gets annualized historical volatility: the sample standard deviation of one-bar
log returns over `period` bars, scaled to a year.

```
r_t = ln(close_t / close_{t-1})
hv  = stdev(r, over the last `period` bars, ddof = 1) × sqrt(bars_per_year)
```

`bars_per_year` depends on the unit of `time_frame`:

| `time_frame` | `bars_per_year` |
| --- | --- |
| sub-day bars: `1s`, `1m`, `3m`, `5m`, `15m`, `30m`, `1h`, `2h`, `4h`, `6h`, `8h`, `12h` | `trading_days × session_minutes / bar_minutes` |
| `1d` | `trading_days` |
| `3d` | `trading_days / 3` |
| `1w` | `52` |
| `1M` | `12` |
| `1y` | `1` |

- **period** `int` (required) The number of returns in the window; at least 2.
- **time_frame?** `str='1d'` The bar time frame. It must be one of the
  [`TimeFrame`](cumulation.md#timeframe) labels. Upper-case aliases such as
  `1W` and `1D` are also accepted. Any other text is a `DirectiveValueError`.
- **trading_days?** `int=252` Trading days per year. It applies to sub-day and
  day bars only. 252 is the US equity convention (thinkorswim and the Cboe
  realized-volatility formula use it); use 365 for a market that trades every
  day.
- **session_minutes?** `int=1440` Minutes of regular trading per trading day,
  from 1 to 1440. It applies to sub-day bars only. The default 1440 fits a
  24-hour market. A sub-day bar longer than the session is a
  `DirectiveValueError`; for example, `hv:10,8h,252,240` raises. A bar whose
  length does not divide the session counts as a fraction of a bar per day. For
  example, `4h` bars on a 390-minute session give 1.625 bars per day.
- **on?** `str='close'` Which column or directive the calculation is based on.

An argument that the time frame does not use is never silently ignored. Passing
a `session_minutes` other than 1440 with a frame of a day or longer, or a
`trading_days` other than 252 with a frame of a week or longer, is a
`DirectiveValueError`. Examples are `hv:10,1d,252,390` and `hv:10,1w,365`. The
default values stay legal on every frame and drop out of the canonical column
name, so `hv:10,1d,252,1440` is cached as `hv:10`.

Second bars are exact: a `1s` bar counts 60 bars per minute of session. The
log returns are demeaned and divided by `n − 1`, as in thinkorswim's
`HistoricalVolatility`; TradingView's built-in HV uses the population form
and does not scale intraday bars by their length. A session-only intraday
series also includes the overnight gap in each session's first return, which
raises the result.

| Market | Regular session | `session_minutes` | 15-minute bars per day |
| --- | --- | --- | --- |
| US equities (NYSE) | 09:30–16:00 ET, 6.5 h | 390 | 26 |
| China A-shares (SSE, SZSE) | 09:30–11:30 and 13:00–15:00, 4 h | 240 | 16 |
| Hong Kong (HKEX) | 09:30–12:00 and 13:00–16:00, 5.5 h | 330 | 22 |
| CME E-mini S&P 500 futures | 18:00–17:00 ET, with a 1-hour daily break, 23 h | 1380 | 92 |
| Crypto | 24 h, every day | 1440 (the default) | 96 |

`bars_per_year` is `trading_days` times the bars per day. For example, US
equities on 15-minute bars give 252 × 26 = 6552, and crypto on 15-minute bars
with `trading_days = 365` gives 365 × 96 = 35040. Pass your exchange's own
trading-day count, which is the number of sessions in its yearly calendar.

```py
# Daily bars, 252 trading days (all defaults)
df['hv:10']

# US equities, 15-minute bars over the 390-minute regular session
df['hv:10,15m,252,390']

# China A-shares, 5-minute bars over the 240-minute session
df['hv:20,5m,252,240']

# CME E-mini futures, hourly bars over the 1380-minute session
df['hv:20,1h,252,1380']

# Crypto, hourly bars: 365 days, the default 24-hour session
df['hv:24,1h,365']

# Weekly and monthly bars annualize by 52 and 12
df['hv:10,1w']
df['hv:12,1M']
```

## <a id="indicator-psy"></a>`psy`, Psychological Line (心理线)

```
psy:<period>@<on>
```

The percentage of rising days (close above the previous close) over the last
`period` bars. The first bar has no previous close, so the first value is at bar
`period` (its window of `period` comparisons reads `period + 1` closes).

- **period?** `int=12`
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
df['psy']
df['psy:6']
```

## <a id="indicator-dpo"></a>`dpo`, Detrended Price Oscillator

```
dpo:<period>@<on>
```

The price `period/2 + 1` bars ago minus the `period`-bar SMA, removing the trend
to expose shorter cycles.

- **period** `int` (required)
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
df['dpo:20']
df['dpo:10']
```

## <a id="indicator-tsi"></a>`tsi`, True Strength Index

```
tsi:<long>,<short>@<on>
```

A double-EMA-smoothed momentum oscillator: `100 * EMA_short(EMA_long(Δclose)) /
EMA_short(EMA_long(|Δclose|))`.

- **long?** `int=25`
- **short?** `int=13`
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
df['tsi']
df['tsi:25,13']
```

## <a id="indicator-kst"></a>`kst`, Know Sure Thing

```
kst@<on>
```

Pring's momentum oscillator: a weighted sum of four SMA-smoothed rate-of-change
terms (ROC 10/15/20/30, smoothed by SMA 10/10/10/15, weighted 1/2/3/4).

- **on?** `str='close'` Which column or directive the calculation is based on.

```py
df['kst']
```

## <a id="indicator-crsi"></a>`crsi`, Connors RSI

```
crsi:<rsi>,<streak>,<rank>@<on>
```

Connors' composite: the average of `rsi:<rsi>`, the RSI of the consecutive up /
down streak length, and the percent-rank of the 1-bar return over the last `rank`
bars.

- **rsi?** `int=3`
- **streak?** `int=2`
- **rank?** `int=100`
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
df['crsi']
df['crsi:3,2,100']
```

## <a id="indicator-chop"></a>`chop`, Choppiness Index

```
chop:<period>@<high>,<low>,<close>
```

How choppy versus trending the market is over `period` bars:
`100 * log10(sum(TR) / (HHV − LLV)) / log10(period)`. Higher is choppier.

- **period** `int >= 2` (required; `log10(1)` is zero)
- **high? / low? / close?** `str` the input columns; default to the like-named frame columns.

```py
df['chop:14']
```

## <a id="indicator-cmf"></a>`cmf`, Chaikin Money Flow

```
cmf:<period>@<high>,<low>,<close>,<volume>
```

The `period`-bar sum of money-flow volume divided by the sum of volume — positive
is buying pressure, negative is selling pressure. A bar without range (`high == low`,
a limit bar) carries no money flow, as in TA-Lib's AD, instead of a `0/0` that would
blank every window holding it.

- **period?** `int=20`
- **high? / low? / close? / volume?** `str` the input columns; default to the like-named frame columns.

```py
df['cmf']
df['cmf:20']
```

## <a id="indicator-emv"></a>`emv`, Ease of Movement

```
emv:<period>@<high>,<low>,<volume>
```

The `period`-bar SMA of price displacement per unit of volume (StockCharts' 1e8
volume scale) — how easily price moves. A midpoint difference that would round
to a subnormal or to zero retains its exponent through division by the box.

- **period** `int` (required)
- **high? / low? / volume?** `str` the input columns; default to the like-named frame columns.

```py
df['emv:14']
```

## <a id="indicator-efi"></a>`efi`, Elder Force Index

```
efi:<period>@<close>,<volume>
```

`EMA_period(Δclose * volume)` — the force of a move, combining its direction, size,
and volume.

- **period?** `int=13`
- **close? / volume?** `str` the input columns; default to the like-named frame columns.

```py
df['efi']
df['efi:13']
```

## <a id="indicator-pvt"></a>`pvt`, Price Volume Trend

```
pvt@<close>,<volume>
```

A cumulative volume line weighted by each bar's return:
`PVT += (Δclose / prev close) * volume`.

- **close? / volume?** `str` the input columns; default to the like-named frame columns.

```py
df['pvt']
```

## <a id="indicator-nvi"></a>`nvi`, Negative Volume Index

```
nvi@<close>,<volume>
```

A cumulative line (base 1000) that compounds the return only on bars where volume
fell — tracking the "smart money" days.

- **close? / volume?** `str` the input columns; default to the like-named frame columns.

```py
df['nvi']
```

## <a id="indicator-pvi"></a>`pvi`, Positive Volume Index

```
pvi@<close>,<volume>
```

A cumulative line (base 1000) that compounds the return only on bars where volume
rose — tracking the "crowd" days.

- **close? / volume?** `str` the input columns; default to the like-named frame columns.

```py
df['pvi']
```

## <a id="indicator-mass_index"></a>`mass_index`, Mass Index

```
mass_index:<period>@<high>,<low>
```

The `period`-bar sum of the 9-EMA / double-9-EMA ratio of the high−low range; a
range "bulge" can flag a coming reversal.

- **period?** `int=25`
- **high? / low?** `str` the input columns; default to the like-named frame columns.

```py
df['mass_index']
df['mass_index:25']
```

## <a id="indicator-bias"></a>`bias`, Bias Ratio (乖离率)

```
bias:<period>@<on>
```

The percentage deviation of the series from its `period`-bar SMA,
`(close − SMA) / SMA × 100`. This is the China-market name for `ppo:1,<period>,0`; the
classic triple is `bias:6`, `bias:12`, `bias:24`.

- **period?** `int=6`
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
df['bias']
df['bias:24']
```

## <a id="indicator-dma"></a>`dma`, Difference of Moving Average (平行线差)

```
dma:<fast>,<slow>@<on>
dma.ama:<fast>,<slow>,<m>@<on>
```

The DDD line is the difference of two SMAs, `SMA_fast − SMA_slow` — the China-market name for
`apo:<fast>,<slow>,0`. The AMA signal line is the `m`-bar SMA of the DDD line. `dma.ddd` is an
alias of the main `dma` line.

- **fast?** `int=10`
- **slow?** `int=50`
- **m?** `int=10` The AMA signal period (only on `dma.ama`).
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
# DDD difference line
df['dma']
# , which is equivalent to
df['dma.ddd']

# AMA signal line
df['dma.ama']
```

## <a id="indicator-vortex"></a>`vortex`, Vortex Indicator

```
vortex.plus:<period>@<high>,<low>,<close>
vortex.minus:<period>@<high>,<low>,<close>
```

Two trend lines built from directional movement relative to the true range:
`+VI = Σₙ|high − prev low| / Σₙ TR` and `−VI = Σₙ|low − prev high| / Σₙ TR`. `+VI` above
`−VI` signals an up-trend, the reverse a down-trend, and their crossings mark turns. Vortex
has no single primary line — request `vortex.plus` (alias `.p`) or `vortex.minus` (alias `.m`).

- **period?** `int=14`
- **high? / low? / close?** `str` the input columns.

```py
df['vortex.plus']
df['vortex.minus']
```

## <a id="indicator-brar"></a>`brar`, BRAR Sentiment (人气意愿指标)

```
brar.ar:<period>@<open>,<high>,<low>
brar.br:<period>@<high>,<low>,<close>
```

Two China-market sentiment lines. AR (人气, popularity) = `Σₙ(H−O) / Σₙ(O−L) × 100`; BR
(意愿, willingness) = `Σₙ max(0, H−Cᵧ) / Σₙ max(0, Cᵧ−L) × 100`, where `Cᵧ` is the prior close
and the `max(0, …)` clamp follows the 通达信 convention. Request `brar.ar` or `brar.br`.

- **period?** `int=26`
- **open? / high? / low? / close?** `str` the input columns (AR uses open/high/low; BR uses high/low/close).

```py
df['brar.ar']
df['brar.br']
```

## <a id="indicator-vr"></a>`vr`, Volume Ratio (成交量比率)

```
vr:<period>@<close>,<volume>
```

A volume-sentiment ratio over `period` bars: `(UVS + ½·PVS) / (DVS + ½·PVS) × 100`, where
UVS / DVS / PVS sum the volume of up- / down- / flat-close days (classified vs the prior close).

- **period?** `int=26`
- **close? / volume?** `str` the input columns.

```py
df['vr']
df['vr:26']
```

## <a id="indicator-coppock"></a>`coppock`, Coppock Curve

```
coppock:<wma>,<roc_long>,<roc_short>@<on>
```

A long-term momentum oscillator: the `wma`-period weighted MA of the sum of two
rate-of-change terms, `WMA(ROC_long + ROC_short)`. A cross above zero is the classic buy
signal.

- **wma?** `int=10`
- **roc_long?** `int=14`
- **roc_short?** `int=11`
- **on?** `str='close'` Which column or directive the calculation is based on.

```py
df['coppock']
df['coppock:10,14,11']
```

## <a id="indicator-relative_vigor"></a>`relative_vigor`, Relative Vigor Index

```
relative_vigor:<period>@<open>,<high>,<low>,<close>
relative_vigor.signal:<period>@<open>,<high>,<low>,<close>
```

An oscillator built on the idea that price closes higher than it opens in up-trends:
`SMAₙ(swma(C−O)) / SMAₙ(swma(H−L))`, where `swma` is the 4-bar symmetric weighted average
`[1, 2, 2, 1] / 6`. `relative_vigor.signal` is the `swma` of the index. (Named in full
because `RVI` also denotes the Relative Volatility Index.)

If either weighted mean rounds to zero or into the subnormal range, the index
recomputes the ratio from the original prices. Two genuinely zero means give NaN.
Direct execution, cached calculation and continuation use the same recovery.

- **period?** `int=10`
- **open? / high? / low? / close?** `str` the input columns.

```py
df['relative_vigor']
df['relative_vigor.signal']
```

## <a id="indicator-dkx"></a>`dkx`, Bull-Bear Line (多空线)

```
dkx@<open>,<high>,<low>,<close>
dkx.ma:<m>@<open>,<high>,<low>,<close>
```

The DKX line is the 20-period weighted MA of a typical price `MID = (3C + L + O + H) / 6`
(a China-market trend line); `dkx.ma` is its `m`-bar SMA signal. DKX crossing above its
signal is bullish.

- **m?** `int=10` The MADKX signal period (only on `dkx.ma`).
- **open? / high? / low? / close?** `str` the input columns.

```py
df['dkx']
df['dkx.ma']
```

## <a id="indicator-wvad"></a>`wvad`, Williams Variable Accumulation/Distribution (威廉变异离散量)

```
wvad:<period>@<open>,<high>,<low>,<close>,<volume>
```

A volume-weighted gauge of intraday buying vs selling power:
`Σₙ( (C − O) / (H − L) × V )`. Positive means buyers dominated the open-to-close range,
negative means sellers. A bar without range (`high == low`) adds 0, the AD / CMF
convention. The flow uses the original price differences while they are
representable, including subnormal differences.

- **period?** `int=24`
- **open? / high? / low? / close? / volume?** `str` the input columns.

```py
df['wvad']
df['wvad:24']
```

## <a id="indicator-cdp"></a>`cdp`, Counter-Trend Operation (逆势操作)

```
cdp@<high>,<low>,<close>
cdp.ah@<high>,<low>,<close>
cdp.nh@<high>,<low>,<close>
cdp.nl@<high>,<low>,<close>
cdp.al@<high>,<low>,<close>
```

Five intraday levels computed from the **prior** bar: `CDP = (H + L + 2C) / 4` (the center),
with `cdp.ah = CDP + (H−L)`, `cdp.nh = 2·CDP − L`, `cdp.nl = 2·CDP − H`,
`cdp.al = CDP − (H−L)`, ordered AH > NH > CDP > NL > AL — a short-term reversal system for
range-bound days.

- **high? / low? / close?** `str` the input columns (read from the prior bar).

```py
df['cdp']        # the CDP center
df['cdp.ah']     # AH (highest)
df['cdp.al']     # AL (lowest)
```

## <a id="indicator-mike"></a>`mike`, MIKE Support/Resistance (麦克指标)

```
mike.weakr:<period>@<high>,<low>,<close>
mike.midr:<period>@<high>,<low>,<close>
mike.strongr:<period>@<high>,<low>,<close>
mike.weaks:<period>@<high>,<low>,<close>
mike.mids:<period>@<high>,<low>,<close>
mike.strongs:<period>@<high>,<low>,<close>
```

Six support / resistance bands around the typical price `TYP = (H+L+C)/3`, using the
`period`-bar high-of-high `HH` and low-of-low `LL`. Resistance: weak `TYP+(TYP−LL)`, mid
`TYP+(HH−LL)`, strong `2·HH−LL`; support mirrors them — weak `TYP−(HH−TYP)`, mid
`TYP−(HH−LL)`, strong `2·LL−HH`. MIKE has no single line — request one of the six.

- **period** `int` (required)
- **high? / low? / close?** `str` the input columns.

```py
df['mike.strongr:12']   # strong resistance
df['mike.weaks:12']     # weak support
```

## <a id="indicator-keltner"></a>`keltner`, Keltner Channels

```
keltner:<ema_period>@<close>
keltner.upper:<ema_period>,<atr_period>,<mult>@<high>,<low>,<close>
keltner.lower:<ema_period>,<atr_period>,<mult>@<high>,<low>,<close>
```

An EMA with an ATR-scaled envelope (the modern convention). The middle line is
`EMA(close, ema_period)`; the bands are `middle ± mult · ATR(atr_period)`. Price riding the
upper band signals strength, the lower band weakness.

- **ema_period?** `int=20`
- **atr_period?** `int=10` (bands only)
- **mult?** `float=2.0` (bands only)
- **high? / low? / close?** `str` the input columns (the middle line uses only close).

```py
df['keltner']          # middle (EMA)
df['keltner.upper']
df['keltner.lower']
```

## <a id="indicator-stoch_momentum"></a>`stoch_momentum`, Stochastic Momentum Index

```
stoch_momentum:<k>,<d>,<signal>@<high>,<low>,<close>
stoch_momentum.signal:<k>,<d>,<signal>@<high>,<low>,<close>
```

A refined stochastic measuring the close relative to the **midpoint** of the `k`-bar range,
double-EMA smoothed: `SMI = Ds / (Dhl/2) × 100`, where `Ds = EMA_d(EMA_d(C − (HH+LL)/2))` and
`Dhl = EMA_d(EMA_d(HH − LL))`. `stoch_momentum.signal` is the `signal`-period EMA of SMI.
(Named in full because `SMI` collides with SMI Ergodic on some platforms.)
At `d=1` the ratio uses the current window directly, including when its range is
subnormal after a much wider window. At `signal=1` the signal mirrors SMI on finite rows.

- **k?** `int=10` (the high/low range)
- **d?** `int=3` (double-EMA smoothing)
- **signal?** `int=3` (signal EMA; only on `.signal`)
- **high? / low? / close?** `str` the input columns.

```py
df['stoch_momentum']
df['stoch_momentum.signal']
```

## <a id="indicator-ttm_squeeze"></a>`ttm_squeeze`, TTM Squeeze

```
ttm_squeeze:<period>,<bb_mult>,<kc_mult>@<high>,<low>,<close>
ttm_squeeze.on:<period>,<bb_mult>,<kc_mult>@<high>,<low>,<close>
```

John Carter's volatility-breakout indicator. `ttm_squeeze` is the momentum histogram — the
linear regression over `period` of `close − ((HH+LL)/2 + SMA(close))/2`. `ttm_squeeze.on` is
`1.0` while the market is "squeezed" (the Bollinger Bands sit inside the Keltner Channels —
low volatility, a breakout is brewing), else `0.0`. The flag compares the
Bollinger and Keltner half-widths. Near the boundary it uses the exact
comparison from the input prices and true ranges, including when the rounded
widths coincide. A true tie gives `0.0`. A change of scale that preserves the
input values' proportions preserves the flag.

- **period?** `int >= 2`, default `20` (one-bar regression / squeeze is degenerate)
- **bb_mult?** `float=2.0` The Bollinger σ multiplier (squeeze flag only).
- **kc_mult?** `float=1.5` The Keltner range multiplier (squeeze flag only).
- **high? / low? / close?** `str` the input columns.

```py
df['ttm_squeeze']       # momentum histogram
df['ttm_squeeze.on']    # 1.0 = squeeze on
```

## <a id="indicator-pivot_points"></a>`pivot_points`, Pivot Points

```
pivot_points@<high>,<low>,<close>
pivot_points.r1@<high>,<low>,<close>   (also .r2, .r3)
pivot_points.s1@<high>,<low>,<close>   (also .s2, .s3)
```

The floor-trader support / resistance levels computed from the **prior** bar: `PP = (H+L+C)/3`
(the pivot), then `r1 = 2·PP − L`, `s1 = 2·PP − H`, `r2 = PP + (H−L)`, `s2 = PP − (H−L)`,
`r3 = H + 2·(PP − L)`, `s3 = L − 2·(H − PP)`. `pivot_points.p` is an alias of the pivot.

- **high? / low? / close?** `str` the input columns (read from the prior bar).

```py
df['pivot_points']      # the pivot
df['pivot_points.r1']   # first resistance
df['pivot_points.s1']   # first support
```

## <a id="indicator-ichimoku"></a>`ichimoku`, Ichimoku Cloud

```
ichimoku.tenkan:<t>,<k>,<sb>@<high>,<low>,<close>
ichimoku.kijun:<t>,<k>,<sb>@<high>,<low>,<close>
ichimoku.senkou_a:<t>,<k>,<sb>@<high>,<low>,<close>
ichimoku.senkou_b:<t>,<k>,<sb>@<high>,<low>,<close>
ichimoku.chikou:<t>,<k>,<sb>@<high>,<low>,<close>
```

The five Ichimoku lines (no primary — request one):

- **tenkan** (alias `conversion`) = `(HH_t + LL_t) / 2`.
- **kijun** (`base`) = `(HH_k + LL_k) / 2`.
- **senkou_a** (`span_a`) = `(tenkan + kijun) / 2`, displaced forward `k` bars.
- **senkou_b** (`span_b`) = `(HH_sb + LL_sb) / 2`, displaced forward `k` bars.
- **chikou** (`lagging`) = the close — the lagging span. It is returned **causally** (so it
  never depends on a future bar); plot it shifted `−k` for charting, or compare `close` to
  `close.shift(k)` for the chikou-vs-price signal.

- **t?** `int=9` · **k?** `int=26` · **sb?** `int=52` (the kijun period `k` is also the forward displacement).
- **high? / low? / close?** `str` the input columns.

```py
df['ichimoku.tenkan']
df['ichimoku.kijun']
df['ichimoku.senkou_a']   # the cloud's leading edge, displaced to each bar
```

## <a id="indicator-wad"></a>`wad`, Williams Accumulation/Distribution (威廉多空力度线)

```
wad@<high>,<low>,<close>
```

Larry Williams' cumulative accumulation/distribution line (distinct from the TA-Lib `ad`): on
an up close it adds `C − min(prev C, L)`, on a down close `C − max(prev C, H)`, and is held
flat otherwise.

- **high? / low? / close?** `str` the input columns.

```py
df['wad']
```

## <a id="indicator-asi"></a>`asi`, Accumulative Swing Index (振动升降指标)

```
asi:<limit_move>@<open>,<high>,<low>,<close>
```

Welles Wilder's cumulative Swing Index, `ASI = Σ SI`, where each
`SI = 50 · (N / R) · (K / limit_move)` weighs the bar's directional move (`N`) against a
Wilder true-range denominator (`R`). `limit_move` is Wilder's per-market limit-move scaling.
A bar with no range and no gap from the bar before (`R = 0`) has no swing: `SI = 0`.

- **limit_move?** `float=3.0`
- **open? / high? / low? / close?** `str` the input columns.

```py
df['asi']
df['asi:3']
```

## <a id="indicator-supertrend"></a>`supertrend`, Supertrend

```
supertrend:<period>,<mult>@<high>,<low>,<close>
supertrend.direction:<period>,<mult>@<high>,<low>,<close>
```

An ATR trailing-stop trend indicator: `hl2 ± mult · ATR` bands, recursively tightened against
the prior bar and flipped into a single trailing line. `supertrend` is that line (support in an
up-trend, resistance in a down-trend); `supertrend.direction` is the `+1` (up) / `−1` (down)
trend.

- **period?** `int=10` (the ATR period)
- **mult?** `float=3.0` (the band multiplier)
- **high? / low? / close?** `str` the input columns.

```py
df['supertrend']            # the trailing line
df['supertrend.direction']  # +1 up / -1 down
```
