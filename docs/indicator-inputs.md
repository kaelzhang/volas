# Missing values and exact window sums

How every built-in indicator (see [INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md))
treats its input data: what a missing (NaN or infinite) input does to the outputs, how
sliding sums stay exact over any history, and how variances and correlations are taken.
These rules hold on every path that computes an indicator: a full computation, a resume
from carried state, a live append, a `time_frame` frame's forming bar and a bounded
(`window=`) frame.

## Rust indicator continuations

Use a state produced by the same indicator with the same parameters. Pass
equal-length input slices and a row or resume position within their bounds.
A resume at the length has an empty tail. The state and its history must
still meet the indicator's requirements, including when the current row is
missing.

A cached continuation can hold live state or frozen words. Borrow existing
words with `StateBuffer::words`, or call `StateBuffer::snapshot` with a
materialization budget to encode live state explicitly. The snapshot budget
covers the resident state and the new words while both are held. An encoded
state or checkpoint can be attached to a frame through a fallible constructor.
See [Rust API and carried state](migration-3-to-4.md#rust-api-and-carried-state).

Directive chains publish a before-last cursor only when at least one row
precedes the last row. Recursive `mavp` can recover a newly requested stage
from the available prefix when given an admitted state.

Raw batch continuations return `Option<Vec<f64>>`. This includes the EMA
family (EMA, SMMA, DEMA, TEMA, T3, TRIX and MACD), ASI, EFI, NVI and PVI.
An invalid position, input shape, period or encoded state can return `None`.
On `None`, a batch continuation leaves `out` untouched and a step leaves
`next` untouched. Pass the returned state to the next valid continuation.
Raw total batch kernels that index aligned columns return an empty output
for incompatible lengths, including the candlestick recognizers. The single-row
TR and Fast %K lookups return NaN when their input slices cannot supply the
requested row. The EMA cascade step (`ema_cascade_step`) takes its period as a
`NonZeroUsize`. A raw EMA cascade emits its first value when its last stage
has seeded, including when a NaN delays the first stage's seed. A NaN supplied
to an already seeded raw recursive stage participates in its IEEE arithmetic.

EMA, SMMA, `ma` with EMA, and the Keltner middle line retain their activity
as a significand and a binary exponent. Each output is a binary64 projection.
A decay can project to signed zero while the recurrence still carries a
nonzero value, including when it crosses an append, slice or pickle boundary.
Ordinary values use the same unfused EMA and Wilder expressions.
EFI uses the same EMA activity for each bar's force. A later force that
exceeds the float64 range cannot change previously computed rows. Its Rust
continuation stores the three EMA words followed by the previous close.

State capture for a chained moving average can decline when the supplied
history cannot hold its ring or recursive seed. Pass the available row count
to `MaStage::initial(rows, origin)` and `MaStage::chained_initial(rows, origin)`.
Both return `None` when the state cannot fit. A stochastic second stage or DKX
smoothing with a period larger than the number of rows also declines state
capture. HMA applies the row bound to its final square-root-period WMA's input
ring.

Keep the absolute positions used by a kernel within `usize`. A batch pass
that cannot represent a needed position yields NaNs without publishing a
checkpoint. A scalar or resumed position must also fit the supplied slices.

`volas_directive::exec::execute_resume_step` takes a reusable
`ResumeScratch` after its `next` argument. Create one with
`ResumeScratch::default()` and reuse it across rows. The step stages the
new state there and returns `Result<Option<f64>>`. It writes `next` only
on `Ok(Some(_))`. A semantic decline, including a decline by a later node
or the final expression in a chain, returns `Ok(None)`. Failure to reserve
scratch or recovery memory returns `Err(VolasError::Memory(_))`.
The staging buffer grows only when a state is longer than any it staged before.

A marked batch pass can publish states before the first complete window,
including the state before the first value of SUM, variance, BETA, IMI, CCI and
MFI. Its carried rings have their full width, zero-padded for rows that precede
the start of the input. Use `States::with_marks` or `KernelPass::run_marked` to
request snapshots. Both sort the requested row counts, remove duplicates and
ignore zero. The pass ignores row counts beyond its input.

## Missing and non-finite inputs

NaN and both infinity signs are missing computation inputs. A missing row affects
only the outputs whose definition reads it:

- An indicator over a **finite window** (a moving average, a rolling sum / variance /
  regression, an oscillator built from windowed sums, …) outputs NaN for a window
  holding a missing row. Once that row has left the window, every output is exactly
  what clean data gives. This holds for every finite-window reduction, not only sums:
  a highest / lowest value and its position (`hhv`, `llv`, `donchian`, `midpoint`,
  `maxindex`, `aroon`, `willr`, `rsv`, `stoch`, `mike`, `ichimoku`, …) and a count
  (`psy`) are NaN while their window holds a missing input — they never step over it. A per-row
  term that reads a missing input is missing too, whatever its formula would make of
  it: a true range (`tr`, and so `chop`, `vortex`, `ultosc`), a signed money flow
  (`mfi`), an up / down split (`vr`, `psy`), a clamped difference (`brar.br`), a rate
  of change over a zero base (`roc`, `rocp`, `rocr`, `rocr100` give `0` over a zero
  base only for a present value), and a missing `mavp` period. A highest / lowest value
  that is zero is `+0.0`, whichever signed zero the window holds, so a later missing
  value never changes an earlier extremum, not even the sign of a zero.
- A **candlestick pattern** (`cdl.<pattern>`) reads whole candles: a bar whose open,
  high, low or close is missing or infinite is a missing candle, and every pattern is
  NaN on the bars whose lookback holds it — its own bars and the bars its body / range
  averages cover — and what clean data gives once it has left (bit for bit: the
  averages are exact window sums, see [Exact window sums](#exact-window-sums)). TA-Lib
  slides those averages as plain running totals, so one bad candle changes every later
  decision. A present no-pattern signal is `+0.0`, matching TA-Lib's integer
  zero code; the candle's direction applies only to a nonzero signal.
- A **leading run of missing rows** is not data: every indicator treats the series as
  starting after it, so a series with a missing head matches the same series started
  later.
- A **recursive** indicator (the EMA family and its cascades — DEMA / TEMA / T3 /
  TRIX / MACD —, Wilder smoothing — RSI / ATR / ADX / CMO —, cumulative lines such as
  OBV / AD / PVT / NVI / PVI / WAD / ASI, KAMA, SAR, Supertrend, Keltner, TSI, KDJ,
  Connors RSI, the Hilbert transform and MAMA, and any command whose MA-type argument
  selects a recursive average) skips a missing row: a row where **any** of its inputs is non-finite
  outputs NaN, and the recursion continues from the last complete row as if that row
  did not exist. Its output equals the indicator run on the series with those rows
  deleted, NaN put back at their positions. The live paths follow the same rule — an
  append, the forming bar of a `time_frame` frame and a period rollover all leave the
  carried state at the last complete row when a new bar is missing.
  This diverges from TA-Lib, which carries a NaN into every
  later output of a recursive indicator.

The pandas-style `rolling` / `expanding` / `ewm` APIs skip non-finite inputs and
count finite observations toward `min_periods`. The rule ends there: a whole-column
reduction — `Series.sum()` / `mean()` / `var()` / `std()` / `cov()` / `corr()`, the
`DataFrame` reductions and `DataFrame.cov()` / `corr()` — skips NaN only and keeps
`±inf` as a value, as pandas does (`sum` is `inf`; `var`, `cov` and `corr` of a column
holding one are `nan`). Element-wise column arithmetic and
comparisons keep IEEE behavior (`close * 2` can remain infinite); the separate
[cumulation aggregation rule](cumulation.md#cumulation-and-datetimeindex) is unchanged.

The missing-input rule applies at computation boundaries. Arithmetic terms produced
inside one indicator keep IEEE behavior: for example, Mass Index can form an infinite
EMA ratio from finite subnormal ranges when its denominator underflows to zero. Its
rolling ratio sum publishes that infinity and recovers when it leaves the window;
batch, captured-state, and single-row continuation use the same exact slide. An output
passed as an explicit input to another indicator or moving-average stage follows the
missing-input rule again.

## True range and period-one smoothing

True range follows [TA-Lib's comparison order](https://github.com/TA-Lib/ta-lib/blob/v0.6.4/src/ta_func/ta_TRANGE.c):
start with `high − low`, compare `abs(previous_close − high)`, then compare
`abs(previous_close − low)`, replacing the range only on a strictly greater value.
Ties keep the initial range's zero sign. A non-finite input makes the whole term
missing under the input rule above, before a comparison can produce a value.

ATR seeds from the first `period` true ranges after the first complete price bar.
At period 1 there is no smoothing: `atr:1` is the current true range and `smma:1`
is the current input on complete rows; a non-finite price row is skipped as above.
NATR uses this same ATR; its documented period-1
normalization remains `TR/close·100`. The period-1 directional sums likewise use
the current movement; a direction with no movement has DI zero without dividing by
TR, including when that TR is NaN (volas keeps its documented ×100 DI scale).
When raw ATR continuation carries a lowered value, Wilder smoothing can recover
even if multiplying that value by `period - 1` overflows.

All true-range consumers share that definition: CHOP, Vortex and ULTOSC sum TR over
their finite windows; `ttm_squeeze.on` uses its SMA; Keltner bands, `kcw` and
Supertrend use ATR. Mass Index uses `high − low`, not true range. SAR and SAREXT
limit their stops with TA-Lib's ordered comparisons too: an arithmetic NaN stop
stays NaN rather than becoming an ordinary high or low again.

## Exact window sums

An indicator built on a sliding sum
(a moving average, a rolling sum, variance, regression, correlation, the sums of CCI /
MFI / IMI / ULTOSC / VWMA / CMF / …, KAMA's sum of changes) slides it by adding the
entering row and subtracting the leaving one. volas keeps that sum exact: every window's
sum is the correctly rounded value of the exact sum of its rows — what Python's
`math.fsum` returns — on every path (a full computation, a resume, a live append, a
bounded frame). It carries the rounding error of every step (compensated summation),
detects the step whose error it could not hold — two outliers of different magnitudes
in one window, such as `1e35` and `1e20` beside ordinary prices — and then re-sums the
window exactly. So a window's value
is that of its own rows, however long the history and whatever has left it: after
`close = [1e20, 1, 2, 3, 4, 5]`, `ma:2` is `[nan, 5e19, 1.5, 2.5, 3.5, 4.5]`; after
`[1.1, 1e35, 1e20, 1.3, 2.7, 3.1, 4.9]`, `sum:4` at the last row is `12.0`; a flat
window's `stddev` is exactly `0` and its `ma` exactly its value, after any history.
TA-Lib's plain running sums give `[nan, 5e19, 1, 2, 3, 4]` for the first example (every
window after the spike stays wrong) and drift over a long history; volas follows the
exact values instead, so on such data the two differ. If an intermediate sum
overflows float64, each term retains its own binary exponent through cancellation.
For example, `sum:5` over `[1e308, 1e308, 1e-310, -1e308, -1e308]` returns `1e-310`
at the last row.
A row's absolute position is kept by a contiguous slice and by a bounded
(`window=`) frame dropping its head, so they compute exactly what the full series does —
the position indicators (`maxindex`, `minindex`, `minmaxindex`) included: they report
the series' own positions, on a slice as on the full frame.

## Centred moments

Whole-column, short-window and exponentially weighted central statistics keep
the mean's low word when forming each deviation. For `[1, 1, nextafter(1, +inf)]`,
the mean lies a third of a float64 step above `1`. That offset contributes to
skewness, variance, EWM moments, `dpo`, `ttm_squeeze`, and both the numerator
and the mean absolute deviation used by `cci`. `cci` and `mfi` also preserve
exact triple sums `H + L + C` without prematurely rounding `(H + L + C) / 3`
when window deviations or adjacent typical prices lie within rounding error,
and `stoch_momentum`, `emv` and `ttm_squeeze` keep midpoint residuals before
subtracting. When CCI's mean absolute deviation is too small for the float64
denominator, it uses the original bars to retain fractional parts of subnormal
typical prices. Long windows center their power, product or ordered prefix
sums before rounding.

`var`, `stddev`, `boll`, `hv`, `correl`, `beta` and the `linearreg` family take each
window's spread from **shifted data**; the window API's `var()` / `std()` / `sem()` from
**exact sums of squares** (see [Why two methods](#why-two-methods) below). The
one-pass raw moments `Σx²/n − (Σx/n)²` (TA-Lib's) cancel catastrophically when a
window's level dwarfs its spread: at a price of `12345.67` a variance of `1e-12` reads
`0`, a variance can go negative, a regression slope of `1e-9` per bar is off by `6e-4`,
a correlation exceeds `1`, and a flat window's correlation can read `-1`.

volas subtracts a **shift** `K` that lies inside the window from every value before
squaring: `d = x − K`, and the centred sum of squares is `C = Σd² − (Σd)²/n`. `K` is the
value at the window's anchor row — the row whose absolute position is a multiple of the
window length (any `W` consecutive rows hold exactly one; where a new anchor enters, the
sums are rebuilt from the window's own rows with its value — `O(W)` once per `W` rows).
It is a function of the absolute position alone, so the full computation, a resume, a
live append, a slice and a bounded frame all shift by the same value and agree bit for
bit. `Σx` stays an exact sum (so `boll`'s middle band is `ma`'s exact mean), `Σd²` is
the exact sum of the rounded squares, and `Σd` is taken from `Σx`'s exact value less
the exact product `n·K`. The regression slides the exact sums `Σy` and `Σ age·y` (the
weighted terms are exact products, so no shift is needed to keep them exact) and reads
them on the data shifted by the same anchor value `K`: `Σd = Σy − n·K` and `Σ age·d =
Σ age·y − K·Σage` from their exact words, then `m = (n·Σ age·d − Σage·Σd) / divisor`
and the intercept `K + (Σd − m·Σage) / n`.

**Accuracy.** Let `u = 2⁻⁵³`, `n` the window's rows, `R` its range (max − min), `C*` its
exact centred sum of squares, and assume no deviation, square or product underflows
(every nonzero one is at least `2⁻¹⁰²²` in magnitude; deviations of normal-range prices
are far from that). Every `|x − K| ≤ R` and `|Σd| ≤ n·R`. Rounding each deviation and
each square costs at most `3u·d²`, the exact sum of the squares is rounded once (`u`),
and `Σd` is within `2u·|Σd| + 4u²·n·|K|` of exact; squaring and dividing it adds `2u`.
So the computed `C` is within `10·u·n·R² + 8u²·n·|K|·R + u·|C|` of `C*`. Two distinct
doubles near `K` differ by at least `u·|K|` (a double's spacing exceeds `u` times its
magnitude), so `u·|K| ≤ R`, and a window spanning `R` has `C* ≥ R²/2`; hence

- a variance is within **`(36·n + 2)·2⁻⁵³` relative** of the exact one (a standard
  deviation within half that, plus its square root's rounding) — `≈ 8e-14` for `n =
  20`, whatever the level;
- a correlation is within `(72·n + 6)·2⁻⁵³` absolute of the exact one (its covariance
  is bounded the same way against `sqrt(Cxx·Cyy)`), and is clamped to `[-1, 1]`
  (Cauchy–Schwarz can only be overshot by that rounding);
- a regression slope `m` is within `90·2⁻⁵³·R/(n + 1) + 2⁻⁵³·|m|` absolute of the exact
  one (each shifted sum within `6u` of its bound — `n·R`, `Σage·R` — the numerator
  within `15u·n·Σage·R`, the divisor `n²(n² − 1)/12`);
- a **flat window** has every `d = 0` and `Σd = 0` exactly: its variance, deviation and
  slope are exactly `0`.

### Values whose squares leave the float range

The bounds above assume no square or product under- or overflows. Finite inputs can
break that although the statistic itself is an ordinary number: the squares of values
beyond `1.3e154` overflow, those of deviations below `1.5e-162` underflow to zero, and
the sum of two values near `1.8e308` overflows while their mean does not. One rule
covers every such window, on every path (full computation, resume, live append):

- a reading is **trusted** while the centred sum of squares it comes from lies in
  `[2⁻⁹⁶⁰, +inf)` — every square was then formed with its full precision, or is too
  small beside the sum to matter. The clean-data pass keeps its arithmetic and only
  follows the least such sum it read; when one was below the range (a constant
  window's zero, or squares that underflowed) its readings stand if every input is
  zero or of a magnitude in `[2⁻³⁸⁰, 2⁴⁸⁰]` — checked once — and else the careful pass
  runs, which settles each window;
- a moment below that belongs to a **constant window** (exactly `0`, as before) or to a
  window whose deviations are too small to square. A window whose anchor value is at
  least `2⁻³⁸⁰` in magnitude cannot hold a smaller nonzero deviation, so it is constant;
  any other is told by its own rows (followed row by row, amortized `O(1)`);
- the remaining dispersion windows are computed from their own rows scaled
  by a power of two. Linear regression and CORREL use the ordinary formula on
  the scaled rows when scaling preserves the inputs and the signed result
  resolves at the working precision. When scaling or cancellation would lose
  small terms, recovery uses the original inputs in a wide-exponent expansion.
  Weighted means, BETA, and both window and whole-column skewness use such
  expansions whenever cancellation or scaling makes rounded moments unreliable.
  BETA uses the shifted x sum of squares and an upper bound on the shifted y
  sum of squares to bound the absolute shifted products and centring correction.
  A carried bound that cannot resolve the moment is tightened from the current
  window. A cross moment within the combined bound times
  128u is recomputed from the window's returns, with both centred moments held
  in exact expansions until the ratio is rounded. Where a price quotient
  overflows, recovery carries its three-word quotient expansion alongside a
  rigorous bound on the remaining division error through the centred moments or
  weighted sum. Whenever cancellation or a near-tie leaves the final float64
  rounding undetermined, it evaluates the exact rational result from the
  original finite binary inputs over a common denominator and rounds once to
  float64. BETA, Coppock, KST, the Relative Vigor signal, EMV and CMF all share
  this exact quotient-sum recovery. Division of an expansion uses a compensated
  quotient estimate and an exact remainder comparison to round it in a fixed
  number of steps.

So `ma`, `wma`, `trima`, `cci`, `boll` / `bbw`, `stddev`, `var`, `correl`, `beta` and the
`linearreg` family return, for prices near `1e-200` or `1e200`, the ordinary result
scaled by their degree; `stddev` is a number where `var` itself overflows (`inf`) or
underflows; `correl` does not depend on either input's scale. The wide `correl`
recovery divides by the shared variance when the two variances are equal.
A recovered nonconstant series correlated with itself can then keep its exact 1.
The window API
(`rolling` / `expanding` `var` / `std` / `sem` / `skew` / `kurt`, `ewm` `var` / `std` / `cov` / `corr`)
and the whole-column `var` / `std` / `sem` / `skew` / `kurt` / `cov` / `corr`
follow the same rule for finite inputs. Whole-column covariance retains each
deviation product's exponent and divides the accumulated result by the degrees of
freedom before restoring float64. Whole-column variance and covariance skip NaN and
return NaN when a retained input is infinite.

Directive windows recover when the product used to centre a moment overflows,
even if the accumulated sums fit in float64. Two identical nonconstant return
series still have beta `1`. Rolling and expanding variance, standard deviation
and standard error use the same exact centered difference on scaled rows.
Whole-column and window covariance and correlation use the same cross-sum
recovery threshold, including cancellation to zero. They use separate binary
units for each side before retaining the individual product exponents. The cross
products can underflow while both variances are normal.

For long rolling and expanding windows, skewness, kurtosis, covariance and
correlation update removable power or product sums in one pass. Median, quantile,
rank, mode and mean absolute deviation maintain an ordered multiset with
logarithmic updates and queries. These statistics incorporate only present rows,
including both sides of each retained pair for covariance and correlation.
Exponentially weighted moments retain the weighted centre's rounding residual
and the scale of a decaying second moment or tiny new weight. When a row,
deviation, weight or moment leaves the native float64 working band, the live
state promotes causally to separate binary exponents using the same two-word
centre recurrence so earlier outputs never depend on later rows and decayed
moments recover without intermediate underflow.
Recursive EWM means also carry contributions at the wider scale
for these weights. EWM variance and covariance round at the output, including to
signed zero below half the smallest subnormal. Standard deviation takes the square
root before that rounding, and correlation uses the retained moments directly.
During a run of missing rows, EWM means and unbiased moments hold the previous result.
With `ignore_na=False`, all weights still decay by the same factor and the
debiasing factor stays constant. The next observation uses the decayed weights,
even when the old total weight is below float64 range. The mean applies the old
weight to the prior mean before rounding to float64. Unbiased moments also retain
the pairwise weight products at the wider scale.
An adjusted EWM sum keeps an overflowing subtotal at a wider scale until decay
or cancellation brings it back into float64 range. Missing rows decay this subtotal
only with `ignore_na=False`.

### Arithmetic that leaves the float range on the way

Beyond squares, a kernel's own arithmetic can leave the range while its result is an
ordinary number. Every directive returns the unscaled result scaled by its degree at
every magnitude a float holds, on every path:

- **Sums and compositions near `1.8e308`** — a typical price `(h + l + c)/3`, a pivot or
  CDP level `2·PP − L`, an SMA seed `Σx / n`, DEMA's `2·e1 − e2`, an EMA step
  `(x − prev)·k + prev` between opposite extremes, `price · volume` in VWMA / MFI / EFI,
  the window sums of CMF / VR / BRAR / Vortex / CHOP. The indicator kernels use
  `volas-numeric` for shared floating-point arithmetic, scaling, and sliding sums:
  - VWMA and MFI recover from a subnormal or overflowing price-volume product
    or subtotal by carrying exponents through the ratio. A zero product from a
    zero operand keeps its ordinary interpretation.
  - a *linear form* of a bar's operands (the price transforms, pivot / CDP / MIKE levels,
    DKX's midpoint, RVI's weighted mean, CCI's typical price) keeps its expression and
    a pass with bounded inputs can use this expression directly. Other passes follow
    their own values and form those that are not finite again from the operands scaled
    by `2⁻⁶⁴` (an exact scaling) and scaled back by their degree;
  - a *price midpoint* uses `(a + b) / 2` while the sum fits, and `a / 2 + b / 2` if
    it overflows. This applies to the Ichimoku lines, Donchian, MIDPOINT, MIDPRICE
    and Supertrend. Indicators that subtract or difference price midpoints (SMI,
    EMV and TTM Squeeze) keep the midpoint's rounding residual through the
    difference and recover overflowing or cancelling sums in an exact expansion;
  - BOP forms price differences at their original scale. CHOP uses the original
    range and rereads true ranges when their mean is subnormal or rounded to zero,
    including when the input prices have a known upper magnitude bound.
    VR, Vortex, BRAR and Relative Vigor recover the quotient if either side
    rounded to zero or into the subnormal range, including in-band Relative Vigor
    batch and signal calculation. BRAR retains subnormal remainders when
    overflowing differences cancel. The raw Rust TSI and Mass Index use the
    leading NaN warm-up of their derived inputs even when finite prices produce
    an overflowing difference. The ACCBANDS factor scales its
    operands by a common power of two and recovers a range erased by fitting;
  - MIKE levels and BBI average at the original scale while their arithmetic fits.
    ALMA uses compensated weight normalisation. If its Gaussian weights enter
    the underflow range together, it measures their exponents relative to the
    nearest sample to the centre, which gives that sample unit weight. It keeps
    each underflowing weight at a wider scale until it multiplies the price.
    SWMA, T3, ADOSC and KDJ recover subnormal weighted terms at the scale of
    the weighted sum. ALMA clamps a recovered result to its window's price
    range. PPO and BIAS scale both averages together if their difference
    overflows, so a representable percentage stays finite;
  - Bollinger edges recover cancellation between an overflowing width and the
    basis. Standard deviation carries the scale through its multiplier before
    rounding. ULTOSC recovers the sum of opposite overflowing buying pressures;
  - WVAD and the AD close-location flows (AD, ADOSC, CMF and III) form their
    differences at the original scale while they fit. This keeps subnormal price
    differences. An overflowing difference goes through range recovery. WVAD
    preserves a subnormal close–open difference even when the bar range overflows.
    The AD close-location flows also recover a close that disappears when
    both distances to the ends of the bar round to the same value. A zero
    move, zero volume or nonpositive range contributes zero flow;
  - a *ratio times a factor* (the flows of AD, ADOSC, CMF, III and WVAD, and
    the PVT, NVI and PVI updates, Williams %R and beta's return rescaling)
    changes the order of operations or scales the operands when a quotient
    overflows. NVI and PVI use the ratio of adjacent closes directly to preserve
    the growth factor after a steep price drop. They retain the quotient's scale
    through multiplication if that quotient is subnormal or rounds to zero.
    III, WVAD, RSV and KDJ, SMI, ROCR100, NATR, BRAR, VR, RSI, IMI, ±DI
    and ULTOSC retain the
    quotient's exponent through multiplication when division alone would
    round to a subnormal or to zero. ULTOSC keeps the exponent through its
    weighted average of three quotients.
  - EMA and Wilder-family seeds, including cascaded EMA seeds, keep a separate
    exponent for an overflowing ordered sum. When cancellation exposes a
    small subsequent input, it keeps its original precision through division.
    RSI and CMO share a binary scale for gains and losses when the seed or
    a decay would otherwise round a nonzero side into the subnormal range.
    Their batch, cache and resume paths use that scale through the ratio,
    including the RSI components of Connors RSI and StochRSI.
  - The product of two ratios in ASI and EMV's division by the box ratio also
    recover their intermediates. EMV keeps the scale of `volume / 1e8`
    separately if it would enter the subnormal range before forming the box.
    It also retains midpoint displacements below the normal range through box division.
    A zero-range bar with positive volume contributes zero, including after
    an oversized midpoint change;
  - the Acceleration Bands fit the range ratio before reading each edge.
    Their window means and EMV's window mean can average terms that individually exceed float64;
  - SAR and SAREXT project the next stop at a scale that fits the price difference.
    SAREXT retains an oversized reversal stop through later bars so the projection can return to range.
    At unit acceleration, the projection starts at the extreme point before applying the stop limit.
  - `vwma` and `mfi` fit price and volume with separate powers of two when a
    product or subtotal overflows. MFI also fits its combined total before taking
    the ratio;
  - ATR fits the true ranges before accumulating its seed. If the average itself
    exceeds float64, Wilder smoothing keeps the scaled value until it fits again.
    ATR keeps decaying values in binary units through subnormal seed and update
    arithmetic. NATR, Keltner bands, Keltner width and Supertrend read the
    carried ATR before rounding. The Keltner rails and width use the same
    active EMA as the middle line. Each rail rounds after combining its EMA
    and scaled ATR. A width can stay finite after both activity values round
    to zero in their own output columns. Keltner width also defers overflow
    of twice its finite multiplier until after the ratio is formed;
  - the directional family (`plus_dm`, `minus_dm`, `plus_di`, `minus_di`, DX,
    ADX and ADXR) carries overflowing directional movements and true-range sums
    through Wilder smoothing. Mass Index keeps both EMA stages in a common
    scale when a high–low range overflows;
  - Vortex, CHOP, IMI and ULTOSC recover overflowing price differences and
    window sums from the prices in the affected window. Scaled sums feed the
    ratio directly. CHOP retains the quotient's exponent through the logarithm
    when the quotient overflows or enters the subnormal range;
  - Supertrend reads the ATR at its carried scale when forming the trailing bands.
    `ttm_squeeze.on` compares the bands at a common scale when a true range overflows;
  - KAMA bounds the efficiency ratio at one for rising and falling prices and fits
    the prices in its efficiency window before summing absolute changes.
    Mean absolute deviation (`dev`) computes the mean and deviations at the window's
    scale when the sum of deviations overflows;
  - RSV and stochastic %K fit both differences before taking their ratio if either
    difference overflows. Williams %R uses the same range recovery with its own
    rounding order. Bollinger Band Width (`bbw`) defers multiplying by four if
    that product would overflow;
  - candlestick patterns (`style.<pattern>` and `cdl.<pattern>`) keep an extended
    binary exponent through bodies, shadows, spans and thresholds in lookbacks
    exposed to extreme finite prices. This retains comparisons involving
    subnormal prices in the same lookback. Batch and live evaluation use the same
    price window and pattern formulas;
  - WMA, including MA and MAVP type 2, retains each weighted product and its
    rounding residual through cancellation. The exact weighted total is
    divided before rounding to float64. The four-term symmetric average
    (`swma` and the weighted averages in RVI) and the DKX midpoint retain
    each weighted term's exponent when overflowing terms can cancel;
  - KST and Coppock carry oversized single-bar rates of change through their
    weighted windows and preserve the offset when opposite rates cancel; KST
    also carries them across legs so cancellation can reveal a finite result
    within or across legs, and its four-leg sum and the Rust KDJ J-line
    projection recover from overflowing intermediate products when the result
    fits in float64.
  - Connors RSI orders the one-bar price ratios before converting to percent and
    uses a wide quotient to distinguish ties caused by overflow or underflow.
  - RSI and CMO keep the Wilder gain and loss in a common scale when a close
    difference overflows. Connors RSI and StochRSI use the same state. TSI and
    SMI carry a common scale across both EMA cascades and read their ratios in
    that scale. TSI also scales its percent calculation if the multiplication
    would overflow before division. At period one, each EMA uses the current
    observation and SMI's price stages choose the scale from the current window.
  - SMI and its signal, TSI, TRIX, Mass Index, Keltner width, PPO with recursive
    MA types (1, 3, 4, 6, 7 or 8), and NATR retain the scale of decaying averages
    before taking a ratio. A cascade switches to a shared binary scale
    before subnormal rounding. Independent averages can keep different
    scales until the ratio is formed. A composed KAMA signal keeps its price
    differences in their original units when the average needs to change scale.
    Cached and pickled continuations
    carry those scales. The Rust `natr_resume` and `kcw_resume` families
    use the states from `natr_final_state` and `kcw_final_state`.
  - BRAR and Relative Vigor retain exponents through the window's weighted
    differences and read their ratio before rounding. The Relative Vigor signal
    retains the exponent of an overflowing ratio through its signal average. CMF retains exponents
    through the money-flow and volume sums on its recovery path. BETA admits
    adjacent prices before computing returns and retains the exponent of an
    overflowing return through the centred moments. Missing prices still yield
    a missing window;
  - a *recursion* (the EMA / Wilder family, DEMA / TEMA / T3, MACD, ADX) runs its plain
    steps, and a pass whose values tell an overflow is run again with steps that form
    a non-finite one from their scaled operands.

  Only a result that is itself past the range is `±inf`.
- **Running totals** — OBV, AD / ADOSC, PVT, WAD and ASI retain a cumulative total
  that leaves float64. WAD also forms oversized price increments at the total's scale.
  ASI retains the swing increment and total with a binary exponent when necessary.
  EFI scales the price change and volume independently when their product overflows,
  then retains the binary exponent through the EMA seed and updates. A total or EMA
  that returns to range is finite again. At period one, EFI uses the current force.
- **The Hilbert transform** (`ht_*`, `mama`, the MAMA type of `ma` / `mavp`) squares its
  in-phase and quadrature terms. Its discriminator steps them as they are while they
  are of a magnitude in `[2⁻³⁸⁰, 2⁴⁸⁰]`, and otherwise carries `re` / `im` scaled by a
  power of two that brings the terms into range — the same ratio, so the same period,
  wherever the plain arithmetic held. At the first price above `2¹⁰⁰⁰` in magnitude,
  the transform lowers its current state and subsequent inputs by `2⁻⁶⁴`. Its smoother
  and DFT sums can reach a few hundred times the price. The transform restores the
  units of each price-valued output on the row where it computes it.
- **Exponentially weighted moments** carry the means and moments with separate
  binary exponents once a pair of observations exceeds the normal working range.
  A variance can return to the float range as old weights decay, and standard
  deviation takes the square root before converting back to float64.
- **TA-Lib's absolute zero `1e-14`** (`TA_IS_ZERO`). Where it guards a quantity computed
  exactly — a bar's `high − low` (BOP), `high + low` (ACCBANDS), a window's exact sum of
  true ranges (ULTOSC) or of one-bar changes (KAMA), a prior price (BETA) — the zero is
  tested exactly; TA-Lib's constant would read every bar of prices below about `1e-14`
  as flat. Wilder's smoothed true range (`plus_di` / `minus_di` / `dx` / `adx` / `adxr`)
  decays after a flat run and never reaches zero, so there the test stays TA-Lib's at a
  price level of magnitude `1` or more and scales with the level below it.

Results outside the recovery conditions are unchanged bit for bit. Range recovery
runs where the plain value is not finite, a ratio's fitted operands round as the plain ones wherever
they are zero or of magnitude at least `2^(k−1022)` (`2⁻¹⁰¹⁸` for a ratio of 16 terms),
the Hilbert discriminator's scaling is exact (the period is the same wherever its plain
arithmetic held) and a price series is lowered only above `2¹⁰⁰⁰`, a running total's
scaled adds round as the plain ones for terms of magnitude at least `2⁻⁹⁵⁸`, and an
exact zero test agrees with TA-Lib's wherever a guarded quantity is zero or at least
`1e-14` (every series quoted to a tick of `1e-14` or coarser).

### Why two methods

A directive kernel is resumed from carried
state and refreshed live, so it must reach a window by the same arithmetic on every path;
the absolute row position is already part of that state (it is what a bounded frame or
a slice keeps), and shifting by the anchor-row value costs no more than the raw moments.
The window API (`rolling` / `expanding` `var()` / `std()` / `sem()`) is a stateless
snapshot whose contract is that a window's value depends on its values alone — the same
for a series, a slice of it, a bounded frame or a fresh series of those rows — so it
cannot shift by a value chosen by absolute position. It keeps exact `Σx` and an exact
`Σx²` (each square split into its rounded value and its rounding error, summed apart)
and forms `n·Σx² − (Σx)²` from their canonical words: rounded once by FMA with the
low-order terms added, or, within `2⁻⁴⁰` of cancellation, summed exactly. That is within
an ulp or two of the exact variance, exactly `0` for a constant window, and a function of
the window's values only; amortized O(n) across both ordinary and extreme-magnitude inputs
(ordinary windows run in one sliding pass; windows whose sums leave the trusted range
either prove constant in amortized O(1) or hand off to segment-amortized scaled / wide
sliding sums that rebuild at most once per window length, or doubling segments for
expanding windows).

A window with a constant series (zero variance, tested exactly) has `correl` and `beta`
`0` — TA-Lib's result there, which TA-Lib reaches through an absolute `1e-14` threshold
on the raw-moment denominator, so it also returns `0` for a small but genuine variance
(e.g. FX-scale returns); volas does not.

`mfi` likewise gives `0` only for a window whose money flow sums to exactly `0`. TA-Lib's
MFI returns `0` whenever the window's total flow is below `1.0`, an absolute threshold in
price × volume units, so its result changes with the volume's unit (a feed quoting
volume in thousands, or a low-priced instrument, reads `0`); volas's MFI is the same
for the same prices whatever the volume's scale.
