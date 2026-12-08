# Operators and aggregation

## Comparisons return a non-nullable bool mask

```py
>>> s = volas.DataFrame({'a': [1, None, 3]})['a']
>>> (s > 0).to_list()
[True, False, True]                       # the missing row is False, not <NA>
```

pandas-nullable would give `[True, <NA>, True]` (three-valued). volas keeps masks
**free of NA** so that `df[mask]`, `.where`, and masked assignment are always total
(every row is selected or not — never "unknown"). A missing value compares `False`
for `==`/`<`/…​ and `True` for `!=`, following IEEE / numpy.

*Gotcha:* if you are migrating from pandas nullable `Int64`, a comparison that you
expected to propagate `<NA>` will instead resolve to `False`/`True`. This is
documented and intentional; it is what keeps the boolean-mask contract simple.

A comparison never produces an NA mask, but you *can* build a bool column that
carries `volas.NA` (e.g. `DataFrame({'m': [True, None, False]})['m']`). Using such
a mask to filter (`df[mask]`), condition (`.where` / `.mask`), or assign is
**rejected** — not silently read as `False`:

<!-- doc-example: setup
df = volas.DataFrame({'sig': [True, None, False], 'px': [1.0, 2.0, 3.0]})
-->
```py
>>> m = volas.DataFrame({'m': [True, None, False]})['m']
>>> df[m]
ValueError: boolean mask/condition contains volas.NA; an unknown signal is not
            treated as False — fill or drop the NA before masking
```

An unknown signal must not silently act like a deliberate negative — in a live
system that would turn a data gap into a trade decision. Fill or drop the NA
(`m.fillna(False)` / `m.dropna()`) to state your intent explicitly.

A **directive** boolean is such a signal, so it does carry `volas.NA`: a comparison
or cross with a missing operand (the warm-up rows of `df['close > ma:20']`) is
missing, and `~ & | ^` in a directive use Kleene logic (see
[Directives](../docs/directives.md#operators)). Filtering by it therefore needs the
explicit `fillna(False)` too.

## Numeric operations on non-numeric columns raise

A `str` or `datetime` column has no numeric meaning, so arithmetic and numeric
reductions raise instead of funneling to `NaN`:

```py
>>> volas.DataFrame({'sym': ['a', 'b']})['sym'].sum()
TypeError: a numeric operation is not supported on a str column
>>> volas.DataFrame({'sym': ['a', 'b']})['sym'] + 1
TypeError: ...
```

This is stricter than pandas (whose `str.sum()` concatenates), and on purpose: in a
quant pipeline a string column reaching a numeric kernel is a bug, and a loud error
is far better than a silent `0.0` or an all-`NaN` column.

*Gotcha:* this also applies inside the directive engine — `ma:20@symbol` over a
string `symbol` column raises rather than producing a silent all-`NaN` feature.

A `DataFrame` reduction reads its numeric and bool columns and skips the rest, per
column (`axis=0`) and over every cell (`axis=None`, what `np.sum(df)` asks for)
alike. pandas 3 reduces a frame's `str` or `datetime` column under `axis=None` too
(and so raises, or concatenates); volas pools only the columns `df.sum()` reads, in
their common dtype:

```py
>>> np.sum(volas.DataFrame({'qty': [1, 2], 'sym': ['a', 'b'], 'px': [0.5, 1.5]}))
np.float64(5.0)
```

Real parameters to `quantile`, `ewm` and `clip` reject complex numbers,
masked values and nested arrays with `TypeError`. Boolean `clip` bounds,
including those stored in zero-dimensional arrays, require boolean columns.
[Scalar parameter rules](../docs/pandas-compatibility.md#indexing--selection)

## int `min` / `max` over an all-NA column

A reduction with no surviving value returns `np.float64(nan)` (reductions return
numpy scalars, and numpy int has no missing representation) — pandas's
numpy-backed behaviour. pandas's *nullable* backend returns `pd.NA` instead;
volas deliberately keeps the numpy-scalar boundary.

## Whole-column floating-point sums and products

NumPy array sums may use partial pairwise summation, which still rounds
intermediate sums. volas `sum()` and `cumsum()` round the exact total or prefix
once to the result dtype. For example, summing `[2.0**60, 1.0, -(2.0**60)]`
as a float64 Series returns `1.0`. This also applies when NumPy calls the
volas methods, such as `np.sum(series)`.

Float `prod()` and `cumprod()` keep a separate binary exponent. The last
prefix of `[2.0**1023, 2.0**1023, 2.0**-1023]` is `2.0**1023` even though
the second prefix rounds to infinity. See the
[Series API](../docs/series-api.md#floating-point-sums-and-products) for the
rounding bound and range behavior.

## Window aggregations (`rolling` / `expanding`): deliberate divergences

The window API is pandas-aligned and differential-tested method by method
(`test_audit_window.py`), with these deliberate departures:

- **`sum()` / `mean()` are exact.** Each window's sum is the correctly rounded exact
  sum of its present values (`math.fsum`), however the window was reached: an
  outlier that has left the window leaves no trace, even two of different magnitudes
  (`[1.1, 1e35, 1e20, 1.3, 2.7, 3.1, 4.9]`, `rolling(4).sum()` ends at `12.0`). A mean
  is that exact sum over the count. Window sums and means retain small terms
  through intermediate overflow. Window and whole-column skewness retain small
  asymmetries whenever third central moment terms cancel, in ordinary and
  extreme ranges alike. An expanding window keeps every value, so once
  its exact sum needs more than two words (an extreme value far from the rest's
  magnitude) each later row is summed exactly the slow way, at several times the
  per-row cost of the compensated add. pandas's Kahan-compensated running sum keeps one
  compensation word and can lose a window to such outliers. `var()` / `std()` /
  `sem()` are the window's centred variance from its exact sums of values and squares
  (within an ulp or two of exact, exactly 0 for a constant window, the same bits on a
  slice or a bounded frame — see [centred moments](../docs/indicator-inputs.md#why-two-methods)),
  where pandas's running moments lose digits when a window's mean dwarfs its spread.
  A window whose sums leave the float range — squares of values beyond `1.3e154` or of
  deviations below `1.5e-162`, or a sum past `1.8e308` — is computed from its own rows
  with range recovery. `[1e308, 1e308]` has the
  mean `1e308`, `[1e160, 2e160]` the standard deviation `7.07e159` (pandas 3.0.3:
  `inf`), and `[1e-200, 2e-200]` the standard deviation `7.07e-201` (pandas 3.0.3:
  `0.0`). Only a statistic that is itself past the range is `inf` or `0` (the variance
  of those windows). `skew()` / `kurt()`, `ewm(...).std()` and the whole-column
  `Series.var()` / `std()` / `sem()` / `skew()` / `kurt()` / `cov()` (and their
  `DataFrame` forms) follow the same rule, and so do `Series.mean()` /
  `DataFrame.mean()` and `ewm(...).mean()`
  (`[MAX, MAX, MAX/2]` has the mean `1.498e308`; pandas 3.0.3: `inf` for both):
  pandas 3.0.3 returns `nan`, `inf` or `0.0` for values near `1e±160`
  (`kurt` already near `1e±80`). The covariance window also recovers when
  the sum of deviation products overflows before division by its degrees of
  freedom. Both window and whole-column covariance retain small cross products
  after larger terms cancel. See [centred moments](../docs/indicator-inputs.md#centred-moments).
- **Whole-column reductions keep infinities as values and skip NaN.** Variance is NaN with an infinite input, and covariance is NaN if an infinity remains after dropping NaN pairs.
  `quantile` returns an infinite endpoint at an exact rank, and returns its sign when interpolating with one infinity or two matching infinities. Opposite infinities yield NaN.
- **A correlation does not depend on its inputs' scale and stays within `[-1, 1]`.**
  `Series.corr`, `rolling(...).corr`, `expanding(...).corr` and `ewm(...).corr` recover near the float range limits and clamp the rounded ratio. Whole-column, rolling and expanding correlation retain small cross products through cancellation and can recover underflowed cross products even with normal variances.
  EWM distinguishes a nonconstant series whose variance rounds to zero from a constant series with undefined correlation. Very small recursive `alpha` can yield a nonzero standard deviation and a defined correlation even when the variance rounds to zero. `bias=False` applies the correction at the wider scale.
  pandas 3.0.3's window correlations can return `0.0` (`rolling`, values near `1e100`), `inf` (near `1e-100`) or `nan` (near `1e160`) there.
- **EWM means and unbiased moments hold the previous result across missing rows.** With `ignore_na=False` the next observation uses the decayed old weights even when they fall below float64 range. A large prior mean can therefore still contribute after a long gap.
  The adjusted EWM sum keeps an overflowing subtotal at a wider scale so decay or cancellation can bring later results back into float64 range.
- **`count()` / `nunique()` return `int64`** with native NA in the warm-up
  region. pandas returns `float64` (NaN-padded) because numpy ints cannot hold
  a missing value; volas ints can, so a count is an integer. volas counts only
  finite inputs; pandas 3.0.3's `count()` also counts infinities because it builds
  the non-NA mask before preparing window values.
- **Central moments preserve precision when the mean dwarfs the spread.** Whole-column
  reductions, short-window `skew()`, `kurt()`, `cov()` and `corr()`, and EWM
  moments (`var()`, `std()`, `cov()`, `corr()`) retain the mean's residual in
  each deviation. Long windows center exact power and product
  sums before reading the moment. pandas's rounded power sums can lose ~8
  significant digits when centering (a price series at 42.60 ± 0.1 is enough
  to move its kurtosis by 0.4%). Differential tests compare against pandas
  with a tolerance and check volas against the closed form.
- **`skew()` keeps working after an NA gap at `min_periods < 3`.** pandas's
  sliding skew kernel goes permanently NaN for every window after an interior
  NA gap in that configuration (kernel-state bug); volas emits the correct
  per-window value.
- **`rank()` with `center=True` at the trailing edge.** Both rank each window's
  last value. Where the centered window is clipped at the end of the data, pandas
  3.0.3 still counts rows that have left the window (it can emit a rank above the
  window's own `count()`); volas ranks within the clipped window.
- **EWM correlation divides by standard deviations separately** to avoid overflow
  or underflow in their product. Equal variances use `cov / variance` for exact self-correlation.

## Integer exactness

The [numeric precision and conversions guide](../docs/pandas-numeric-precision.md)
covers these differences in detail.

- <a name="indicator-arithmetic-at-extreme-magnitudes"></a>[Indicator arithmetic at extreme magnitudes](../docs/pandas-numeric-precision.md#indicator-arithmetic-at-extreme-magnitudes), including [power-of-two recovery for linear regression and CORREL](../docs/indicator-inputs.md#centred-moments). The wide CORREL directive uses the common variance directly when both variances are equal.
- <a name="integer-overflow-raises"></a>[Checked integer overflow](../docs/pandas-numeric-precision.md#integer-overflow-raises)
- <a name="integer-results-are-exact-float64-math-past-2⁵³-raises"></a>[Exact integer results and float64 limits](../docs/pandas-numeric-precision.md#integer-results-are-exact-float64-math-past-2⁵³-raises)
- <a name="conversions-are-lossless-or-raise"></a>[Lossless dtype conversions](../docs/pandas-numeric-precision.md#conversions-are-lossless-or-raise)
- <a name="float-round-is-the-correctly-rounded-decimal"></a>[Correctly rounded decimals](../docs/pandas-numeric-precision.md#float-round-is-the-correctly-rounded-decimal)
- <a name="float_format-precision-stops-where-a-float64-does"></a>[Float format precision limits](../docs/pandas-numeric-precision.md#float_format-precision-stops-where-a-float64-does)

## A missing value has no truth value

In volas, Series `&` / `|` / `^` raise `TypeError` for a boolean paired with
an integer in either operand order. Cast integers with `ints.astype("bool")`
for truth or booleans with `flags.astype("int32")` or `flags.astype("int64")`
for integer bit operations.

Boolean pairs use Kleene logic. For example, `True & volas.NA` is `volas.NA`
and `False & volas.NA` is `False`. Integer pairs use the wider width and
propagate missing values. A Python `int` scalar uses the Series' integer
width and raises `OverflowError` if it is out of range. NumPy integer scalars
follow the integer width rules. Unary `~` preserves width and validity.
Untyped missing scalars such as `None`, floating `NaN` and `volas.NA`
preserve the Series dtype. See the [Series bitwise rules](../docs/series-api.md#bitwise-operators).

Float, text, and datetime columns and present scalars of those types raise
`TypeError` in bitwise operations. A one-element Series can be converted to
`bool` when it holds a present bool or integer. A single missing cell raises
`TypeError`, and any other Series length raises `ValueError`. Series and
DataFrame `any` / `all` skip missing cells and support numeric and boolean
columns.

Window computations treat NaN and ±inf as missing inputs. One intentional pandas
3.0.3 exception is `rolling.count()` / `expanding.count()`: pandas builds a
`notna()` mask before preparing numeric window values and therefore counts raw
infinities; volas excludes them. pandas `sem()` inherits that raw-infinity
count in its `std / sqrt(count)` denominator. Compare `count()` and `sem()`
against pandas after replacing ±inf with NaN. Element-wise column arithmetic and comparisons keep IEEE behavior.
