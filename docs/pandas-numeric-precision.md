# Numeric precision and conversions

An integer is an exact value, so volas never changes one silently: where pandas /
NumPy would wrap, round or saturate, volas computes exactly or raises.

## Indicator arithmetic at extreme magnitudes

Price midpoints, weighted prices and money-flow ratios recover representable
results when intermediate arithmetic overflows. ATR keeps an out-of-range value
through Wilder smoothing so NATR and Keltner channels can use it before rounding.
KAMA, mean absolute deviation, band width and stochastic ratios also recover
representable results. The directional movement family and Mass Index carry
scaled differences through smoothing. CHOP, Vortex, IMI, ULTOSC, Supertrend
and the TTM Squeeze flag also read true ranges and differences before rounding
them to infinity. RSI, CMO, Connors RSI, StochRSI, TSI, SMI, Relative Vigor,
BRAR and beta also recover when finite prices have an overflowing difference.
EFI, EMV, ASI, WAD, Acceleration Bands, SAR and SAREXT recover values after an oversized term or stop.
EMV retains subnormal volume scaling and Keltner width can use a multiplier whose doubling exceeds float64.
WVAD, the AD close-location indicators, BOP, CHOP, MIKE and BBI retain subnormal inputs to their formulas.
WVAD, RSV and KDJ, SMI, ROCR100, NATR, BRAR, VR, RSI, IMI, ±DI and ULTOSC recover representable results when a quotient underflows before multiplication.
AD, ADOSC, CMF and III retain small close-location terms after cancellation. III preserves representable flow through a subnormal or rounded-to-zero quotient. EMA seeds, including cascade seeds, keep a separate exponent when an ordered subtotal overflows.
VR, Vortex, BRAR and Relative Vigor recover ratios when one side rounds to zero. BRAR also preserves subnormal remainders after overflowing differences cancel. Bollinger edges, ULTOSC, ALMA and multiplied standard deviation recover representable extreme-scale values.
Candlestick signals recover after an overflowing body, shadow, range, or threshold.
Period-one EMA and EFI use the current observation. Connors RSI preserves extreme return ordering. KST can average oversized rates of change, and CHOP can take the logarithm of a quotient outside the normal float64 range.
Cached recursive MAVP uses the same overflow recovery through its
[history checkpoints](directives.md#refresh-cost).
See the [indicator input reference](indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way).

## Integer overflow raises

pandas and NumPy wrap int64 arithmetic modulo 2⁶⁴ (`max + 1 == min`,
`abs(min) == min`). Every volas integer kernel is checked instead and raises
`OutOfBoundsError` (an `OverflowError`), identically in debug and release builds: `+ - *`, `sum` / `prod`,
`cumsum` / `cumprod`, `diff`, `abs`, `round` to a negative number of decimals, and
`//` (`min // -1`). int32 operands overflow at int32 (int32 `sum` / `prod`
accumulate in int64, like pandas). A missing cell is never computed, so its
placeholder never raises.

```py
>>> s = volas.DataFrame({'a': [2**63 - 1]})['a']
>>> s + 1
OverflowError: int64 overflow in `+`; integer results never wrap — cast to
               float64 first if an approximate result is acceptable
```

## Integer results are exact; float64 math past 2⁵³ raises

NumPy compares and reduces int64 through float64 in many places, so `2**53 + 1`
and `2**53` compare equal and `nlargest` / `df.max()` can return the wrong row or
value. volas decides per operation by the kind of result it produces:

| operation | integer input |
|---|---|
| `== != < <= > >=` (int vs int, int vs float, Series or scalar, and in a directive — whose integer literals are exact int64), `between`, `is_monotonic_*`, `nlargest` / `nsmallest`, `sort_values`, `rank`, `idxmin` / `idxmax`, `cummin` / `cummax` | **exact** — compared in the integers' own order (an int against a float by exact value, so `2**53 + 1 > 2**53`) |
| `sum` / `prod` / `min` / `max` (Series and DataFrame), `cumsum` / `cumprod`, `+ - *`, `//` (int // int; an integer operand past int64 converts to float64 exactly or raises `PrecisionLossError` — a `ValueError` — as in a comparison), `abs`, `round`, `diff`, `fillna` / `where` / `mask` with an integer fill | **exact** — computed in int64 (int32 where pandas keeps it), checked for overflow |
| a DataFrame `sum` / `min` / … over int **and** float columns | float64 result; each integer converts exactly or raises `PrecisionLossError` (`ValueError`) |
| `mean`, `var`, `std`, `median`, `quantile`, `sem`, `skew`, `kurt`, `describe`, `corr` / `cov`, the math transforms (`sqrt`, `floor`, `exp`, …), `/`, `//` by zero, `+ - *` with a float operand, `clip` with a fractional bound, `interpolate`, every `rolling` / `expanding` / `ewm` aggregation except `count` / `first` / `last`, directive arithmetic (`+ - * /`, unary `-`) and inputs to indicators that consume Float64 | **float64 math** — a present int64 with `|x| > 2⁵³` raises `PrecisionLossError` (a `ValueError`, because its float64 image is not the value); within `±2⁵³` every integer and its neighbours are exact, so the result is the float64 result of the true input |

For declared indicator inputs consumed as Float64, admission checks the entire
visible int64 input range before narrowing the evaluation window. An out-of-range
integer raises even if that row would go unread. Direct int64 input to
`increase:1@close` keeps integer ordering. In batch and cached execution,
`[2**53, 2**53 + 1]` yields `[NA, True]`. A nested indicator that consumes
Float64 still checks its own declared inputs.

For integer `//`, the float64 rule applies when a present dividend has a present
zero divisor. For example, `[NA, 2**53 + 1] // [0, 2]` produces the integer result
`[NA, 2**52]`. A present dividend divided by zero still promotes the whole result.

pandas returns a float computed from the rounded input in the last row of the table.

## Conversions are lossless or raise

One conversion rule serves every target-typed write (`iat` / `iloc` / `at` / `loc`
with a scalar or an array, Series and mask assignment, dict / `Row` / DataFrame
`append` and the row replacement of a repeated label, the live time-frame fold),
column ingress (lists, tuples, NumPy arrays of any kind), and `astype` between
numeric dtypes:

| source → target | converts | raises |
|---|---|---|
| int → float64 / float32 | exactly representable (`2**60`) | `PrecisionLossError` (`ValueError`) otherwise (`2**53 + 1` → float64, `2**24 + 1` → float32) |
| float → int64 / int32 | integral and in range (`5.0`) | `PrecisionLossError` (`ValueError`) for a fraction (`2.5`), `InvalidCastValueError` (`ValueError`) for `NaN`, `OutOfBoundsError` (`OverflowError`) out of range (`1e20` or `±inf`) |
| int64 → int32 | in range | `OutOfBoundsError` (`OverflowError`) |
| float64 → float32 | rounds to the nearest float32 (float precision) | `OutOfBoundsError` (`OverflowError`) for a finite value past float32 (`1e300`, never `inf`) |

pandas / NumPy round, saturate or wrap in these cases. For volas ingress:

- A NumPy array supplying a column must be 1-D. An array inside a list of column
  values must be 0-D.
- An integer past int64 raises `OutOfBoundsError` (`OverflowError`). Unsigned arrays widen to int64
  if every value fits.
- integers mixed with floats infer float64 (like pandas) only when every integer
  is exact in float64, else `PrecisionLossError` (`ValueError`);
- tuples and `object` arrays follow the list rules (so `Decimal` raises everywhere);
- complex values raise `TypeError` (pandas keeps `complex128`).

Cell assignment, dict append values, comparisons, arithmetic, logical operators,
`replace`, `fillna`, `where` and `mask` reject Decimal, complex and timedelta
scalars before numeric conversion or NaN detection. A datetime scalar belongs
to a datetime column. A numeric scalar cannot be interpreted as an epoch when
used as a datetime cell value or compared with a datetime column.

`astype('int64')` and `astype('int32')` from a float require exact integral
values: a fractional float (`2.7`) raises `PrecisionLossError` (`ValueError`),
and a value past the target integer range raises `OutOfBoundsError` (`OverflowError`)
instead of saturating. Floating-point columns
(`float32` / `float64`) cannot be cast with `astype('datetime64[...]')` and raise
`DTypeError` (`TypeError`) (use `to_datetime` for float epochs). An explicit float-to-int cast
raises `InvalidCastValueError` (`ValueError`) for valid `NaN` and `OutOfBoundsError` (`OverflowError`) for `±inf`.
Text `astype('float32')` rounds directly to float32 and raises for numeric
overflow (`'1e400'`). A float32 column clipped with a bound outside the float32
range returns float64. See [numeric conversions](pandas-compatibility.md).
`clip` treats bool values as `0` and `1` and uses float64 for any bound outside those two values, keeping `volas.NA` for missing cells.

`read_csv` never rounds an integer token either: a column whose integer tokens
float64 cannot hold exactly (past int64, or past 2⁵³ next to a float token) is read
as text, losslessly — pandas reads `uint64` / `object` or rounds to float64. Finite
decimal or exponent tokens that overflow float64 (such as `1e400`) also fall back to
text rather than becoming `±inf`, whereas explicit infinity literals (`inf`,
`-Infinity`, etc.) parse as `float64` infinity. A
`nan` token is parsed as a valid floating-point `NaN` (including with
`keep_default_na=False`, unless listed in `na_values` or converted via
`nan_to_na=True`), and an NA token in a `True` / `False` column is a missing bool
rather than a literal.

## Float `round` is the correctly rounded decimal

pandas rounds a float column through NumPy, which scales by a float `10^k`, rounds to an
integer and scales back. Each step rounds, so the result is not the decimal value asked
for: `2.675` (stored as `2.67499999…`) rounds to `2.68`, `1e300` at 10 places becomes
`inf` (the scaled value overflows) and any value at 400 places becomes `NaN`. volas
returns Python's `round`: the float nearest to the exact value rounded half-to-even at
the `k`-th decimal place (for float32, the float32 nearest to that decimal). A value
whose scaled form would overflow is already whole at that precision and comes back
unchanged, and a result past the dtype's range raises `OverflowError`.
`decimals` follows `__index__` with bools excluded.

```py
>>> s = volas.DataFrame({'x': [2.675, 1e300, 1.25]})['x']
>>> s.round(2).to_list(), s.round(10).to_list()[1], s.round(400).to_list()[2]
([2.67, 1e+300, 1.25], 1e+300, 1.25)
```

## `float_format` precision stops where a float64 does

`to_csv` / `to_string` take the printf forms `%[.N]f`, `%[.N]e` and `%[.N]g`. pandas
passes any `N` to the formatter, so `'%.100000000f'` writes a hundred megabytes of zeros
per cell. volas accepts `N` up to 1074 — the decimal places of the smallest float64, past
which no value has a digit — and raises `ValueError` beyond it.

[Type-system comparison](https://github.com/kaelzhang/volas/blob/main/PANDAS-DIFFERENCES.md)

`clip` compares bounds before converting to a column dtype. An integer bound keeps
its value when clipping an integer column. If clipping requires floating storage,
an integer bound must fit the output dtype exactly. A typed Series operand in
`fillna`, `where`, or `mask` uses the numeric supertype for mixed numeric dtypes;
`bool` columns are strict and accept only `bool` scalars, Series, or arrays
(passing integer `0`/`1` or other numeric inputs raises `DTypeError`). With
`limit=0`, `fillna` validates its argument and preserves the dtype and values.
