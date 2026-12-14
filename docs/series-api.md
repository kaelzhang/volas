# Series API

`df[col]` and `df[directive]` return a `Series` — a named 1-D column whose API is
pandas-compatible: arithmetic / comparison operators, `.sum()` /
`.mean()` / `.std()` / …, `.shift()` / `.diff()` / `.fillna()`, `.iloc` /
`.loc`, `.to_numpy()` / `.to_list()`. See
[the rest of the pandas-compatible API](pandas-compatibility.md#the-rest-of-the-pandas-compatible-api)
for the full list. There is no public `Series` constructor — a `Series` is
always obtained by indexing a `DataFrame`.

Derived Series preserve checked index labels: selecting a row twice raises
`ValueError`; a reverse slice or sort raises if its resulting datetime labels
no longer strictly increase. Datetime labels always strictly increase without NaT. Integer and
string labels may be reordered while they remain unique; the source is unchanged.

```py
s = df['close']
s.name                 # 'close'
(s - s.shift(1)).mean()
df['ma:5 > ma:20']     # a directive likewise returns a Series (here a bool one)
```

NumPy's reduction functions are the Series methods: `np.sum(s)`, `np.mean(s)`,
`np.min(s)`, `np.max(s)`, `np.prod(s)`, `np.any(s)` and `np.all(s)` skip missing
values exactly like `s.sum()` …, and `np.std(s)` / `np.var(s)` are the population
forms `s.std(ddof=0)` / `s.var(ddof=0)` (NumPy's default `ddof`; the methods default
to the sample form, `ddof=1`). The methods accept what NumPy passes — `axis=None` or
`0`, `dtype=None`, `out=None`, `keepdims=False` — and raise for anything else; a
`DataFrame` follows the same rule (see
[the rest of the pandas-compatible API](pandas-compatibility.md#the-rest-of-the-pandas-compatible-api)).
A binary operator takes
an equal-length 1-D array, list or tuple on either side, paired by position
(`s + arr`, `arr + s`, `s > arr`, `np.float64(2) * s`), and returns a `Series`; a
ufunc called by name (`np.sqrt(s)`, `np.isnan(s)`) takes the values and returns an
array.

```py
import numpy as np

assert np.sum(s) == s.sum() and np.std(s) == s.std(ddof=0)
arr = np.ones(len(s))
assert (arr + s).equals(s + arr)        # a Series from either side
assert (-s).equals(s * -1)              # unary minus keeps the dtype
```

Beyond pandas, a `Series` also exposes the 15 TA-Lib **Math Transform** functions
as methods — `acos` `asin` `atan` `ceil` `cos` `cosh` `exp` `floor` `ln`
`log10` `sin` `sinh` `sqrt` `tan` `tanh`:

```py
df['close'].ln()
df['high'].sqrt()
```

A `datetime64[ns]` Series exposes the pandas `.dt` accessor: calendar
components (`year` `month` `day` `hour` `minute` `second` `microsecond`
`nanosecond` `quarter` `dayofweek` `dayofyear` `days_in_month`), calendar
predicates (`is_month_start` … `is_year_end`, `is_leap_year`), names
(`day_name()` / `month_name()`), formatting (`strftime(fmt)`), bar alignment
(`floor(freq)` / `ceil(freq)` / `round(freq)` / `normalize()`), and
`isocalendar()`. A missing element yields `NA` in every component:

<!-- doc-example: setup
df = DataFrame({'time': ['2024-01-02 09:30:00', '2024-01-02 09:47:00'], 'close': [1.0, 2.0]})
-->
```py
t = volas.to_datetime(df['time'])
t.dt.hour                  # int64 Series, 0..23
t.dt.dayofweek             # Monday=0 .. Sunday=6
t.dt.floor('15min')        # datetime Series aligned to the 15-minute bar
```

Integer subscripts on a Series read and write by position. Use `series.loc[k]`
to address an integer label. On a `DatetimeIndex`, text with nonzero fractional
digits beyond nanoseconds (position 10+) raises `KeyError` on exact lookup
(`s.loc[T]`, `s.at[T]`), while label slicing `s.loc[T:]` starts at the first label
`>= T` (`ceil`) and `s.loc[:T]` ends at the last label `<= T` (`floor`). Comparing
a datetime Series with such text evaluates exactly against `floor` / `ceil`
(`>=`/`>` use `ceil`, `<=`/`<` use `floor`, `==` all `False`, `!=` all `True`,
preserving NA), while writes and value creation still raise `PrecisionLossError`
(trailing zeros are exact). `Series.isin` accepts 1-D list-like containers —
lists, tuples, ranges, `set` / `frozenset`, `Series`, and 1-D NumPy/pandas/Arrow
arrays — and rejects scalars, strings, generators, and dict views with
`TypeError`. Element matching follows `==` admission (parsing datetime text with
`==`'s rules and raising `DTypeError` on incompatible dtypes, including `NaT` on
non-datetime Series). Linear `series.interpolate()` fills interior
gaps and leaves leading and trailing gaps missing. For pandas' default
trailing fill, use `series.interpolate().ffill()`. See
[Differences from pandas](https://github.com/kaelzhang/volas/blob/main/PANDAS-DIFFERENCES.md#at-a-glance).

## Bitwise operators

volas applies the same dtype rule to both operand orders for `&`, `|` and `^`,
including Series, scalars, and arrays or lists. Two boolean operands use Kleene
logic. Two integer operands use bitwise operations at the wider width and
propagate missing values.

Mixing a boolean and an integer raises `TypeError`. Use
`flags & ints.astype("bool")` to test truth. The cast maps nonzero integers to
`True`, zero to `False`, and preserves missing cells. Use
`flags.astype("int32") & ints` or `flags.astype("int64") & ints` for integer
bitwise operations.

A Python `int` scalar uses the Series' integer width. With an `int32` Series,
`s & 1` returns `int32` and `s & 2**31` raises `OverflowError`. A NumPy scalar
or zero-dimensional array with dtype `int32` or `int64` retains that width for
promotion.

Unary `~` preserves the boolean or integer dtype and validity. Float, text and
datetime columns and present scalars of those types raise `TypeError`. Untyped
missing scalars such as `None` and `volas.NA` keep the Series
dtype. In a boolean result, `False & volas.NA` is `False` and
`True | volas.NA` is `True`.

## Floating-point sums and products

For a `float32` or `float64` Series, `sum()` and each prefix of `cumsum()`
round the exact sum directly to the column dtype, with ties to even. A small
term survives cancellation even if an earlier prefix rounded to infinity.
These operations share the arithmetic used by [exact window sums](indicator-inputs.md#exact-window-sums).

`prod()` and each prefix of `cumprod()` keep a separate binary exponent
and round the magnitude to the column dtype at output. For `n` finite nonzero
factors and `u = 2⁻⁶³`, the internal magnitude bounds are at least
`(1 − u)ⁿ` and at most `(1 + u)ⁿ` times the exact magnitude. The output
rounds the lower bound to nearest, ties to even, using the upper bound if the
lower bound rounds to zero. Thus the pre-output relative error is at most
`(1 + u)ⁿ − 1`, plus the destination rounding error of at most half a step
of its floating-point grid at the rounded bound. A finite nonzero product
rounds to zero or infinity only when the bounds certify that the exact
product rounds out of range. If the bounds straddle a range threshold, the
result stays finite and nonzero within the same error bound.

All four methods skip NA by default. The cumulative methods emit NA at gap rows
and retain the accumulator. Valid NaN propagates by default and can be omitted or
rejected with `nan_policy`. Input infinities follow IEEE arithmetic,
so adding opposite infinities or multiplying infinity by zero produces NaN.
With the default `min_count=1`, a sum or product with no participating values
returns NA. With `min_count=0`, the empty sum is zero and the empty product is
one. Integer arithmetic keeps its checked overflow behavior.

## Series.from_arrow

`Series.from_arrow(data, name=None, *, copy=False, max_bytes=None, nan_to_na=None) -> Series`

A **volas-specific static method** that builds a `Series` from any object exposing the
Arrow **C-Data** array protocol (`__arrow_c_array__`) or from a
`pyarrow.ChunkedArray`. Imports borrow matching buffers by default (`copy=False`),
with a fresh `RangeIndex`. Multiple chunks materialize into one column within
the import budget. Unsupported input types raise `TypeError`. Malformed Arrow
data raises `ValueError`, as in [`DataFrame.from_arrow`](dataframe-api.md#dataframefrom_arrow).

- **data** an object implementing `__arrow_c_array__`, or a `pyarrow.ChunkedArray`.
- **name?** `str | None = None` the name for the resulting `Series`.
- **copy** keyword-only `bool = False`. `True` takes an owned snapshot. Arrow data is immutable: the producer and every alias must never write borrowed memory while imported objects or views survive. Conversion layouts still copy.
- **max_bytes** keyword-only `SupportsIndex | None = None`. The most bytes the import may materialize, read and bounded as in [`DataFrame.from_arrow`](dataframe-api.md#dataframefrom_arrow).
- **nan_to_na** keyword-only `bool | None = None`. Default (`None` or `False`) preserves valid Arrow floating-point `NaN`; `True` converts valid floating-point `NaN` to NA. Source nulls stay NA. See [NA and NaN at import and export](interop.md#na-and-nan-at-import-and-export).

<!-- doc-example: setup
import pyarrow as pa
pa_array = pa.array([1.0, 2.0])
-->
```py
s = Series.from_arrow(pa_array, name='close')   # pyarrow.Array -> Series
```

## series.to_numpy(dtype=None, na_value=...) -> np.ndarray

Dense numeric and bool columns keep their width and dtype. A bare export of a
nullable integer or bool column raises `DTypeError` (a `TypeError`). You can fill NA in the
requested dtype with `na_value`, or preserve it using `dtype="object"`. A fill
only affects NA. An ordinary floating array represents both NA and valid NaN
as NaN. Datetime exports use `NaT` for missing instants.
A bare string export preserves `volas.NA` in its object array.

<!-- doc-example: illustrative -->
```py
from volas import DataFrame, NA

s = DataFrame({'qty': [2**53 + 1, None]})['qty']
s.to_numpy()                           # DTypeError (TypeError)
s.to_numpy(dtype='int64', na_value=0)  # array([9007199254740993, 0])
assert s.to_numpy(dtype='object')[1] is NA
```

`series.to_masked_array()` returns a one-dimensional NumPy masked array with
separate validity and values. The [NumPy export rules](interop.md#numpy-export-rules)
also apply to `np.asarray(series)` and `df.exec(directive, dtype=..., na_value=...)`.

## series.to_pandas(dtype_backend='numpy_nullable') -> pandas.Series

Export to a `pandas.Series` — the single-column form of
[`df.to_pandas`](dataframe-api.md#dfto_pandasdtype_backendnumpy_nullable---pandasdataframe),
with the same backends (`'numpy_nullable'`, `'numpy'` and `'pyarrow'`). It
keeps the index in its own zone and preserves the Series name. The `'numpy'`
backend raises `PrecisionLossError` (a `ValueError`) when a nullable integer column
must be promoted to float64 and contains a value that `float64` cannot hold exactly
(every integer within `±2**53` is exact; outside, values like `2**53 + 1` raise
while exact values such as `2**60` are accepted). pandas is imported lazily.

<!-- doc-example: illustrative -->
```py
series.to_pandas()                           # nullable dtype with a separate mask
series.to_pandas(dtype_backend='pyarrow')    # Arrow-backed dtype
```

## series.to_arrow() -> pyarrow.Array

A **volas-specific** export of the column to a `pyarrow.Array`, **zero-copy** where
the dtype matches (the numeric / string / datetime buffer is shared; `bool` and the
null bitmap are repacked). Requires `pyarrow` (imported lazily). It is a convenience
over volas's Arrow **C-Data** bridge: any Arrow consumer can read the series directly
through the standard `__arrow_c_array__` PyCapsule protocol.

```py
import pyarrow as pa
from volas import DataFrame

series = DataFrame({'value': [1.5, 2.0]})['value']
arr = series.to_arrow()    # -> pyarrow.Array (shares the buffer)
arr = pa.array(series)     # identical, via the __arrow_c_array__ protocol
```

Returns a `pyarrow.Array`. The column also exports zero-copy to NumPy / PyTorch / JAX
via DLPack (`np.from_dlpack(series)`) — see
[Arrow & DLPack interop](interop.md#arrow--dlpack-interop-zero-copy).


`nlargest(n)` and `nsmallest(n)` select ordinary values in stable order and
validate the index of the final selection. NA and NaN are excluded. With a datetime index, an empty or single-row result
is valid; a longer result must retain increasing timestamps, even if sorting all
values would produce an invalid index.
