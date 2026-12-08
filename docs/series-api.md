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
to address an integer label. Linear `series.interpolate()` fills interior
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
missing scalars such as `None`, floating `NaN` and `volas.NA` keep the Series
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

All four methods skip NaN. The cumulative methods emit NaN at those positions
and resume at the next present value. Input infinities follow IEEE arithmetic,
so adding opposite infinities or multiplying infinity by zero produces NaN.
An empty or all-missing sum returns zero, and an empty or all-missing product
returns one. Integer arithmetic keeps its checked overflow behavior.

## Series.from_arrow

`Series.from_arrow(data, name=None, *, copy=False, max_bytes=None) -> Series`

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

<!-- doc-example: setup
import pyarrow as pa
pa_array = pa.array([1.0, 2.0])
-->
```py
s = Series.from_arrow(pa_array, name='close')   # pyarrow.Array -> Series
```

## series.to_numpy(dtype=None, na_value=...) -> np.ndarray

The column values as a 1-D NumPy array. A dense integer column keeps its native
dtype by default. An integer column with missing cells uses float64 and raises
`TypeError` if a present integer lies outside `±2**53`.

- **dtype** `str | None` — an optional export cast. `None` (the default) gives the
  column's native representation; otherwise any NumPy dtype string accepted by
  `numpy.ndarray.astype`, the common values being:
  - `'int64'`, `'int32'`, `'int16'`, `'int8'` (and the unsigned `'uint64'`, `'uint32'`,
    `'uint16'`, `'uint8'`) — integer. Over a column with missing values this **raises**
    unless `na_value` is given (an NA has no integer representation).
  - `'float64'`, `'float32'`, `'float16'` — floating point; a missing cell is
    `NaN`, a datetime `NaT` included (a present datetime is its epoch-ns count).

  - `'bool'` — boolean. Over a column with missing values this **raises** unless
    `na_value` is given (an NA has no boolean representation).
  - `'datetime64[ns]'` — datetime nanoseconds; a missing cell is `NaT`, and so is
    a float that names no instant (`NaN`, `+inf`, `-inf`). A finite float is its
    integral part, held at the `int64` bounds when it lies outside them.
  - `'object'` (or `'O'`) — Python objects, each cell its own typed value (lossless).
- **na_value** `Any` — the value to substitute for each missing cell. Default: the
  NA-model representation (`NaN` for floats; `None` for default string export).
  Explicit `dtype='object'` preserves typed missing cells: int, bool, string and
  datetime use `volas.NA`; float keeps its in-band `NaN`. With
  an explicit integer `dtype`, the values stay **exact** (a large int is not funnelled
  through `float64`) and the holes become `na_value`.

```py
series = DataFrame({'qty': [1, None, 3]})['qty']    # int64 with a missing value

series.to_numpy()                          # -> array([ 1., nan,  3.])   (float64; a missing int -> NaN)
series.to_numpy(dtype='int64', na_value=0) # -> array([1, 0, 3])         (int64; NA filled, dtype kept)
series.to_numpy(na_value=-1)               # -> array([ 1., -1.,  3.])   (default float export, NA -> -1)

# without na_value, an integer dtype over a missing value raises
series.to_numpy(dtype='int64')   # ValueError: cannot convert a column with missing values to NumPy dtype 'int64' ...
```

Default string Series / `exec` exports use object arrays with `None`; explicit
object exports use typed cells with `volas.NA`.

```py
from volas import DataFrame, NA

text = DataFrame({'x': ['a', None]})['x']
integer = DataFrame({'x': [1, None]})['x']
assert text.to_numpy()[1] is None
assert text.to_numpy(dtype='object')[1] is NA
assert integer.to_numpy(dtype='object')[1] is NA
```

Notes:
- The default (no `dtype`, no `na_value`) is the dtype-specific export: a missing
  int / datetime cell collapses to `NaN` / `NaT` (NumPy has no `NA`), while a dense
  column keeps its native dtype. A **bool** column with a missing cell has no default
  export and **raises** — a `nan` / `None` placeholder would be read as `True` /
  `False` by `np.where` or boolean indexing; pass `na_value=` (e.g. `False`, a bool
  array), `dtype='float64'` (`NaN`) or `dtype='object'` (`volas.NA`). The same rule
  covers `np.asarray(series)` and `df.exec(directive, dtype=..., na_value=...)`. A float `NaN` is in-band, so a float column
  cast to an integer dtype likewise raises when any value is `NaN` (pass `na_value`).
- Like pandas, `na_value` only changes the missing cells — without an explicit `dtype`
  an int column with NA still exports `float64` (the default), and `na_value` simply
  fills the `NaN` slots.
- For a **lossless** NA round-trip that keeps the native dtype *and* the missing
  positions (no fill, no float collapse), use the Arrow path (`series.to_arrow()` carries
  the null bitmap) or `series.to_pandas(dtype_backend='numpy_nullable')`; the NA mask
  alone is `series.isna().to_numpy()`.

## series.to_pandas(dtype_backend='numpy') -> pandas.Series

Export to a `pandas.Series` — the single-column form of
[`df.to_pandas`](dataframe-api.md#dfto_pandasdtype_backendnumpy---pandasdataframe),
with the same **dtype_backend** (`'numpy'`, or the lossless `'numpy_nullable'`): the
values as that method exports the column, the index in its own zone, and the name.
pandas is imported lazily, here only.

<!-- doc-example: illustrative -->
```py
series.to_pandas()                                  # 'numpy' backend: a missing int -> float64 + NaN
series.to_pandas(dtype_backend='numpy_nullable')    # masked Int64 / boolean / string, pd.NA kept
```

## series.to_arrow() -> pyarrow.Array

A **volas-specific** export of the column to a `pyarrow.Array`, **zero-copy** where
the dtype matches (the numeric / string / datetime buffer is shared; `bool` and the
null bitmap are repacked). Requires `pyarrow` (imported lazily). It is a convenience
over volas's Arrow **C-Data** bridge: any Arrow consumer can read the series directly
through the standard `__arrow_c_array__` PyCapsule protocol.

```py
import pyarrow as pa
arr = series.to_arrow()    # -> pyarrow.Array (shares the buffer)
arr = pa.array(series)     # identical, via the __arrow_c_array__ protocol
```

Returns a `pyarrow.Array`. The column also exports zero-copy to NumPy / PyTorch / JAX
via DLPack (`np.from_dlpack(series)`) — see
[Arrow & DLPack interop](interop.md#arrow--dlpack-interop-zero-copy).


`nlargest(n)` and `nsmallest(n)` keep missing values last (after every present value,
in position order, as pandas 3.0.3 does; `DataFrame.nlargest(n, column)` selects the
same rows) and validate only the final selection after truncation. With a datetime index, an empty or single-row result
is valid; a longer result must retain increasing timestamps, even if sorting all
values would produce an invalid index.
