# pandas-compatible API

## The rest of the pandas-compatible API

The interfaces below follow their `pandas` calling conventions. The strict
[index rules](#indexing--selection) and deliberate
[NA-model divergences](#known-pandas-divergences-the-volasna-model) still apply.

<!-- doc-example: illustrative -->
```py
# --- DataFrame: metadata --------------------------------------------------
df.columns / df.shape / len(df) / df.dtypes      # dtypes -> dict
df.index                          # row labels, as a NumPy array (a tz-aware index: its UTC instants)
col in df ; for col in df         # membership / iterate column names
df.tz / df.tz_localize(tz) / df.tz_convert(tz)   # DatetimeIndex tz; see Timezones

# --- DataFrame: selection -------------------------------------------------
df[col]                           # -> Series
df[[col, ...]]                    # -> DataFrame
df[bool_mask]                     # -> DataFrame (filter rows; mask = Series | ndarray)
df.iloc[...] / df.loc[...] / df.at[label, col] / df.iat[i, j]
df.head(n=5) / df.tail(n=5)

# --- DataFrame: reshaping & dtypes ----------------------------------------
df.drop([label, ...], axis=0)     # drop rows by label (axis=1 -> columns)
df.dropna(how='any') / df.sort_index(ascending=True) / df.reset_index(drop=False)
df.rename({old: new}) / df.astype({col: dtype}) / df.set_index(col)  # astype: data columns only
df[[]]                                  # no columns over the same rows (pandas)
df.astype({col: 'datetime64[s]'})  # exact int64 epoch -> datetime (unit s|ms|us|ns; use to_datetime for float/int32)
df.copy() / df.equals(other) / df.to_csv(path=None, ...)   # to_numpy: see its own section (dtype, na_value)

# --- DataFrame: writing ---------------------------------------------------
df[col] = scalar | array | Series          # add / replace a column (Series: same index)
df.loc[mask, col] = value ; df.iloc[i, j] = value ; df.at[label, col] = value

# --- Series ---------------------------------------------------------------
s.name / s.dtype / len(s) / s.tz / s.index
s.to_list()                       # to_numpy has NA caveats -> see its own section (dtype, na_value)
s.iloc[...] / s.loc[...]
s + s, s - 1, -s, ...             # elementwise arithmetic (an equal-length array / list pairs by position)
s > 0, s == t, s != t, ...        # comparison -> bool Series
s & t, s | t, ~s, s ^ t           # volas bitwise operators
s.sum() / s.mean() / s.min() / s.max() / s.std(ddof=1) / s.var(ddof=1) / s.median()   # skip missing
s.shift(n=1) / s.diff(n=1) / s.fillna(v) / s.ffill() / s.bfill()           # see Missing values: NA keeps the dtype
s.isna() / s.notna() / s.dropna() / s.equals(t)
```

For `np.asarray(df)` and `np.array(df)`, see [DataFrame NumPy export](dataframe-api.md#dfto_numpydtypenone-na_value---npndarray). For one column, see [Series NumPy export](series-api.md#seriesto_numpydtypenone-na_value---npndarray).

### Series bitwise operators in volas

For `&`, `|` and `^`, boolean pairs use Kleene logic and integer pairs use the
wider width. A boolean paired with an integer raises `TypeError` in either
operand order. Cast with `ints.astype("bool")` for truth or
`flags.astype("int32")` / `flags.astype("int64")` for integer bit operations.
A Python `int` scalar keeps the Series' integer width and raises
`OverflowError` if it is out of range. See the [Series bitwise rules](series-api.md#bitwise-operators).

### Window operations (`rolling` / `expanding` / `ewm`) — compatibility only

> **This surface exists so pandas research / labeling code moves over verbatim.
> It is NOT the recommended way to compute indicators, and it should NOT be
> used in a live trading system**: a window result is a plain Series — it does
> not join the directive cache and is **not** incrementally refreshed by
> `append()` / `fulfill()`; every new bar costs a full `O(n)` recompute.
> Prefer the equivalent directive (`df['ma:20']`, `df['median:30']`,
> `df['stddev:20']`, …): same kernels, plus caching and `O(lookback)` per-bar
> refresh.

<!-- doc-example: illustrative -->
```py
s.rolling(window, min_periods=None, center=False, *, skipna=True, min_count=1, nan_policy="propagate")   # int window; min_periods defaults to window
s.expanding(min_periods=1, *, skipna=True, min_count=1, nan_policy="propagate")
s.ewm(com=|span=|halflife=|alpha=, min_periods=0, adjust=True, ignore_na=False, *, nan_policy="propagate")
                                                    # exactly ONE decay spelling

# Rolling / Expanding (pandas semantics: NA skipped, min_periods gates):
.count() .nunique()                                 # -> int64 Series (native NA)
.sum() .mean() .median() .min() .max()
.var(ddof=1) .std(ddof=1) .sem(ddof=1) .skew() .kurt()
.quantile(q, interpolation='linear') .rank(method='average', ascending=True, pct=False)
.first() .last()                                    # dtype-preserving
.corr(other) .cov(other, ddof=1)

# Ewm:
.mean() .sum() .var(bias=False) .std(bias=False) .corr(other) .cov(other, bias=False)
```

With `min_periods=0`, empty rolling / expanding windows return 0 for `nunique`,
and return 0 for `sum` when `min_count=0` is also requested (with the default
`min_count=1`, an empty `sum` window remains missing); statistics without an
empty identity remain missing. Rolling,
expanding and EWM count valid observations, including infinity. Valid NaN is
handled by `nan_policy`. The generic windows advance by row position.
`min_periods` gates availability and `min_count` gates participation in a
reduction.

With `ignore_na=False`, EWM mean uses the decayed old weight at the next
observation, including when the weight alone is too small for float64.
An adjusted EWM sum can return to a finite value after decay or cancellation
of an overflowing subtotal. Rolling and expanding correlation recover
underflowed cross products at tiny scales, even with normal variances.
See [window arithmetic](indicator-inputs.md#centred-moments).

A `DataFrame` reduction (`sum` `prod` `mean` `median` `var` `std` `sem` `skew` `kurt`
`min` `max` `any` `all`) reduces each column by default (`axis=0`: a Series indexed
by column name) and every cell to one scalar with `axis=None`, as pandas 3 does, so
NumPy's reduction functions take a frame: `np.sum(df)` is the sum of every cell and
`np.std(df)` the population standard deviation of every cell
(`df.std(axis=None, ddof=0)`). Both forms read the same columns — numeric and bool;
text and datetime columns are skipped — and `axis=None` reduces their cells in their
common dtype. On a float32 frame the numeric reductions return `np.float32`.
Integer sums return `np.int64` and raise on overflow. Min and max preserve
`np.int32` for present int32 extrema. An integer a float64 cannot hold exactly
raises when converted for a reduction. `count`, `nunique`, `idxmax`, `idxmin`
and `quantile` take `axis=0` only, as in pandas; a row-wise reduction (`axis=1`) is
not supported. Like the Series reductions, they accept the arguments NumPy passes at
their defaults (`dtype=None`, `out=None`, `keepdims=False`) and raise for anything
else.

`DataFrame.describe()` includes bool columns in the numeric summary as `0` and
`1`, matching `Series.describe()`. Median uses the arithmetic middle pair for
even counts, including in rolling and expanding windows and the `50%` line of
`describe`. Whole-column means can retain a small term left by cancellation
after a finite intermediate sum overflows.

Whole-column `Series.corr` and `DataFrame.corr` recover Pearson correlation
when either side's second moment is near underflow, even if the product of the
moments fits. `Series.quantile` and `DataFrame.quantile` keep infinities as values.
An exact rank returns its infinite value. Interpolation with one infinity, or
two matching infinities, returns that infinity. Opposite infinities yield `NaN`.

`nlargest(n, column)` on a frame and `nlargest(n)` on a Series (and `nsmallest`)
select only ordinary values and preserve position order for ties.

Scalar `replace` preserves dtypes: a matched column that cannot hold the new value
raises and leaves the source frame unchanged. A value matches only a column of its
own kind, so `df.replace(0, 1)` works on a frame that also holds text and datetime
columns: a `str` column matches text only; a datetime column matches an instant
(`Timestamp`, `datetime`, `np.datetime64`) or text that reads as a datetime, never a
number; a numeric or bool column matches neither text nor an instant. Numeric membership and replacement
match equal integer / float values across storage dtypes without rounding large
integers. `Series.mode()` lists tied modes in ascending order. `clip` treats a `NaN`
bound as no bound. Bool values compare with bounds as `0` and `1`. A bound other
than `0` or `1` promotes the bool column to float64 and preserves its validity.
A float32 column clipped to a bound outside the float32 range gives float64.
Text `astype('float32')` rounds directly to float32. Numeric text that overflows
raises `OutOfBoundsError` (a subclass of `OverflowError`), while signed or unsigned `inf` and `infinity` literals are
accepted case-insensitively. `rank` preserves NA and valid NaN. Percentile
ranks divide by the ordinary value count, or by the largest dense rank for
`method="dense"`. `sort_values` places NaN and NA independently through
`nan_position` and `na_position`, both defaulting to `"last"`. When they are on
the same side, NA is outermost. `nlargest` and `nsmallest` select ordinary
values only. `Series.interpolate()` and `DataFrame.interpolate()`
fill interior gaps by linear interpolation. Leading and trailing gaps stay
missing. Chain `.ffill()` to carry the final value through trailing gaps as
pandas does by default. `DataFrame.mode()` keeps the smallest value among tied modes in each column; a
missing-only column is padded with NA when another column has a mode, and a frame
with only missing values returns zero rows.

Datetime `value_counts()` returns UTC datetime labels only if the selected output
order is strictly increasing. Use `Series.value_counts(sort=False)` when distinct
timestamps first appear in time order. Incompatible orders raise `TypeError`,
including through the single-column `DataFrame.value_counts()` method.
Frame and Series `round(decimals=...)` accept Python's `__index__` protocol,
including NumPy integer scalars and unmasked zero-dimensional integer arrays.
Bools and masked counts raise `TypeError`.

`center=True` labels each window at its center — it reads **future** bars
relative to the label. That is exactly what a labeling pass wants, and exactly
what a live signal must never do; it is supported for the former.

Time-based windows (`rolling('5min')` / a `timedelta`) are deliberately not
implemented. For multi-timeframe computation, maintain **two tf-aware
DataFrames** (see [Cumulation](cumulation.md#cumulation-and-datetimeindex)) and `append`
each bar to both — that is the supported, `O(lookback)`-per-bar design;
emulating a coarser timeframe through window arithmetic recomputes everything
on every bar.

Not provided (pandas members that conflict with volas's model): `apply` /
`agg` / `pipe` (arbitrary-Python-per-window), `win_type`, `step`, `on`,
`closed`, `method`, `ewm(times=...)`, `ewm.online()` — `append()` + directives
already cover the streaming use case.

### Datetime rounding

`Timestamp.normalize()` returns local midnight. `floor(freq)`, `ceil(freq)`,
and `round(freq)` select a point on the local frequency grid. `round` takes
the nearest point and breaks ties toward the even multiple. For an aware
timestamp, volas interprets the result in the same timezone using the rules
at the rounded wall time. A result in a DST gap or repeated interval raises
`ValueError`, as with pandas's default policy. Volas exposes this policy
without `ambiguous` or `nonexistent` parameters.

These methods also apply to `Timestamp` labels read from a datetime index,
such as `df.iloc[0].name`. `Series.dt` rounds datetime column values in UTC
and preserves missing values and the row index.

A `Timestamp.replace()` call with no changes preserves the instant. When the
replacement lands in a repeated wall-clock interval, it keeps the timestamp's
fold. `Timestamp.time()` returns a `datetime.time` with that same fold.

### Known pandas divergences (the `volas.NA` model)

A handful of APIs diverge from pandas **by design**, because volas stores missing
values natively as [`volas.NA`](#missing-values-volasna) (no `object` dtype, no
silent float upcast):

- **`shift` / `diff` / `fillna` and friends** keep the column's dtype — a missing
  value is `volas.NA`, not an int/bool/str column upcast to float/object.
- **Typed fills** leave missing values in place with `fillna(None)`. Datetime
  columns accept `Timestamp`, Python `datetime` or `date`, NumPy `datetime64`, or a
  datetime string in `fillna`, `where` and `mask`. A Series also accepts an
  index-aligned Series as the fill.
- **Comparisons** propagate NA into Bool results. Valid NaN compares false
  except for inequality. A boolean mask selects true rows on read. Assignment
  rejects an unknown mask cell. With `where` and `mask`, unknown conditions
  produce NA, and frame conditions must have columns and labels in the same order.
- **Storage keeps the dtype.** `to_list()` returns the NA singleton for missing
  cells. Bare nullable int and bool NumPy exports raise `DTypeError` (`TypeError`). Use a
  representable fill, an explicit dtype with an NA representation, or a masked
  export. [Interop](interop.md#na-and-nan-at-import-and-export)

For the full picture — why volas's type system is built this way, where pandas's
breaks, and the migration gotchas — see
[volas vs pandas — the type system](https://github.com/kaelzhang/volas/blob/main/PANDAS-DIFFERENCES.md).

The pandas-shaped indexing and writing details have their own sections —
[Indexing & selection](#indexing--selection) and
[Writing & assignment](#writing--assignment).

## Indexing & selection

A pandas-compatible subset for label and positional access. The row index may be
a range, a `DatetimeIndex`, an integer index, or a **string index**.
Both axes of `iloc` / `loc` accept one-dimensional bool masks, including NumPy
arrays with positive or negative strides (`df.iloc[:, column_mask]` also works
for scalar assignment). For array assignment, select one column. A bool dtype
never becomes integer positions; scalar or
multidimensional bool selectors raise. An empty list selects no rows or columns.
A boolean Series key must have the same labels as the selected axis, in the same
order (row masks use only the visible window; column masks use column names).
Index names and display zones are ignored; mixing naive and aware datetime
indexes raises. NumPy masked arrays preserve their mask as `volas.NA`: reading
selects only `True` rows (excluding masked cells), while assignment raises
`ValueError` until masked cells are explicitly filled.
Label-based entries (`.loc`, `.at`, `Series.loc`, `Series.at`, `drop`, and label
slices) match labels by value equality, as in pandas, and never call `__index__`
or `__float__`.
Row selection and assignment on `.loc` accept any one-dimensional label sequence
(`list`, `tuple`, 1-D NumPy `ndarray` such as `df.index`, `Series`, pandas `Index`,
or `range`) in addition to a single label, label slice, partial-date period, or
boolean mask; a bare 2-tuple in `df.loc[rows, cols]` remains a `(rows, cols)` pair.
On integer indexes, numeric scalar labels are Python `int` (excluding `bool`),
Python `float`, NumPy signed/unsigned integer or floating-point scalars, and
unmasked zero-dimensional integer or floating-point NumPy arrays: a finite,
integral-valued float exactly inside `int64` (such as `20.0`, `np.float32(20)`,
or `-0.0`) matches its equal integer label. Any key equal to no label of the
index — including non-integral or non-finite floats, `Decimal` / `Fraction` /
`complex`, non-numeric objects even if they implement `__index__` or `__float__`,
bools, non-0-d or non-numeric arrays passed as individual labels, and values
outside `int64` — is absent and raises `KeyError`, so `drop(..., errors='ignore')`
ignores it. Integer-index label slices compare Python/NumPy integer and float
bounds numerically against exact `int64` labels without rounding large integer
labels to `float64` (fractional and infinite bounds work on ordered integer
indexes; unordered integer indexes require existing exact labels; `NaN` bounds
raise `KeyError`). A slice bound of an incomparable type raises `TypeError`, as
in pandas. By contrast,
position-based entries (`.iloc`, `.iat`, integer positions, slice steps), cell
values, and `append(dict)` integer index labels use Python's `__index__` protocol
(with bools excluded) and propagate conversion errors; an `append(dict)` integer
label outside int64 raises `OverflowError`, and a cell `__index__` returning
anything but an `int` raises `TypeError`. Integer subscripts on a Series read
and write by position. Use `s.loc[k]` to access an integer label as in pandas.

`DataFrame.equals` and `Series.equals` compare index labels, ignoring index names
and display zones; a naive / aware datetime pair raises. Different labels return
`False`. An object of a different type also compares unequal. Series equality
requires the same dtype and values and ignores Series names.

`clip` bounds, `quantile` probabilities (including rolling and expanding
quantiles) and `ewm` decay parameters require real scalars. NumPy scalars
and zero-dimensional arrays are read from their stored value, including
object arrays that contain a scalar. Complex, temporal, `Decimal`, masked and
other non-real values raise `TypeError`, as do nested arrays and arrays with
one or more dimensions. Convert a `Decimal` explicitly with `float()` if
lossy conversion is acceptable. A boolean Series or an all-boolean DataFrame
also accepts boolean `clip` bounds, including booleans stored in zero-dimensional arrays.

Column names in `loc`, `at` and export selections resolve equivalent directive
spellings to the stored physical label; these reads never materialize a missing
column (use `df[directive]` first).

<!-- doc-example: setup
label, lo, hi, col, i, j = df.index[5], df.index[5], df.index[9], 'close', 3, 0
-->
```py
df.iloc[2]          # a Row by position (row.name is its index label)
df.iloc[10:]        # a DataFrame slice by position
df.loc[label]       # a Row by index label
df.loc[lo:hi]       # inclusive label slice (lexicographic for string indexes)
df.at[label, col]   # a scalar by label + column
df.iat[i, j]        # a scalar by position
df.index            # the row labels, as a NumPy array (a tz-aware index: its UTC instants)
```

String (symbol) index — `set_index` on a string column, then look up by symbol:

```py
df = DataFrame({'sym': ['aa', 'bb', 'cc'], 'px': [1.0, 2.0, 3.0]}).set_index('sym')
df.loc['bb']           # the row keyed 'bb'
df.loc['aa':'bb']      # inclusive, lexicographic slice
df.at['cc', 'px']      # 3.0
df.drop(['bb'])        # drop by string label
```

A label slice follows the index's label order, as in pandas. Integer and string
labels only need to be unique, so they may come in any order:

- **increasing labels** select every row with `lo <= label <= hi`; a bound need
  not be a label of the index;
- **decreasing labels** select every row with `lo >= label >= hi`;
- **any other order** locates each bound by its exact label and selects the rows
  between the two positions. A bound that is not a label of the index raises
  `KeyError`, because comparing by value would select (or, in
  `df.loc[lo:hi, col] = v`, overwrite) rows outside the requested labels.

```py
df = DataFrame({'x': [20, 0, 10]}, index=[2, 0, 1])
df.loc[0:1]            # the rows labelled 0 and 1
df.loc[0:1, 'x'] = 99  # writes those two rows only: x == [20, 99, 99]
df.loc[0:5]            # KeyError: 5 is not a label of this unordered index
```

A label slice takes a **step**, as in pandas: the (inclusive) bounds select the rows,
the step then walks them — `df.loc[::2]` is every second row, `df.loc['a':'e':2]`
every second row between two labels. A negative step walks from the far end, with
`start` as the upper bound: `df.loc['e':'a':-1]` (and `df.loc[::-1]`) on a string or
integer index, `df.loc[:, ::-1]` for the columns in reverse. A zero step raises
`ValueError`. Because a frame's datetime labels only increase, a reversed selection
of a `DatetimeIndex` **frame** raises, exactly as `df.iloc[::-1]` does (reverse the
values instead: `df['close'].to_numpy()[::-1]`).

On an increasing datetime index a bound written as a **partial date** names a whole
period, as in pandas: a year (`'2024'`), a month (`'2024-01'`), a day, an hour
(`'2024-01-02 10'`), a minute or a second; a start bound is the period's first instant
and a stop bound its last, so `df.loc['2024-01':'2024-02']` holds both whole months. A
single year or month key (`df.loc['2024-01']`, `s.loc['2024-01']`) selects its period's
rows the same way, for reading and for writing (`df.loc['2024-01', 'x'] = 0`).
Either is a contiguous selection, so cached directive columns continue on it (see
[Derived frames](dataframe-api.md#derived-frames)).

Both period endpoints, including the exclusive end, must fit in `datetime64[ns]`
in the index's time zone. An out-of-range endpoint raises `OverflowError` for
`.loc` and `df[lo:hi]`. If assignment raises this error, the source data keeps its values.
Datetime text with nonzero fractional digits beyond nanoseconds (position 10+) lies
strictly between consecutive nanosecond grid points `floor` and `ceil = floor + 1 ns`:
exact label lookup (`df.loc[T]`, `s.loc[T]`, `s.at[T]`) raises `KeyError`, while slicing
`loc[T:]` starts at the first label `>= T` (`ceil`) and `loc[:T]` ends at the last label
`<= T` (`floor`). Trailing zeros past 9 fractional digits remain exact.

A **column** selection
(`df[['close', 'ma:5']]`, `df.loc[:, cols]`) and a value transform (`fillna`, `abs`,
`where`, …) give plain data columns, as pandas does: a cached directive column becomes
its values and is never continued afterwards. With `drop(axis=1)`, a retained cached
directive becomes plain data when an input is removed. Caches with all their inputs continue.

Datetime labels must strictly increase and contain no NaT at every construction
entry, including `index=`, `set_index`, `read_csv(index_col=...)` and `from_pandas`.
Duplicates, decreasing order and missing labels raise `ValueError` immediately;
there is no invalid datetime index to repair later with Timestamp bounds or sorting.
A slice bound of an incomparable type (such as a string against an integer index, any non-string against a string index, or an incomparable object
against a datetime index) raises `TypeError`.

A DataFrame or Series derivation must preserve those label invariants. Selecting
the same row twice raises `ValueError` for every index kind. On a datetime index,
reverse slicing, `sort_index(ascending=False)`, and value sorting raise if their
result no longer strictly increases; the source remains unchanged. Integer and string labels can
be reversed or otherwise reordered while they remain unique.

`s.iloc` accepts positions, slices, position lists and boolean masks.
`s.loc` accepts labels, slices, label sequences and boolean masks. `s.iat` and
`s.at` select one cell. All four support assignment. A Series assigned through
`.loc` or `.iloc` must match the selected row labels in order. A saved
Series indexer or `.dt` accessor reads from the current Series.

Series iteration yields the same Python values as `to_list()`. Membership on a
Series checks its index labels. Membership on a DataFrame checks column names.

### Differences from pandas (vs pandas)

volas is pandas-shaped on the surface, but its **type system is deliberately
different** in more than the index: missing values keep their dtype, there is no
`object` dtype, value-returning methods stay `Series`, and a lossy conversion
raises instead of degrading silently. **See
[volas vs pandas — the type system](https://github.com/kaelzhang/volas/blob/main/PANDAS-DIFFERENCES.md) for the full
comparison — why volas is built this way, where pandas's type system breaks, and
the migration gotchas.**

The index specifically is a **single level** of one homogeneous label type.
Relative to pandas, volas does **not** support:

- **`MultiIndex`** (hierarchical / multi-level indexes), on rows *or* columns —
  columns are a flat list of unique string names.
- **Arbitrary label dtypes** — an index is exactly one of range, datetime
  (`datetime64[ns]`), integer, or string. There is no float, categorical,
  interval, period, timedelta, or mixed-type `object` index.
- **Index algebra** — reindexing, index set operations (union / intersection),
  and automatic alignment-on-index when combining frames.
- **Duplicate labels** — a label names one row: a frame built with repeated labels
  (`index=`, `set_index`, `read_csv(index_col=...)`, `from_pandas`) raises `ValueError`.
  A bar sent again is appended, where a row labelled like the last one replaces it.

If your workflow needs any of these, keep using pandas; volas targets the
single-level, OHLCV-shaped index that candlestick data uses.

## Writing & assignment

Assign a whole column, or write into a positional / label / boolean selection
(copy-on-write under the hood). A Series value must carry the frame's index (the same
labels; the alignment rule of every operand) and is then paired by position — volas
never re-aligns by label, so a differently-labelled Series raises. A scalar — a Python
`int` / `float` / `bool` / `str`, a NumPy scalar or a 0-d array — fills the column and
keeps its exact type: an int is an `int64` column (never a float), `np.int32(7)` an
`int32` one, `np.float32(0.5)` a `float32` one, `np.array(True)` a `bool` one. An array
of any other shape, a list or a tuple is values, one per row (a one-element array on a
two-row frame is a length error, never a broadcast; an array is told from a scalar by
NumPy's own rank, so an `ndarray` subclass overriding `ndim` is the array it is). A boolean-frame mask
(`df[mask] = v`) pairs with the columns by **name** and must carry the frame's index.
Every cell write (`iloc` / `loc` / `iat` / `at`, `df[mask] = v`) lands in place, all or
nothing, and on a numeric, bool or datetime column costs time in the cells it writes,
not in the frame's length: no column is copied (unless a Series or an export still
shares it), and a label is found by a binary search over an ordered index — on a plain,
time-frame or windowed frame alike. Three writes do cost time in the length: a write
into a `str` column rebuilds the column's contiguous text bytes; a boolean-mask write
reads its whole mask, one flag per row; and on a windowed frame a label-slice write
(`df.loc['a':'b', col] = v`) first lays out the visible rows' labels. Like a bulk read, a cell write requires fresh cached columns.
A selection with no rows leaves the frame unchanged. On a bounded (`window=`) frame, whole-column assignment
writes the visible rows only and keeps the hidden margin's history. Overwriting a cached column in a window requires fresh cached columns. Call `fulfill()` first (see
[Bounded rolling window](dataframe-api.md#bounded-rolling-window)).

<!-- doc-example: setup
df = sample_bars()
-->
```py
df['signal'] = 0.0                      # add / replace a column (scalar | array | Series)
df.iat[3, 0] = 99.0                     # one cell by position (one value: an array raises)
df.at[label, 'close'] = 99.0            # one cell by label + column
df.iloc[10:20, 0] = 0.0                 # a column slice
df.loc[df['close'] > df['open'], 'signal'] = 1.0   # masked column assignment
```

A scalar assigned to a whole column broadcasts in its own type: a number, bool or
string as that dtype, an instant (`Timestamp`, `datetime`, `date`, `np.datetime64`)
as a datetime column. `None` or `volas.NA` fills an existing column with
NA of its dtype. A new column assigned either marker is an all-NA float64 column.
A zero-dimensional NumPy `MaskedArray` broadcasts with its dtype and mask
intact, so `df['x'] = np.ma.array(42, mask=True)` creates an all-missing int64
column. A masked scalar used as a cell value, replacement, or fill is missing in
the target dtype, unless its kind has no volas dtype (complex, `timedelta64`,
byte strings or void): that raises the `TypeError` an unmasked one raises,
before its mask is read. In a list of cells — or any other sequence of cells, such as a
`tuple` or a `collections.deque` — it is treated like `None`. As an arithmetic
operand it supplies NA. An admitted comparison with a missing scalar returns
Bool NA. A masked scalar is invalid as a position, slice bound or timestamp.

A position is an integer, never a bool — `s[True]`, `s.iloc[False]`,
`df.iat[True, 0]` and a bool slice bound or step (`df.iloc[True:]`,
`df.loc[::np.bool_(True)]`) raise `TypeError` instead of reading row 1 or 0; a
position past the machine word is out of range (`IndexError`), and a step past it
walks as in a Python list (the first position only) — and a duration
(`np.timedelta64`, `datetime.timedelta`) or a `bytes` object is not a column value:
volas has no timedelta or binary dtype, so both raise `TypeError` rather than being
read as bare numbers.

A datetime cell accepts a `Timestamp`, Python date or datetime, NumPy datetime64
scalar, datetime string, or missing value. A NaT scalar (`pd.NaT`,
`np.datetime64('NaT')`, as `to_pandas()` and `to_numpy()` export a missing
instant) is a datetime-typed missing value: it is missing on datetime columns,
while on any non-datetime column (`float64`, `float32`, `int64`, `int32`, `bool`,
`str`) it raises `DTypeError` in cell writes (`loc` / `iloc` / `at` / `iat` /
`__setitem__`), `append`, lists mixing NaT with non-datetime values, `fillna`,
`where` / `mask`, `replace` (both `to_replace` and replacement), `isin`,
arithmetic, bitwise operations, and comparisons. Assigning NaT to a whole column
or listing only NaT (with optional `None` / `NA`) still infers a new datetime
column. Datetime cells accept `NaT` text case-insensitively.

Series and DataFrame comparisons with datetime columns require a datetime scalar
or datetime string. This rule also applies to datetime replacement values and
fills. A bare number still represents epoch nanoseconds when passed to
`Timestamp` or used as a datetime index label.

`Series.isin` and `DataFrame.isin` accept 1-D list-like containers (lists,
tuples, ranges, `Series`, and 1-D NumPy, pandas, or Arrow arrays) and sized
sets (`set` and `frozenset`). Both raise an `isin`-specific `TypeError` for
`dict`, `DataFrame`, scalars, strings, generators, and dict views
(`dict.keys()`, `dict.values()`, `dict.items()`).
Both `Series.isin` and `DataFrame.isin` use the dtype and value admission
rules of `==`. On a datetime column, text is parsed with the same time-zone
rules as `==`. Unparseable text raises `ValueError`, sub-nanosecond text
never matches, and integer values raise `DTypeError`. Text probes against
numeric or bool columns and numeric probes against `str` columns raise
`DTypeError`. Numeric int/float equality is exact and bool can match numeric
0 or 1.

After admission, `isin` compares membership keys and returns a valid Boolean
for every row. All valid NaN payloads share one key, and NA has its own key.
For an input `[NaN, NA]`, `isin([NaN])` returns `[True, False]`, `isin([NA])`
returns `[False, True]`, and `isin([NaN, NA])` returns `[True, True]`.
On that same Series, `== NaN` returns `[False, NA]` and `== NA` returns
`[NA, NA]`. Use `isna()` to get `[False, True]`.

Datetime text with nonzero digits beyond nanosecond precision (fractional position
10+) raises `PrecisionLossError` on value creation and writes (`to_datetime`,
`astype`, CSV parse, cell write, `Timestamp`, and decimal epoch text; trailing
zeros remain exact). Comparing a datetime column against such text (`>=`, `>`,
`<=`, `<`, `==`, `!=`) evaluates exactly against `floor` and `ceil = floor + 1 ns`:
`>=` and `>` test `>= ceil`, `<=` and `<` test `<= floor`, `==` is all `False`,
and `!=` is all `True`, while missing cells keep the standard NA comparison result.

Writing a fractional value into an integer column **raises** — the int dtype is
kept, and a lossy write errors rather than silently widening to float (see
[Differences from pandas](https://github.com/kaelzhang/volas/blob/main/PANDAS-DIFFERENCES.md); writing `volas.NA` / `None`
keeps the int dtype and marks the cell missing). Any assignment to a cached directive
column turns it into ordinary data. If the new data name shadows a built-in command
used by a cached directive that would survive the assignment, the entire write raises
`ValueError`. A single write may turn both the command column and its cached users into data.

## Missing values (`volas.NA`)

Every dtype stores cell validity independently of its values. A missing cell
returns the singleton `volas.NA` and displays as `<NA>`. A valid NaN is a
floating value and displays as `NaN`. `na_rep` formats NA cells.

`isna`, `notna`, `fillna`, `dropna`, `ffill` and `bfill` operate on validity.
In a pandas NumPy-backed floating column, `fillna` also replaces NaN and
reductions with `skipna=True` also skip NaN. In volas, use `isnan`, `fill_nan`
and `drop_nans` for valid NaN. `isfinite` is false
for NA, NaN and both signs of infinity in numeric data. `na_count()` counts
invalid slots, `nan_count()` counts valid NaNs, and `count()` counts valid
slots including NaN and infinities.

```py
from volas import DataFrame, NA

s = DataFrame({'a': [1.5, None, float('nan')]})['a']
assert s.iat[1] is NA
assert s.isna().to_list() == [False, True, False]
assert s.isnan().to_list() == [False, False, True]
assert s.count() == 2
assert s.sum(nan_policy='omit') == 1.5
```

Numeric reductions default to `skipna=True`, `min_count=1` and
`nan_policy="propagate"`. After the `skipna` and `min_count` checks, a
participating NaN propagates as a valid NaN even when the statistic needs more
observations for a finite result. With `nan_policy="omit"`, valid NaN is
skipped. With `"raise"`, a participating NaN raises `ValueError`. A statistic
with no propagated NaN returns NA when its observation minimum is unmet. `min_count=0` allows the sum and product identities
when no values participate. NA also propagates through arithmetic. Boolean
operators use Kleene logic, so `False & NA` is false and `True | NA` is true.
The truth of an entire Series or DataFrame raises `ValueError`.

Key operations such as `unique`, `duplicated` and `isin` treat NaN payloads as
one key and NA as its own key. `Series.value_counts()` defaults to
`dropna=True`. With `dropna=False`, an NA raises `ValueError` because it
cannot be an index label. Floating values cannot be used as those labels.

[Source and target representations](interop.md#na-and-nan-at-import-and-export)
