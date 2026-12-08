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
df.astype({col: 'datetime64[s]'})  # numeric epoch -> datetime (unit s|ms|us|ns; truncating)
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

For `np.asarray(df)` and `np.array(df)`, see the [NumPy export rules](interop.md#numpy-export-rules).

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
s.rolling(window, min_periods=None, center=False)   # int window; min_periods defaults to window
s.expanding(min_periods=1)
s.ewm(com=|span=|halflife=|alpha=, min_periods=0, adjust=True, ignore_na=False)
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

With `min_periods=0`, empty rolling / expanding windows return 0 for `sum`
and `nunique`; statistics without an empty identity remain missing. Rolling,
expanding and EWM treat NaN and both infinity signs as missing computation inputs.
The window preparation matches pandas 3.0.3; volas also excludes infinities in
`count()`, whereas pandas builds that method's non-NA mask before window preparation.
pandas `sem()` uses the same raw count as its denominator; volas excludes infinities there too.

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
select the same rows: ties in position order, and missing values after every
present one, in position order — never dropped (pandas 3.0.3).

Scalar `replace` preserves dtypes: a matched column that cannot hold the new value
raises and leaves the source frame unchanged. A value matches only a column of its
own kind, so `df.replace(0, 1)` works on a frame that also holds text and datetime
columns: a `str` column matches text only; a datetime column matches an instant
(`Timestamp`, `datetime`, `np.datetime64`) or text that reads as a datetime, never a
number; a numeric or bool column matches neither text nor an instant. Numeric membership and replacement
match equal integer / float values across storage dtypes without rounding large
integers. `Series.mode()` lists tied modes in ascending order. `clip` treats a `NaN`
bound as no bound. Bool values compare with bounds as `0` and `1`. A bound other
than `0` or `1` promotes the bool column to float64 with `NaN` for missing cells.
A float32 column clipped to a bound outside the float32 range gives float64.
Text `astype('float32')` rounds directly to float32. Numeric text that overflows
raises `ValueError`, while signed or unsigned `inf` and `infinity` literals are
accepted case-insensitively. `rank(na_option='top'|'bottom')` treats missing cells as one tie group,
including percentile ranks. `Series.interpolate()` and `DataFrame.interpolate()`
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
- **Comparisons** (`==` `!=` `<` `<=` `>` `>=`) return a *non-nullable* bool mask:
  a missing value compares `False` (and `!=` compares `True`), following IEEE /
  NumPy — not pandas-nullable's three-valued `NA`. This keeps masks free of `NA`
  so `df[mask]` and assignment stay total. A **directive** boolean
  (`df['close > ma:20']`) is different: it is a signal, so a row whose operand is
  missing (an indicator's warm-up rows) is `volas.NA`, never a made-up `False` —
  see [Directives](directives.md#operators).
- **Cumulation never skips a missing value**: a period's `first` / `last` / `max` /
  `min` / `sum` is missing as soon as one of its values is — pandas `resample`
  skips missing values instead (see [Cumulation](cumulation.md)).
- **Storage keeps the dtype.** Where pandas upcasts an int/bool column with a missing
  value to `float64` / `object`, volas keeps it `int64` / `boolean` with the hole as
  `volas.NA` — so `to_list()` returns exact ints and `volas.NA`. The numpy *export*
  (`to_numpy()`) still follows pandas 3.0 exactly: a missing cell becomes `NaN` / `NaT`
  by default, an integer `dtype=` over missing values raises, and `na_value=` fills —
  see [`df.to_numpy`](dataframe-api.md#dfto_numpydtypenone-na_value---npndarray)
  and [`series.to_numpy`](series-api.md#seriesto_numpydtypenone-na_value---npndarray).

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
indexes raises. NumPy masked arrays preserve their mask: any unknown boolean
signal raises until explicitly filled or dropped. This applies to reads and writes.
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
as a datetime column, and `None` / `volas.NA` as a float64 column of `NaN`.
A zero-dimensional NumPy `MaskedArray` broadcasts with its dtype and mask
intact, so `df['x'] = np.ma.array(42, mask=True)` creates an all-missing int64
column. A masked scalar used as a cell value, replacement, or fill is missing in
the target dtype, unless its kind has no volas dtype (complex, `timedelta64`,
byte strings or void): that raises the `TypeError` an unmasked one raises,
before its mask is read. In a list of cells — or any other sequence of cells, such as a
`tuple` or a `collections.deque` — it is treated like `None`. As an arithmetic
operand it is `volas.NA`; comparing with it raises `TypeError`, as comparing with
`None` or `volas.NA` does; it is never a position, a slice bound or a timestamp.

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
instant) is a missing value in every cell entry: writes, `append`, fills,
`where` / `mask`, `replace`, `isin` and list construction. Comparing with it raises
the missing-value `TypeError`, and a NaT assigned to a whole column or listed
without other values gives a datetime column. Series and DataFrame comparisons with
datetime columns require a datetime scalar or datetime string. This rule also
applies to datetime replacement values and fills. A bare number still represents
epoch nanoseconds when passed to `Timestamp` or used as a datetime index label.

Datetime cells accept `NaT` text case-insensitively. A datetime comparison
against that text raises the missing-value `TypeError`. NaT scalars in arithmetic
or bitwise operations with a non-datetime column raise `TypeError`. Floating NaN
in a list of datetimes or NaT scalars becomes a missing datetime cell.

Writing a fractional value into an integer column **raises** — the int dtype is
kept, and a lossy write errors rather than silently widening to float (see
[Differences from pandas](https://github.com/kaelzhang/volas/blob/main/PANDAS-DIFFERENCES.md); writing `volas.NA` / `None`
keeps the int dtype and marks the cell missing). Any assignment to a cached directive
column turns it into ordinary data. If the new data name shadows a built-in command
used by a cached directive that would survive the assignment, the entire write raises
`ValueError`. A single write may turn both the command column and its cached users into data.

## Missing values (`volas.NA`)

`Series.isin` and `DataFrame.isin` match a missing cell when the candidates
contain a missing value. For membership, bool values match numeric `0` and `1`.

`volas.NA` is the single missing-value marker, and **every dtype supports it** —
crucially, a missing value **never changes the column's dtype**:

| dtype | how missing is stored | element access | console display |
|---|---|---|---|
| `float64` / `float32` | `NaN`, in-band | `np.float64(nan)` / `np.float32(nan)` | `<NA>` |
| `int64` / `int32` / `bool` / `str` | a validity mask (dtype kept) | `volas.NA` | `<NA>` |
| `datetime64[ns]` | `NaT` | `volas.NA` | `<NA>` |

Whatever the storage, the **console always prints `<NA>`** — one symbol for a
missing value, regardless of dtype (a float `NaN`, a datetime `NaT`, and an int /
bool / str hole all render identically; `to_string(na_rep=...)` overrides it).
Element access and `to_numpy` stay dtype-specific (a float hole reads back as
`np.nan`), so numpy / pandas interop is lossless.

This tracks pandas' own direction ([PDEP-16]) and means volas has **no `object`
dtype**: an `int` / `bool` / `str` column with a hole stays `int` / `bool` /
`str`, where pandas 3.0 upcasts to `float64` / `object`.

```py
import volas
s = volas.DataFrame({'a': [1, None, 3]})['a']
s.dtype                  # 'int64'        (pandas would give float64)
s[1]                     # <NA>           (s[1] is volas.NA; a float hole stays np.nan)
s.sum()                  # np.int64(4)    reductions skip NA
s.fillna(0).to_list()    # [1, 0, 3]
s.isna().to_numpy()      # [False, True, False]
print(s)                 # the missing cell prints as <NA>

# shift / diff keep the int dtype (pandas upcasts to float); the gap is NA:
volas.DataFrame({'a': [10, 20, 30]})['a'].shift(1).to_list()   # [<NA>, 10, 20]
```

- **Producing NA** — `None` (or `volas.NA`) in a constructor list, the `shift` /
  `diff` gap, and the default fill of `where` / `mask`.
- **Consuming NA** — reductions (`sum` / `mean` / `min` / …) and `count` skip it.
  Arithmetic, integer bitwise operations, and unary `~` propagate it. Boolean
  results from `&` / `|` / `^` use Kleene logic (`NA & False = False`,
  `NA | True = True`). `cumsum` / `abs` / `round` / `clip` / indexing carry it
  through. `isna` / `notna` / `dropna` / `fillna` / `ffill` / `bfill` work on
  every dtype.
- **Comparisons** treat a missing value IEEE / numpy style: `==`, `<`, `<=`,
  `>`, `>=` involving NA compare `False`, while `!=` compares `True` — so a
  boolean mask is always pure `bool`, clean for `df[mask]`. Note the `!=`
  exception: `s != value` therefore *includes* missing rows.

[PDEP-16]: https://github.com/pandas-dev/pandas/pull/58988

Window computations treat NaN and ±inf as missing inputs. One intentional pandas
3.0.3 exception is `rolling.count()` / `expanding.count()`: pandas builds a
`notna()` mask before preparing numeric window values and therefore counts raw
infinities; volas excludes them. pandas `sem()` inherits that raw-infinity
count in its `std / sqrt(count)` denominator. Compare `count()` and `sem()`
against pandas after replacing ±inf with NaN. Element-wise column arithmetic and comparisons keep IEEE behavior.
