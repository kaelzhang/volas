# DataFrame API

## Usage

```py
from volas import DataFrame, Series, read_csv, to_datetime, TimeFrame, Timestamp
```

See [top-level functions](functions.md) and the [pandas-compatible API](pandas-compatibility.md)
for the rest of the public surface.

`df.sum()` and `df.prod()` reduce each numeric or boolean column by default (`axis=0`).
With `axis=None` they reduce those cells in column order in their common dtype.
`df.cumsum()` and `df.cumprod()` run per column. The [Series floating-point rules](series-api.md#floating-point-sums-and-products)
apply to all four methods, including exact sums and exponent-scaled products.

### DataFrame(data, columns=None, index=None, time_frame=None, cumulators=None, dtype=None, window=None, max_lookback=None, *, nan_to_na=None, nan_policy="propagate", ignore_na=True, window_basis="observations", skipna=True, min_count=1)

`DataFrame` has a **pandas-compatible API**, so if you are familiar with
`pandas.DataFrame`, you are already ready to use volas. Unlike pandas, volas is
backed by a Rust kernel and has no pandas runtime dependency.

<!-- doc-example: illustrative -->
```py
df = read_csv('stock.csv')
```

We can use `[]`, which is called **pandas indexing** (a.k.a.
`__getitem__` in python) to select out lower-dimensional slices. In addition to
indexing with `colname` (the column name of the `DataFrame`), we could also do
indexing by `directive`s.

<!-- doc-example: illustrative -->
```py
df[directive]                  # Gets a Series

df[[directive0, directive1]]   # Gets a DataFrame
```

We have an example to show the most basic indexing using `[directive]`

```py
df = DataFrame({'close': [5, 6, 7, 8, 9]})

df['ma:2']

# 0   <NA>
# 1    5.5
# 2    6.5
# 3    7.5
# 4    8.5
# Name: ma:2, dtype: float64
```

Which gets the 2-period simple moving average on column `"close"`.

#### Parameters

- **data** `dict[str, list | np.ndarray] | DataFrame` the column data, one of:
  - a **dict** mapping each column name to an equal-length list or NumPy array
    (`float`, `int`, `bool`, `datetime64`, or `string`); a NumPy **masked array**'s
    masked cells become `volas.NA`. See [how a frame admits its inputs](frame-input-admission.md);
  - another volas **`DataFrame`**, which is then copied (like `pandas.DataFrame(df)`):
    `DataFrame(df)` is `df.copy()` — its cached directive columns, a bounded window and
    a time-frame state included. Re-labelled (`index=`) or re-typed (`dtype=`), it is a
    new series of the source's visible data columns (see [Derived frames](#derived-frames));
    a tf-aware source gives the tf-aware frame of its new rows, the last one the forming
    bar (see [Writing to a time-frame frame](cumulation.md#writing-to-a-time-frame-frame)).

  The constructor does **not** accept a `pandas.DataFrame` or an Arrow object — bridge
  those with the dedicated [`DataFrame.from_pandas`](#dataframefrom_pandaspdf---dataframe) /
  [`DataFrame.from_arrow`](#dataframefrom_arrow) instead. To attach a
  [`DatetimeIndex`](https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html),
  parse a column with `to_datetime`, promote it with `set_index`, then tag a zone with
  `tz_localize` / `tz_convert`. See [Timezones](cumulation.md#timezones).
- **columns** `Optional[list[str]] = None` Select and order the columns to keep —
  the same projection as `df[[...]]` (see [Derived frames](#derived-frames)): the same
  rows, each listed cached directive column as a data column of its values (a stale one
  is refreshed first), never continued; a bounded-window source gives its visible rows.
  On a DataFrame source, valid directives are computed on first request; an invalid entry raises the same error as `df[[...]]`, with no partial source changes. The constructor publishes the projected cache only after every argument, including window declarations, succeeds and only if the source has not changed since it was projected. An `index=` callback can modify the source, even by assigning equal values. In that case the source keeps the callback's writes and the result uses the projection taken before the callback.
  Dict sources require existing keys (`KeyError` for a missing key). Duplicate identities raise, an empty list keeps no column, and absent columns are never silently filled.
  With `index=`, `dtype=` or `window=`, a source `DataFrame` is read like any bulk read:
  it raises while one of its cached directive columns is stale.
- **index** `Optional[list | np.ndarray] = None` Row labels (int64, string or datetime),
  one per row. A label names one row: a repeated label raises `ValueError`, consecutive
  or not. Datetime labels must strictly increase and cannot contain NaT; missing or out-of-order labels raise `ValueError` at construction. Datetime text with nonzero fractional digits beyond nanoseconds (position 10+) raises `KeyError` on exact lookup (`df.loc[T]`, `df.at[T, col]`), while label slicing `df.loc[T:]` starts at the first label `>= T` (`ceil`) and `df.loc[:T]` ends at the last label `<= T` (`floor`). `set_index`, `read_csv(index_col=...)` and
  `DataFrame.from_pandas` label a frame the same way. Bars sent again (the same
  timestamp twice) are fed to a frame with `append`, where a row labelled like the last
  one replaces it, or to a time-frame frame, whose fold keeps the last of them.
- **time_frame** `Optional[str | TimeFrame] = None` If set, makes this a
  **tf-aware** (cumulating) DataFrame at this bar interval: the given rows are bars
  at that frame, each labelled with its **period start**, and the last one is the
  **forming** bar — a later `append` of a finer bar in its period folds into it
  (the last row must not already contain that bar). The constructor displays the
  preaggregated rows as supplied. Appending a fresh or re-sent bar applies the
  configured `skipna`, `min_count`, and `nan_policy`. Requires a `DatetimeIndex`
  whose labels are distinct period starts. Use `df.cumulate(tf)` to resample finer rows.
  See [Live cumulation](#live-cumulation--a-tf-aware-dataframe).
- **cumulators** `Optional[dict[str, str]] = None` Per-column aggregator overrides
  used when folding (e.g. `{'amount': 'sum'}`). Overrides name data columns and
  require `time_frame`. Defaults to OHLCV semantics (`open`=first, `high`=max, `low`=min,
  `close`=last, `volume`=sum; any other column `last`). Each dict **value** is one of:
  - `'first'` — the first value in the bucket
  - `'last'` — the last value in the bucket
  - `'max'` — the maximum
  - `'min'` — the minimum
  - `'sum'` — the sum
  - `'count'` — the number of valid cells, including NaN and infinity

  Live folding uses the same participation rules as batch
  [cumulation](cumulation.md#cumulation-and-datetimeindex).
  A `datetime` column has no `sum`, and `bool` and `str` support
  `first`, `last` and `count`. Unsupported combinations are rejected during
  construction.
- **nan_to_na** overrides [the input's interpretation of NaN](interop.md#na-and-nan-at-import-and-export).
- **nan_policy**, **ignore_na** and **window_basis** set persistent
  [directive options](directives.md#operators) for computed projections and
  directive entries in `max_lookback`. A non-default directive option with no
  applicable directive raises `ValueError`. A `time_frame` can also use
  **nan_policy** and is required for non-default **skipna** and **min_count**.
- **dtype** `Optional[str] = None` Cast every column to this one dtype at construction
  (e.g. `'float32'`), like pandas `DataFrame(data, dtype=...)`.
- **window** `Optional[int] = None` Make this a **bounded rolling-window** frame
  showing only the last `window` rows (see [Bounded rolling window](#bounded-rolling-window)).
  Requires `max_lookback`.
- **max_lookback** `Optional[int | list[str]] = None` **Required with `window`** (and
  valid only with it): the hidden margin of rows kept behind the visible ones, and the
  directives the frame computes exactly (see
  [What a bounded window computes](#bounded-rolling-window)). Pass a **list of
  directives** to **declare** them: the margin covers their largest lookback or
  continuation reach (e.g. `['atr:14', 'ma:50']` → margin 50), and each is computed at
  construction over all the given rows and cached — a running accumulator or a recursive
  one (`ma`, EMA, Wilder smoothing, a cumulative line, …) can only be computed this way.
  Or pass an **int**: the margin alone, declaring nothing. A raw-column directive
  (`'close'`) is also valid:
  its lookback is zero and it stays a data column. Equivalent spellings of a physical
  data column are also data declarations, with no computed warm-up. Unknown columns (`'ma50'`) and an
  empty list are rejected, and so is a
  directive whose column name is a data column of the frame (`'macd:'` beside a data
  column `macd`): rename that column to declare it.

### Bounded rolling window

Pass `window=` to cap the frame at the last `window` rows. This is the live-trading
/ NN-input shape: you keep `append`-ing bars forever, but memory stays **bounded** —
the frame retains its last `window + max_lookback` rows (and at least
`max_lookback + 2`, so a re-sent last row can resume from the row before it); once it
holds twice that it drops its head back to it, amortized O(1) per bar. Every indicator
it computes equals what an unbounded frame fed the same rows computes, **bit for bit**,
across every drop, re-sent row, missing value and write.

<!-- doc-example: setup
bars = sample_bars()
seed, feed = bars.iloc[:300].cumulate('15m'), [bars.iloc[i:i + 1] for i in range(300, 600)]
history, stream, one_minute, new_candle_1m = bars.iloc[:300], feed, bars.iloc[:-1], bars.iloc[-1:]
pandas_df, model = bars.to_pandas(), np.sum
-->
```py
# A bounded 30-bar window; the margin is sized from the indicators you declare.
wf = DataFrame(seed, time_frame='15m', window=30, max_lookback=['atr:14'])

for bar in feed:            # runs forever; memory never grows
    wf.append(bar)          # fold a 1m bar into the forming 15m bar
    wf.fulfill()            # refresh the cached atr:14 tail (O(lookback))
    if wf.ready:            # warmed up: all 30 rows have valid history
        x = wf[['close', 'atr:14']].to_numpy('float32')   # the 30×2 feature window
```

Every row-facing surface — `len`, `shape`, `index`, indexing (`[]` / `.iloc` /
`.loc` / `.iat` / `.at`), `head` / `tail`, reductions, `to_numpy`, `to_csv`,
`to_pandas`, `repr`, `exec`, `tz_localize` / `tz_convert`, comparisons, and a windowed
frame used as an `append` source or a constructor source — shows **only** the `window`
rows; the margin is never visible.

Row labels stay unique over the rows the frame **retains** — the last
`window + max_lookback` rows: the visible ones and the hidden margin, never the older rows
the buffer may still hold until its next compaction. An integer or string label that an
earlier row in the margin still holds raises, and says so:

```text
ValueError: cannot append label 20: an earlier row with that label is still retained in the window's hidden margin (max_lookback)
```

A label whose row has already been dropped from the retained rows is accepted again.

#### What a bounded window computes

A bounded window holds only its recent rows, so it computes an indicator only where it
can do so exactly. Every directive has one of three **history classes** (owned by the
command table): **class 1** depends on a trailing window with no running accumulator
(`roc`, `llv`, `maxindex`, `willr`, `psy`, `close > open`, …); **class 2** on a running
accumulator over a trailing window (`ma`, `wma`, `boll`, `stddev`, `cci`, `mfi`,
`linearreg`, …); **class 3** on every row before — a recursion, a cumulative line or an
unbounded count (EMA, Wilder smoothing, `obv`, `increase`, …). A directive takes the
highest class among its parts.

- **Declared directives** (`max_lookback=[...]`) are computed at construction over every
  row given — the whole history — and cached. A recursive one keeps a **checkpoint** of
  its history: the same continuation state used for append refresh, including every
  stateful node's kernel state, complete input tail and output ring. It moves with each
  drop of the head. A write replays the directive from that state; missing rows emit
  NA and leave the recurrence at its last observation on the default clock. During warm-up the checkpoint
  retains the raw input rows until all nodes have a state.
  Declared chains such as `'ema:5@(rsi:5)'`, `'ema:3 - ema:5'`, `'close > ema:20'`,
  `'ema:2@(maxindex:2)'` and `'close-ma:5+obv'` stay exact across appends, compaction
  and visible writes, including on time-frame frames. CRSI, stochastic momentum,
  and composite averages at every MA type also carry their states and can be declared.
  Declared observation windows keep the observations their stages need as rows
  leave the retained frame. Gaps can put those observations farther back than
  the lookback measured in rows.
  A cached recursive `mavp` keeps state for selected periods. While another period
  can still be selected for the first time, the checkpoint holds its displaced
  complete inputs once. First selection replays those inputs for that period.
  The checkpoint releases the shared prefix when every declared period is initialized. See
  [directive refresh costs](directives.md#refresh-cost).
- **A directive requested later** (`wf[d]`, `wf[[...]]`, `wf.exec(d)`) is computed only
  for class 1 with a lookback within `max_lookback`. In observation mode, a sparse
  column can need an older observation even when its lookback fits that limit.
  The request uses observations available in the retained rows and their retained
  leading history. If compaction discarded an observation the directive needs,
  it raises `ValueError`. Declare the directive at construction or evaluate it on
  an unbounded frame with the required history. Classes 2 and 3 require declaration
  on a bounded frame. For an already declared directive, `exec` points to its column.

```text
ValueError: cannot compute 'ema:10' on this windowed frame: each of its values depends on every row before it, and the frame keeps only its last 50 rows. Declare it when constructing the frame — DataFrame(data, window=30, max_lookback=[..., 'ema:10']) — and read its column df['ema:10'], or compute it on an unbounded frame.
ValueError: cannot compute 'ma:5' on this windowed frame: it carries a running accumulator (a class-2 directive). Declare it when constructing the frame — DataFrame(data, window=30, max_lookback=[..., 'ma:5']) — and read its column df['ma:5'], or compute it on an unbounded frame.
```

A frame copied into a window (`DataFrame(df, window=..., max_lookback=...)`) keeps the
cached columns it carries only when their lookback fits the margin. Recursive caches
must also fit their resume reach. Construction raises if either reach exceeds the margin.

Assigning a whole column (`wf['x'] = values`, a scalar, an array or a Series of the
visible rows) writes the visible rows only: the hidden margin keeps the history it
holds — the column's own values, converted exactly to the new values' dtype (an inexact
value, `float32` rounding included, raises `PrecisionLossError` — a `ValueError` — an
out-of-range value raises `OutOfBoundsError`, and an incompatible dtype raises
`DTypeError`), or missing values
for a new column. To overwrite a cached column, call `fulfill()` first if any cached
columns are stale.

A frame built from a tail of another (`DataFrame(df.iloc[-50:], window=..., ...)`) keeps a
recursion that tail carries in a state, from that state: it is exact on append. Its
checkpoint and lead retain the history needed to replay a visible write exactly.

#### `ready` — has the window warmed up?

`ready` is `True` when every declared column has recoverable history and its
recorded first value falls at or before the first visible row. KDJ can meet
that condition on its first bar while the frame still uses a 27-row
lookback margin for the default parameters.
The frame records each cached column's first value when an append or an assignment produces it, whether or not the column is read, so `ready` depends on the data alone. The record survives compaction and later missing values; rewriting the row that produced it withdraws it.
Until its first value, a cached column of a bounded frame is refreshed as rows arrive, at a cost bounded by the rows added; after it, appends leave the column lazy and `ready` is O(1).
An input the column cannot read (an int64 past 2^53) is raised by its next read, and the values before that row still count.
Assigning over a declaration removes it. With no declarations left, `ready` is `True`. Use `fulfill()` to refresh values.

```py
wf = DataFrame(seed, time_frame='15m', window=30, max_lookback=['atr:14'])
wf.ready          # False — atr:14 has no value yet at the first visible row
...               # append until warmed
wf.ready          # True  — the window starts at or after the first atr:14 value
```

An **unbounded** frame (no `window=`) has no warm-up contract and is **always `True`**.

#### `fill_into(out, columns=None)` — write into a preallocated array

`fill_into(out, columns=None, *, na_value=None) -> None`

`fill_into` writes the visible rows straight into your NumPy array. The export
needs no temporary storage that grows with the number of rows or columns. Each
successful call registers a writable NumPy borrow. Parsing an equivalent directive
spelling can also allocate, and passing a sequence other than a built-in
list or tuple as `columns` takes one snapshot of the supplied names. These costs
are limited to the writable borrow and the arguments passed to the call.

Contract:

- **Only existing columns** (data or cached): materialize a directive first with
  `name = wf['atr:14'].name`. Use `df.columns` or that returned name for the exact
  stored label; equivalent directive spellings resolve to the same physical owner.
  A declaration in `max_lookback` is cached at construction. `fill_into` exports
  existing values and never computes a missing directive.
- **`out`** must be a `float32` **or** `float64` 2-D array whose shape is **exactly**
  `(len(df), k)`, where `k` is the number of exported columns (strides are respected, so a
  non-contiguous, reversed or Fortran-order view works too). A wrong shape or dtype raises; so does (`ValueError`, the array untouched) a read-only array, one whose memory is not whole aligned elements (a packed-record field, a buffer at an odd offset), or one that reaches an element through two indices (a zero or overlapping stride, as `np.lib.stride_tricks.as_strided` can make).
- **`columns`** takes a sequence of column names in export order, such as a list,
  tuple or one-dimensional NumPy array of strings. `None` selects every column.
  A string column has no float representation and raises `DTypeError` (a `TypeError`).
  Select the numeric columns to exclude it.
- NA becomes `NaN` by default. Set `na_value` to fill only NA slots (a `str` `na_value`
  for a float target raises `DTypeError`, a `TypeError`). Values are read from native storage
  without a temporary float64 column. Conversion follows the float export rule:
  booleans become 0/1; every present integer or datetime epoch nanosecond count
  within `±2**53` for `float64` or `±2**24` for `float32` is exact, and outside
  that range a value raises `PrecisionLossError` (a `ValueError`) unless the
  destination holds it exactly (for example, `2**60` fits `float64`, while
  `2**53 + 1` raises), leaving the destination untouched. Use
  `to_numpy(dtype='int64')` or `dtype='object'` for exact export.
  A float32 target rounds float64 values to nearest float32. A finite float
  outside the `float32` range raises `OutOfBoundsError` (an `OverflowError`).
- An `append` leaves the cached indicators stale, so **call `fulfill()` before
  `fill_into()`** — exporting with an unrefreshed directive column raises.

```py
import numpy as np

wf = DataFrame(seed, time_frame='15m', window=30, max_lookback=['atr:14'])
atr = wf['atr:14'].name               # read the declared directive's column name back: a
                                      # cached directive lands under its CANONICAL form (here
                                      # 'atr:14', but e.g. 'MA: 5' -> 'ma:5'), not the string
                                      # you passed
COLS = ['open', 'high', 'low', 'close', atr]    # k = 5 features

# One reusable buffer for the whole run — shape (window, k), the model's input tensor.
buf = np.empty((30, len(COLS)), dtype=np.float32)

for bar in feed:
    wf.append(bar)
    wf.fulfill()                      # refresh atr's stale tail before exporting
    if not wf.ready or len(wf) < 30:
        continue                      # warming up: indicators not valid / buf not (30, k) yet
    wf.fill_into(buf, columns=COLS)   # write the 30×5 window directly into buf
    prediction = model(buf)           # feed the model the same memory every bar
```

> **Shape note.** The shape match is exact against `len(df)`, which **grows during
> warm-up** (1, 2, … up to `window`) and only then settles at `window`. `ready` speaks
> for the indicators only, so the loop above also waits for `len(wf) == window`, and a
> fixed `(window, k)` buffer then always fits. To export mid-warm-up, size `out` to the
> current `len(df)` instead.

`fill_into` is not windowed-only — on a plain frame it exports the whole logical view
the same way; the bounded window is just where reusing one buffer matters most.

### DataFrame.from_pandas(pdf) -> DataFrame

`DataFrame.from_pandas(pdf, *, nan_to_na=None) -> DataFrame`

A **volas-specific static method** that builds a `DataFrame` from a `pandas.DataFrame`
(`pdf`) — the inverse of `df.to_pandas()`. pandas is imported lazily (only here, so volas
stays pandas-free at import). A nullable column keeps its dtype + `volas.NA`, and a
`DatetimeIndex` (tz-aware too) round-trips. The index stays the index under its own
name (an unnamed index stays unnamed), independent of the columns — a column that
shares the index's name is kept as a column. Invalid labels raise at import: datetime must strictly increase without NaT, and integer/string labels must be unique. See [pandas interop](interop.md#pandas-interop).

- **pdf** the source `pandas.DataFrame`.
- **nan_to_na** keyword-only `bool | None = None`. Default (`None`) converts pandas NumPy-backed floating-point and object `NaN` to NA while preserving nullable and Arrow-backed masks and valid `NaN`; `True` converts every valid floating-point `NaN` to NA; `False` preserves valid `NaN` even in NumPy-backed float or object columns. Source nulls stay NA. See [NA and NaN at import and export](interop.md#na-and-nan-at-import-and-export).

```py
df = DataFrame.from_pandas(pandas_df)   # pandas.DataFrame -> volas DataFrame
```

### DataFrame.from_arrow

`DataFrame.from_arrow(data, *, copy=False, max_bytes=None, nan_to_na=None) -> DataFrame`

Builds a `DataFrame` from the Arrow **C-Stream** protocol (`__arrow_c_stream__`):
`pyarrow.Table` / `RecordBatch` / `RecordBatchReader`, polars `DataFrame`, etc. Imports
borrow matching buffers by default (`copy=False`), with a fresh
`RangeIndex`. Producer arrays are validated before their values are used: a malformed array (buffer
counts or alignment, offsets out of range or not monotonic, a string view outside its buffer, a present
string that is not valid UTF-8) raises `ValueError`. How much memory backs each buffer cannot be checked
and is the producer's guarantee: see the [Arrow import trust boundary](interop.md#arrow-import-trust-boundary).
A null string slot's bytes are unspecified in Arrow and are never read.
A frame holds at most 2⁶⁰ − 1 rows (every row of an 8-byte cell then fits one allocation): a source
with no columns names its row count without any buffer, and one past that bound raises `ValueError`.
An import with a planned materialization peak above its budget raises
`ValueError` before allocating the destination columns. [Arrow import budget](interop.md#arrow-import-trust-boundary)

On a zero-column frame with a range index, slicing with a step and sorting by
index preserve an implicit range, including descending ranges. Equality compares
ranges without materializing labels. Operations that need per-row storage, such
as `df.index`, `reset_index(drop=False)`, scalar column assignment, and
`duplicated()`, raise `MemoryError` if the reservation fails. A length an input
declares without memory behind it (a `range`, a zero-stride NumPy array, a class's
`__len__`, a pickle state) is admitted before anything is reserved, as is what Python
or NumPy would expand for volas (a sequence listed as cells, an `object` array's
values, a masked array's mask): storage past the host's physical memory raises
`MemoryError` naming its bytes. A string is charged with the text it holds. The text repr
shows five head and five tail labels past 60 rows, with the shape in its footer.
`to_string(max_rows=...)` uses the same truncation rules as for populated frames.

- **data** the Arrow source, implementing `__arrow_c_stream__`. An object without that protocol raises `TypeError`.
- **copy** keyword-only `bool = False`. `True` takes an owned snapshot, including multi-chunk sources. `False` borrows matching numeric and ns-datetime buffers. Arrow data is immutable. The producer and every alias must never write borrowed memory again while any imported object or view survives. Other layouts, and multi-chunk sources, copy.
- **max_bytes** keyword-only `SupportsIndex | None = None`. The standalone import limit covers materialized columns, generated masks, peak alignment copies, and Volas-owned frame schema, batch directory and per-batch column directory storage. Borrowed producer buffers are outside this limit. The effective cap is the host's physical memory lowered by `max_bytes`, if supplied. Exceeding it raises `ValueError`. Allocator refusal and exhaustion of a caller's operation budget raise `MemoryError`. It is read by Python's integer protocol (`__index__`, whose own error propagates): a bool or a masked NumPy scalar raises `TypeError`, as does a non-integer, and a negative count raises `ValueError`.
- **nan_to_na** keyword-only `bool | None = None`. Default (`None` or `False`) preserves valid Arrow floating-point `NaN`; `True` converts valid floating-point `NaN` to NA. Source nulls stay NA. See [NA and NaN at import and export](interop.md#na-and-nan-at-import-and-export).

<!-- doc-example: illustrative -->
```py
df = DataFrame.from_arrow(pa_table)        # pyarrow.Table     -> DataFrame
df = DataFrame.from_arrow(polars_df)       # polars.DataFrame  -> DataFrame
```

> Arrow is **not** accepted by the `DataFrame(data=...)` constructor (which takes a
> `dict` or another `DataFrame`); use `from_arrow` for whole Arrow tables. Arrow arrays implementing `__arrow_c_array__` inside a `dict` are supported and copied.

### df.exec(directive: str, dtype=None, na_value=None, *, nan_policy="propagate", ignore_na=True, window_basis="observations") -> np.ndarray

Evaluates the given directive and returns its values as a numpy ndarray. It is a
pure, **stateless** evaluation — the frame is never modified (no column is
created, and no cache is read or written). A name in the directive reads a data
column or runs a built-in command, never a cached directive column, so the result is
fresh even while the frame is stale (see
[Names](directives.md#names-a-data-column-or-a-built-in-command)). A bounded-window
frame returns its visible rows.

The result is exported exactly like [`series.to_numpy`](series-api.md): **dtype**
`DTypeLike | None = None` is any NumPy dtype specifier or object to export as, and
**na_value** the value of each missing cell. A boolean result holding a missing truth (the warm-up rows of
`'close > ma:20'`) raises unless one of them says what a missing cell is. The
keyword-only options **nan_policy** (`"propagate"`, `"omit"`, or `"raise"`),
**ignore_na** (recursive nodes; default `True`), and **window_basis**
(`"observations"` or `"rows"` for finite-window nodes) set the input policy for
this evaluation (see [directive options](directives.md#operators) and
[input policies](indicator-inputs.md#missing-and-non-finite-inputs)).

```py
# Compute the directive without touching the frame
df.exec('ma:20')
df.exec('close > ma:20', na_value=False)
```

The difference between `df[directive]` and `df.exec(directive)` is that
- `df[directive]` creates a column for the result and caches it (incrementally
  refreshed after an append), while `df.exec(directive)` computes fresh every
  time and leaves the frame untouched — for a cached ndarray, use
  `df[directive].to_numpy()`
- `df[directive]` also accepts other indexing targets (a column name, a list, a
  boolean mask, a slice), while `df.exec(directive)` only accepts a valid
  **volas** directive string
- `df[directive]` returns a `Series` or `DataFrame` object while
  `df.exec(directive)` returns an [`np.ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html)

### df.get_column(key: str) -> Series

Directly gets the column value by `key`, returning a `Series` — and **never
computes**: unlike `df[key]`, which parses an unknown key as an indicator
directive and executes it, `get_column` only fetches an existing column and
raises `KeyError` otherwise. It is a column read: a cached directive column left
stale by an `append` is refreshed first, exactly as `df[key]` refreshes it. Use it whenever the column name comes from
external data (CSV headers, user input, configuration), so a name that happens
to look like a directive (e.g. `"ma:5"`) can never silently trigger a
computation.

```py
df = DataFrame({'close': [5, 6, 7, 8, 9]})

df.get_column('close')
# 0    5
# 1    6
# 2    7
# 3    8
# 4    9
# Name: close, dtype: int64
```

### df.append(other: DataFrame | Row | dict) -> DataFrame

Appends rows of `other` to the end of the caller in place, returns the same
`DataFrame`, and applies the `DatetimeIndex` to the newly-appended row(s) if
possible. Use `copy()` first when the original frame must stay unchanged.

`other` is a `DataFrame`, a `Row`, or a **scalar bar dict** — one bar written as
`{column: value}` with the bar's timestamp under the key equal to the index's name
(a `RangeIndex` auto-increments). The dict form is the fast live path — it builds the
bar straight into the frame with no per-bar 1-row `DataFrame`:

<!-- doc-example: illustrative -->
```python
df.append({'time_key': ts, 'open': o, 'high': h, 'low': l, 'close': c, 'volume': v})
```

A data column the dict leaves out is a missing value of the bar, exactly as in a
`DataFrame` / `Row` bar, and an unknown key raises. The
timestamp is read in its own zone: an aware `Timestamp` / `datetime` / offset string is
an instant, a naive one a wall clock — judged against the frame's index like any other
row (a naive bar onto a tz-aware frame raises), a raw epoch-ns count — an integer or a
NumPy `datetime64`, the form instants are exported in — read in the frame's zone. On a
plain frame, reusing the last row's label (`df.index[-1]` or the row's `.name`) replaces
that row. On a tz-aware frame those forms are a UTC `datetime64` and an aware
`Timestamp`, respectively. Each value is one cell: an array (even of one
element) raises. A positional (`RangeIndex`) frame continues its labels, a bounded window's too.
Cached directive columns are not supplied — they are padded and refreshed automatically. Column and validity capacity is admitted before publication; a capacity error leaves the index, values, height and caches unchanged.

Rows are keyed by their index label:

- a row labelled like the frame's **last** row **replaces** it whole (a column the
  row lacks becomes missing) — so an exchange re-sending the bar it is still building
  updates that bar instead of adding a second one;
- a `DatetimeIndex` only ever increases: a row labelled **before** the last row raises
  `ValueError`;
- an integer or string index stays unique: a row labelled like an **earlier** row
  raises `ValueError` (a new label before the last is appended);
- rows without labels of their own (a `RangeIndex`) take the next labels — on an
  integer index the labels after the last one, which must not already be in the index.

What the rows may carry:

- **the frame's data columns only.** A column the frame does not have raises
  `ValueError`; a column the frame lacks in the rows is padded with a missing value. A
  column the frame **caches** (an indicator directive it computes itself) raises
  `ValueError`, in every form — select the data columns first:

  ```text
  ValueError: cannot append columns ['ema:12']: they are cached directives that this DataFrame computes itself. Select the data columns first, e.g. df.append(other[['open', 'high', 'low', 'close', 'volume']]).
  ```

- **values the frame's dtypes hold exactly.** Each value is converted to the column's
  dtype when that changes nothing (an integer `2` into a float column, `3.0` into an
  integer column); an inexact value (`2.5` into an integer column) raises
  `PrecisionLossError` (a `ValueError`), an incompatible type (text into a
  number column) raises `DTypeError` (a `TypeError`), and a value past the
  dtype's range raises `OutOfBoundsError` (an `OverflowError`). The same
  rule decides a new row and a replacing row.
- **labels of the frame's index kind.** A `DatetimeIndex` takes timestamps only — of
  the same awareness: tz-naive rows onto a tz-aware frame (or the reverse) raise
  `ValueError`, while tz-aware rows in another zone are the same instants and keep the
  frame's zone; a `NaT` label raises. An integer or string index takes labels of its
  own kind; rows with a `RangeIndex` onto a `DatetimeIndex` raise.
- **a source frame that is fresh.** Appending a `DataFrame` reads it like any bulk
  read: while one of its cached directive columns is stale it raises (call its
  `fulfill()` first), and a bounded-window source contributes its visible rows only.

The rows are checked whole before anything is written: on an error the frame is left
exactly as it was — every column, the index and the cached indicators — and the next
append continues as if the rejected one never happened.

```python
times = ['2026-01-01 17:00', '2026-01-01 17:01', '2026-01-01 17:02']
df = DataFrame({'time': to_datetime(times), 'close': [10.0, 11.0, 12.0]}).set_index('time')
df['ma:2']
df.append({'time': Timestamp('2026-01-01 17:02'), 'close': 12.5})  # re-sent 17:02
len(df)                 # 3
df['ma:2'].iloc[-1]     # 11.75
```

Cached indicators stay exact after a replacement, and refreshing one costs what a
newly appended row does — one step per recursive indicator, one window per
finite-window one.

If the caller is a **tf-aware** DataFrame (one built with a `time_frame`, or
the result of `cumulate`), `append` instead **folds** each bar into the open
period. A bar stamped like the latest fine bar replaces that bar. A timestamp
before it raises `ValueError`. The period's cumulation **replaces the last row**,
and a bar of a later period starts a new row. See
[Live cumulation](#live-cumulation--a-tf-aware-dataframe).

A rollover keeps the target index's timezone and name on the open period's bars.
Populate an empty time-frame frame by appending indexed rows. First-column
assignment on an empty range-indexed windowed frame applies the usual compaction
bound before returning. A window with an explicit non-range index requires
indexed rows via `append`.

`append` is lazy: it does not recompute the indicator columns of the new rows.
They stay stale until an indicator-**column read** refreshes them or `df.fulfill()`
is called (see below).

### df.cumulate(time_frame: TimeFrame | str, cumulators: dict | None = None, *, skipna=True, min_count=1, nan_policy="propagate") -> DataFrame

Cumulate (resample) the data frame to a coarser `time_frame`, returning a new
`DataFrame`. Requires a `DatetimeIndex`.

- **time_frame** `TimeFrame | str` the target bar interval, e.g. `TimeFrame.m5`
  or `'5m'`. See [TimeFrame](cumulation.md#timeframe).
- **cumulators?** `dict[str, str] | None = None` per-column aggregator overrides
  (e.g. `{'amount': 'sum'}`). Defaults to OHLCV semantics (`open`=first, `high`=max,
  `low`=min, `close`=last, `volume`=sum; any other column `last`). Each dict **value**
  is `'first'`, `'last'`, `'max'`, `'min'`, `'sum'` or `'count'`, as for the constructor's `cumulators`.
- **skipna?** keyword-only `bool = True`. Skips NA cells in each bucket by default;
  when `False`, an NA in a bucket yields NA (`count` still counts valid cells).
- **min_count?** keyword-only `int = 1`. Minimum participating cells required to
  emit a non-NA result; buckets with fewer participating cells return NA
  (`min_count=0` returns `0` for an empty sum).
- **nan_policy?** keyword-only `Literal["propagate", "omit", "raise"] = "propagate"`.
  Controls valid floating-point `NaN`: `"propagate"` propagates `NaN`, `"omit"`
  excludes valid `NaN`, and `"raise"` raises `ValueError`. Positive and negative
  infinity participate as values.

  An aggregator the column's dtype does not support raises up front (see [Cumulation](cumulation.md)).

Only the data columns are cumulated: a cached directive column of the caller (say
`ma:20` over 1-minute closes) is not carried into the coarse frame — requested there,
it is computed over the coarse bars.

```py
# from 1-minute klines to 5-minute klines
five_minute = one_minute.cumulate('5m')
fifteen_minute = one_minute.cumulate('15m')

five_minute.append(new_candle_1m)
# appending a 1-minute candle to a 5-minute DataFrame folds it into the 5m bar

fifteen_minute.append(new_candle_1m)
# so 1-minute data conveniently generates 5m and 15m test datasets
```

See [Cumulation and DatetimeIndex](cumulation.md#cumulation-and-datetimeindex) for details.

### df.fulfill() -> None

Refresh publishes all stale cached columns together. If any column fails, the
frame, existing views and memory budget retain their pre-call state.

Batch-refresh every cached indicator column's stale tail in place
(`O(lookback + new rows)` each, not an `O(n)` recompute), and return `None`.

Since `append` is lazy, the cache becomes fresh in one of two ways:

- **Reading an indicator column** — `df['ma:20']`, `df[['ma:20', 'rsi:14']]`,
  `df.get_column('ma:20')`, or `DataFrame(df, columns=[...])` — auto-refreshes just
  those columns' stale tails on access, so a column read is always fresh and cheap.
  The single- and multi-column forms behave identically.
- **Every other read** — `to_numpy()`, `.iloc` / `.loc` / `.at`, row slices and
  boolean masks (`df[a:b]`, `df[mask]`), the reductions (`sum` / `mean` / `max` /
  `describe` / …), `isna` / `notna`, `rolling` / `expanding` / `ewm`, `tz_localize` /
  `tz_convert`, `to_csv`, `repr`, … — does **not** auto-refresh; while the frame is
  stale it **raises**, telling you to call `fulfill()` first. So does a stale frame
  used as an **operand**: the right-hand side of a comparison, a `where` / `mask` or
  `df[mask] = v` condition, an `append` source. `df.exec(d)` reads data columns only,
  so it is never stale. This is deliberate: a half-updated frame fails loud instead
  of silently returning stale values, and you control when the (bounded) refresh
  cost is paid — which matters on a latency-sensitive live path.

<!-- doc-example: setup
df, new_bar = bars.iloc[:-1], bars.iloc[-1:]
-->
```py
df['ma:20']              # cache + read the 20-period SMA (fresh)
df.append(new_bar)       # lazy: the new row's ma:20 is now stale
df['ma:20']              # a column read auto-refreshes only the tail (fresh again)

df.append(new_bar)       # stale again
df.fulfill()             # batch-refresh every cached column's tail
df.to_numpy()            # now fresh (a bulk read would have raised while stale)
```

### df.is_computed(name: str) -> bool

Whether the column `name` is a **directive (computed)** column — one derived from
a directive (e.g. `df['rsi:14']`) and refreshed by `fulfill` — rather than a plain
data column you supply per bar. Raises `KeyError` if `name` is not a column.

Use it to tell the two kinds of column apart, e.g. to export only the raw columns:

```py
df['ma:5']                                              # materialize a directive column
df.is_computed('ma:5')                                  # True
df.is_computed('close')                                 # False
raw = [c for c in df.columns if not df.is_computed(c)]  # ['open', 'high', 'low', 'close', 'volume']
```

How a derived frame keeps the cached columns of its source is stated in
[Derived frames](#derived-frames).

### Derived frames

A frame derived from another either **continues its series** or **starts a new one**:

- A **contiguous row selection** — the rows `[a, b)` in order, however it is written:
  `df.iloc[a:b]`, `df[a:b]`, `df.loc[lo:hi]` (a partial date string too), `df.loc['2024-01']`
  on an increasing index, `head` / `tail`, or any mask, list or row method that selects a run — continues the series.
  An empty selection continues at the resolved slice start or, without a slice boundary, at the first visible row.
  With columns `:` or `::1`, a two-axis read is the same as a row-only read, including for rows with gaps.
  A continuation keeps cached directive values. An `append`, a re-sent last row or a `fulfill` continues them
  bit for bit as the source would have — and so does a selection of a selection. For a
  recursion carried by its state (EMA, Wilder smoothing, SAR, a cumulative line, …) the
  selection keeps the nearest checkpoint of its history before its first row and the
  state at its last (the source's own for a selection ending at its last row, else
  computed the first time the column continues, from the nearest anchor before it); it
  keeps the data rows before its
  first row that its columns read — back to that checkpoint — however short it is (a
  missing row there counts as the recursion skips it). After a write, every column is
  recomputed from those, exactly as the source would recompute it. Every recursion,
  including recursive moving-average types and expressions combining recursive nodes,
  carries the continuation owner's state: kernel state, complete input tail, and any
  node output rings. Slices retain their required checkpoint and input tail rather
  than the entire raw prefix.

  Cached recursions start keeping periodic **anchors** after seeding. Their spacing
  starts at 512 rows and grows with the size of the state. A selection keeps a nearby
  anchor and its following rows or computes a checkpoint at its boundary. Cached
  recursive `mavp` and expressions containing it seal checkpoints only at history
  boundaries. See [directive refresh costs](directives.md#refresh-cost).
- A **column projection** keeps the rows and the named columns as **data columns**.
  This includes `df[[...]]`, `DataFrame(df, columns=[...])`, `df.loc[:, [...]]`, and bounded or non-unit-step column slices, even when a slice covers every column.
  A projected cached directive column keeps its values exactly as the source shows them (under
  its canonical name: `df[['close', 'ma:05']]` gives `['close', 'ma:5']`) and is never
  continued afterwards — even when the projection also holds the directive's inputs. An
  `append` treats it like any data column: a bar without it leaves it missing, a bar with
  it gives that value. An unlisted cached column is dropped, and the projection keeps no
  history before its rows. New directives start at computation position zero on the
  projection's own rows; index labels are preserved. A failed projection leaves the
  source frame, including its caches and freshness, unchanged.
- A **column removal** (`drop(axis=1)`) keeps the other columns' values. A cached directive
  whose input is removed becomes plain data, including if that input is later added back.
  Caches with all their inputs keep continuing and only their required history is retained.
- **Every other derivation is a new series**: a selection of rows that are not consecutive
  or not in order (a mask with gaps, `iloc[[0, 2, 5]]`, a valid descending integer/string index,
  `nlargest`), `astype`, `rename`, `set_index` / `reset_index`, a new `index=` or `dtype=`,
  `tz_localize` / `tz_convert`, and every **value transform** that builds a frame from
  the cells (`fillna`, `ffill` / `bfill`, `isna` / `notna`, `round`, `abs`, `clip`,
  `cumsum` / `cummax` / `cummin` / `cumprod`, `diff`, `shift`, `rank`, `isin` (which follows `==` admission per column, parsing datetime text with `==`'s rules and raising `DTypeError` on incompatible dtypes), `replace`,
  `interpolate`, `where` / `mask`, `df == x` / `df != x` (comparing datetime columns against sub-nanosecond text exactly via `floor` / `ceil`), the `rolling` / `expanding` /
  `ewm` aggregations). A value transform reads every column as a projection gives it: a
  cached column's transformed values are a plain data column under its name, never
  continued. A cached column read as a Series (`df['ma:5']`) is its values: `to_frame()` /
  `reset_index()` make it a data column. The other derivations above hold the source's
  data columns only: a cached column is dropped, and requested again it is computed from
  the new frame's own rows. A 2-D
  selection of rows that are not consecutive (`df.loc[mask, cols]`) naming a cached column
  raises `KeyError` — read its values as a Series, `df.loc[mask, 'ma:5']`.
- Every derivation checks its resulting labels: repeated rows raise `ValueError`; reverse slicing or sorting that leaves a DatetimeIndex out of order raises too. Integer/string labels may be reordered if unique. The source stays unchanged. `copy()` / `DataFrame(df)` copy everything.

A derivation of a frame whose cached columns are stale raises, like any bulk read (call
`fulfill()` first); `copy()` proceeds. A derived frame of a bounded window is an unbounded
frame of its visible rows (its hidden margin serves as the rows before them); a
time-frame frame's model is kept where the result is still a frame of its bars (see
[Live cumulation](#live-cumulation--a-tf-aware-dataframe)). A bounded window's own drop of
its head is not a derivation: its cached columns stay cached, a recursion with the
checkpoint of its history (see [What a bounded window computes](#bounded-rolling-window)).

### Copying and pickling

`df.copy()`, `copy.copy(df)` and `copy.deepcopy(df)` give the same independent copy:
the data, the cached directive columns (still cached, still refreshed incrementally)
and the time-frame / window state. Buffers are copy-on-write, so a copy costs
O(columns) until one side is written.

`pickle` carries supported state across a process boundary, for example through
`multiprocessing`, `joblib` or a cache on disk. The unpickled frame has the same data, dtypes, index (its kind, name
and zone), time frame (the open period's fine bars included), window and cached
directive columns, and it continues like the copy: appending the same bars to both
gives the same values, bit for bit. A `Series`, a `Row` and a `Timestamp` pickle with
their index, label and zone. `volas.NA` and a `TimeFrame` come back as the very same
object from `pickle`, `copy.copy` and `copy.deepcopy` alike, so a list of cells that
holds `NA` can be copied and pickled. After a write to a cached directive, pickle restores the assigned values as a data column.

A prefix selected with `df.head(k)` or `df.iloc[:k]` can round-trip through `pickle`
while its cached directives are still warming up. As you append the remaining bars,
those columns continue with the same values as on the whole frame, bit for bit.

```py
import copy, pickle

df['ma:5']                                   # cache a directive
clone = pickle.loads(pickle.dumps(df))       # e.g. sent to a worker process
clone.is_computed('ma:5')                    # True — still cached, still refreshed
assert clone.equals(df) and copy.deepcopy(df).equals(df)
assert pickle.loads(pickle.dumps(volas.NA)) is volas.NA
```

Load pickles only from sources you trust. Python executes the outer pickle
protocol before volas can validate its state.

The supported volas pickle format is version 9. A DataFrame state has six
fields: `format`, `version`, `type`, `index`, `columns` and `continuation`.
The continuation is a `bytes` record starting with `VOLASCT1`. Volas validates
it against the decoded data and complete index before restoring the frame.
Wrong Python field types can raise `TypeError`. Invalid record fields, unknown
stored dtype tags and schema-version mismatches raise `ValueError`. A dtype
refusal from the library retains its specific `DTypeError` or
`UnsupportedDTypeError` class. Layout arithmetic overflow raises
`OutOfBoundsError` (`OverflowError`). Restoration that exceeds the memory budget
or encounters an allocator refusal raises `MemoryError`. Recreate persisted data
and caches from their source when upgrading from an older pickle format.
[Exception classes](functions.md#errors)

### df.to_numpy(dtype=None, na_value=...) -> np.ndarray

The frame as a 2-D NumPy array (rows × columns). Homogeneous numeric or bool
data keeps its dtype, and homogeneous datetime data uses `datetime64[ns]`.
Supported mixed data uses typed object cells. A bare export of nullable
integer or bool data raises `DTypeError` (a `TypeError`).

`dtype` sets the target representation. Use `dtype="object"` to keep typed
cells, including `volas.NA`. A target without an NA representation requires
a representable `na_value`, which fills only NA slots. An ordinary floating
array merges NA and valid NaN.

<!-- doc-example: illustrative -->
```py
from volas import DataFrame

qty = DataFrame({'a': [2**53 + 1, None]})
qty.to_numpy()                            # DTypeError (TypeError)
qty.to_numpy(dtype='int64', na_value=0)   # exact int64, [[9007199254740993], [0]]
qty.to_numpy(dtype='object')              # typed cells with volas.NA
```

`df.to_masked_array()` returns a 2-D NumPy masked array with NA in its mask.
See the [NumPy export rules](interop.md#numpy-export-rules) for dtype and
conversion details.

- `to_numpy()` is a bulk read; it does not auto-refresh stale indicator columns and
  raises if any are stale — call [`df.fulfill()`](#dffulfill---none) first.
- The export admits its materialization peak against the host's physical memory.
  This covers the output, a fill's mask, and the source and converted cells
  needed during conversion. A refused reservation raises `MemoryError`.
- Direct fixed-width conversions that need no Python boxes write cell by cell
  without allocating Python objects (for example, a text column exported to a
  native-order `'U'` dtype, or to an `'S'` dtype when its cells are ASCII); boxed
  exports price Python objects analytically and work under any allocator
  (including `tracemalloc` and `mimalloc`).

For a zero-copy hand-off to Arrow / DLPack consumers, see
[Arrow & DLPack interop](interop.md#arrow--dlpack-interop-zero-copy).

### df.to_arrow() -> pyarrow.Table

A **volas-specific** export to a `pyarrow.Table`, **zero-copy** where the dtypes
match — the numeric / string / datetime column buffers are shared with Arrow, while
`bool` and the null bitmap are repacked. Requires `pyarrow` (imported lazily, only
here). It is a convenience over volas's Arrow **C-Stream** bridge: any Arrow consumer
can read the frame directly through the standard `__arrow_c_stream__` PyCapsule
protocol, with no `to_arrow()` call and without volas depending on pyarrow. A column
name containing a NUL byte cannot cross the Arrow C interface and raises `ValueError`.

```py
import pyarrow as pa
tbl = df.to_arrow()        # -> pyarrow.Table (shares the column buffers)
tbl = pa.table(df)         # identical, via the __arrow_c_stream__ protocol
```

polars reads the frame through the same protocol: `polars.from_dataframe(df)`.

Returns a `pyarrow.Table`. See [Arrow & DLPack interop](interop.md#arrow--dlpack-interop-zero-copy)
for the full zero-copy contract and the DLPack export.

### df.to_pandas(dtype_backend='numpy_nullable') -> pandas.DataFrame

Export to a `pandas.DataFrame` (pandas is imported lazily, only here — it is not a
runtime dependency). A `DatetimeIndex` round-trips with its zone; a datetime **column**
exports as UTC-aware `datetime64[ns, UTC]` (columns hold UTC instants and store no
zone — see [Datetime columns are UTC instants](interop.md#datetime-columns-are-utc-instants)).
The reverse bridge is [`DataFrame.from_pandas`](#dataframefrom_pandaspdf---dataframe).

- `numpy_nullable` (default) preserves missing cells in nullable arrays and
  valid NaN in floating data. It preserves the width of float32 and float64.
- `numpy` uses the NumPy-backed conventions. NA and valid NaN share the NaN
  representation in floating arrays. A nullable integer column exported as
  float64 accepts every integer within `±2**53`, and outside that range raises
  `PrecisionLossError` (a `ValueError`) unless `float64` holds the integer
  exactly (for example, `2**60` is accepted while `2**53 + 1` raises).
- `pyarrow` uses Arrow-backed pandas columns and preserves validity.

```py
pdf = df.to_pandas()
pdf_arrow = df.to_pandas(dtype_backend='pyarrow')
```

A single column exports the same way: `series.to_pandas(dtype_backend=...)` is the
`pandas.Series` this method gives for that column, under its name and index.

The result preserves index labels and their name. The one copy pandas makes is localizing a datetime column
or a zoned index; a text column or index that pandas stores in Arrow is converted
by pyarrow. The whole export, those pandas-side buffers included, is admitted
against the host before its first buffer exists (`MemoryError` otherwise).

See [pandas interop](interop.md#pandas-interop) for the round-trip details.

### df.to_csv(path=None, ...) -> str | None

Write the frame as CSV — a subset of pandas `to_csv`. With a `path` it writes the
file and returns `None`; with `path=None` it returns the CSV as a `str`.

- **path?** `str | os.PathLike | None = None` the output file; `None` returns a string.
- **sep?** `str = ','` the field delimiter: one single-byte character other than a
  quote or a line break (the `read_csv` rule), else `ValueError`.
- **index?** `bool = True` write the row index as the first column.
- **header?** `bool = True` write the column-name header row.
- **na_rep?** `str = ""` the field value written for NA. Valid floating-point NaN is written as `NaN`.
- **columns?** `list[str] | None = None` the columns to write, in order; `None`
  (the default) writes **every** column.
- **float_format?** `str | None = None` a printf-style float format, e.g. `'%.2f'`: `%[.N]f`, `%[.N]e` or `%[.N]g`, `N` at most 1074 (the decimal places the smallest float64 has — no value has a digit past it; a larger `N` raises `ValueError`).

By default `to_csv` writes **every column the frame holds — directive (computed)
columns included**. A directive column like `ma:3` is a real column once
materialized (it counts in `df.columns`), so it is exported alongside the raw
OHLCV columns. Its missing warm-up rows are empty fields by default. Pass `columns=` to
choose exactly what to write — e.g. the raw columns only. Like every bulk read,
`to_csv` first requires the frame to be fresh: call `fulfill()` after an `append`,
or it raises while a cached column is stale.

#### CSV round trips

An export can include zero, one, or more data columns when it writes an index.
Read with the same separator and header setting. Use `index_col=0` to use the
first field as the row index. With a header, a blank index name is preserved.
The inferred labels must be unique and present, with strictly increasing
datetime labels. If every label reads as missing, an undeclared index column
can infer `float64` and raise `DTypeError` during index dtype validation.

CSV stores text and `read_csv` infers dtypes. For example, string labels `"001"`
and `"2"` can come back as integers `1` and `2`, while `"001"` and `"1"` can
become duplicate labels. Use `parse_dates` to recover datetime columns and `tz`
to restore the display zone of an aware datetime index. Its CSV labels retain
their numeric UTC offsets. Narrow numeric dtypes and the original dtype of an
empty or all-missing column can be lost, and `float_format` can round values.

`read_csv` always treats empty fields as missing, including quoted empty strings.
It also matches `na_values` and, with `keep_default_na=True` (the default), the
built-in missing tokens. A custom `na_rep` needs a matching read token. For
example, use `read_csv(path, na_values=["MISSING"])` after writing with
`na_rep="MISSING"`. Both missing cells and valid text matching an active read
token become `volas.NA`. A string index label that becomes missing causes
`ValueError`. Disable default tokens with `keep_default_na=False` or omit a custom
token from `na_values` to preserve those labels. Empty labels always become
missing. [CSV read options](functions.md#read_csv)

The writer encodes a record of one empty field as `""` so the reader counts it
as a record. This includes a missing cell in a one-column `index=False` export
and the header of an unnamed index-only export. With `index=False` and no
selected columns, `to_csv` raises `ValueError`.

```py
from volas import DataFrame

df = DataFrame({
    'open':   [1.0, 2, 3, 4, 5],
    'high':   [2.0, 3, 4, 5, 6],
    'low':    [0.5, 1, 2, 3, 4],
    'close':  [1.5, 2.5, 3.5, 4.5, 5.5],
    'volume': [10, 20, 30, 40, 50.0],
})
df['ma:3']                                # materialize a directive (computed) column
df.fulfill()                              # refresh the cache before a bulk export

# Default: EVERY column is written — the ma:3 directive column included:
df.to_csv(index=False)
# 'open,high,low,close,volume,ma:3\n1.0,2.0,0.5,1.5,10.0,\n...,2.5\n...'
#                            ^^^^ directive column present; warm-up rows blank

# Pass columns= to write exactly what you want — here the raw columns only:
df.to_csv(index=False, columns=['open', 'high', 'low', 'close', 'volume'])
```

### Series

`df[col]` and `df[directive]` return a named 1-D `Series`. See the
[Series API](series-api.md) for operators, datetime access, and export methods.

`dt.strftime(fmt)` applies the same format language as `Timestamp.strftime(fmt)`.
`%f` writes six fractional digits; `%.f` writes the nonzero fraction in groups of
three digits, up to nanoseconds. Missing values stay `NA`. Format errors are
reported when formatting the first present value; an empty or all-NaT Series
returns its empty or missing result.

### Series.from_arrow

See [Series Arrow import](series-api.md#seriesfrom_arrow).

### series.to_numpy(dtype=None, na_value=...) -> np.ndarray

See [Series NumPy export](series-api.md#seriesto_numpydtypenone-na_value---npndarray).

### series.to_arrow() -> pyarrow.Array

See [Series Arrow export](series-api.md#seriesto_arrow---pyarrowarray).

### Row

`df.iloc[i]` and `df.loc[label]` return a `Row` — a single record whose `.name`
is its index label. A `Row` has **no public constructor** (`Row(...)` raises
`TypeError: No constructor defined for Row`); you only obtain one by indexing a
frame, and you may pass it to `df.append`.

```py
row = df.iloc[-1]      # the latest bar
row.name               # its index label (e.g. a Timestamp for a DatetimeIndex)
row.to_dict()          # {column: value}
row.to_numpy()         # the row as a 1-D ndarray
```

Row iteration yields column names in frame order. Use the read-only mapping through `dict(row)`, `get`, `keys`, `values` or `items`. Equality compares the names and Python values of the cells.
`Row.to_numpy(dtype=..., na_value=...)` checks the target and the row's values before it
allocates. Read exact values with `row[column]` or `row.to_dict()`. Both exports are
admitted against the host before their first buffer exists: `to_dict()` prices the
dict, each column name and each boxed value (`MemoryError` otherwise).

### Live cumulation — a tf-aware DataFrame

See [Live cumulation API](cumulation.md#live-cumulation-api) for append, forming-bar, and derivation behavior.

- **df.cumulate(target)** must be a whole multiple of the source frame (e.g.
  `5m→15m`, not `5m→7m`; a week or 3-day bar does not nest into a month/year);
  at the same time frame the same effective cumulators return a copy with its open fine bars,
  different ones raise an error before any change; cached columns are dropped (see [Cumulation](cumulation.md)).

```py
df = history.cumulate('5m')   # a tf-aware 5m frame (history is finer, e.g. 1m)
for bar in stream:            # each `bar` is a finer DataFrame
    df.append(bar)            # folds into the forming 5m bar
    df['macd']                # indicators over the cumulated frame (refreshes its tail)
    df.iloc[-1]               # the live, still-forming bar
```
