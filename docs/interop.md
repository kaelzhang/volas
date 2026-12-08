# pandas, Arrow and DLPack interop

## pandas interop

pandas is **not** a runtime dependency; these bridges import it lazily, only when
called, so `import volas` stays pandas-free.

<!-- doc-example: setup
pandas_df = df.to_pandas()
-->
```py
from volas import DataFrame

df = DataFrame.from_pandas(pandas_df)  # numeric / bool / str / datetime native; a (tz-aware) DatetimeIndex round-trips;
                                   # a nullable Int64 / boolean / string column reads back as int / bool / str + volas.NA
pdf = df.to_pandas()               # -> pandas.DataFrame ('numpy' backend: int with NA becomes float64 + NaN; bool with NA becomes nullable boolean + pd.NA)
pdf = df.to_pandas(dtype_backend='numpy_nullable')  # faithful masked Int64 / boolean (a lossless NA round-trip)
df.to_csv('out.csv', index=True)   # subset of pandas to_csv; returns a str if path=None
```

`to_pandas`'s **dtype_backend** (`'numpy'` vs the lossless `'numpy_nullable'`) governs
how a missing value crosses into pandas — see
[`df.to_pandas`](dataframe-api.md#dfto_pandasdtype_backendnumpy---pandasdataframe) for the per-value
breakdown. A single column exports the same way with
[`series.to_pandas`](series-api.md#seriesto_pandasdtype_backendnumpy---pandasseries).

`from_pandas` keeps index labels and their name, including in frames containing
only an index. Import and export preserve an implicit pandas `RangeIndex`,
including its signed step. Import checks labels:
datetime labels must strictly increase without NaT, and integer/string labels
must be unique; invalid inputs raise `ValueError`. Column labels become
strings; labels that collide after stringification (such as `1` and `'1'`) raise
`ValueError`. Signed int32 extension columns, including `int32[pyarrow]`, keep
int32 width. Nullable unsigned columns keep missing values and widen to int64
when their integers fit. In pandas `object` columns, scalar NaN is treated as
missing before inferring the dtype from present values. Empty string and object
indexes import as empty string indexes. For an empty or single-label
`RangeIndex`, import can normalize unused parameters that are too wide to
represent. The `numpy_nullable` backend exports text as pandas `string` with
`pd.NA` for missing values.

A NumPy array that supplies one column must be one-dimensional. Contiguous arrays
are read directly and other strides are copied in logical order. A NumPy array
inside a list of column values must be zero-dimensional. NumPy Unicode and
`StringDType` arrays give string columns, and int8 and int16 arrays give int64
columns, including when empty. NumPy byte-string and void arrays raise `TypeError`,
and so do byte-string and void scalars, zero-dimensional arrays included, wherever
a cell value is read.

CSV escapes every field, including index labels, index names and column headers.
The supported printf float formats `%f`, `%e`, `%g` (and their unsigned decimal precision forms)
apply to CSV and `to_string`; `%g` counts significant digits and uses scientific
notation when its rounded exponent is below −4 or at least the precision.
`to_string(max_rows=..., min_rows=...)` clamps `min_rows` to `max_rows`; a zero
`max_rows` means no explicit truncation.
Text dimensions use the selected column count. The displayed rows determine the
default float precision, and HTML preserves the source whitespace in string cells.
CSV and text exports raise `MemoryError` when their output exceeds the host's
physical-memory budget. NumPy exports check the budget before allocating: a
frame's matrix, a Series' 1-D copy, an `index` array, the missing-value masks a
`na_value` fill writes through, and a DLPack copy. `to_list`, `to_dict`,
`items`, `to_numpy(dtype='object')`, a text column's or a mixed frame's default
`to_numpy()` and a string `index` check the Python objects they create first,
priced as the interpreter's allocator lays them out. That allocator is read at
each export: pymalloc and the system allocator, with or without the debug hooks
(`-X dev`, `PYTHONMALLOC=debug` or `malloc_debug`). Any other allocator raises
`RuntimeError` from these exports instead of guessing: while `tracemalloc` is
tracing (`tracemalloc.start()`, `-X tracemalloc`, `PYTHONTRACEMALLOC`), or under
`PYTHONMALLOC=mimalloc`. Explicit dtype export of a text column raises
`RuntimeError` when it needs Python objects and the active allocator cannot be
priced, including while `tracemalloc` is active. Direct fixed-width conversions
that need no Python boxes are unaffected.

### Datetime columns are UTC instants

A datetime **column** stores absolute instants (UTC epoch-nanoseconds) and no zone of
its own — only the `DatetimeIndex` carries a zone. Direct construction and `to_datetime`
read a pandas datetime Series as its UTC instants in its native unit, including
naive values. pandas Arrow timestamp and date columns import as UTC instants.
Passing a pandas datetime index as `index=` preserves its display zone.
Passing a volas datetime Series as `index=` produces a naive index, as `set_index` does.
Every column export that can state a zone states **UTC**:

| export | a datetime column becomes |
|---|---|
| `to_pandas()` (both backends) | `datetime64[ns, UTC]` |
| `pa.table(df)` / `pa.array(s)` / `to_arrow()` | `timestamp[ns, tz=UTC]` |
| `s.to_list()` / `to_dict()` / `items()`, cells, `to_numpy(dtype='object')` | `Timestamp(..., tz='UTC')` (`volas.NA` for `NaT`) |
| `s.dt.tz` | `'UTC'` (`.dt` fields read the UTC wall clock) |
| `to_numpy()` / `__array__` | `datetime64[ns]` of the same UTC instants (NumPy has no zone) |
| `s.dtype` / `df.dtypes`, `repr`, `to_csv` | `datetime64[ns]` (no tz in the dtype name). Text shows the UTC wall clock and uses the same 0, 3, 6 or 9 fractional digits for each present cell of a column, according to the precision needed by the rows being written. |

Text and HTML displays include the UTC offset of each aware index label.
`str(Timestamp)` and `repr(Timestamp)` also include the offset for an aware value.
Scalar fractions use six or nine digits when present.

So the instant is never ambiguous, but the **source column's zone is not stored**: a
pandas `datetime64[ns, Asia/Shanghai]` column comes back `datetime64[ns, UTC]` (the
same instants). Restore the zone by converting — in pandas, or in volas through the
index:

<!-- doc-example: setup
df = DataFrame({'t': to_datetime(['2024-01-02 09:30', '2024-01-02 09:31']), 'close': [1.0, 2.0]})
-->
```py
pdf = df.to_pandas()
pdf['t'] = pdf['t'].dt.tz_convert('Asia/Shanghai')      # pandas: restate the zone

df.set_index('t').tz_localize('UTC').tz_convert('Asia/Shanghai')
# volas: the column's UTC instants become a UTC-anchored index, then restated
```

A naive pandas datetime column is read as UTC instants too, so it also exports as
`datetime64[ns, UTC]` (drop the zone in pandas with `.dt.tz_localize(None)` if needed).

## Arrow & DLPack interop (zero-copy)

A volas column owns one contiguous buffer per dtype (Arrow-native string layout
included), so it crosses to Arrow and DLPack consumers **without a copy** — the
consumer borrows the same bytes, kept alive by volas.

<!-- doc-example: setup
import pyarrow
pa_array = pyarrow.array([1.0, 2.0])
pa_table = pyarrow.table({'close': pa_array})
-->
```py
import pyarrow as pa, numpy as np

# Arrow C-Data / C-Stream — pyarrow, polars, … read volas directly via the
# standard PyCapsule protocols (__arrow_c_array__ / __arrow_c_stream__).
pa.array(df['close'])              # Series  -> pyarrow.Array  (shares the buffer)
pa.table(df)                       # DataFrame -> pyarrow.Table (one RecordBatch)
df['close'].to_arrow()             # convenience for pa.array(...)

Series.from_arrow(pa_array, name='close')   # borrows matching buffers by default
Series.from_arrow(pa_array, name='close', copy=True)   # owned snapshot
DataFrame.from_arrow(pa_table)              # Arrow table  -> DataFrame (row count kept even with no columns)
DataFrame.from_arrow(pa_table, max_bytes=1 << 30)      # refuse to materialize more than 1 GiB

# DLPack — NumPy / PyTorch / JAX borrow a dense numeric (or bool) column.
np.from_dlpack(df['close'])        # zero-copy ndarray view
```

The high-level entry points — [`df.to_arrow`](dataframe-api.md#dfto_arrow---pyarrowtable) /
[`DataFrame.from_arrow`](dataframe-api.md#dataframefrom_arrow),
[`series.to_arrow`](series-api.md#seriesto_arrow---pyarrowarray) /
[`Series.from_arrow`](series-api.md#seriesfrom_arrow) — are documented under
Usage. They sit on these **standard protocol methods**, which Arrow / array consumers
call automatically (so you rarely call them yourself):

- **`Series.__arrow_c_array__`** — the Arrow C-Data array protocol; returns the
  `(schema, array)` PyCapsule pair, so `pa.array(s)` / `pl.Series(s)` read a column.
- **`Series.__arrow_c_schema__`** — the schema-only half (the column's Arrow dtype).
- **`DataFrame.__arrow_c_stream__`** — the Arrow C-Stream protocol; the frame as one
  `RecordBatch`, so `pa.table(df)` / `pl.from_dataframe(df)` read a frame.

Both export methods take the protocol's optional `requested_schema` (an
`arrow_schema` capsule, which `pa.array(s, type=...)` / `pa.table(df, schema=...)`
pass). As the Arrow PyCapsule Interface's
[schema requests](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html#schema-requests)
allow, volas always exports its native types and the consumer casts: a request is
honoured best-effort when it is another representation of the same data, and raises
`ValueError` ("incompatible Arrow requested_schema: …") when it is not. A frame request
must be a struct with one field per column, named as the columns in their order; each
field's (or a Series request's) type must be a flat Arrow type volas reads that
represents the column's values — any numeric type for a number column, `bool` for a
bool column, `string` / `large_string` / `string_view` for a `str` column, any
`timestamp` for a datetime column, or a dictionary with integer keys over such a type.
Field metadata and nullability are not compared. Anything other than an
`arrow_schema` capsule raises (`TypeError`, or `ValueError` for a capsule of another
name).
- **`Series.__dlpack__` / `Series.__dlpack_device__`** — the DLPack protocol, so
  `np.from_dlpack(s)` / `torch.from_dlpack(s)` borrow a dense numeric / bool column. The
  borrowed view is **read-only** (a versioned-DLPack flag) so writing through it can't
  bypass copy-on-write and corrupt the frame; a pre-1.0 consumer that cannot receive the
  flag is given an independent copy instead. `np.from_dlpack(s, copy=True)` returns an
  independent **writable** copy. A non-CPU device or a stream is refused (`BufferError`);
  an int/bool column with a missing value (DLPack has no null mask) or a str/datetime
  column raises.

**Arrow import contract.** Arrow data is immutable. `Series.from_arrow(array)`
and `DataFrame.from_arrow(table)` default to `copy=False`, borrowing matching
native numeric (`int32` / `int64` / `float32` / `float64`) and dense ns-datetime
buffers. **The producer and every alias must never write borrowed memory while
any imported object or view survives.** This includes finite-value changes;
volas cannot detect external writes or invalidate their caches.

`copy=True` takes an owned snapshot, isolating columns, cached directives,
resume states and checkpoints from later producer writes. Do not write inputs
concurrently with import: copying does not provide an atomic snapshot across columns.
`copy=False` permits borrowing rather than requiring it: incompatible layouts copy,
and so does every multi-chunk column (its chunks share no buffer to borrow), each
chunk read through its own buffers and dictionary. A valid buffer volas cannot read
where it lies is copied too (see buffer alignment below). Direct NumPy imports and ordinary constructors
receiving Arrow arrays copy; pass a `Series.from_arrow(array)` result to the frame
constructor to share its column.

**Zero-copy export contract.** Native numeric and ns-datetime columns export shared,
read-only data buffers; strings also export zero-copy.
Frame export repacks boolean and null bitmaps once per shared column storage.
Export raises `MemoryError` when the new buffers and stream metadata exceed the
host's physical memory.

**A held Series or export is a snapshot.** `df['close']`, `np.from_dlpack(df['close'])`
and `to_arrow()` share the column's storage and hold the rows the frame had at that
moment. A later `append` lands past those rows in the same storage — holding a Series
or an export does not make an append copy the column or the index labels — and is not
visible through the snapshot. Rewriting a row that a live snapshot of the column may
hold (a bar re-sent under the last label, a cell write) copies that column first, once:
the frame's column then has storage of its own and later rewrites are in place again,
until a new snapshot is kept. Rows appended after the last snapshot was taken are
rewritten in place. In a loop that revises the forming bar on every tick, read scalars
(`df['rsi:14'].iloc[-1]`) or release the previous Series before the next `append`
rather than keeping one that covers the forming row: such a Series costs one copy of
that column, O(rows), per tick. The same rule holds for a column's null mask (only an
`int` / `bool` / `str` column with missing values has one) and for every index kind,
string labels included: an append lands past a held snapshot in place. The mask packs
64 rows to a word; the last, partly filled word is the one both a snapshot and the next
append touch, so rewriting or extending past a held snapshot copies that single word,
never the whole mask.
The remaining repacks are:

- on **import**, every string column (`string` / `large_string`, sliced or not) — it is
  copied into volas-owned buffers and validated there (in-range monotonic offsets, valid
  UTF-8 for each present value; a null slot's unspecified bytes are dropped), so a
  producer rewriting its buffers after the import cannot reach the volas column;

- **`bool`** — volas stores one byte per value, Arrow one *bit*;
- the **null bitmap** (≤ `n/8` bytes) — including, on export, a one-pass scan that turns
  a missing `float` (in-band `NaN`) into a real Arrow null;
- on **import only**: a `string_view` (materialised to contiguous bytes), a coarser-than-ns timestamp
  (rescaled), a `Decimal128` / `Decimal256` (→ the nearest `f64`, **lossy** past ~15 digits —
  keep prices as strings for exactness), a narrow / unsigned integer (→ `i64`; a `UInt64` past
  `i64::MAX` has no lossless image and raises), a dictionary / categorical column (decoded
  to its values), a typeless `Null` column (→ an all-NA `f64` column), or a
  `Date32` / `Date64` (→ ns datetime). Any other Arrow type raises `ValueError` naming
  its C format (for example `unsupported Arrow column format "w:64"`) before any of
  its buffers is read; a stream whose schema is not a struct of columns is refused too.

**NA at the boundary.** Every missing value — int, bool, **and float** — crosses as a
real Arrow null (a missing float is the in-band `NaN`, scanned into the null bitmap on
export), so a downstream `is_null` / `null_count` sees them all consistently. DLPack and
an integer `to_numpy` have no null channel, so they raise on a missing value — pass
`na_value=`, or use the Arrow path, which carries the null bitmap losslessly:

<!-- doc-example: setup
df = DataFrame({'qty': [1, None, 3]})
-->
```py
df['qty'].to_numpy(dtype='int64')                # ValueError when any value is NA (pandas-aligned)
df['qty'].to_numpy(dtype='int64', na_value=0)    # or fill the holes with na_value
pa.array(df['qty'])                              # lossless: keeps int64 + the null bitmap
```

### Arrow import trust boundary

The Arrow C-Data and C-Stream interfaces hand over raw pointers together with the
lengths the producer declares for them. No consumer can find out how much memory
really stands behind a pointer, so an import checks everything the structs and their
contents state and relies on the producer for the rest.

**What volas checks.** Before anything dereferences them: every struct pointer — the
capsule payloads, the stream, and each child and dictionary — is present and aligned
for its struct, and an array capsule and its schema capsule do not overlap. Before
arrow-rs reads anything: the schema's shape — a stream
is a struct of columns, and a column has no children and at most one dictionary, whose
values are a plain column (so a schema whose pointers loop back is refused) — and the
C structs: a supported format, a non-negative `length` and `offset` whose buffer extents fit in memory, a null
count within the length and backed by a validity bitmap (a declared count of 0 with a
bitmap is checked against the bitmap, which arrow-rs would otherwise drop), the buffer and child counts of
the format and its schema, a stream batch's row window (`offset + length`) inside each
of its columns, and the presence of every pointer the layout needs, a decimal's
precision and scale (an integer precision from 1 to 38 digits for `decimal128`, to 76
for `decimal256`, and a scale no greater than that maximum nor, when positive, than the
precision) — and the values arrow-rs's own import reads, with their alignment: a
string array's last offset and a string view array's buffer sizes (non-negative).
Before any value is used: the remaining layout and alignment, every string offset (in
range and monotonic), every string view (inside the data buffer it names, by its
declared size) and the UTF-8 of every present string. A malformed field raises
`ValueError`. Schema metadata is never read: volas imports names, types and
nullability only.

**Buffer alignment.** Arrow aligns a buffer to the width of its items, at most 8 bytes,
and a buffer so aligned is valid wherever it lies: an IPC stream or file pads every
buffer to 8 bytes, so a memory-mapped `string_view`, `decimal128` or `decimal256`
column can start 8 bytes past a 16-byte boundary. Such a column imports, through
`__arrow_c_array__` and `__arrow_c_stream__` alike, with `copy=False` or `copy=True`.
volas reads its views or decimal values in place only on a 16-byte boundary, so it
first copies the array's window of that buffer. Each view or `decimal128` cell
uses 16 bytes, and each `decimal256` cell uses 32 bytes. The import releases the
alignment copies after writing the batch to the final columns. The memory budget
includes the final column storage and the largest total of alignment copies held
by any one batch. A buffer below Arrow's alignment (`int32` keys or offsets off a
4-byte boundary; 8-byte items, views or decimals off an 8-byte one) is malformed:
`ValueError` names the buffer and the rule, for example `the views buffer is not
aligned to 8 bytes (Arrow aligns a buffer to the width of its items, at most 8 bytes)`.

**Memory budget.** Some layouts declare cells that no memory backs: a `null` column has
no buffers at all, and a dictionary-encoded column copies its value into every cell its
keys name. A few kilobytes of valid Arrow can declare terabytes this way, and an
operating system that overcommits memory grants such an allocation, then kills the
process as it is filled. Before it allocates column storage, an import counts the bytes
it would materialize, over every column of every batch: 8 bytes a cell (4 for `int32`
and `float32`, 1 for `bool`), a `str` column's text plus 8 bytes of offset a cell and
one more, and a missing-value mask of one bit a cell, in 8-byte words, for integer,
bool and `str` columns (floats and datetimes keep missing values in band). A column
imported by borrowing counts only the mask it builds, and a buffer copied to read it in
place counts its window's bytes (see buffer alignment above). Over the budget, the import
raises `ValueError` naming the size (`the Arrow import would materialize N bytes, over
…`). The budget is the host's physical memory, and `from_arrow(..., max_bytes=n)`
lowers it to `n` bytes; a larger `n` does not raise it. An allocation within the
budget that the host still refuses raises `ValueError` too.

A multi-batch import reads and retains the producer's existing buffers while it
computes the materialization peak. Those buffers are already allocated by the
producer. After admission the import allocates the final columns, then aligns,
validates and writes each batch and releases its buffers before processing the next.

**What the producer guarantees.** Each buffer really holds the bytes that the array's
`length` and `offset`, its string offsets and its string view sizes declare. An array
that declares more than its producer allocated — a huge `offset` on an otherwise valid
array, or a string view size larger than its buffer — makes the import read memory the
array does not own, which can return foreign bytes or crash the process. pyarrow,
polars and other Arrow libraries keep this guarantee for the arrays they export.

**Untrusted data.** Do not pass Arrow structs from an untrusted producer to
`from_arrow` directly. Receive the data as Arrow IPC bytes instead, read it with
`pyarrow.ipc` (which bounds every buffer by the message it arrived in), check it with
`validate(full=True)`, and import the resulting pyarrow objects with a `max_bytes`
that fits what the process may spend: valid IPC can still declare more cells than its
messages carry (see the memory budget above).

### NumPy export rules

`np.asarray(df)` and `np.array(df)` use the same 2-D export as `df.to_numpy()`.
They accept NumPy dtypes and allocate a new array. With `copy=False`, both
raise `ValueError` as they do for Series. Use Arrow for borrowed frame columns.

Default string Series / `exec` exports are object arrays whose missing cells are
`None`. Explicit `dtype='object'` exports preserve typed cells: missing int,
bool, string and datetime cells are `volas.NA`; floats retain in-band `NaN`.
Default mixed / string Frame exports also use typed cells.

```py
from volas import DataFrame, NA

text = DataFrame({'x': ['a', None]})['x']
integer = DataFrame({'x': [1, None]})['x']
assert text.to_numpy()[1] is None
assert text.to_numpy(dtype='object')[1] is NA
assert integer.to_numpy(dtype='object')[1] is NA
```

The default numeric / bool Frame is a `float64` matrix (including `NaN` for
missing bools); datetime-only Frames retain `datetime64[ns]`; other mixtures
use typed object cells. Series / `exec` defaults retain dense native types,
promote missing integers to `float64` + `NaN`, and reject missing bools.
These default float64 conversions raise `TypeError` naming the column when an
integer lies outside `±2**53`. Use `dtype='int64'` or `dtype='object'` for exact
large integers, or pass a float dtype explicitly to allow rounding.
Every explicit dtype converts valid slots directly from each column's native
representation, with or without `na_value`. Adding NA in another row never
changes a valid value in a target that holds it losslessly (including time and
text targets); integers never pass through the default float64 export.
Default missing representations are chosen separately: integer / bool holes
use NaN, string holes use None, and datetime holes retain NaT. Missing bools
only allow float / complex / object targets unless a fill is supplied. Missing
is one rule between the float and the temporal representation, for Frame,
Series and `exec` alike: float / complex targets export NaT as NaN, and
datetime / timedelta targets export a float that names no instant (NaN, +inf,
-inf) as NaT. Frames have one datetime exception: integer / bool targets keep
NaT's epoch-ns sentinel.
These missing representations are converted into the requested target;
`na_value` replaces the original missing slots when supplied.
A Frame containing strings rejects numeric / temporal targets (even all-NA
strings). These policies take precedence over plain NumPy casts.

For a `datetime64` result, a volas `Timestamp` used as `na_value` supplies its
UTC epoch nanoseconds. NumPy converts that instant to the exported unit. Object
exports keep the `Timestamp` object.

With an explicit NumPy dtype and `na_value`, only valid slots are converted, and `na_value`
is filled in the target array. Missing payloads cannot cause conversion errors
or warnings, including in an all-missing column. For example:
`DataFrame({'qty': [1, None]})['qty'].to_numpy(dtype='float64', na_value=0.5)`
returns `[1.0, 0.5]`. Integer exports cast directly from native integer values;
`dtype='int64', na_value=0` preserves values beyond 2⁵³ exactly. Python errors
from NumPy conversion or scalar boxing propagate to the caller.
Each column retains its own source dtype until the common target is resolved
by NumPy. Conversions then read those source arrays independently: a datetime
column keeps its ns unit even beside numeric columns, and numeric columns
interpret epoch counts in the resolved target unit. The output is assembled
only after conversion and target filling. No shared i64 / f64 / object source
matrix participates in explicit casts.
For Frame, Series and `exec`, unsized text dtypes (`'U'`, `'str'`, `'S'`) infer
their width from NumPy's valid-slot conversion, widened to fit the fill.
The resolved dtype is retained before allocation: generic `datetime64` / `M`
and `timedelta64` / `m` keep a datetime source's unit, and `V` / `V0` keep
its native itemsize. All-missing columns resolve from an empty array of the
source dtype without reading missing payloads. Explicit widths such as `'U2'`
keep the requested width, including NumPy's truncation behavior.


**Timezone.** Arrow tables have no *index*, so the frame's index — and its timezone — is
not carried, and `from_arrow` returns a fresh `RangeIndex`. A datetime column exports
as `timestamp[ns, tz=UTC]` (see
[Datetime columns are UTC instants](#datetime-columns-are-utc-instants)); an imported
timestamp column of any zone (or none) becomes its exact instants, the zone itself not
kept. Restate a zone after import with `set_index` + `tz_localize('UTC')` +
`tz_convert`.
