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
pdf = df.to_pandas()                              # Int64 and boolean keep pd.NA
pdf_numpy = df.to_pandas(dtype_backend='numpy')    # nullable int exports as float64 with NaN
pdf_arrow = df.to_pandas(dtype_backend='pyarrow')  # Arrow-backed columns preserve validity
df.to_csv('out.csv', index=True)   # subset of pandas to_csv; returns a str if path=None
```

See the [DataFrame pandas export](dataframe-api.md#dfto_pandasdtype_backendnumpy_nullable---pandasdataframe)
and [Series pandas export](series-api.md#seriesto_pandasdtype_backendnumpy_nullable---pandasseries)
for dtype-specific behavior.

See [CSV round trips](dataframe-api.md#csv-round-trips) for CSV read options and
the limits of text-based export.

`from_pandas` keeps index labels and their name, including in frames containing
only an index. Import and export preserve an implicit pandas `RangeIndex`,
including its signed step. Import checks labels:
datetime labels must strictly increase without NaT, and integer/string labels
must be unique; invalid inputs raise `ValueError`. Column labels become
strings; labels that collide after stringification (such as `1` and `'1'`) raise
`ValueError`. Signed int32 extension columns, including `int32[pyarrow]`, keep
int32 width. Nullable unsigned columns keep missing values and widen to int64
when their integers fit. Empty string and object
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
A leading U+FEFF in the first field is quoted so it remains field content. The
reader strips a stream BOM at byte zero. See the CSV round-trip rules for empty
fields, missing markers, and string indices. [DataFrame CSV export](dataframe-api.md)
The supported printf float formats `%f`, `%e`, `%g` (and their unsigned decimal precision forms)
apply to CSV and `to_string`; `%g` counts significant digits and uses scientific
notation when its rounded exponent is below −4 or at least the precision.
`to_string(max_rows=..., min_rows=...)` clamps `min_rows` to `max_rows`; a zero
`max_rows` means no explicit truncation.
Text dimensions use the selected column count. The displayed rows determine the
default float precision, and HTML preserves the source whitespace in string cells.
CSV string output and text exports check the materialized output against the
host's physical-memory budget, raising `MemoryError` on refusal. CSV file output
streams rows. NumPy exports check the budget before allocating a
frame's matrix, a Series' 1-D copy, an `index` array, the missing-value masks a
`na_value` fill writes through, and a DLPack copy. `to_list`, `to_dict`,
`items`, `to_numpy(dtype='object')`, a text column's or a mixed frame's default
`to_numpy()` and a string `index` check the Python objects they create first,
pricing those Python objects and their allocator overhead analytically against
the host's physical-memory budget. They work under any active allocator —
including `tracemalloc` (`tracemalloc.start()`, `-X tracemalloc`,
`PYTHONTRACEMALLOC`) and `PYTHONMALLOC=mimalloc` — and raise `MemoryError` if
the estimated export exceeds the budget. Direct fixed-width conversions that
need no Python boxes write cell by cell without allocating Python objects (for
example, a text column exported to a native-order `'U'` dtype, or to an `'S'`
dtype when its cells are ASCII).

## NA and NaN at import and export

| Source | Default interpretation |
|---|---|
| Python lists, NumPy arrays including object arrays | `None` becomes NA and floating NaN remains valid |
| NumPy `MaskedArray`, pandas nullable and Arrow-backed arrays, Arrow | Preserve the mask and valid NaN |
| pandas NumPy-backed floating and object columns | NaN becomes NA |
| CSV | Empty fields and configured missing tokens become NA. Other floating NaN text is a value |

NumPy datetime `NaT` is NA in both a plain array and an unmasked slot of a
`MaskedArray`. A masked slot is NA without reading its stored value.

`nan_to_na=True` converts valid NaN to NA. `nan_to_na=False` preserves NaN
that is valid in the source, including in pandas NumPy-backed float or object
columns. Source nulls stay NA. For Parquet, read the file into an Arrow table
with a Parquet reader, then call `DataFrame.from_arrow(table)`.

```py
import math
import numpy as np
import pandas as pd
from volas import DataFrame, NA

s = DataFrame({'x': [float('-inf'), None, float('nan'), float('inf')]})['x']
assert s.iat[1] is NA
assert math.isnan(s.iat[2])
assert s.count() == 3 and s.na_count() == 1 and s.nan_count() == 1
assert s.isfinite().to_list() == [False, False, False, False]
assert s.to_masked_array().mask.tolist() == [False, True, False, False]
values = s.to_numpy()
assert np.isneginf(values[0]) and np.isposinf(values[3])
assert np.isnan(values[1:3]).all()

pdf = pd.DataFrame({'x': [float('nan')]})
assert DataFrame.from_pandas(pdf)['x'].iat[0] is NA
assert math.isnan(DataFrame.from_pandas(pdf, nan_to_na=False)['x'].iat[0])
```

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
| `to_pandas()` (`numpy_nullable` / `numpy`) | `datetime64[ns, UTC]` |
| `to_pandas(dtype_backend='pyarrow')` | `timestamp[ns, tz=UTC][pyarrow]` |
| `pa.table(df)` / `pa.array(s)` / `to_arrow()` | `timestamp[ns, tz=UTC]` |
| `s.to_list()` / `to_dict()` / `items()`, cells, `to_numpy(dtype='object')` | `Timestamp(..., tz='UTC')` (`volas.NA` for a missing cell) |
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
np.from_dlpack(df['close'])        # zero-copy view of a dense column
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
`DTypeError` (a `TypeError`, `"incompatible Arrow requested_schema: …"`) when it is not. A frame request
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
  a column with a missing value (DLPack has no null mask) or a str/datetime
  column raises.

**Arrow import contract.** Arrow data is immutable. `Series.from_arrow(array)`
and `DataFrame.from_arrow(table)` default to `copy=False`, borrowing matching
native numeric (`int32` / `int64` / `float32` / `float64`) and ns-datetime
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
Frame export repacks boolean values and non-borrowable validity bitmaps once per
shared column storage under the active memory budget, attaching fallible keepalives
that retain backing owners, packed bitmaps, and any active cross-ledger serving
leases until the consumer invokes the release callback (DLPack copies similarly use
fallible budgeted keepalives). Export raises `MemoryError` when the new buffers,
packed bitmaps, and stream metadata exceed the active budget or the allocator
refuses the request.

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
that column, O(rows), per tick. The same rule holds for a column's validity bitmap
and for every index kind,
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
- the **null bitmap** (one bit per row) when the column has NA;
- on **import only**: a `string_view` (materialised to contiguous bytes), a coarser-than-ns timestamp
  (rescaled; unit conversion overflow or a valid value hitting the `i64::MIN` `NaT` sentinel raises
  `OutOfBoundsError`, an `OverflowError`), a `Decimal128` / `Decimal256` (→ the nearest `f64`, **lossy** past ~15 digits —
  keep prices as strings for exactness), a narrow / unsigned integer (→ `i64`; a `UInt64` past
  `i64::MAX` has no lossless image and raises `OutOfBoundsError`, an `OverflowError`), a dictionary / categorical column (decoded
  to its values), a typeless `Null` column (→ an all-NA `f64` column), or a
  `Date32` / `Date64` (→ ns datetime). Any other Arrow type raises `UnsupportedDTypeError` (a `TypeError`) naming
  its C format (for example `unsupported Arrow column format "w:64"`) before any of
  its buffers is read; a stream whose schema is not a struct of columns raises `ValueError`.

**NA at the boundary.** Arrow carries NA in the null bitmap and valid NaN in
the floating data buffer. DLPack accepts dense floating columns with valid NaN
but rejects NA. An integer NumPy target needs a representable fill for NA.

<!-- doc-example: setup
df = DataFrame({'qty': [1, None, 3]})
-->
```py
df['qty'].to_numpy(dtype='int64')                # DTypeError (TypeError) when any value is NA (pandas-aligned)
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
process as it is filled. Before it allocates column storage, an import reserves its
materialized working set on a quantized memory budget (`MemoryBudget`, default 64 KiB
quantum), over every column of every batch: 8 bytes a cell (4 for `int32` and `float32`,
1 for `bool`), a `str` column's text plus 8 bytes of offset a cell and one more, and a
validity bitmap with one bit per cell, rounded up to 8-byte words. Borrowed producer
payloads (`copy=False` on compatible single-chunk aligned buffers) are excluded from the
budget and charge **0 bytes** regardless of row count while retaining a fallible producer
keepalive through the last consumer; newly allocated structures on the import route
(generated validity masks such as `nan_to_na` NaN-to-null masks, alignment copies,
expanded dictionaries or null layouts, owned schemas, and batch/column directories)
remain charged. Standalone `Series.from_arrow` and `DataFrame.from_arrow` map budget-cap
refusals (`ExplicitCap` / `HostCap`) to `ValueError` against the effective limit (the
host's physical memory, lowered by `max_bytes` if supplied): when the logical request
itself exceeds the limit, the message reads `the Arrow import would materialize N bytes,
over max_bytes=L` (or `the host's physical memory of L bytes`); when refused due to
quantized reservation rounding or prior usage within the same import, it reads `the
Arrow import requested R bytes (requiring D additional reserved bytes, only A available
under max_bytes=L)` (or `under the host's physical memory of L bytes`). Arrow ingestion
within another operation, such as DataFrame construction from a mapping of column
inputs, uses that operation's shared budget and raises `MemoryError` on refusal. An allocation within the budget that the host still refuses raises `MemoryError`. This includes any OS allocator (`Allocator`) OOM, such as during keepalive creation.

A stream import includes its Volas-owned schema and the allocated capacity of
its batch and per-batch column directories in the same limit. A schema that
alone exceeds the limit is rejected before requesting a batch. It stops requesting batches once the directories
and a lower bound on materialized data exceed the budget. The producer's existing
buffers stay live during planning and are outside this limit. After admission the
import allocates the final columns, then aligns, validates and writes each batch
and releases its buffers before processing the next.

**What the producer guarantees.** Both `copy=True` and `copy=False` require a live
Arrow C Data or C Stream producer. It supplies readable structs and buffers,
callbacks that follow the Arrow C ABI, and release callbacks that remain valid
until consumption or release. Each buffer really holds the bytes that the array's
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

See [Copying and pickling](dataframe-api.md#copying-and-pickling) for the trust
boundary of Python pickle.

### NumPy export rules

`np.asarray(df)` and `np.array(df)` use the same 2-D export as `df.to_numpy()`.
They accept NumPy dtypes and allocate a new array. With `copy=False`, both
raise `ValueError` as they do for Series. Use Arrow for borrowed frame columns.
Note that NumPy's `np.asarray(obj, dtype=...)` strips unsized flexible dtypes
with `itemsize == 0` (`'V'`, `'U'`, `'S'`) before calling `__array__` (passing
`dtype=None` and then casting the default export on NumPy's side), which
bypasses volas's explicit export checks; use `to_numpy(dtype=...)` when
targeting unsized flexible dtypes.

Homogeneous numeric and bool frames keep their dtype. Float32 and float64 each
keep their width. A datetime-only frame uses `datetime64[ns]`. A supported mixed
frame uses typed object cells. A bare export of nullable integer or bool data
raises `DTypeError` (a `TypeError`). For example, an integer export can supply a fill with
`to_numpy(dtype="int64", na_value=0)`; an object export can keep `volas.NA`.
An ordinary floating array represents both NA and valid NaN as NaN.

A bare text export uses object dtype and preserves `volas.NA`.

```py
from volas import DataFrame, NA

frame = DataFrame({'text': ['a', None], 'integer': [1, None]})
text, integer = frame['text'], frame['integer']
assert text.to_numpy()[1] is NA
assert text.to_numpy(dtype='object')[1] is NA
assert integer.to_numpy(dtype='object')[1] is NA
```

Explicit dtype conversion reads valid values in their native representation and
checks that the target admits them. A dtype without a missing representation
requires a representable `na_value`. A fill changes only NA slots. Exporting a
string column to a numeric, bool, or temporal (`datetime64` / `timedelta64`)
target (across `DataFrame.to_numpy`, `Series.to_numpy`, row export, and `exec`;
call `to_datetime` first for datetime text), exporting a datetime column to a `timedelta64` target, exporting a
float or bool column to a `datetime64` or `timedelta64` target, or passing a
`str` `na_value` for a numeric or temporal target (or an `int` `na_value` for a
temporal target) raises `DTypeError` (a `TypeError`).
An integer or datetime epoch nanosecond count goes into a float target
(`float64`, `float32`, `float16`) only if the target holds it exactly — every
integer within `±2**53` (`float64`), `±2**24` (`float32`), or `±2**11`
(`float16`) is exact; within the target's finite range, values needing more than
53 / 24 / 11 significant bits raise `PrecisionLossError` (a `ValueError`) unless
the target holds them exactly (for example, `2**60` → `float64` is accepted
while `2**53 + 1` raises), whereas an integer exceeding the `float16` finite
range (`±65504`) raises `OutOfBoundsError` (an `OverflowError`) — and
non-integer floats exported to an integer target also raise `PrecisionLossError`
(`ValueError`). A finite float past the `float32` or `float16` range raises
`OutOfBoundsError` (an `OverflowError`), while an in-range float rounds to the
nearest representable value. A valid `NaN` converted or exported to an integer
or `bool` target (including `astype('bool')` and `to_numpy(dtype='bool')`)
raises `InvalidCastValueError` (a `ValueError`); `±inf` to an integer target or
fixed-width magnitude overflow raises `OutOfBoundsError` (an `OverflowError`).
See [Errors](functions.md#errors). Use
`to_masked_array()` on a frame or Series for a NumPy result with mask and data,
or use Arrow for per-column buffers and validity.

For a `datetime64` target, `na_value` accepts `Timestamp`, `np.datetime64`,
`datetime.datetime` (naive as UTC; timezone-aware converted to its UTC instant),
or `datetime.date`, scaled exactly to the target unit (a sub-unit remainder
raises `PrecisionLossError`, out-of-range values raise `OutOfBoundsError`, and
`str`, `int`, or other types raise `DTypeError`). For a `timedelta64` target,
`na_value` accepts `np.timedelta64` or `datetime.timedelta`, scaled exactly to
the target unit (calendar/fixed unit-family mismatches — including cross-family
`NaT` — and non-duration types such as `str` or `int` raise `DTypeError`,
sub-unit remainders raise `PrecisionLossError`, and out-of-range values raise
`OutOfBoundsError`). Object exports keep the `Timestamp` object.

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
keeps a datetime source's `ns` unit (whereas exporting a datetime column to
`timedelta64` / `m`, or a float or bool column to `datetime64` / `timedelta64`,
raises `DTypeError` before reading any row). NumPy void targets — both plain
void (`'V'`, `'V0'`, fixed-width `np.void`) and structured / record void
dtypes, including subarray wrappers — are rejected with
`UnsupportedDTypeError` (a `TypeError`) across all export entries
(`to_numpy`, `__array__`, `exec`, `fill_into`) before missing-value checks; for
raw bytes, export first and use `.to_numpy().view(...)`. All-missing columns
resolve from an empty array of the source dtype without reading missing
payloads. Explicit widths such as `'U2'` or `'S2'`
keep the requested width and truncate longer values and `na_value` like NumPy.
Text targets check `na_value` types statically: `'U'` targets accept only
`str`, `'S'` targets accept only `bytes` or ASCII `str` (raising
`InvalidCastValueError` on non-ASCII text), and NumPy `StringDType` targets
accept only `str` or that dtype's configured `na_object` sentinel; any other
`na_value` type raises `DTypeError` (`TypeError`). Integer columns
exported to `bool` (`'?'`) follow NumPy truthiness (`0` → `False`, nonzero →
`True`), a valid floating-point `NaN` raises `InvalidCastValueError`
(`ValueError`) on both `astype('bool')` and `to_numpy(dtype='bool')`, and a
`bool` target's `na_value` accepts `bool`, `int`, or `float` by
truthiness while refusing `str` and other types with `DTypeError` (`TypeError`).


**Timezone.** Arrow tables have no *index*, so the frame's index — and its timezone — is
not carried, and `from_arrow` returns a fresh `RangeIndex`. A datetime column exports
as `timestamp[ns, tz=UTC]` (see
[Datetime columns are UTC instants](#datetime-columns-are-utc-instants)); an imported
timestamp column of any zone (or none) becomes its exact instants, the zone itself not
kept. Restate a zone after import with `set_index` + `tz_localize('UTC')` +
`tz_convert`.
