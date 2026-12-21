# How a frame admits its inputs

`DataFrame(dict)`, `DataFrame.from_pandas` and `to_datetime` plan every input — each
column and the `index=` — before they allocate anything, admit the whole frame against
the host's physical memory, and only then build the columns. This page states what is
refused, when, and with which error.

## Refused first: what the inputs declare

The frame checks input declarations before reading values, pricing lengths or calling
value-conversion callbacks. It checks the `index=` first (a kind volas has no dtype
for, or a dtype that labels no row such as float or bool), then each column (a kind
volas has no dtype for, or a dtype the `dtype=` cast or `to_datetime`'s ingestion does
not take under the same cast rule `astype` applies). What an input declares is its
NumPy dtype (masked or not), a `Series` dtype, a pandas object's dtype, a `range`, or
an array-like's declared dtype. A list, a tuple or another sequence declares nothing
until its cells are read and is checked by the same rule once they decide its dtype.
`DataFrame.from_pandas` checks its index and columns in the same order.

A declaration error for a named column adds an exception note `column <repr>`, where
`<repr>` is Python's `repr()` of the column name. `DataFrame.from_pandas` uses the
stringified name. The note is available in `__notes__` alongside the original exception
type and message.

## Planning: every input gets a contract

Planning an input makes a contract with its build. The contract holds everything the
build depends on:

- the route: a NumPy array read in place by its element kind, a masked array, an
  array-like read by the dtype it declares (`datetime64` values read through `.values`
  or `numpy.asarray`, `object` values listed by `tolist()`, unsigned values converted by
  `numpy.asarray`, or its items), a list, a tuple, another sequence, a `range`, a
  pandas object (its own route by dtype) or an Arrow array;
- the type: for an input read in place (a NumPy or masked array, an array-like, a
  pandas object), its own type (`type(v)`, never what its `__class__` attribute
  claims), and for a pandas object its dtype;
- the rows: a column, like an `index=`, has a length. An array-like or sequence without
  `len()` raises `TypeError` before any column is built;
- the element layout of the values the route reads, mask included: the source's own
  dtype, or what its conversion hands back. A conversion's result is a NumPy array
  itself (never a masked array or another subclass, also when an array-like's
  `__array__` hands one to NumPy). Pandas extension columns follow their own routes:
  Arrow-backed columns (`ArrowDtype` and `string[pyarrow]`) read through `__arrow_array__()`
  and the Arrow import path (preserving validity bitmaps and valid `NaN`); `Categorical`
  columns read `categories` and `codes` (`-1` as `volas.NA`) and keep the categories'
  dtype instead of widening through `to_numpy()`; `Sparse` columns with an NA fill value
  read `sp_values` directly by their subtype, while other extension arrays using
  `to_numpy()` are priced at the wider layout pandas produces with or without missing cells;
- the element kind: one volas has no dtype for (complex, timedelta, byte-string, void)
  raises `TypeError` before any column is built, wherever the values come from — a
  NumPy array, a masked array (the same refusal as an unmasked one), an array-like's or
  a pandas column's declared dtype, or a cell (and so does such a scalar wherever a cell
  is written: `fillna`, `replace`, an assignment);
- the bytes: what the column holds. The cells of a list, a tuple or a sequence are
  classified once while planning — an exact `float`, `int`, `bool`, `str` or `None` read
  where it is, any other cell normalized once by its own protocol into a compact hold
  the plan keeps (and counts) until the column is built — and decide the exact column
  they build: its dtype, its values, its validity bitmap and its text. The cells of an
  `object` array or a pandas `object` column price their text. Text is counted from
  each string's code points (no UTF-8 copy of a string is made before the frame is
  admitted; unpickling prices its strings the same way). A fixed-width Unicode array
  holds at most its item size of text a cell; a `StringDType` array's text is priced as
  it is read;
- the bytes the plan already holds: a sequence other than a list or a tuple is read into
  a list of cells, which lives until its column is built.

A sequence other than a list or a tuple is read once, after every input of the frame
was priced, to exactly the rows it declares: an iteration yielding past them stops at
the first extra item, and one ending before them, like the extra item, raises
`ValueError` ("sequence changed from N to … rows after admission") before any column is
built. Its column is built from the cells read, never from a second iteration.

Each item is decided a cell the moment it is read, by the one owner of what a cell is,
before anything holds it:

- an item no column holds is refused then, as its column's build refuses it — a
  container (a tuple, a list), any other object that is no number, text, instant or
  missing value (`TypeError`), a `Decimal` or an element kind volas has no dtype for
  (`TypeError`), an integer past int64 (`OverflowError`);
- any other item is held as the exact cell its column reads of it, never the object
  itself: a `str` subclass as a `str` copy of its text (its attributes are not kept; the
  copy is priced from the subclass's own code points and charged before it is made), a
  `float` (a subclass, NumPy's `float64`) as its value, any other number as the `int`
  its integer protocol gives when it has one, else the `float` its float protocol gives
  (one call per object, the order a list's and a datetime ingestion's cells are read in
  too), a bool as `True` or `False`, a missing value as `None` (NaT as NumPy's), an
  instant as a volas `Timestamp` of its UTC nanoseconds (a NumPy `datetime64` as
  itself), a 0-d NumPy array as its scalar.

The column a sequence builds — or the refusal — is the one its cells build as a list.
The list of cells — a slot a row, and each cell at its own size (as `sys.getsizeof`
counts it; no cell refers to another object) — counts in the frame's budget while every
input before it is built. Each cell is admitted before it is kept: the read is refused
with `MemoryError` before the list holds more than the host's physical memory leaves the
frame with it.

A pandas `Interval` column, of any subtype, and an Arrow interval (`ArrowDtype`) have no
volas dtype: they are refused with `TypeError` from the dtype's type before any pandas
predicate or conversion runs on it, whatever their length.

A pandas `Series` or `Index` of a NumPy dtype is read by its own `to_numpy(copy=False)`
at its NumPy width (an int32 or float32 one stays int32 or float32), in a dict, an
assignment, an `index=` and `from_pandas` alike. A pandas nullable or string column is
planned from its public dtype and length; only its build reads the private backing
pandas keeps for the exact classes selected for direct reads. The build checks the
values and mask of an exact pandas masked array or the cells of an exact
`string[python]` backing array for rank, dtype, strides and rows. A missing required
backing buffer raises `ValueError`. Text is copied within what the frame leaves the
column. Inputs on a public route use that route's callbacks. Nullable `Series` and
`Index` subclasses call both `isna()` and `tolist()`.

An untyped empty list, tuple, sequence or `range` given as `index=` is an empty integer
index; an empty float or bool array is refused as labels by its dtype.

One quantized memory budget prices the frame through a single live reservation
envelope: building each column while the inputs after it hold what they hold,
building the index, and the cast of the columns built (a `dtype=` cast, or
`to_datetime`'s ingestion: one cast target) — the frame is admitted at the most
of them before its first column is built, growing the live reservation as
pending normalized cells are retained and carving retained holds into each
materialized column and the index without releasing and reacquiring capacity
between phases. The cast is priced by the one rule an `astype` is (the
core's), for columns not yet built: a `dtype=str` of values the plan reads in place (a
NumPy array of a width volas reads, an Arrow array, the cells of a list or tuple of
numbers) at the exact text the cast's own formatter writes for them; of any other values
at the most text their dtype formats to (a `float64` cell up to 327 bytes), any cell
possibly missing. So a cast the host cannot hold beside the columns is refused before
the first of them is built; the cast of the built columns executes directly on the
live frame reservation.

Unpickling (`DataFrame`, `Series`, `Row`) follows the same continuous-reservation
model: cumulative index, columns, validity masks, and frame fields are admitted onto
one live reservation before semantic validation and payload copying, and retained holds
are carved directly from that reservation as buffers materialize. For `DataFrame`
restoration, continuation transport bytes remain admitted across both frame decoding
and live-state restoration until the transport is dropped.

## Building: the contract, verified

Every column (and the index) is priced first and the frame admitted as a whole. Python
code runs in between — another input's `__len__` or conversion — so each column's
build checks its source against the whole contract, right before it allocates from it,
and executes the route its plan decided. It never looks at the input again to pick
another route: an Arrow array, a masked array or a pandas object the input has grown or
turned into since is not read. A source that diverged raises `ValueError` naming it:

- its type: an input read in place is no longer of the type it was planned as (`…
  changed type after admission`);
- a conversion's result: `to_numpy()`, `.values` or NumPy's array protocol hands back
  something other than the NumPy array the route reads (`… to_numpy() returned a …, not
  the NumPy array it was admitted as`), or `__arrow_array__()` another type than it
  handed back when planned (`… __arrow_array__() returned a …, not the Arrow array it
  was admitted as`);
- its rows: other than those admitted (`… changed from N to M rows after admission`);
- its dtype: a pandas object's dtype, an array's or array-like's element layout, or the
  layout of what its conversion hands back is not the planned one (`… values changed
  dtype after admission`);
- its text: cells read while planning now hold more text than was priced (`… values
  changed from P to B bytes after admission`).

Text that exists only once a conversion makes it (`tolist()`, `to_numpy()`, a NumPy
`StringDType` array) may take what the frame's other inputs retain or hold of the host's
physical memory; more raises `MemoryError` before it is copied.

A value a column's declared dtype does not hold — text in an array-like declaring
float64 — raises `DTypeError` (a `TypeError`) naming the declared dtype, and the frame's column; a
missing cell stays missing in the declared dtype, an inexact number raises `PrecisionLossError`
(a `ValueError`), and one past the dtype's range raises `OutOfBoundsError` (an `OverflowError`).

A datetime or unsigned array-like assigned outside a frame's plan (`df[key] = values`)
is read the same way: `.values`, or what its `__array__` hands NumPy, that is no NumPy
array itself (a masked array) raises `ValueError`, as do datetime values of another
dtype than `datetime64`.
