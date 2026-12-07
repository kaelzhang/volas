# How a frame admits its inputs

`DataFrame(dict)`, `DataFrame.from_pandas` and `to_datetime` plan every input — each
column and the `index=` — before they allocate anything, admit the whole frame against
the host's physical memory, and only then build the columns. This page states what is
refused, when, and with which error.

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
  `__array__` hands one to NumPy). A pandas extension array's `to_numpy()` (categorical,
  sparse, Arrow) may widen its values for a filled or missing cell (an `int8`
  categorical with a missing cell is `float64`): its contract is the two layouts pandas
  produces for its dtype, without and with such a cell, priced at the wider. A pandas
  Arrow datetime column's `__arrow_array__()` hands back an Arrow array of the type it
  handed back when planned, of the Arrow type its dtype declares;
- the element kind: one volas has no dtype for (complex, timedelta, byte-string, void)
  raises `TypeError` before any column is built, wherever the values come from — a
  NumPy array, a masked array (its byte-string refusal says `masked`), an array-like's
  or a pandas column's declared dtype, or a cell (and so does such a scalar wherever a
  cell is written: `fillna`, `replace`, an assignment);
- the bytes: what the column holds. For cells read while planning — a list, a tuple, a
  sequence, an `object` array, a pandas `object` or `string[python]` column — that is
  their text, counted from each string's code points (no UTF-8 copy of a string is made
  before the frame is admitted; unpickling prices its strings the same way);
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
  itself: a `str` subclass as a `str` copy of its text (its attributes are not kept), a
  number as the `int` or `float` it converts to, a bool as `True` or `False`, a missing
  value as `None` (NaT as NumPy's), an instant as a volas `Timestamp` of its UTC
  nanoseconds (a NumPy `datetime64` as itself), a 0-d NumPy array as its scalar.

The column a sequence builds — or the refusal — is the one its cells build as a list.
The list of cells — a slot a row, and each cell at its own size (as `sys.getsizeof`
counts it; no cell refers to another object) — counts in the frame's budget while every
input before it is built. Each cell is admitted before it is kept: the read is refused
with `MemoryError` before the list holds more than the host's physical memory leaves the
frame with it.

A pandas `Interval` column, of any subtype, has no volas dtype: it is refused with
`TypeError` from its dtype while the frame is planned, before any of its values is
converted.

One budget prices the frame: building each column while the inputs after it hold what
they hold, building the index, and a `dtype=` cast of the columns built (or
`to_datetime`'s conversion) — the frame is admitted at the most of them before its first
column is built, and each column and the index is then built within what the frame
leaves it. The cast is priced by the one rule an `astype` is (the core's), for columns
not yet built: any cell may be missing, and each writes the most text its dtype formats
to (a `float64` cell up to 327 bytes), so a `dtype=str` the host cannot hold beside the
columns is refused before the first of them is built.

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

A datetime or unsigned array-like assigned outside a frame's plan (`df[key] = values`)
is read the same way: `.values`, or what its `__array__` hands NumPy, that is no NumPy
array itself (a masked array) raises `ValueError`, as do datetime values of another
dtype than `datetime64`.
