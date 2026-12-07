# How a frame admits its inputs

`DataFrame(dict)`, `DataFrame.from_pandas` and `to_datetime` plan every input — each
column and the `index=` — before they allocate anything, admit the whole frame against
the host's physical memory, and only then build the columns. This page states what is
refused, when, and with which error.

## Planning: every input has a route and a price

Planning an input decides how it is read — its conversion route — and prices the
column built from it:

- the route: a NumPy array read in place by its element kind, a masked array, an
  array-like read by the dtype it declares (`datetime64` values, `object` values listed
  by `tolist()`, unsigned values converted by `numpy.asarray`, or its items), a list, a
  tuple, another sequence, a `range`, a pandas object (its own route by dtype) or an
  Arrow array;
- the rows: a column, like an `index=`, has a length. An array-like or sequence without
  `len()` raises `TypeError` before any column is built;
- the element kind: one volas has no dtype for (complex, timedelta, byte-string, void)
  raises `TypeError` before any column is built, wherever the values come from — a
  NumPy array, a masked array (its byte-string refusal says `masked`), an array-like's
  or a pandas column's declared dtype;
- the bytes: what the column holds. For cells read while planning — a list, a tuple, a
  sequence, an `object` array, a pandas `object` or `string[python]` column — that is
  their text, counted from each string's code points (no UTF-8 copy of a string is made
  before the frame is admitted).

A sequence other than a list or a tuple is read once, while it is planned, at most to
the rows it declares (an iteration yielding past them stops at the first extra item):
its column is built from the items read, never from a second iteration.

## Building: the planned route, nothing else

Every column (and the index) is priced first and the frame admitted as a whole. Python
code runs in between — another input's `__len__` or conversion — so each column's
build checks its source again, right before it allocates from it, and executes the
route its plan decided. It never looks at the input again to pick another route: an
Arrow array, a masked array or a pandas object the input has grown or turned into since
is not read. A source that changed raises `ValueError` naming it:

- its type: an input read in place (a NumPy or masked array, an array-like, a pandas
  object) is no longer of the type it was planned as (`… changed type after
  admission`);
- a conversion's result: a pandas column's `to_numpy()` hands back something other
  than the NumPy array the route reads (`… to_numpy() returned a …, not the NumPy array
  it was admitted as`);
- its rows: other than those admitted (`… changed from N to M rows after admission`);
- its dtype: another element layout (`… values changed dtype after admission`);
- its text: cells read while planning now hold more text than was priced (`… values
  changed from P to B bytes after admission`).

Text that exists only once a conversion makes it (`tolist()`, `to_numpy()`, a NumPy
`StringDType` array) may take what the frame's other inputs leave of the host's
physical memory; more raises `MemoryError` before it is copied.
