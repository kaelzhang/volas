# Time and time zones

## Datetime is `i64` UTC epoch-nanoseconds

Datetimes are stored as true `i64` UTC epoch-ns and **never** pushed through an `f64`
channel. A contemporary epoch-ns value (~1.7×10¹⁸) is far past 2⁵³, where `f64` steps
in ~256 ns increments — so any timestamp routed through `f64` is quantised and
corrupted. volas keeps datetime a distinct logical type (so it is never summed,
averaged, or compared through the float funnel), with an independent validity
bitmap (`volas.NA` for missing cells, mapped to `NaT` only at NumPy/pandas boundaries) and
a per-frame timezone that governs display and matching while storage stays UTC.

Partial-date label slices and standalone year or month keys on a DatetimeIndex
require both period endpoints to fit in `datetime64[ns]`. An out-of-range
endpoint raises `OverflowError` in volas. See [indexing and selection](../docs/pandas-compatibility.md#indexing--selection).
An hourly slice bound in a DST gap or fold raises `TypeError` with the wall-clock
reason, as a minute-precision bound in the same interval does.

The timezone lives on the **DatetimeIndex only** — a datetime **column** holds UTC
instants and stores no zone (pandas attaches one to every datetime column). Every
export that can state a zone states UTC: `to_pandas()` gives `datetime64[ns, UTC]`,
Arrow `timestamp[ns, tz=UTC]`, cells are `Timestamp(..., tz='UTC')` and `.dt.tz` is
`'UTC'` (NumPy `datetime64[ns]` has no zone slot and carries the same UTC instants).
A pandas datetime column imports as exact UTC instants and exports back as
`datetime64[ns, UTC]`. `reset_index()` on a tz-aware frame moves labels into a UTC
column. Using a volas Series as `index=` gives a naive index, as `set_index` does.
To display a column's instants in a zone, use
`df.set_index('t').tz_localize('UTC').tz_convert(zone)`.

A tz-aware **index** exports by the same rule: `df.index` is its UTC instants as
`datetime64[ns]` (NumPy has no zone slot), while a row's `.name` and a cell are aware
`Timestamp`s. A label read back from `df.index` is the same label: a label written to a
frame follows one rule — an aware value is an instant, a naive `Timestamp` /
`datetime` / string a wall clock (a naive / aware mix raises) — and a raw epoch-ns count,
an integer or an `np.datetime64`, is read in the frame's zone. A frame built with
`index=df.index` of an aware frame is naive (UTC instants) and does not align with it;
restore the zone as for a column: `mask.tz_localize('UTC').tz_convert(zone)`. Labels
given as `index=` keep the one zone their aware timestamps carry, including a
pandas Series whose datetime dtype carries a zone. Aware and naive timestamps,
or two zones, in one index raise.

A naive `Timestamp`, Python datetime or string used as a label on an aware
index is interpreted in that index's zone. A gap or fold is a missing label
with its reason in the `KeyError`.

Named-zone `Timestamp` rounding follows pandas's default policy: a rounded
wall time in a gap or repeated interval raises `ValueError`. Volas omits
the `ambiguous` and `nonexistent` options. `Series.dt` rounds column values in
UTC. See [Datetime rounding](../docs/pandas-compatibility.md#datetime-rounding).

Two `Timestamp` objects of the same awareness compare by instant. For equality
with an aware `datetime` (including `pd.Timestamp` at whole-microsecond precision),
volas uses the UTC `datetime` corresponding to the instant. An ambiguous local
datetime compares unequal for both `fold` values under Python's inter-zone rule.
Convert it to UTC before comparing or using it as the same dictionary key.
Ordering of aware instants uses UTC nanoseconds. Python datetimes can be compared
across their full year range, including with sub-second UTC offsets. Exceptions
from `utcoffset()` propagate. A naive `Timestamp` also compares exactly with
`np.datetime64` scalars and arrays in their native unit, including instants
outside the datetime64[ns] storage range and instants between nanoseconds. An
array subclass such as `np.matrix` compares as its base `ndarray` (its shape, dtype
and `__array_ufunc__` take no part), and the result is a plain `ndarray`. An array is
told from a scalar by NumPy's own rank wherever a value is assigned, filled or
compared: an `ndarray` subclass overriding `ndim` is the array it is.
Array `NaT` elements are unequal and every ordering comparison with them is
false. Creating or storing an instant still requires a whole nanosecond in range.
Datetime cells take instants and datetime text. Series and DataFrame comparisons
with a bare numeric operand on a datetime column raise `TypeError`, as do writes
of bare numbers into datetime cells. Strings and integers compare
unequal and raise `TypeError` for ordering, as does ordering against `NaT`.
Parse strings with `Timestamp(...)` for scalar comparison. Index selection and
`.loc` also accept strings.
Naive and aware instants compare unequal and cannot be ordered. Equality implies
equal hashes, with the existing NumPy exception for sub-microsecond `np.datetime64`.

Text and numbers cross the instant boundary by one rule each. A float epoch is the
float's exact binary value times the unit, rounded to the nearest nanosecond (ties to
even) — pandas' result for `s` / `ms` / `us`, while pandas truncates a fractional
`unit='ns'` input. `Timestamp.strftime('%s')` is the instant's real epoch second
(pandas reads the wall clock in the host's local zone), and `%z` / `isoformat()` keep
a second-precision offset (`+05:21:10`); a `tzinfo` offset with a sub-second part
raises rather than being truncated.

`to_datetime` accepts `int32`, `int64`, `float32` and `float64` epochs. A datetime
`astype` cast accepts only `int64` epoch columns; `int32`, `float32` and `float64`
columns raise `TypeError` (use `to_datetime` for float epochs). As in pandas,
`to_datetime(format="%f")` defaults omitted whole seconds to zero.

Aware timestamps and displayed datetime index labels include their instant's
UTC offset. Datetime data columns use UTC wall times without a zone suffix in
text and CSV. Each column uses a common fractional precision for the rows
exported. See the [interop guide](../docs/interop.md#datetime-columns-are-utc-instants).
