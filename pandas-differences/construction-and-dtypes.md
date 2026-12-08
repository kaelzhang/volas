# Construction and dtypes

## 1. Why volas's type system is built this way

volas is built for **live quantitative trading**, where the worst possible failure
is not a crash — it is **silent wrong data** that flows into a signal, an order, or
a backtest and is only noticed after money moves. A `float64` column that should
have been `int64`, a `NaN` that should have been a real value, an all-`NaN` feature
column produced by a typo — none of these raise; they just quietly produce wrong
numbers of the right shape.

So volas's type system is built on one principle: **dtype is honest end to end, and
anything that cannot be done losslessly fails loudly instead of degrading quietly.**
That principle is enforced by four rules.

### The container is decided by row correspondence

pandas decides a method's return type by an old "value-level vs index-preserving"
distinction, which is why `unique()` returns a bare `ndarray` while `sort_values()`
returns a `Series` — and why, in the nullable era, `unique()` had to start returning
an `ExtensionArray` instead. volas uses one rule: **does the result still line up,
row for row, with column-shaped data?**

- equal-length / element-wise / filtered / sorted / sliced / **de-duplicated** → a
  `Series` (which carries the dtype, the validity, and an index);
- a reduction (one value, no rows) → a **dtype-aware numpy scalar** (`np.int64`,
  `np.float64`, `np.bool_`);
- "I want to leave volas" → an **explicit boundary method** (`to_numpy`, `to_list`,
  `to_pandas`).

numpy is treated as an **export format, not a compute container**. Every pandas
method that returns a numpy array by default is a forced, lossy export; volas keeps
data in dtype-faithful containers until you explicitly ask to leave.

### Missing values are native (`volas.NA`), and never change a dtype

A missing value is a first-class symbol, [`volas.NA`](../docs/pandas-compatibility.md#missing-values-volasna),
stored per dtype: a `float` uses in-band `NaN`, an `int` / `bool` / `str` uses a
validity bitmap (the dtype is preserved), a `datetime` uses `NaT`. Adding a missing
value to a column **never** upcasts it. The pandas-3.0 "missing → widen the dtype"
behaviour exists in volas only at the export boundary (`to_numpy`, `to_pandas`),
never as an internal semantic.

With integer operands, Series floor division (`//`) retains the integer supertype
unless a row has a present dividend and a present zero divisor. That row promotes
the result to `float64`. A missing dividend paired with zero stays missing, and
integer quotients on other rows stay exact when no row requires promotion.
Floating-point operands follow NumPy floor division at integer rounding
boundaries, underflow, signed zero and infinity.

Whole-column assignment preserves the mask and dtype of a zero-dimensional NumPy
`MaskedArray`. A masked scalar in a list of cells is treated like `None`, so its
hidden value cannot produce a match in `isin`; every other sequence of cells (a
`tuple`, a `collections.deque`, a `range`, …) is read as that list, under the same
rules. Arithmetic with a masked scalar gives the same all-missing result as
arithmetic with `volas.NA`. A NaT scalar (`pd.NaT`, `np.datetime64('NaT')`) is
a missing cell too, of the datetime kind when a list or a whole-column assignment
infers its dtype. Comparing with `None`, `volas.NA`, `pd.NA`, a NaT or a
masked scalar raises `TypeError`. A masked position or positional slice bound
raises `TypeError` and an integer or datetime label or instant raises `ValueError`.
NumPy can hand the hidden value to `__index__` / `__float__`.

NaT scalars raise `TypeError` in arithmetic and bitwise operations with
non-datetime columns. See [Series bitwise operators](../docs/series-api.md#bitwise-operators).
Floating NaN does not supply dtype evidence when a list
contains datetime values or a NaT scalar. A list of only floating NaNs is still
floating-point. Datetime cell text recognizes `NaT` without regard to case.
`isin` treats all missing probes as one missing value and matches bool with
numeric `0` or `1`. Scalar `replace` keeps bool and numbers distinct.

### Every `Series` is a single dtype; there is no `object`

A `Series` is always exactly one of `float64 / float32 / int64 / int32 / bool /
str / datetime64[ns]`. There is **no `object` dtype** — the pandas catch-all that
trades away both type safety and performance. The only place a heterogeneous numpy
array can appear is `df.to_numpy()` on a genuinely mixed frame, because numpy itself
has no other way to express it — and that is an export, not storage.

### A lossy implicit conversion raises immediately

When an operation would require a dtype conversion that cannot be done legally and
losslessly, volas **raises** instead of producing `NaN` / `object` / a precision-lost
value / a placeholder. Promoting `int` to `float` for a fractional fill, or `bool`
to `int`, is lossless and allowed; pushing a `str` column through a numeric kernel,
writing a fractional value into an `int` column, or narrowing out of range is not,
and it errors.

Together these mean: **what you put in is what you get out, with the dtype intact —
or you get a clear exception, never a quiet wrong number.**

## Missing values keep the dtype

```py
>>> import volas
>>> s = volas.DataFrame({'qty': [1, None, 3]})['qty']
>>> s.dtype, s.to_list()
('int64', [1, <NA>, 3])                   # int stays int; the hole is volas.NA
>>> s = volas.DataFrame({'qty': [2**53 + 1, None]})['qty']
>>> s.to_list()[0]
9007199254740993                          # exact — no float upcast, no lost bit
```

*Gotcha:* `shift`, `diff`, `fillna`, `where`, `mask`, and assignment all keep the
dtype too — where pandas would upcast an `int` column to `float` (or a `str`/`bool`
column to `object`), volas keeps the dtype and marks the cell `volas.NA`.

A frame-level `fillna(value)` resolves the typed fill **per column, atomically,
and lazily**: a column with no holes is untouched (so the everyday `df.fillna(0)`
skips a holeless `str` column on a mixed frame), but a column whose hole the fill
cannot legally take raises a `TypeError` for the *whole frame* — nothing is
partially written:

```py
>>> volas.DataFrame({'x': [1.0, None], 's': ['a', 'b']}).fillna(0)   # dense str: ok
>>> volas.DataFrame({'x': [1.0, None], 's': ['a', None]}).fillna(0)
TypeError: fill for a str column must be a string
```

volas has no `object` dtype to absorb a mismatched fill, so the error is the only
honest outcome — silently filling the numeric columns while leaving the `str` hole
as NA would defeat the very "no NA left after fillna" expectation the call states.
Fill heterogeneous frames per column (`df['s'] = df['s'].fillna('')`).

## Value-returning methods stay Series, not arrays

```py
>>> u = volas.DataFrame({'a': [3, None, 1, 3, None]})['a'].unique()
>>> u.dtype, u.to_list()
('int64', [3, <NA>, 1])                   # a Series; dtype + NA preserved
```

pandas's `unique()` would return `array([3., nan, 1.])` — a `float64` numpy array
that has lost both the `int` dtype and the distinction between a real value and a
hole. Because volas keeps it a `Series`, the result flows losslessly into the next
operation.

## Durations and bytes are not column values

volas has no timedelta dtype (and no binary one). A `timedelta64` array, a list of
`np.timedelta64` / `datetime.timedelta` values or a `bytes` object given as column
values raises `TypeError` instead of being read as bare numbers; convert explicitly
first — `arr / np.timedelta64(1, 's')` for float seconds, `arr.astype('int64')` for
integer counts. A `Timestamp` still adds and subtracts a duration
(`np.timedelta64`, `datetime.timedelta`, an integer nanosecond count), and the
difference of two timestamps is an `np.timedelta64` scalar. NumPy byte-string
and void arrays also raise `TypeError`, including when empty, and so do their
scalars (`np.bytes_`, `np.void` and zero-dimensional arrays, masked or not) as
cells, fills, replacements, list values and operands. Unicode and `StringDType` arrays keep their
string type when empty, and int8 and int16 arrays widen to int64.
Zero-dimensional Unicode and `StringDType` arrays are text cells and are never
read as numbers.

## Integer arguments

Python integer counts, sizes and axes use `__index__` and propagate exceptions
from that method. Python `bool`, `numpy.bool_`, and masked NumPy scalars raise
`TypeError`; pandas accepts `head(True)` and treats it as `head(1)`. Pass an
integer explicitly. For CSV's separate boolean option, `index_col=False` and
`index_col=np.bool_(False)` both request the default index.
