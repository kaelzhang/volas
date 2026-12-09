# Indexing and assignment

## A `Row` is a typed record, not an `object` Series

Indexing a single row gives a `Row` — a read-only, per-column-typed record — not a
squeezed `object` Series:

```py
>>> row = volas.DataFrame({'price': [100.0], 'qty': [5]}).iloc[0]
>>> row['qty']                            # keeps its int64 dtype
5
```

`row['col']` and `row.to_dict()` read each cell in its own dtype. A `Row` never
gains cross-column arithmetic or reductions (those would force the `object`/`float`
collapse that `iterrows` suffers) — the computation surface is always the column.
A Row is a read-only mapping. Iteration yields column names in frame order.
`len(row)`, membership and `keys()` use those names, and `dict(row)`,
`values()` and `items()` expose its typed cells. Equality compares column names
and cell values independently of the row label. The smallest value among tied
modes is used in each column of `DataFrame.mode()`.

## DataFrame selections with cached directives

Volas `drop(axis=1)` preserves the values of cached directive columns whose inputs it removes. Those columns become plain data, and caches with all their inputs continue.

An unbounded column slice (`:` or `::1`) uses the same derivation as selecting
rows alone. Empty selections continue cached directives. Non-contiguous row
selections keep only data columns, and a projection that explicitly includes an
uncarried cached directive raises `KeyError`. A column projection on contiguous
rows preserves the selected values as data, including when a bounded column
slice covers every column. See [derived frames](../docs/dataframe-api.md#derived-frames).

## `append` aligns by name; the live fold demands ordered, present timestamps

`df.append(rows)` aligns columns **by name**, not position. A column the appended
rows are *missing* is padded with dtype-preserving NA (see [above](construction-and-dtypes.md#missing-values-keep-the-dtype)); a column they add
that the target lacks is **rejected**, not silently dropped:

```py
>>> volas.DataFrame({'x': [1.0]}).append(volas.DataFrame({'x': [2.0], 'z': [9.0]}))
ValueError: append: column "z" is not in the target frame — appended rows must not
            introduce a new column ...
```

pandas (`concat`, outer) would instead grow the frame with the new column. volas
rejects it so an exchange adding a field can never quietly lose data.

Appending also raises `OverflowError` if the exclusive end of the frame's absolute
row positions would exceed the platform's row-position limit, or `2**53` when the
frame has cached directives. The directive cache stores row positions in float64.

Rows appended with a default `RangeIndex` carry no labels of their own, so they take
the next row labels: appended to a frame with integer labels `0, 1, 2`, one such row
is labelled `3` (pandas `concat` keeps the row's own `0`, giving `0, 1, 2, 0`). This
keeps a sliced or windowed frame's labels absolute and gap-free; a continued label
that the index already holds raises, as does continuing past the int64 range. Rows
appended with explicit integer labels keep them.

The appended values take the **target's dtypes** when that changes no value (an
integer `2` into a float column, `3.0` into an integer one); a value that would change
raises. pandas `concat` instead upcasts the result column (`int64` + `2.5` →
`float64`, number + text → `object`). The index kind must match too: a `DatetimeIndex`
frame takes timestamps of the same tz awareness only, where pandas `concat` would mix
the labels into an `object` index. A column the target caches (an indicator directive
it computes) is rejected in the rows of every append form — it is not data, and
pandas has no such column: select the data columns first.

Contiguous row prefixes preserve volas's cached directives through [copying and pickling](../docs/dataframe-api.md#copying-and-pickling), including columns still warming up. Pickle readers require the current wire format (version 7) and raise `ValueError` for older formats.

A scalar assigned to a whole column keeps its own dtype — a Python `int` is `int64`,
`np.int32` is `int32`, `np.float32` is `float32` — and a one-element array is one value
per row, not a scalar: on a frame of another height it is a length error (pandas
broadcasts a length-1 array).

A row appended with an explicit label equal to the **last** row's label **replaces**
that row. A `DatetimeIndex` only increases — a row labelled before the last raises —
and an integer or string index stays unique — a row labelled like an earlier row
raises (in both cases the frame is left unchanged). pandas keeps both rows — `concat`
happily builds a duplicate or out-of-order label — while volas treats a repeated label
as the same bar sent again, which is what a live feed means by it. A frame built with
repeated labels (`index=`, `set_index`, `read_csv(index_col=...)`, `from_pandas`) raises
(pandas builds a duplicate-label index). Datetime labels must also strictly
increase and contain no NaT at all construction and import entries.

On a `time_frame` frame the appended bars are *folded* into the forming period, so
the live feed must be well-ordered: a `NaT`-timestamped bar (no period — symmetric
with `cumulate`, which also rejects `NaT`) and an **out-of-order** bar (a timestamp
earlier than the forming period's latest bar) both **raise**, rather than silently
producing a `NaT` period row or a non-monotonic index. Re-sending the latest fine
bar (same timestamp) replaces it. A rejected multi-bar append or a same-period
append that raises `MemoryError` leaves the frame and open period unchanged.
Handle late or reordered data explicitly before folding.

## A missing column name raises `DirectiveValueError`, not `KeyError`

`df[name]` first looks for a column, then reads `name` as an indicator directive
(`df['ma:5']`, `df['close > open']`). A name that is neither — a typo, a column of
another frame — therefore raises `DirectiveValueError`, a `ValueError` subclass,
where pandas raises `KeyError`. The message keeps the spelling you wrote and says
what was tried:

```python
df['Close']   # DirectiveValueError: "Close" is neither a column nor a built-in command
```

Catch `ValueError` (or `volas.DirectiveError`) where pandas code catches `KeyError`
for a missing column. The label accessors keep `KeyError`: `df.loc[label]`,
`df.at[label, col]`, `df.get_column(name)`, `df.drop([...])`.

## Index limitations

The index has one level and one label type. An int32 column used as an index
widens to int64. Empty pandas string and object indexes import as string indexes. It keeps pandas `RangeIndex` implicit through stepped slicing and `to_pandas`. Reading `df.index` materializes a NumPy array and raises `MemoryError` if its storage cannot be reserved. Relative to pandas, volas does **not** support:

- **`MultiIndex`** (hierarchical / multi-level indexes), on rows *or* columns —
  columns are a flat list of unique string names.
- **Arbitrary label dtypes** — an index is exactly one of range, datetime
  (`datetime64[ns]`), integer, or string. There is no float, categorical, interval,
  period, timedelta, or mixed-type `object` index.
- **Index algebra** — reindexing, index set operations (union / intersection), and
  automatic alignment-on-index when combining frames (volas aligns by **position**,
  and raises on a mismatch rather than silently reindexing). One rule decides every
  pairing of two labelled operands — arithmetic, comparisons, `where` / `mask`
  conditions, `df[mask] = v` cell masks (whose columns pair by name), a Series
  assigned to a column (`df[col] = s`), `corr` / `cov` and the pairwise window
  statistics: the labels must be equal (the same instants, regardless of index
  name and display zone), and a tz-naive index never pairs with a tz-aware one.
- **Duplicate labels** — a label names one row (see the append rule above).
  Construction and row derivation reject repeated labels, including a gather that selects the same row twice.
- **Unordered datetime labels or NaT index labels** — datetime indexes strictly
  increase and contain no NaT. Reverse slices (`df.iloc[::-1]`, `df.loc[::-1]`),
  descending index sorting and value sorting that reverses datetime labels raise
  `ValueError`, leaving the source unchanged. Integer and string indexes permit
  arbitrary order if unique.

## Bounded DataFrame retention

An optional volas frame-level retention window also carries declared indicator history
across batch appends. A declaration list sizes the hidden margin for both warm-up and
continuation. `ready` requires recoverable history and a recorded first value at or
before the first visible row for every declaration.
See [bounded rolling windows](../docs/dataframe-api.md#bounded-rolling-window).

## Assignment to cached directives

When projecting from a DataFrame with `columns=`, the constructor skips cache publication
if an `index=` callback writes to the source. See [constructor arguments](../docs/dataframe-api.md#usage).

Writing to a cached directive turns it into a data column and removes any window declaration for it.
The assigned values retain that data-column role across pickle.
The write raises `ValueError` if a surviving cached directive uses the newly shadowed command.
See [writing and assignment](../docs/pandas-compatibility.md#writing--assignment).
