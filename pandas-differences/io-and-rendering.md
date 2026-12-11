# I/O and rendering

## `to_numpy` / `to_pandas` choose a missing-value representation

A bare NumPy export of a nullable integer or bool column raises `DTypeError` (a `TypeError`).
A representable `na_value` fills NA in the requested dtype. An object export
keeps `volas.NA` and the types of valid cells. An ordinary floating array
represents both NA and valid NaN as NaN.

```py
from volas import DataFrame, NA

qty = DataFrame({'a': [2**53 + 1, None]})['a']
assert qty.to_numpy(dtype='int64', na_value=0).tolist() == [9007199254740993, 0]
assert qty.to_numpy(dtype='object')[1] is NA
assert qty.to_masked_array().mask.tolist() == [False, True]
```

Homogeneous numeric and bool frames retain their dtype. Supported heterogeneous
frames export typed object cells. `to_pandas()` defaults to `numpy_nullable`.
It preserves masks and keeps valid NaN in floating data. The `pyarrow` backend
also preserves validity. The `numpy` backend combines NA and valid NaN in
ordinary floating arrays.
[Import and export rules](../docs/interop.md#na-and-nan-at-import-and-export)

`df.fill_into(out, na_value=...)` writes into a preallocated float32 or float64 matrix.
Before writing, it checks that every integer and datetime epoch nanosecond fits the
destination exactly — every integer within `(±2**24 for float32, ±2**53 for float64)`
is exact, and outside that range a value raises `PrecisionLossError` (a `ValueError`)
unless the destination holds it exactly. It maps NA to NaN unless `na_value` supplies a
fill. A float32 destination
then rounds each float value to the nearest float32. A finite float outside the
`float32` range raises `OutOfBoundsError` (an `OverflowError`). The export uses no temporary storage that grows with the
frame's rows or columns. See the [DataFrame API](../docs/dataframe-api.md#fill_intoout-columnsnone--write-into-a-preallocated-array)
for writable-borrow and column-selection bookkeeping.

`np.asarray(df)` and `np.array(df)` use these same DataFrame export rules.
Like Series, DataFrame raises `ValueError` for an explicit `copy=False`.
