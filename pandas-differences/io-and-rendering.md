# I/O and rendering

## `to_numpy` / `to_pandas` choose a missing-value representation

numpy genuinely cannot represent `volas.NA` in an integer or boolean array, so when —
and only when — you explicitly ask to leave volas, missing values export as `NaN`
and the dtype widens to `float64` (or `NaT` for datetime):

```py
>>> volas.DataFrame({'a': [1, None, 3]})['a'].to_numpy()
array([ 1., nan,  3.])                    # the pandas-style upcast, but only here
```

*Gotcha:* the upcast you would get implicitly all over pandas happens in volas
**only** at this boundary, where you asked for it. Storage and `to_list()` keep the
dtype and `volas.NA`.

A **bool** column holding a missing value is the exception: it has **no** bare NumPy
export. NumPy has no missing bool, and any placeholder reads as a decided truth — the
`nan` pandas puts in its object array is truthy, so `np.where(mask, …)` or
`arr[mask]` would act on an unknown signal as if it were `True` (the same laundering
[the NA-mask rule above](operators-and-aggregation.md#comparisons-return-a-non-nullable-bool-mask) rejects). `to_numpy()`, `np.asarray(...)` and `df.exec(...)`
therefore raise for it until you say what a missing cell means:

<!-- doc-example: setup
df = sample_bars()
-->
```py
>>> sig = df['close > ma:20']            # the warm-up rows are volas.NA
>>> np.asarray(sig)
ValueError: cannot export a bool column with missing values to NumPy: ...
>>> sig.to_numpy(na_value=False)         # bool array, unknown -> False
>>> sig.to_numpy(dtype='float64')        # 1.0 / 0.0, unknown -> NaN
>>> sig.to_numpy(dtype='object')         # True / False / volas.NA (whose bool() raises)
>>> df.exec('close > ma:20', na_value=False)
```

A float export (`dtype='float64'`, `np.asarray(x, dtype=np.float64)`, a frame's
default numeric matrix) carries `NaN` as float data. `to_pandas()` gives such a
column pandas' masked `boolean` dtype (`pd.NA`) under either backend.

`DataFrame.to_numpy(dtype=...)` is an export boundary — you are *leaving* volas — so
an explicit `dtype` is honored per cell exactly like pandas (the internal no-lossy
contract governs *computation*, not what you convert *out*). The matrix:

| frame \ dtype | `None` (default) | `"object"` | integer / bool | float |
|---|---|---|---|---|
| numeric / bool | `float64` matrix, exact integer domain | typed-cell object | exact cast | cast |
| datetime | 2-D `datetime64[ns]` | `Timestamp` / `NA` | **exact epoch-ns** (NaT → `i64::MIN`) | epoch-ns as float (lossy past 2⁵³, NaT → `NaN`) |
| mixed | object (typed cells) | typed-cell object | exact cast | cast |
| contains `str` | object (typed cells) | strings kept | **error** | **error** |

So `dtype="object"` is always **lossless** (each cell its own typed value —
`Timestamp` / `volas.NA` / str / number), an **integer** dtype takes the exact `i64`
channel (a datetime exports its true epoch-ns; a large `int64` survives past 2⁵³ —
neither round-trips through `float64`), a **float** dtype is your sanctioned lossy
opt-in (epoch-ns as float), and a `str` column rejects any **numeric** dtype (it has
no numeric meaning — use `dtype="object"`). pandas can keep a homogeneous integer
or bool dtype by default. volas uses a float64 matrix for any numeric/bool frame
and raises `TypeError` naming the column for any integer outside `±2**53`. The
same check applies when a nullable integer Series or directive result uses its
default float64 export, or when the pandas `'numpy'` backend converts a nullable
integer column. The pandas `'numpy_nullable'` backend preserves the integers and NA.

`DataFrame.fill_into(out)` writes into a preallocated float32 or float64 matrix.
It checks the float64 domain for integers and datetime epoch nanoseconds before
writing to either destination dtype and maps missing cells to NaN. A float32 destination then rounds the float64
result. The export uses no temporary storage that grows with the
frame's rows or columns. See the [DataFrame API](../docs/dataframe-api.md#fill_intoout-columnsnone--write-into-a-preallocated-array)
for writable-borrow and column-selection bookkeeping.

`np.asarray(df)` and `np.array(df)` use these same DataFrame export rules.
Like Series, DataFrame raises `ValueError` for an explicit `copy=False`.
