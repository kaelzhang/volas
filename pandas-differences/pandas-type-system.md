# The pandas type system

## 2. Where pandas's type system breaks today

pandas grew up as a general-purpose analytics library on top of numpy, and numpy
has no missing-value concept and no string dtype. The workarounds pandas adopted —
upcasting to `float` and falling back to `object` — are the source of most of its
type-system problems.

### 2.1 A single missing value silently destroys an integer column

This is the canonical pandas footgun:

```py
>>> import pandas as pd
>>> pd.Series([1, None, 3]).dtype
dtype('float64')          # one None turned an int column into floats
```

It is not just cosmetic. `float64` cannot represent every `int64`, so the upcast
**silently loses integer precision past 2⁵³**:

```py
>>> big = 2**53 + 1                       # 9007199254740993
>>> pd.Series([big, None]).iloc[0]
9007199254740992.0                        # the +1 is gone, forever
```

A trade id, an order id, a nanosecond timestamp, a sequence number — any large
integer that shares a column with one missing value is quietly corrupted.

volas keeps the integer and marks only the hole — the value survives exactly:

```py
>>> import volas
>>> volas.DataFrame({'qty': [1, None, 3]})['qty'].to_list()
[1, <NA>, 3]                              # int64 stays int64; the hole is volas.NA
>>> volas.DataFrame({'qty': [2**53 + 1, None]})['qty'].to_list()[0]
9007199254740993                          # exact — no float upcast, no lost bit
```

### 2.2 `object` dtype — type safety and performance, both gone

When pandas cannot find a single numpy dtype, it falls back to `object`: a column of
boxed Python pointers. It is the dtype of every string column, every mixed column,
and — crucially — **every row pandas hands you**:

```py
>>> pdf = pd.DataFrame({'price': [100.0], 'qty': [5]})
>>> next(pdf.iterrows())[1].dtype
dtype('float64')          # qty (an int) silently became a float...
# ...and for a frame with a string column, the row would be dtype: object,
# where every value is a boxed Python object and per-column dtype is lost.
```

`iterrows()` is one of pandas's most infamous traps: it squeezes a heterogeneous
row into a single `Series`, which forces `object` (or a lossy upcast), which is both
type-unsafe and an order of magnitude slower than column-wise work.

volas has no `object` dtype and never squeezes a row into one shared type — a `Row`
is a typed record that keeps each column's own dtype:

```py
>>> import volas
>>> row = volas.DataFrame({'price': [100.0], 'qty': [5]}).iloc[0]
>>> row.to_dict()                         # each cell keeps its column's dtype
{'price': 100.0, 'qty': 5}                # no boxed objects, no int -> float upcast
```

### 2.3 Silent, inconsistent coercion

Because reductions funnel through numpy, applying them to the "wrong" type produces
surprising results rather than errors — and pandas is not even internally consistent
about which:

```py
>>> pd.Series(['a', 'b', 'c']).sum()      # string "sum" is concatenation
'abc'
>>> pd.Series(['a', 'b', 'c']).mean()     # but "mean" raises
TypeError
```

`sum` concatenating strings is a genuine surprise in a numeric pipeline; that `sum`
and `mean` disagree about whether a string column is even a valid input makes it
worse.

volas refuses a numeric reduction on a non-numeric column — the same way for *every*
reduction, so there is no per-op surprise:

```py
>>> import volas
>>> s = volas.DataFrame({'s': ['a', 'b', 'c']})['s']
>>> s.sum()
TypeError: a numeric operation is not supported on a str column
>>> s.mean()
TypeError: a numeric operation is not supported on a str column   # identical to sum()
```

### 2.4 The nullable retrofit is opt-in, incomplete, and splits return types

pandas does have a newer, better answer — the nullable `Int64` / `boolean` /
`string` extension dtypes and the `pd.NA` scalar (PDEP-16). But it is **opt-in** (the
default `int` column is still the un-nullable numpy one), only **partially adopted**
across the API, and it **splits return types**: the same `unique()` returns a numpy
`ndarray` for a default column and an `ExtensionArray` for a nullable one. You end up
having to know, per call, which type system you are in.

volas does not retrofit nullability onto a non-nullable core — **it is nullable from
the ground up**, with one consistent set of return types. The same call returns the
same type whether or not the column has a hole:

```py
>>> import volas
>>> type(volas.DataFrame({'x': [3, 3, 1]})['x'].unique()).__name__      # dense column
'Series'
>>> type(volas.DataFrame({'x': [3, None, 1]})['x'].unique()).__name__   # column with a hole
'Series'                                                                # same return type
>>> volas.DataFrame({'x': [3, None, 1]})['x'].unique().to_list()
[3, <NA>, 1]                                                            # int64 + volas.NA, kept
```

### 2.5 The same column changes dtype between loads (financial-data scenario)

A live pipeline ingests OHLCV one file per session and concatenates the history.
`volume` is a whole-share integer — until one session's feed has a gap. pandas
infers each file's dtype **independently**, so the *same logical column* is `int64`
on clean days and `float64` on the day with a hole:

```py
>>> import io, pandas as pd
>>> clean = "ts,volume\n1,100\n2,200\n3,300\n"
>>> gappy = "ts,volume\n1,100\n2,\n3,300\n"          # one session missing volume
>>> pd.read_csv(io.StringIO(clean)).volume.dtype
dtype('int64')
>>> pd.read_csv(io.StringIO(gappy)).volume.dtype
dtype('float64')                                      # SAME column, different dtype
```

The dtype now depends on *which day you happened to load*, not on what the data
means. Every downstream step inherits that instability: a `groupby` / `merge` key
silently mismatches `int` vs `float`, an `==` check that held yesterday fails today,
and large volumes lose precision on the float days, as in [the first example](#21-a-single-missing-value-silently-destroys-an-integer-column).

volas decides a column's dtype from the **values**, and a gap is `volas.NA` without
changing it — the column is the same dtype on every load:

<!-- doc-example: setup
open('clean.csv', 'w').write(clean)
open('gappy.csv', 'w').write(gappy)
-->
```py
>>> import volas
>>> volas.read_csv('clean.csv')['volume'].dtype
'int64'
>>> col = volas.read_csv('gappy.csv')['volume']        # the day with a hole
>>> col.dtype, col.to_list()
('int64', [100, <NA>, 300])                            # still int64; the hole is NA
```

*Why the type system is built this way:* missingness is independent of
dtype, so identical data always types identically — reproducibility a backtest
depends on.

CSV header naming follows pandas when suffixing duplicate names. For example,
both readers reserve the original `a.1` in `a,a,a.1` for the third column.
See [Top-level functions](../docs/functions.md) for the CSV reader's naming rules.

### 2.6 A join silently rewrites values that were never missing

The upcast is not confined to the rows that go missing. **Any** pandas operation
that *introduces* a hole — `merge`, `reindex`, `align`, `concat`, `unstack` —
upcasts the **whole** column to `float64`, rewriting the present, correct values
along with it:

```py
>>> import pandas as pd
>>> fills  = pd.DataFrame({'sym': ['AAA', 'BBB'], 'qty': [1, 2]})
>>> master = pd.DataFrame({'sym': ['AAA'],
...                        'shares_out': [9007199254740993]})   # 64-bit, int64
>>> m = fills.merge(master, on='sym', how='left')   # BBB has no match -> NaN row
>>> m['shares_out'].dtype
dtype('float64')                                    # the column got upcast...
>>> m['shares_out'].iloc[0]                          # ...so AAA's MATCHED value:
9007199254740992.0                                  # the exact int lost its last bit
```

AAA matched perfectly and was never missing, yet its share count is now wrong —
purely because a *different* row (BBB) was unmatched. A number you can see and have
already validated is corrupted by a hole elsewhere in the column.

volas has no path that does this: introducing a missing value keeps the `int` dtype
and touches only the hole, so every present value stays bit-exact (shown here with
`where`, which masks the unkept rows to NA):

```py
>>> import volas
>>> s = volas.DataFrame({'shares_out': [9007199254740993, 9007199254740995]})['shares_out']
>>> keep = volas.DataFrame({'keep': [True, False]})['keep']
>>> s.where(keep).to_list()
[9007199254740993, <NA>]                            # present value exact; only the hole is NA
```

*Why the type system is built this way:* NA storage is independent of the dtype, so an
NA-introducing operation can never silently rewrite a value that was already there.

### 2.7 A missing trade signal silently becomes a trade

A boolean signal column that picks up a missing value — a `reindex`, an `np.nan`
flowing in from an upstream gap, a hand-assembled column — is no longer `bool`; it
is `object`. The moment anything coerces it back into a usable mask, the unknown
bar resolves to a hard `True`, because `bool(np.nan)` is `True`:

```py
>>> import numpy as np, pandas as pd
>>> sig = pd.Series([True, np.nan, False])   # "go long", with one UNKNOWN bar
>>> sig.dtype
dtype('O')                                   # object — no longer a bool column
>>> sig.astype(bool).to_list()               # forced back into a boolean mask...
[True, True, False]                          # the UNKNOWN bar now fires a trade
```

"I don't know" silently became "yes, enter" — the most expensive direction for the
error to take, and invisible until it has already placed orders.

volas keeps a bool column `bool` with the gap as `volas.NA`, and **refuses** to act
on an NA-carrying mask rather than guess its truth value:

```py
>>> import volas
>>> df = volas.DataFrame({'sig': [True, None, False], 'px': [1.0, 2.0, 3.0]})
>>> df['sig'].dtype, df['sig'].to_list()
('bool', [True, <NA>, False])                # stays bool; the gap is volas.NA
>>> df[df['sig']]                            # using the gap as a row mask:
ValueError: boolean mask/condition contains volas.NA; an unknown signal is not
            treated as False — fill or drop the NA before masking
```

An unknown signal can never fire a trade by accident: you must resolve it
explicitly (`df['sig'].fillna(False)`) before it is allowed to act.

*Why the type system is built this way:* the absence of `object` means a bool column
cannot decay into a bag of Python truth-values, and the NA-aware mask check turns
"did a gap just place an order?" from a silent loss into a loud, fixable error.
