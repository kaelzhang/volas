# volas vs pandas — the type system

volas uses pandas-style `DataFrame` and `Series` methods and indexing with its
own type system.

1. [Why volas's type system is built this way](#1-why-volass-type-system-is-built-this-way)
2. [Where pandas's type system breaks today](#2-where-pandass-type-system-breaks-today)
3. [The differences in practice — examples and gotchas](#3-the-differences-in-practice)
4. [When to use pandas instead](#4-when-to-use-pandas-instead)

## At a glance

| | pandas | volas |
|---|---|---|
| An `int` column gains one missing value | silently becomes `float64` | stays `int64`, the cell is `volas.NA` |
| Integer precision past 2⁵³ after a missing | lost (`float64`) | exact (dtype never changes) |
| A mixed-type row (`iterrows`) | an `object` Series | a typed `Row` record (each cell keeps its column dtype) |
| `Series([...]).unique()` | `ndarray` (nullable int → `float64`+`NaN`) | a `Series` (keeps dtype + `volas.NA`) |
| A numeric op on a `str` column | mixed: `sum` concatenates, `mean` raises, … | always raises (a `str` is not numeric) |
| `x > y` where `x` is missing | three-valued `<NA>` (nullable) or `False` (numpy) | `False`, a non-nullable bool mask |
| Catch-all `object` dtype | yes (and it is everywhere) | **never** — no `object` dtype exists |
| Missing → dtype change | implicit and silent | never internal; only at an explicit export boundary |
| Datetime storage | `datetime64[ns]` (`i64`) | `i64` UTC epoch-ns (never funneled through `f64`) |
| `df[name]` for a name that is no column | `KeyError` | a directive is tried: neither a column nor a built-in command raises `DirectiveValueError` (a `ValueError`) |
| Cached negated comparison directive, e.g. `-(ema:3 > ema:5)` | no directive cache | nullable `int64` in both the first result and refresh after append |
| Relative Vigor Index | no built-in indicator | batch calculation and append recover the ratio when cancellation rounds either mean to zero. Its signal recovers representable averages after an internal ratio overflows. [Relative Vigor Index](docs/indicators-volas.md#user-content-indicator-relative_vigor) |
| BETA and Coppock | no built-in indicators | recover representable outputs after overflowing internal returns. BETA also recovers small cross moments exposed by cancellation. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| Keltner rails | no built-in indicators | form the rails from the active EMA and ATR, then round to float64. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| Stochastic momentum, TSI, TRIX, Mass Index, Keltner width, recursive PPO and NATR | no built-in indicators | keep recurrence terms in binary units through long decays so representable ratios survive. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| ALMA, SWMA, T3, ADOSC, KDJ, RSI, CMO, PPO, BIAS, NVI and PVI | no built-in indicators | preserve representable weighted values, percentages and volume-index growth across extreme input scales. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| KST and CHOP | no built-in indicators | preserve representable results when a rate of change exceeds float64 before averaging or when CHOP's quotient leaves the normal range before taking its logarithm. [Indicator arithmetic](docs/indicator-inputs.md#arithmetic-that-leaves-the-float-range-on-the-way) |
| A `timedelta64` array as a column | a `timedelta64[ns]` column | raises `TypeError` — there is no timedelta dtype |

---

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

A missing value is a first-class symbol, [`volas.NA`](docs/pandas-compatibility.md#missing-values-volasna),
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

NaT scalars raise `TypeError` in arithmetic and logical operations with
non-datetime columns. Floating NaN does not supply dtype evidence when a list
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

---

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
See [Top-level functions](docs/functions.md) for the CSV reader's naming rules.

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

---

## 3. The differences in practice

Each subsection below is a behaviour volas deliberately changed, with the pandas
contrast and the gotcha to keep in mind. These are the same divergences summarised in
the pandas-compatible API guide's [Known pandas divergences](docs/pandas-compatibility.md#known-pandas-divergences-the-volasna-model).

### Missing values keep the dtype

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

### Comparisons return a non-nullable bool mask

```py
>>> s = volas.DataFrame({'a': [1, None, 3]})['a']
>>> (s > 0).to_list()
[True, False, True]                       # the missing row is False, not <NA>
```

pandas-nullable would give `[True, <NA>, True]` (three-valued). volas keeps masks
**free of NA** so that `df[mask]`, `.where`, and masked assignment are always total
(every row is selected or not — never "unknown"). A missing value compares `False`
for `==`/`<`/…​ and `True` for `!=`, following IEEE / numpy.

*Gotcha:* if you are migrating from pandas nullable `Int64`, a comparison that you
expected to propagate `<NA>` will instead resolve to `False`/`True`. This is
documented and intentional; it is what keeps the boolean-mask contract simple.

A comparison never produces an NA mask, but you *can* build a bool column that
carries `volas.NA` (e.g. `DataFrame({'m': [True, None, False]})['m']`). Using such
a mask to filter (`df[mask]`), condition (`.where` / `.mask`), or assign is
**rejected** — not silently read as `False`:

```py
>>> m = volas.DataFrame({'m': [True, None, False]})['m']
>>> df[m]
ValueError: boolean mask/condition contains volas.NA; an unknown signal is not
            treated as False — fill or drop the NA before masking
```

An unknown signal must not silently act like a deliberate negative — in a live
system that would turn a data gap into a trade decision. Fill or drop the NA
(`m.fillna(False)` / `m.dropna()`) to state your intent explicitly.

A **directive** boolean is such a signal, so it does carry `volas.NA`: a comparison
or cross with a missing operand (the warm-up rows of `df['close > ma:20']`) is
missing, and `~ & | ^` in a directive use Kleene logic (see
[Directives](docs/directives.md#operators)). Filtering by it therefore needs the
explicit `fillna(False)` too.

### Numeric operations on non-numeric columns raise

A `str` or `datetime` column has no numeric meaning, so arithmetic and numeric
reductions raise instead of funneling to `NaN`:

```py
>>> volas.DataFrame({'sym': ['a', 'b']})['sym'].sum()
TypeError: a numeric operation is not supported on a str column
>>> volas.DataFrame({'sym': ['a', 'b']})['sym'] + 1
TypeError: ...
```

This is stricter than pandas (whose `str.sum()` concatenates), and on purpose: in a
quant pipeline a string column reaching a numeric kernel is a bug, and a loud error
is far better than a silent `0.0` or an all-`NaN` column.

*Gotcha:* this also applies inside the directive engine — `ma:20@symbol` over a
string `symbol` column raises rather than producing a silent all-`NaN` feature.

A `DataFrame` reduction reads its numeric and bool columns and skips the rest, per
column (`axis=0`) and over every cell (`axis=None`, what `np.sum(df)` asks for)
alike. pandas 3 reduces a frame's `str` or `datetime` column under `axis=None` too
(and so raises, or concatenates); volas pools only the columns `df.sum()` reads, in
their common dtype, exactly:

```py
>>> np.sum(volas.DataFrame({'qty': [1, 2], 'sym': ['a', 'b'], 'px': [0.5, 1.5]}))
np.float64(5.0)
```

### Value-returning methods stay Series, not arrays

```py
>>> u = volas.DataFrame({'a': [3, None, 1, 3, None]})['a'].unique()
>>> u.dtype, u.to_list()
('int64', [3, <NA>, 1])                   # a Series; dtype + NA preserved
```

pandas's `unique()` would return `array([3., nan, 1.])` — a `float64` numpy array
that has lost both the `int` dtype and the distinction between a real value and a
hole. Because volas keeps it a `Series`, the result flows losslessly into the next
operation.

### `to_numpy` / `to_pandas` choose a missing-value representation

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
the NA-mask rule above rejects). `to_numpy()`, `np.asarray(...)` and `df.exec(...)`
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
frame's rows or columns. See the [DataFrame API](docs/dataframe-api.md#fill_intoout-columnsnone--write-into-a-preallocated-array)
for writable-borrow and column-selection bookkeeping.

`np.asarray(df)` and `np.array(df)` use these same DataFrame export rules.
Like Series, DataFrame raises `ValueError` for an explicit `copy=False`.

### A `Row` is a typed record, not an `object` Series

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

### DataFrame selections with cached directives

Volas `drop(axis=1)` preserves the values of cached directive columns whose inputs it removes. Those columns become plain data, and caches with all their inputs continue.

An unbounded column slice (`:` or `::1`) uses the same derivation as selecting
rows alone. Empty selections continue cached directives. Non-contiguous row
selections keep only data columns, and a projection that explicitly includes an
uncarried cached directive raises `KeyError`. A column projection on contiguous
rows preserves the selected values as data, including when a bounded column
slice covers every column. See [derived frames](docs/dataframe-api.md#derived-frames).

### Datetime is `i64` UTC epoch-nanoseconds

Datetimes are stored as true `i64` UTC epoch-ns and **never** pushed through an `f64`
channel. A contemporary epoch-ns value (~1.7×10¹⁸) is far past 2⁵³, where `f64` steps
in ~256 ns increments — so any timestamp routed through `f64` is quantised and
corrupted. volas keeps datetime a distinct logical type (so it is never summed,
averaged, or compared through the float funnel), with `NaT` as its missing value and
a per-frame timezone that governs display and matching while storage stays UTC.

Partial-date label slices and standalone year or month keys on a DatetimeIndex
require both period endpoints to fit in `datetime64[ns]`. An out-of-range
endpoint raises `OverflowError` in volas. See [indexing and selection](docs/pandas-compatibility.md#indexing--selection).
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
UTC. See [Datetime rounding](docs/pandas-compatibility.md#datetime-rounding).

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

`to_datetime` accepts `int32` and `float32` epochs. A datetime `astype` cast
of one of these columns raises `TypeError`.

Aware timestamps and displayed datetime index labels include their instant's
UTC offset. Datetime data columns use UTC wall times without a zone suffix in
text and CSV. Each column uses a common fractional precision for the rows
exported. See the [interop guide](docs/interop.md#datetime-columns-are-utc-instants).

### `append` aligns by name; the live fold demands ordered, present timestamps

`df.append(rows)` aligns columns **by name**, not position. A column the appended
rows are *missing* is padded with dtype-preserving NA (see above); a column they add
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

Contiguous row prefixes preserve volas's cached directives through [copying and pickling](docs/dataframe-api.md#copying-and-pickling), including columns still warming up. Pickle readers require wire format 4 and raise `ValueError` for older formats.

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

### A missing column name raises `DirectiveValueError`, not `KeyError`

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

### Durations and bytes are not column values

volas has no timedelta dtype (and no binary one). A `timedelta64` array, a list of
`np.timedelta64` / `datetime.timedelta` values or a `bytes` object given as column
values raises `TypeError` instead of being read as bare numbers; convert explicitly
first — `arr / np.timedelta64(1, 's')` for float seconds, `arr.astype('int64')` for
integer counts. A `Timestamp` still adds and subtracts a duration
(`np.timedelta64`, `datetime.timedelta`, an integer nanosecond count), and the
difference of two timestamps is an `np.timedelta64` scalar. NumPy byte-string
and void arrays also raise `TypeError`, including when empty. Unicode and
`StringDType` arrays keep their string type when empty, and int8 and int16
arrays widen to int64.

### Index limitations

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

---

## 4. When to use pandas instead

volas targets the single-level, OHLCV-shaped, dtype-honest frame that candlestick /
market data uses, and it is intentionally narrow. Reach for pandas when your workflow
genuinely needs what volas leaves out:

- hierarchical (`MultiIndex`) rows or columns;
- float / categorical / interval / period / timedelta / `object` indexes, or
  duplicate index labels;
- index algebra — reindexing, union / intersection, automatic alignment-on-label;
- the long tail of general-purpose analytics APIs (pivot, melt, groupby-apply,
  rolling-apply with arbitrary Python, etc.) that are out of volas's scope.

For everything on the numeric / trading hot path, volas's promise is the one pandas
cannot make: **the dtype you see is the dtype you get, missing values are lossless,
and anything lossy is an exception — never a silent wrong number.**

## `pct_change` → the `change` directive

volas has no `Series.pct_change()` / `DataFrame.pct_change()` method: rate-of-change
is an *indicator*, and indicators live in the directive engine (one computation
path). The equivalent of pandas `df['close'].pct_change()` is:

```py
df['change']          # (close - prev_close) / prev_close, first row NaN
df.exec('change')     # same values as a raw ndarray
```

Both directive entry points raise `MemoryError` if their required buffers cannot be reserved.

Mapping notes: `change` operates on the `close` column with a 1-bar period
(`pct_change()`'s default `periods=1`). Both leave the warm-up row missing.
`change` subtracts the two values before dividing to retain small changes.
pandas rounds the quotient before subtracting one. A zero prior gives NaN in
`change`. For a different period or column, see the directive syntax in
`docs/directives.md`.

## `cumulate` across a DST transition: one local grid for every bar

Sub-day time frames bucket by real instants on the frame's **local** grid (anchored
at local midnight), and day-and-coarser frames by the local civil calendar. pandas
instead lays absolute-length bins from the first day's local midnight. The two agree
whenever the offset change is a whole multiple of the step — e.g. New York's one-hour
DST under `1h` and finer: on a fall-back day the repeated `01:00` hour is two bars in
both. They differ otherwise: after the transition pandas' bins leave the local grid,
while volas keeps every bar on it —
- a multi-hour frame across a one-hour change (on 2026-11-01 in `America/New_York`,
  pandas `resample('2h')` labels `00:00`, `01:00`, `03:00`, …; volas `00:00`, `02:00`,
  `04:00`, …, the `00:00` bar spanning three real hours that day);
- a half-hour DST (`Australia/Lord_Howe`) under `1h` or coarser, and historical LMT
  offsets that are not whole minutes, under any step;
- a fall-back across local midnight (`America/St_Johns` until 2010, set back at
  `00:01`) under `1d` or coarser: the repeated last hour of the evening before stays
  in the day that had already begun, so the day's bar starts at its first midnight
  and periods never step back.

So a bar's period never depends on where the data happens to start, and live folding
can place each bar on its own.

## int `min` / `max` over an all-NA column

A reduction with no surviving value returns `np.float64(nan)` (reductions return
numpy scalars, and numpy int has no missing representation) — pandas's
numpy-backed behaviour. pandas's *nullable* backend returns `pd.NA` instead;
volas deliberately keeps the numpy-scalar boundary.

## Cumulation never skips a missing value

pandas `resample` skips missing values: one `NaN` high inside an hour gives the
hour the maximum of the other highs, and an all-missing hour sums to `0`. volas's
`cumulate` and the live `time_frame` fold instead make a period's `first` / `last` /
`max` / `min` / `sum` **missing as soon as one of its values is**, for every dtype
(an int / bool / str `volas.NA` or a datetime `NaT` as much as a float `NaN`,
whatever value the missing cell carries). An understated range or volume with no
sign that data was missing is the failure this avoids; the indicators then treat the
bar as a missing row. The supported aggregations per dtype are tabled in
[Cumulation](docs/cumulation.md) (a datetime has no `sum`; `bool` / `str` only
`first` / `last`), and an unsupported pair is rejected when the frame is built.
Cumulation or a live rollover raises `MemoryError` if its required buffers
cannot be reserved. See [live cumulation](docs/dataframe-api.md#live-cumulation--a-tf-aware-dataframe).

## Bounded DataFrame retention

An optional volas frame-level retention window also carries declared indicator history
across batch appends. A declaration list sizes the hidden margin for both warm-up and
continuation. `ready` requires recoverable history for every declaration.
See [bounded rolling windows](docs/dataframe-api.md#bounded-rolling-window).

## Window aggregations (`rolling` / `expanding`): deliberate divergences

The window API is pandas-aligned and differential-tested method by method
(`test_audit_window.py`), with these deliberate departures:

- **`sum()` / `mean()` are exact.** Each window's sum is the correctly rounded exact
  sum of its present values (`math.fsum`), however the window was reached: an
  outlier that has left the window leaves no trace, even two of different magnitudes
  (`[1.1, 1e35, 1e20, 1.3, 2.7, 3.1, 4.9]`, `rolling(4).sum()` ends at `12.0`). A mean
  is that exact sum over the count. Window sums and means retain small terms
  through intermediate overflow. Window and whole-column skewness retain small
  asymmetries whenever third central moment terms cancel, in ordinary and
  extreme ranges alike. An expanding window keeps every value, so once
  its exact sum needs more than two words (an extreme value far from the rest's
  magnitude) each later row is summed exactly the slow way, at several times the
  per-row cost of the compensated add. pandas's Kahan-compensated running sum keeps one
  compensation word and can lose a window to such outliers. `var()` / `std()` /
  `sem()` are the window's centred variance from its exact sums of values and squares
  (within an ulp or two of exact, exactly 0 for a constant window, the same bits on a
  slice or a bounded frame — see [centred moments](docs/indicator-inputs.md#why-two-methods)),
  where pandas's running moments lose digits when a window's mean dwarfs its spread.
  A window whose sums leave the float range — squares of values beyond `1.3e154` or of
  deviations below `1.5e-162`, or a sum past `1.8e308` — is computed from its own rows
  with range recovery. `[1e308, 1e308]` has the
  mean `1e308`, `[1e160, 2e160]` the standard deviation `7.07e159` (pandas 3.0.3:
  `inf`), and `[1e-200, 2e-200]` the standard deviation `7.07e-201` (pandas 3.0.3:
  `0.0`). Only a statistic that is itself past the range is `inf` or `0` (the variance
  of those windows). `skew()` / `kurt()`, `ewm(...).std()` and the whole-column
  `Series.var()` / `std()` / `sem()` / `skew()` / `kurt()` / `cov()` (and their
  `DataFrame` forms) follow the same rule, and so do `Series.mean()` /
  `DataFrame.mean()` and `ewm(...).mean()`
  (`[MAX, MAX, MAX/2]` has the mean `1.498e308`; pandas 3.0.3: `inf` for both):
  pandas 3.0.3 returns `nan`, `inf` or `0.0` for values near `1e±160`
  (`kurt` already near `1e±80`). The covariance window also recovers when
  the sum of deviation products overflows before division by its degrees of
  freedom. Both window and whole-column covariance retain small cross products
  after larger terms cancel. See [centred moments](docs/indicator-inputs.md#centred-moments).
- **Whole-column reductions keep infinities as values and skip NaN.** Variance is NaN with an infinite input, and covariance is NaN if an infinity remains after dropping NaN pairs.
  `quantile` returns an infinite endpoint at an exact rank, and returns its sign when interpolating with one infinity or two matching infinities. Opposite infinities yield NaN.
- **A correlation does not depend on its inputs' scale and stays within `[-1, 1]`.**
  `Series.corr`, `rolling(...).corr`, `expanding(...).corr` and `ewm(...).corr` recover near the float range limits and clamp the rounded ratio. Whole-column, rolling and expanding correlation retain small cross products through cancellation and can recover underflowed cross products even with normal variances.
  EWM distinguishes a nonconstant series whose variance rounds to zero from a constant series with undefined correlation. Very small recursive `alpha` can yield a nonzero standard deviation and a defined correlation even when the variance rounds to zero. `bias=False` applies the correction at the wider scale.
  pandas 3.0.3's window correlations can return `0.0` (`rolling`, values near `1e100`), `inf` (near `1e-100`) or `nan` (near `1e160`) there.
- **EWM means and unbiased moments hold the previous result across missing rows.** With `ignore_na=False` the next observation uses the decayed old weights even when they fall below float64 range. A large prior mean can therefore still contribute after a long gap.
  The adjusted EWM sum keeps an overflowing subtotal at a wider scale so decay or cancellation can bring later results back into float64 range.
- **`count()` / `nunique()` return `int64`** with native NA in the warm-up
  region. pandas returns `float64` (NaN-padded) because numpy ints cannot hold
  a missing value; volas ints can, so a count is an integer. volas counts only
  finite inputs; pandas 3.0.3's `count()` also counts infinities because it builds
  the non-NA mask before preparing window values.
- **Central moments preserve precision when the mean dwarfs the spread.** Whole-column
  reductions, short-window `skew()`, `kurt()`, `cov()` and `corr()`, and EWM
  moments (`var()`, `std()`, `cov()`, `corr()`) retain the mean's residual in
  each deviation. Long windows center exact power and product
  sums before reading the moment. pandas's rounded power sums can lose ~8
  significant digits when centering (a price series at 42.60 ± 0.1 is enough
  to move its kurtosis by 0.4%). Differential tests compare against pandas
  with a tolerance and check volas against the closed form.
- **`skew()` keeps working after an NA gap at `min_periods < 3`.** pandas's
  sliding skew kernel goes permanently NaN for every window after an interior
  NA gap in that configuration (kernel-state bug); volas emits the correct
  per-window value.
- **`rank()` with `center=True` at the trailing edge.** Both rank each window's
  last value. Where the centered window is clipped at the end of the data, pandas
  3.0.3 still counts rows that have left the window (it can emit a rank above the
  window's own `count()`); volas ranks within the clipped window.
- **EWM correlation divides by standard deviations separately** to avoid overflow
  or underflow in their product. Equal variances use `cov / variance` for exact self-correlation.

## Integer arguments

Python integer counts, sizes and axes use `__index__` and propagate exceptions
from that method. Python `bool`, `numpy.bool_`, and masked NumPy scalars raise
`TypeError`; pandas accepts `head(True)` and treats it as `head(1)`. Pass an
integer explicitly. For CSV's separate boolean option, `index_col=False` and
`index_col=np.bool_(False)` both request the default index.

## Integer exactness

The [numeric precision and conversions guide](docs/pandas-numeric-precision.md)
covers these differences in detail.

- <a name="indicator-arithmetic-at-extreme-magnitudes"></a>[Indicator arithmetic at extreme magnitudes](docs/pandas-numeric-precision.md#indicator-arithmetic-at-extreme-magnitudes), including [power-of-two recovery for linear regression and CORREL](docs/indicator-inputs.md#centred-moments). The wide CORREL directive uses the common variance directly when both variances are equal.
- <a name="integer-overflow-raises"></a>[Checked integer overflow](docs/pandas-numeric-precision.md#integer-overflow-raises)
- <a name="integer-results-are-exact-float64-math-past-2⁵³-raises"></a>[Exact integer results and float64 limits](docs/pandas-numeric-precision.md#integer-results-are-exact-float64-math-past-2⁵³-raises)
- <a name="conversions-are-lossless-or-raise"></a>[Lossless dtype conversions](docs/pandas-numeric-precision.md#conversions-are-lossless-or-raise)
- <a name="float-round-is-the-correctly-rounded-decimal"></a>[Correctly rounded decimals](docs/pandas-numeric-precision.md#float-round-is-the-correctly-rounded-decimal)
- <a name="float_format-precision-stops-where-a-float64-does"></a>[Float format precision limits](docs/pandas-numeric-precision.md#float_format-precision-stops-where-a-float64-does)

## Assignment to cached directives

When projecting from a DataFrame with `columns=`, the constructor skips cache publication
if an `index=` callback writes to the source. See [constructor arguments](docs/dataframe-api.md#usage).

Writing to a cached directive turns it into a data column and removes any window declaration for it.
The assigned values retain that data-column role across pickle.
The write raises `ValueError` if a surviving cached directive uses the newly shadowed command.
See [writing and assignment](docs/pandas-compatibility.md#writing--assignment).

## A missing value has no truth value

`&` / `|` / `^` / `~` use Kleene logic over every dtype: a missing operand — a
float `NaN`, an int / bool `volas.NA`, or a missing scalar (`None` / `NaN` /
`volas.NA`) — is unknown, so `True & NaN` is `volas.NA` and `False & NaN` is
`False`. NumPy reads `NaN` as truthy, so pandas gives `True & nan == True`. The same
rule makes `bool()` of a one-element Series holding a missing value raise
`TypeError` (like `bool(pd.NA)`), and makes `any` / `all` skip missing cells on both
the Series and the DataFrame; a DataFrame `any` / `all` covers the numeric and bool
columns only, as `Series.any` raises for a `str` / `datetime` column.

Window computations treat NaN and ±inf as missing inputs. One intentional pandas
3.0.3 exception is `rolling.count()` / `expanding.count()`: pandas builds a
`notna()` mask before preparing numeric window values and therefore counts raw
infinities; volas excludes them. pandas `sem()` inherits that raw-infinity
count in its `std / sqrt(count)` denominator. Compare `count()` and `sem()`
against pandas after replacing ±inf with NaN. Element-wise column arithmetic and comparisons keep IEEE behavior.
