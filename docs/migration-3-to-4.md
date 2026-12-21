# Upgrading from 3.0.4 to 4.0.0

volas 4.0.0 changes public behaviour that 3.0.4 code may rely on. A project pinned to
`volas>=3,<4` stays on the 3.x series until it upgrades. This page describes the
changes and what to do when upgrading.

## Python package

### CPython support is 3.11 through 3.15

- Before: the installer could select the source distribution on CPython 3.15,
  where the locked PyO3 could not build it.
- Now: there are wheels for CPython 3.15 and metadata limits this release to
  `>=3.11,<3.16`.
- To do: use a supported CPython version when installing this release.

### Named time zones use Python's zoneinfo database

- Before: named time zones used the rules bundled with the Rust `chrono-tz` crate.
- Now: volas reads the interpreter's `zoneinfo.TZPATH`, then falls back to the
  `tzdata` package, a runtime dependency. `volas.tz_database(key)` reports the
  source and version for a named zone.
- To do: include `tzdata` when assembling an offline or vendored installation.
  For reproducible named-zone results, keep the zoneinfo source and version
  consistent across deployments. See [Reproducible timezone deployment](cumulation.md#reproducible-timezone-deployment).

### Argument type errors name the argument in a note

- Before: a binding argument of the wrong type raised `TypeError` whose message
  began with the argument name, for example `argument 'n': ...` from
  `df.head("bad")`.
- Now: the binding still raises `TypeError`. For example, `df.head("bad")` has
  the message `argument must be an integer` and includes `while processing 'n'`
  in `exc.__notes__`.
- To do: match on the exception type, or read `__notes__` for the argument name,
  rather than on the `argument '...':` prefix.

### Datetime columns export as UTC-aware instants

Commit `3cebab6` (`feat(python)!`).

- Before: a datetime column exported naive values: `to_pandas()` gave
  `datetime64[ns]`, Arrow gave a timestamp without a time zone, and a cell read gave
  a naive `Timestamp`.
- Now: a datetime column holds instants and exports them as UTC: pandas
  `datetime64[ns, UTC]`, Arrow `timestamp[ns, tz=UTC]`, UTC `Timestamp` cells,
  `.dt.tz == 'UTC'`, and `to_numpy()` typed objects are UTC-aware.
- To do: compare and format datetime cells as UTC instants; convert to a local zone
  explicitly where a local wall time is wanted
  ([Cumulation, time frames and timezones](cumulation.md)).

### Timestamp compares with strings and integers as pandas does

Commit `c0d7b33` (`fix(python)!`).

- Before: comparing a `Timestamp` with a string or an integer followed volas' own
  rules.
- Now: `==` is `False` and `!=` is `True` against a string or an integer, ordering
  comparisons (`<`, `<=`, `>`, `>=`) raise `TypeError`, NaT is unequal to everything,
  and NumPy arrays defer to `Timestamp`'s comparison.
- To do: parse text into a `Timestamp` (or compare `.value`) before ordering.

### A bool column with missing values needs a stated fill to reach NumPy

Commit `df389c3` (`fix(python)!`).

- Before: a bool column holding `volas.NA` converted to NumPy implicitly.
- Now: `to_numpy()`, `__array__` and `exec` raise unless `na_value=` is given or the
  requested dtype is a float or object dtype; `to_pandas()` keeps `pd.NA`.
- To do: pass `na_value=` (for example `na_value=False`) or `dtype='float64'` / `'object'`.

### Series bitwise operators require explicit casts for mixed dtypes

- Before, `&`, `|` and `^` used integer truth values when paired with a
  boolean. An `int32` Series paired with a Python `int` produced `int64`.
- Now, a boolean paired with an integer raises `TypeError` in either operand
  order. An `int32` Series paired with a Python `int` stays `int32` and raises
  `OverflowError` if the scalar is out of range. NumPy integer scalars follow
  the same width rules as integer columns.
- For truth, use `flags & ints.astype("bool")`. For integer bit operations,
  use `flags.astype("int32") & ints` or `flags.astype("int64") & ints`.
  For a mask outside the `int32` range, cast the Series to `int64` first.
  See [Series bitwise operators](series-api.md#bitwise-operators).

### Choose when to copy imported data

- Before: `from_arrow` borrowed compatible buffers and had no `copy` argument.
- Now: `Series.from_arrow` and `DataFrame.from_arrow` borrow compatible buffers by
  default when the input can be borrowed as one chunk. Multi-batch tables take an owned snapshot
  even with `copy=False`, reading each batch with its own dictionary. `copy=True`
  also takes an owned snapshot. Direct NumPy imports and ordinary constructors
  receiving Arrow arrays copy their data.
- To do: use `from_arrow(copy=True)` to isolate the data from later producer writes.
  Keep the source and every alias immutable for the lifetime of a borrowed view.
  See [Interop](interop.md).

### Arrow imports refuse data past a memory budget

- Before: a buffer-less `null` column and a dictionary-encoded column were
  materialized cell by cell. A small valid input declaring more cells than the host
  holds, such as a 49 KB IPC stream that passes `validate(full=True)` and declares
  2⁴⁰ null rows, grew until the operating system killed the process: the
  `ValueError` it promised came only when the allocator refused a reservation, which
  an overcommitting host does not do.
- Now: `Series.from_arrow` and `DataFrame.from_arrow` count the bytes the import
  would materialize, over every column of every batch, before allocating any of them,
  and raise `ValueError` ("the Arrow import would materialize N bytes, over …") past
  the budget: the host's physical memory, or the new keyword-only `max_bytes`, which
  can only lower it. `max_bytes` is a byte count read by `__index__`: a bool or a
  masked NumPy scalar raises `TypeError`, a negative count `ValueError`, and a count
  of 2⁶⁴ or more keeps the host's budget. An allocation the host refuses within the
  budget raises `MemoryError` for every imported layout, never aborting the process.
- To do: pass `max_bytes=` when importing untrusted data, and match oversized inputs
  by `ValueError` rather than by the old `cannot hold N missing values` or
  `cannot reserve … strings of … bytes` messages. See the
  [memory budget](interop.md#arrow-import-trust-boundary).

### Inputs declaring lengths without memory raise `MemoryError`

- Before: a sequence argument or key (`columns=`, `drop(labels)`, `parse_dates=`,
  `na_values=`, list keys of `[]`, `loc` and `iloc`,
  pickle states) was read by reserving the length its `__len__` declared before its
  first item was checked, and a NumPy array was copied at the length it declared. A
  `range(2**50)`, a zero-stride (broadcast) array or a class claiming a huge length
  aborted the interpreter (`memory allocation of … bytes failed`), raised
  `PanicException: capacity overflow`, or was materialized until the operating system
  killed the process.
- Now: the first item is read before anything is reserved, so a sequence of another
  kind (a `range` of integers given as column names or a boolean mask) raises the
  `TypeError` or `KeyError` of that kind. Storage past the host's physical memory
  raises `MemoryError` ("cannot reserve N … : B bytes exceed the host's physical
  memory of H bytes") before any allocation, room past the first 4096 items grows
  with the items actually read, and a refused reservation is a `MemoryError`. A
  `__len__` raising anything but `TypeError` (as `range(2**64)` raises
  `OverflowError`) propagates, as `operator.length_hint` does. A `range` of column
  values is read as its integers, and what Python or NumPy itself would expand — a
  sequence listed as cells, an `object` array's `tolist()`, a masked array's mask and
  data, an array-like's own `astype` or `__array__` — is admitted by its declared length
  first; an array volas widens (an unsigned, int8 or int16 array, a datetime64 array of
  any unit), whatever its strides or byte order, is read where NumPy says its elements
  are, straight into the one column admitted for it, with no intermediate copy.
  Strings are charged with the text they hold, and positions and labels (`iloc`,
  `drop`) are converted one at a time, so the bytes admitted are the bytes held. An
  int64 position array given to `iloc` (to select or to assign) is read straight into
  the row positions it names, so the `MemoryError` for one past the host names its
  storage `row positions` (`cannot reserve N row positions: …`) where it named
  `NumPy values` before.
- To do: match such inputs by `MemoryError`, `TypeError` or `KeyError`, not by the
  storage named in the message; nothing changes for a sequence whose items exist.

### Frame inputs are built as they were priced

- Before: `DataFrame(dict)` built an array-like or sequence without `len()` (an object
  with a `dtype` and `.values`, `__array__` or `tolist()`, a class with only
  `__getitem__`) as whatever converting it produced, outside the frame's memory
  admission; a list or array whose strings were replaced by longer ones after the frame
  was priced was built at the new size; and a sequence was listed in full, however far
  its iteration ran past its length, before its row count was checked.
- Now: such a column or `index=` (and `to_datetime`'s input) raises `TypeError`
  ("column values must have a length …") before any column is built. A source whose
  cells were read while pricing (a list, a tuple, a sequence, an `object` array, a pandas
  `object` or `string[python]` column) raises `ValueError` ("… values changed from P to
  B bytes after admission") when its text outgrew the price, and a source yielding past
  its admitted rows raises `ValueError` ("… changed from N to more than N rows after
  admission") at the first extra item; a sequence yielding fewer rows than it declared
  raises `ValueError` ("sequence changed from N to M rows after admission") when it is
  read. A build executes the route its plan decided: an
  input read in place whose type changed meanwhile (an array whose `__class__` was
  reassigned) raises `ValueError` ("… changed type after admission"), as does a pandas
  column whose `to_numpy()` (or a datetime input whose `.values`, or an array-like whose
  `__array__`) hands back anything but a NumPy array (a masked array included), a pandas
  Arrow datetime column whose `__arrow_array__()` hands back another type than planned,
  and an input or conversion result of another dtype than planned ("…
  values changed dtype after admission"); an Arrow array,
  masked array or pandas object an input turned into is not read. A sequence (other
  than a list or a tuple) is read once, before any column is built: an iteration that
  runs only once builds, and changes made to it afterwards are not seen. Each of its
  items is decided a cell as it is read: one no column holds (a tuple, a list, an object
  that is no number, text, instant or missing value) raises then, and any other is held
  as the cell its column reads (a `str` subclass as a `str` copy, without its
  attributes); the column is the one its items build as a list. A pandas `Interval`
  column raises `TypeError` from its dtype. A `dtype=` cast is admitted with the frame,
  each cell priced at the most text its dtype writes (327 bytes for `float64`), so
  `dtype=str` of a frame the host cannot hold so cast raises `MemoryError` before any
  column is built.
- To do: give a column a length (`list(values)` or `numpy.asarray(values)`), and do not
  change a column's values while the frame is being built. See
  [How a frame admits its inputs](frame-input-admission.md).

### Python-object exports price boxed memory analytically

- Before: `to_list()`, `items()`, `to_dict()`, `to_numpy(dtype='object')`, a text
  column's or a mixed frame's default `to_numpy()` and a string `index` built their
  Python objects without checking the memory they take.
- Now: each checks the objects it creates against the host's physical memory
  first using analytical boxed-object size estimates (`sys.getsizeof` plus a
  conservative allocator overhead bound), without inspecting internal allocator
  state. Exports work under any Python allocator, including while `tracemalloc`
  is active and under CPython 3.13's `mimalloc`.
- Also note: `astype('int64')` from a float now rejects fractional values with
  `PrecisionLossError` (`ValueError`), matching `astype('int32')`; core
  out-of-bounds index errors map to `IndexError`; and the Rust facade removes
  `OpenPeriod`, `RawFineInput`, `PeriodAggregate`, `PeriodPush`, `PeriodRestart`,
  and `Cumulator::{from_raw, append_raw}` in favour of `volas::LiveFrame` and
  `volas::time::FormingBar`.

### Bounded frames keep every computed column equal to the unbounded history

Commits `d671412` and `7d944b3` (`fix(window)!`).

- Before: a computed column of a bounded (`window=`) frame could depend on how much
  history the frame still held.
- Now: declared directives are computed over the whole seed, and a recursion keeps a
  checkpoint it replays on recompute, so every computed column equals the unbounded
  history; a directive requested later is admitted only when it is window-local
  within the frame's margin, and raises otherwise. Each directive has one of three
  history classes, which decides how it is admitted and how its warm-up counts toward
  readiness.
- To do: declare the directives a bounded frame needs when it is built (`max_lookback`
  / the directive list), or give the frame a margin that covers a directive added
  later ([DataFrame API](dataframe-api.md)).

## Rust crates

Only the `volas` facade crate is part of the documented Rust API. Internal
workspace sub-crates (`volas-core`, `volas-compute`, `volas-directive`,
`volas-time`, `volas-io`, `volas-numeric`, `volas-arrow`) and `#[doc(hidden)]`
items are not part of the documented API and carry no stability promise.

### Indicators use the directive engine and checked options

- Before: 3.x exposed `ndarray`-based raw slice kernels and per-indicator Rust
  functions, and recursive kernels could propagate a missing row into later
  results.
- Now: Rust indicator computation goes through the directive engine
  (`volas::directive::{parse, execute}` with `volas::IndicatorOptions`) for
  batch evaluation and `volas::LiveFrame` for cached incremental continuation.
  Generic rolling, expanding, and exponentially weighted statistics live in
  `volas::compute::window` (`WindowRequest` and window functions taking
  `&Column` and `&mut MemoryBudget`). Recursive indicators emit `NA` on missing
  rows (distinct from valid `NaN`) and preserve their carried state under the
  default observation clock (`Clock::Observations`).
- To do: replace direct kernel or per-indicator calls with
  `volas::directive::{parse, execute}` (choosing `IndicatorOptions { window_clock,
  recursive_clock, nan_policy }`) or `volas::compute::window::*` with
  `&mut MemoryBudget::tracked()` (or
  `MemoryBudget::with_cap(max_bytes)` when capping usage).

### Import core types directly from `volas`

- Before: `volas::core` re-exported the `volas-core` crate.
- Now: the `volas` facade exposes its user-facing types at the crate root
  (`volas::Column`, `volas::DataFrame`, `volas::Series`, `volas::Index`,
  `volas::MemoryBudget`, `volas::IndicatorOptions`, `volas::LiveFrame`, CSV I/O,
  and `volas::TimeFrame`), alongside `volas::directive`, `volas::compute::window`,
  and `volas::time`.
- To do: depend only on `volas` and import from the facade root or its
  documented modules (for example, replace `volas::core::Column` with
  `volas::Column`).

### Column storage is opaque and Series construction is checked

- Before: `Column` was a public enum and `Series` exposed its `name`, `data`
  and `index` fields. `Series::new` returned the series directly.
- Now: `Column` is an opaque struct with a borrowed `ColumnView`. `Series`
  keeps its fields private and `Series::new` returns `Result<Self>`, reporting
  a shape error when the column and index have different lengths.
- To do: construct columns with typed constructors such as `Column::i64` and
  match on `.view()` and its `ColumnView` variants to read the values. Build
  series with `Series::new` and propagate or handle the error. Replace field
  reads with `name()`, `data()` and `index()`.

### Column exports and allocations are fallible and admitted

- Before: `Column::to_f64_vec() -> Vec<f64>` and
  `Column::validity_mask(present) -> Vec<bool>` were infallible, and
  `Column::export_i64_as_f64`, `Column::export_f64`, and `F64Export` were
  public. Nothing checked an output's size against host memory.
- Now: `Column::to_f64_vec() -> Result<Vec<f64>>` and
  `Column::validity_mask(present) -> Result<Vec<bool>>` price their outputs
  against the host physical memory limit before allocating and return
  `Err(VolasError::Memory(..))` if exceeded. `Column::to_f64_vec()` also checks
  exact float64 representability for `i64` and datetime values above `2^53`,
  returning `VolasError::PrecisionLoss` on inexact values.
  `Column::export_i64_as_f64`, `Column::export_f64`, and `F64Export` are no
  longer public.
- To do: propagate the error with `?`. Use `Column::to_f64_vec()` for checked
  `Vec<f64>` export, or read native buffers through `Column::view()`
  (`ColumnView`) and typed slice accessors (`as_f64`, `as_i64`, `as_bool`,
  `as_datetime`, `str_at`).

### Named time zones use loaded TZif rules

- Before: `volas` depended on `chrono`, `chrono-tz`, and `thiserror`. `Tz`
  implemented `Copy` and `Tz::Named` held a `chrono_tz::Tz`.
- Now: `volas` uses its own calendar, TZif reader, and error implementation,
  and `Tz` implements `Clone`.
- To do: borrow or clone a `Tz` that you used to copy. Use `Tz::parse` with
  system zoneinfo (or the directory selected by `TZDIR`), or `Tz::fixed` for a
  fixed offset. Declare any of the removed dependencies directly if your own
  code still uses them.

### Published window helpers validate their parameters

Commit `8195ca3` (`fix(compute)!`).

- Before: window helpers accepted parameters they could not honour.
- Now: `volas::compute::window` functions and `WindowRequest` validate their
  parameters before reading rows and return `Err(VolasError::Value(_))`.
  `quantile` validates `q` in `[0, 1]` and uses `QuantileMethod`, the same
  interpolation type as `Reduction::Quantile`.
- To do: let the checked window operation validate `q` and match
  `VolasError::Value(_)` directly. Use `DType::from_name` to resolve
  canonical Rust dtype names.

### Every public write needs checked ownership

Commit `0226506` (`fix(core)!`).

- Before: the `volas` data model accepted writes through paths that skipped the
  index admission checks.
- Now: every public write goes through checked ownership, reusing the index
  admission plans and typed exports; a rejected write leaves the frame unchanged.
- To do: write through the checked constructors and write methods.

### Memory budgets, CSV writing, and candlestick style directives

- `volas::MemoryBudget` is a cloneable, thread-safe quantized capacity ledger
  (default quantum `65_536` bytes / 64 KiB, fixed at ledger creation). It
  exposes `MemoryBudget::tracked()` / `tracked_with_quantum(q)` (host-bounded
  with live accounting), `MemoryBudget::with_cap(max_bytes: u64)` /
  `with_cap_and_quantum(max_bytes, q)` (explicit cap at
  `min(max_bytes, host_memory)`), fallible `try_tracked()` / `try_with_cap()` /
  `try_with_cap_and_quantum()`, `ledger_id()`, `limit()`, `quantum()`,
  `report()` (returning `volas::MemoryReport` with `limit_bytes`,
  `reserved_bytes`, `peak_reserved_bytes`, `quantum_bytes`, `explicit_cap`, and
  `refusal_count`), `reset_peak()`, and `try_reserve(bytes, role)` (returning a
  mutable RAII `volas::MemoryReservation` with `try_grow`, `try_resize`,
  `shrink`, `free`, and `into_hold` -> `volas::MemoryHold`). Clone a
  `MemoryBudget` directly to share capacity across threads or concurrent
  transactions (`BudgetLedgerHandle` and `MemoryBudget::ledger()` are removed).
  One-shot construction and edits (`DataFrame::append`, `Column::append`,
  `Index::new`, `scatter`, and similar helpers) allocate against the host
  physical memory limit.
- Stream CSV output with `volas::write_csv` / `volas::write_csv_in` or
  `volas::write_csv_path` / `volas::write_csv_path_in`, configured via
  `volas::WriteCsvOptions` and `volas::FloatFormat`. Budgeted CSV string output
  (`volas::frame_to_csv_string_funded`) returns `volas::HeldString` (`as_str()`,
  `Deref<Target = str>`), which frees its string buffer strictly before
  refunding its `MemoryHold` on drop.
- The unused `Style` enum is removed; use the `style.bullish` / `style.bearish`
  directives instead.

## Pre-release fixes

### Indicator and statistical results

Recompute stored outputs and regenerate their fingerprints on the original inputs
when a condition below applies. This includes values produced by appending live
bars, resuming cached indicators or recomputing from retained history. An indicator
fed by a changed line can also change wherever it reads that line.

| Input and affected output | Before | 4.0 and what to do |
| --- | --- | --- |
| A flat, gapless bar in `asi` | A zero denominator could make the cumulative line NaN from that bar onward. | The bar contributes zero and the running line continues. Recompute from before the first such bar. |
| A displaced price of `+inf` or `-inf` in `dpo:1` or `dpo:2` | Early 4.0 previews treated an infinite displaced price as missing (`NaN`). | `±inf` participates in IEEE arithmetic like any float value: subtracting a finite moving average yields `±inf` (and `±inf - ±inf` yields `NaN` when the same infinity is inside the moving-average window). Exclude infinities explicitly via `isfinite()` or import conversion when desired. |
| A window holding a `volas.NA`, a valid `NaN` or an infinity in `correl:N` or `beta:N`, with the other side constant | The zero-variance shortcut could return `0.0`. A missing `beta` price immediately after a zero price could also produce a finite result. | `volas.NA` leaves a gap (handled by the observation clock), valid `NaN` propagates under the default `nan_policy="propagate"`, and `±inf` participates as an IEEE float value rather than collapsing to `0.0` (including in the return following a zero price). Recompute affected windows. A complete constant finite window still gives zero. |
| An overflowing window sum in `ma` (including SMA, WMA and TRIMA types), `wma`, `trima`, the `boll` middle band, `cci`, the `linearreg` family (`linearreg`, `linearreg_slope`, `linearreg_intercept`, `linearreg_angle`, `tsf`), `dpo` or `bias` | A finite average, fitted value or derived result could become NaN. | These kernels recover the representable result. Recompute windows near the limit of float64, including windows that mix values of very different magnitudes. |
| Squares or products of deviations outside the float range in `stddev`, `var`, `sem`, `boll.upper`, `boll.lower`, `bbw`, `correl`, or `beta` | Extreme inputs could yield infinity, NaN, zero or collapsed bands, including when a centering product or squared return overflowed. | Scaled arithmetic recovers representable results, including correlation of differently scaled inputs and beta from large finite returns. Complete constant windows have zero dispersion even when their sums overflow. Variance itself can still round to infinity or zero. Recompute all affected lines, including the bands and widths they feed. |
| Tied values in a `rank:<period>` window | `rank:<period>` used average rank for ties in 3.0.4. | It now uses the highest tied rank. A flat five-point window returns 1.0 instead of 0.6, which changes threshold signals such as `rank:20 > 0.95`. |
| Higher powers of deviations outside the float range in `skew` and `kurt` directives, `rolling()` and `expanding()`, or `Series` and `DataFrame` reductions | A nonconstant sample could produce NaN. | A representable statistic is recovered. Recompute both statistics on extreme or mixed magnitudes. |
| An overflowing sum in `rolling().mean()`, `expanding().mean()`, `Series.mean()`, `DataFrame.mean()` or `ewm().mean()` | A mean could become NaN or infinity even though it was finite. | For example, the mean of two `1e308` values is `1e308`. Recompute affected averages and dependent window statistics, including deviations, covariance and correlation that use these means. |
| Extreme finite inputs to `rolling()` or `expanding()` `var`, `std`, `sem` or `cov`, or to whole-column `Series` / `DataFrame` `var`, `std`, `sem` or `cov` | A center or accumulated deviations could overflow, or tiny squares or products could round away before division by the degrees of freedom. | Recompute affected statistics, including `df.var(axis=None)` and covariance matrices. Scaling recovers results that fit, including window covariances whose sum overflows before division. Standard deviation and standard error can fit even when the variance does not. Whole-column variance skips `volas.NA` by default, propagates valid `NaN` under the default `nan_policy="propagate"` (pass `nan_policy="omit"` to skip `NaN`), and returns `NaN` for a retained infinity. Whole-column covariance drops pairs with either value `volas.NA`, propagates valid `NaN` under the default `nan_policy="propagate"`, and returns `NaN` if a retained pair contains infinity. |
| Extreme finite inputs to `Series.corr()`, `rolling().corr()` or `ewm().corr()`, or to `ewm().std()` | Correlations could be zero, ±1, infinity or NaN because a moment overflowed or underflowed. Windowed correlations could also round outside `[-1, 1]`. EWM standard deviation could be infinity or zero because its variance left the float range. | Recompute affected correlations and EWM deviations. EWM can keep a decayed second moment outside float64 long enough to recover a representable deviation or correlation. Rolling and EWM correlations stay in `[-1, 1]`. Whole-column correlation still treats infinity in the input as a value. |

#### Very small prices and near-zero thresholds

- Before: the fixed TA-Lib threshold `1e-14` could treat nonzero terms on small-price
  instruments as zero. For example, BOP could read the whole bar as flat.
- Now: `bop`, `accbands.upper` / `.lower`, `ultosc`, `kama` and `beta` use exact zero
  tests for the affected terms (bar range, sum of high and low, true-range sum, sum
  of one-bar changes and previous price, respectively). The smoothed true-range
  threshold for `plus_di`, `minus_di`, `dx`, `adx` and `adxr` scales with price below
  magnitude `1`. It retains the TA-Lib threshold at magnitude `1` or above.
- To do: regenerate these outputs where a guarded term used to fall below `1e-14`.
  Include `ma` and `mavp` with KAMA (`matype=6`), and every `apo`, `ppo` or `macdext`
  line that uses a KAMA stage. The input price alone is an approximate guide. The
  actual condition is the size of the term the indicator tests.

#### Hilbert and MAMA at extreme price scales

- Before: the period discriminator's products could underflow or overflow. At
  exceptionally large prices the input smoother or phase sums could also overflow.
- Now: the discriminator scales its products when needed, and prices above
  `2^1000` take a scaled path through the transform. Period and phase recover their
  representable values, and the price-valued lines follow the input's scale,
  including subnormal prices after a large prefix in HT Trendline, MAMA and FAMA.
- To do: regenerate `ht_dcperiod`, `ht_dcphase`, `ht_phasor` and `ht_phasor.quadrature`,
  `ht_sine` and `ht_sine.leadsine`, `ht_trendline`, `ht_trendmode`, `mama` and `mama.fama`,
  and MAMA-type `ma` or `mavp` (`matype=7`) on such histories. Examples include price series scaled by
  `2^-900`, `2^-1000` or `2^1000` from ordinary OHLC prices, or histories whose
  price scale changes by hundreds of powers of two.

#### Price combinations, flows and running state at the float limit

- Before: arithmetic on finite inputs could produce infinity, NaN or zero even
  where the final value fit in float64. A running total could stay infinite after
  returning to range. CCI could give zero when its sum of deviations overflowed.
- Now: affected operations recover representable values. An out-of-range total
  reads as infinity on the affected row and can return to a finite value later.
  An infinite price or volume at input is a valid IEEE float value that participates
  and propagates through floating-point arithmetic rather than being treated as
  missing data (use `isfinite()` or explicit filtering if infinities should be
  excluded).
- To do: rebuild the following lines where their intermediate arithmetic left the
  float range. For a recursive line, include subsequent rows or recompute from the
  original history.

| Arithmetic at risk | Previous behavior or affected directives | 4.0 behavior and what to do |
| --- | --- | --- |
| Adding, subtracting or weighting prices near the float64 limit | `avgprice`, `medprice`, `typprice`, `wclprice`, all `pivot_points` and `cdp` lines, `dkx` and `dkx.ma`, `relative_vigor` and its signal, `cci`, `hma`, and the middle and weak `mike` lines. | These recover representable results from oversized intermediate values. |
| Prices whose direct sum overflows before computing the midpoint | `midpoint`, `midprice`, `donchian.middle`, Ichimoku Tenkan, Kijun, Senkou A and Senkou B, and the midpoints inside TTM Squeeze, Supertrend, SMI and EMV. | These use the finite midpoint wherever it fits, with the same warm-up and displacement. |
| Four-term smoothing in `swma`, `relative_vigor` and its signal | Doubling a price could overflow before division by six. Overflow recovery could round differently from the same expression at an ordinary scale. | Representable weighted averages are recovered in the same operation order as at ordinary scale. Antisymmetric windows return positive zero. Recompute affected averages and the RVI lines that use them. |
| Overflow in a reciprocal or scale ratio | Williams %R, ASI, BETA and EMV. | These recover the finite result when an intermediate quotient exceeds the float range. This includes zero covariance in BETA and a nonzero subnormal result in EMV. |
| Premature rounding of a scale factor | EMV and Keltner width. | EMV retains the effective `volume / 1e8` scale through the subnormal range. Zero-range bars with positive volume contribute zero, including after an oversized midpoint change. Keltner width defers overflow of twice a finite multiplier until after projection, preserving a finite result or correctly signed infinity where applicable. |
| A ratio formed from individually overflowing price combinations, ranges or sums | `bop`, `accbands.upper` / `.lower`, `chop`, `vortex`, `brar`, `ultosc`, `vr`, `cog`, `bbi` and the strong `mike` lines. | These recover representable results. The fixed power-of-two scaling used by some of these can change the last bits when nonzero operands enter the subnormal range. For a 16-term scaling factor this can happen below `2^-1018`. |
| Overflow in a seed sum, recursive step or a combination of smoothed values | `ema`, `smma`, `dema`, `tema`, `t3`, `trix`, `atr`, `natr`, `rsi`, `cmo`, the Wilder-smoothed directional indicators (`plus_di`, `minus_di`, `dx`, `adx`, `adxr`), `macd` lines, `keltner` lines and `kcw`, and forms using the affected moving-average stages. | These recover representable results from oversized intermediate values. |
| Extreme price–volume products, money-flow or return intermediates, and totals that cross the float limit | `vwma`, `mfi`, `cmf`, `emv`, `iii`, `wvad`, `nvi`, `pvi`, `pvt`, `obv`, `ad`, `adosc`, `wad`, `asi` and `efi`. A tiny range or prior close can overflow the quotient even when the final flow or index is finite. | These recover that finite product where applicable. III and the other indicators using AD's close location also retain positive subnormal ranges that could round away when prices were scaled. |
| An overflowing true range, net change, total absolute difference, or ratio intermediate | ATR, NATR, Keltner, KAMA and its MA-type 6 consumers, `dev`, `bbw`, RSV, KDJ, Stochastic and Williams %R. | ATR retains the scaled range through smoothing and lets NATR and Keltner use it before rounding. The other listed indicators return the representable results. |
| Finite prices with an overflowing difference, or a TSI percentage with an overflowing numerator | `rsi`, `cmo`, `crsi`, both `stochrsi` lines, `tsi`, `stoch_momentum` and its signal, `relative_vigor` and its signal, both `brar` lines and `beta`. | These recover representable results. |
| An overflowing directional movement, true range, high–low range, or sum of price differences | `plus_dm`, `minus_dm`, `plus_di`, `minus_di`, DX, ADX, ADXR, both Vortex lines, CHOP, IMI, ULTOSC and Mass Index. | `plus_dm` and `minus_dm` can return to a finite value after an oversized gap. The other listed indicators recover representable ratios that could previously be wrong, infinite or NaN. |
| Oversized intermediates in Supertrend and TTM Squeeze | A range, channel boundary or regression input could overflow before comparison or fitting. | Supertrend uses the carried ATR to calculate both the trailing line and its direction. `ttm_squeeze.on` compares exact channel half-widths near the boundary at every scale, and the squeeze momentum regression keeps oversized differences until the fitted value is read. |
| Extreme prices or volumes in `vwma`, `mfi` and `efi` | A volume sum or typical price could overflow, or a nonzero price–volume product could round away. An overflowing money-flow subtotal could give NaN only on the resumed path. | Prices and volumes are scaled separately. VWMA recovers the weighted average, and MFI preserves the price direction even if the first typical price overflows and recovers the ratio from scaled subtotals in batch and continuation. EFI carries an oversized force through the EMA so cancellation can return a finite value. |
| Oversized window terms, cumulative increments or trailing stops | An intermediate could overflow before averaging, comparing or continuing. | EMV and both outer Acceleration Bands recover finite window means. ASI and WAD retain oversized increments through accumulation. SAR and SAREXT preserve the initial direction comparison and recover the stop projection across opposite-sign prices. SAREXT can continue from a reversal offset whose stop itself exceeds float64. |
| An overflowing candle body, shadow, span or threshold, or a subnormal shadow threshold | Candle geometry could leave the float64 range or a positive threshold could round to zero. | Candlestick patterns (`style.<pattern>` and `cdl.<pattern>`) retain the geometry through the pattern comparisons, including thin-shadow tests such as Marubozu. Recompute these signals on affected OHLC windows. |
| Subnormal price differences in `wvad`, `iii`, `ad`, `adosc` and `cmf` | Scaling could round away a difference before computing flow. | The per-bar flow uses the original differences while they fit. |
| Subnormal widths in Stochastic and `stoch_momentum` (SMI), or subnormal mean deviation in CCI | A nonzero width or deviation could round away or lose precision before the final ratio. With `d=1`, a much wider previous window could also erase the SMI denominator. | The ratios preserve small price differences. SMI with `d=1` uses the current window directly, including across sharp changes in width. Recompute affected Stochastic, CCI and SMI lines, including the SMI signal. |
| Subnormal weights or sums in Vortex, BRAR, VR or RVI | Rounding the weighted terms or separate means first could produce NaN or a wrong ratio. | The ratio retains the small contributions, including the half-weight of unchanged-price volume in VR and the weighted price differences in RVI. |
| Cancellation in both weighted RVI means | Batch calculation could produce NaN where appending the same data recovered a finite ratio. | Direct calculation and append both recover the ratio from the original prices. Recompute affected `relative_vigor` and `relative_vigor.signal` rows. |
| A small observation after a large prefix in period-one EMA, EFI, RSI, CMO or TSI | Cancellation or a historical scale could erase the current nonzero input. | The period-one stages use the current input. Recompute affected indicators. |
| Extreme finite inputs in KAMA, SAREXT, KST, KDJ or Connors RSI | Downward KAMA efficiency could exceed one. SAREXT could lose its extreme point at unit acceleration. Weighted sums and one-bar returns could overflow before the result or rank was formed. | KAMA bounds efficiency in both directions. SAREXT uses the extreme point at unit acceleration before applying the stop limit. KST and KDJ recover representable projections, and Connors RSI preserves the ordering of extreme price ratios. |
| Extreme price ratios in HV, extreme ATR or multipliers in Keltner, or extreme cancellation in COG | A price ratio could overflow or underflow before the logarithm. A Keltner width could round away before division or a zero multiplier could spoil the middle-band value on the outer lines. A COG residual could be lost. | HV keeps the finite log return, Keltner recovers representable width and a zero multiplier gives outer bands equal to the basis, and COG preserves a representable residual after cancellation. |

See [Missing values and exact window sums](indicator-inputs.md) for the arithmetic
and missing-input rules.

### pandas compatibility and array interop

#### Datetime text, timezones and cumulation

| Operation | Before | 4.0 and what to do |
| --- | --- | --- |
| Plain `%f` in `to_datetime(format=...)` | Digits were an integer nanosecond count, so `.5` meant 5 ns. | Digits are a fraction of a second, so `.5` means 0.5 s. Use nine digits (`.000000005`) for 5 ns. Up to nine digits plus any trailing zeros are exact; nonzero digits beyond the ninth decimal place raise `PrecisionLossError` (coerced to NA under `errors='coerce'`). |
| Offset directly after a date, such as `2024-01-01+08:00`, `2024-1-1+08:00` or `2024/01/01-05` | The parser could reject the text. A `.loc` bound like `'2024-01-02-03'` could mean the hour starting at 03:00. | Offsets are accepted. `'2024-01-02-03'` denotes the exact instant `2024-01-02T00:00-03:00`, including in label slices. Use `'2024-01-02 03'` for the whole 03:00 hour. |
| `cumulate` or live folding in `1d`, `3d`, `1w`, `1M` or `1y` across a local midnight fall-back | The bucket could move backwards and raise. | Repeated late-evening wall times after the first midnight stay in the new day and its enclosing period. Recompute affected bars, for example for historical `America/St_Johns`, `America/Goose_Bay` or `America/Moncton` data. |
| Names of cumulative indexes | A fresh or restarted aggregate could take its index name from the incoming fine bar. | The first aggregate row uses the destination index name. An open aggregate keeps its index name when it starts a later period. |
| Non-native byte order `datetime64` columns or index arrays | The wrong instant could be read. | Values are read in the array's byte order, including strided inputs. Remove any compensating byte swap and rebuild data imported with misread instants. |
| `tz_localize`, `tz_convert` on a frame or Series, and `read_csv(tz=...)` | These accepted zone strings only. | They also take `ZoneInfo` and other `tzinfo` objects. Zone strings are trimmed, so `' UTC '` works. A bad object raises `TypeError` explaining the accepted timezone types. |
| `Timestamp` arithmetic | Subtracting a naive timestamp from an aware one could give a duration. Some timedelta operands raised. An integer count outside int64 could raise `TypeError`. | Mixed naive/aware subtraction raises `TypeError`. `ts ± timedelta` and `timedelta + ts` work with `datetime.timedelta`, including `pandas.Timedelta.min` when the result is in range. An integer count outside int64 raises `OverflowError`. |
| `value_counts()` on datetimes | The result could inherit the Series row index zone or fail with a generic index-order error. | Result labels are UTC. If their requested order cannot form an increasing datetime index, the operation raises `TypeError`. Use `Series.value_counts(sort=False)` when distinct timestamps first appear in time order. |
| Writing a changed value into a forming row already folded from multiple fine bars | Earlier code could write the aggregate directly. The pre-release error advised re-sending a bar at the same timestamp without naming which timestamp. | `ValueError` says to write to closed rows or “re-send the latest fine bar with corrected values”. Re-send at the latest fine bar's timestamp. Re-sending a same-period snapshot replaces the whole row while it is the only held bar. See [live cumulation](cumulation.md#writing-to-a-time-frame-frame). |
| `repr(TimeFrame.D1)` | `TimeFrame.1d`. | `TimeFrame.D1`. Use `str(TimeFrame.D1)` for the stable interval label `'1d'`. |

#### Selecting, assigning and converting data

| Operation | Before | 4.0 and what to do |
| --- | --- | --- |
| Label slices in `.loc` (rows, columns, reads and writes), `Series.loc` or `df['a':'b':s]` | The step could be silently ignored. | A positive or negative step follows pandas-style label slicing. Zero raises `ValueError`, a non-integer raises `TypeError`, and reversing multiple datetime rows raises `ValueError` to preserve increasing order. Remove a workaround that applied the step a second time. |
| Column slices on empty frames and slices with out-of-range endpoints | Some slices could panic, including `.loc[:, :]` on a frame without columns. | Empty selections work, and bounds produce a valid half-open span internally. Label slices still include an existing stop label. Remove panic-specific workarounds. |
| `DataFrame.replace` and `Series.replace` with mixed kinds | Numbers could be treated as epochs in datetime columns, and text that failed datetime parsing or an instant tested against a numeric column could raise. | Matches respect the column's kind. Unparseable text and numeric scalars do not match datetime cells, and instants do not match numeric cells. Use an instant or a parseable datetime string to match datetime data. |
| `df[df] = v` and `s[s] = v` on boolean data | Self-mask assignment raised `TypeError`. | It applies the boolean mask, including when the target is the mask. An intermediate mask copy is optional. |
| `DataFrame({}, index=...)` and column assignment on a frame with rows and zero columns | Construction could raise, or assigning a wrong-length column could change the row count and discard labels. | Construction preserves the supplied rows and index. Wrong-length assignment raises `ValueError` and preserves the frame. Supply a column of matching length. |
| `Series.mode()` and frame `nlargest` / `nsmallest` | Tied modes followed appearance order. Frame top-N selection could include missing or NaN rows inconsistently. | Tied modes sort by value. Frame `nlargest` and `nsmallest` exclude both `NA` and `NaN` rows, returning at most the available non-missing, non-NaN rows. |
| `clip` with a NaN bound or a bound beyond float32 | NaN bounds could turn bool values into `True` or promote ints. An oversized float32 bound could cast to infinity. | NaN acts as an absent bound, and a finite bound outside float32 range promotes the result to float64. Remove any compensating casts or sentinels. |
| Text `astype('float32')` | An out-of-range number could become infinity, and parsing through float64 could round twice. | Rounding goes directly to float32. Out-of-range numeric text raises `OutOfBoundsError` (`OverflowError`), including text too large for float64. Explicit infinity literals still work. |
| NumPy array columns and mixed scalar inputs | Some multidimensional arrays were flattened, and some integer scalar variants silently overflowed or lost bits. | Each array supplying a column must be 1-D, and each array inside a list of scalar values must be 0-D. Integer scalars outside int64 raise `OutOfBoundsError` (`OverflowError`). Inexact promotion of present integers to float64 raises `PrecisionLossError` (`ValueError`), including when a typed mask declares float64. |
| NumPy byte-string and void scalars (`np.bytes_`, `np.void`, zero-dimensional `S` or `V` arrays, masked or not) as cells, fills, replacements, list values and operands | A void value was parsed as float text: `np.void(b"1.5")` wrote `1.5` into a numeric column through cell writes, `append`, `fillna`, `where` / `mask`, `replace`, `isin` and list construction. Other bytes raised `ValueError` or an unrelated `TypeError`, after the value was copied. A masked zero-dimensional byte-string or void array was read as a missing cell, so it silently wrote a missing value. | Each of these raises `TypeError` (“NumPy byte-string and void values hold bytes, and bytes have no volas dtype”) before the value is read, as a byte-string or void array does. A masked zero-dimensional byte-string or void array raises it too, as a masked byte-string or void array does. Decode text to `str` first, and write `None` or `volas.NA` for a missing cell. Zero-dimensional Unicode and `StringDType` arrays stay text cells and are never read as numbers. |
| Masked zero-dimensional complex and `timedelta64` arrays as cells, fills, replacements, list values and operands | A masked one was read as a missing cell: cell writes, `append`, `fillna`, `where` / `mask`, `replace`, `isin`, list construction and arithmetic used a missing value, and comparisons raised the missing-value comparison `TypeError` ("cannot compare with a missing value …"), while whole-column assignment and a masked complex or `timedelta64` array raised `TypeError`. | Each raises the `TypeError` an unmasked one raises (“complex values have no volas dtype …”, “timedelta values have no volas dtype …”) before its mask is read. Write `None` or `volas.NA` for a missing cell, or convert the value explicitly. |
| Direct datetime inputs | A pandas datetime Series or tz-aware DatetimeIndex could raise during construction. A volas datetime Series used as `index=` could lend its original row timezone. | Direct pandas inputs convert native-unit UTC values. A pandas DatetimeIndex used as `index=` preserves its timezone. A volas Series used as `index=` gives a naive index, like `set_index`. |
| `round(decimals=...)` | NumPy integer scalars were rejected and Python bools were treated as decimal counts. | Frames and Series accept `__index__` counts and reject bools. |
| Datetime fill and scalar column assignment | `fillna` on datetime columns could reject Python and NumPy instants. Assigning a datetime or missing scalar as a whole column could raise. | `fillna` accepts `datetime`, `date` and `np.datetime64` as well as `Timestamp` and datetime strings. `df[col] =` a `Timestamp`, `datetime` or `date` broadcasts a datetime column. `None` or `volas.NA` broadcasts an all-NA `float64` column (`isna()` is all `True`, `isnan()` is all `False`). |
| Numeric NumPy arrays in a non-native byte order (`>f4`, `>i4`, `>u8`, `>u4` … on a little-endian machine) | `>f4` and `>i4` widened to float64 and int64, `>u8` raised a misleading `TypeError` about 1-D arrays, while `>f8` and `>i8` kept their dtype. | Every non-native numeric array is read in its byte order and keeps its dtype as a native array would: `>f4` is float32, `>i4` int32, unsigned arrays widen to int64 (a `uint64` value past int64 raises `OverflowError`). Remove casts that compensated for the widening. |
| NumPy `ndarray` subclasses as column data | The constructor called the subclass's own `copy`, `astype` or `view`. An override returning the original array could make volas read the wrong values, and an `astype` returning itself recursed until the process crashed. | An array is read by its own dtype, shape, strides and memory, and NumPy's own methods are used where a cast is needed; no subclass override is called. A subclass that changed values through `copy` or `astype` must convert explicitly before construction. |
| NumPy `ndarray` subclasses as assigned values, fills and operands | A subclass whose `ndim` property returned 0 or raised was taken for a scalar: a one-element array was broadcast over a whole column (and accepted by cell writes, `append`, `fillna` / `where` / `mask`, `replace`, arithmetic and comparisons). Another object's `ndim` or `dtype` property raising was read as "no array". | An array is classified by NumPy's own rank and dtype, so a subclass is the array it is and a length mismatch raises `ValueError` as for a plain `ndarray`. An error raised by another object's `ndim` or `dtype` (other than `AttributeError`) propagates. |
| `Timestamp` compared with an `ndarray` subclass | The subclass's `shape`, `dtype` or `__array_ufunc__` could decide the result, which kept the subclass type (`np.matrix`) for nanosecond and generic units; an object claiming `__class__ = np.ndarray` compared as an array. | The array compares as its base `ndarray` and the result is a plain `ndarray` of its shape; an object that is not an array compares as any other object. |
| Non-list sequences of column values, such as a `deque` | Some sequences bypassed list validation, so masked cells could be read by value or numeric values could be silently rounded. | Sequences such as `deque`, `range`, pandas sequences and any object with `__getitem__` (registered as a `collections.abc.Sequence` or not) follow list rules. Masked cells and `volas.NA` are missing; an integer outside int64 raises `OutOfBoundsError` (`OverflowError`), a mixed int/float input with an integer that cannot be represented exactly raises `PrecisionLossError` (`ValueError`), and a `Decimal` raises `UnsupportedDTypeError` (`TypeError`). Convert values explicitly to the intended dtype before passing them. |
| A NumPy masked array whose masked cells hide values no column holds (a `uint64` past int64, a `datetime64` past the nanosecond range, an arbitrary object) | The whole underlying array was converted first, so a hidden value raised `OverflowError` or `TypeError`. | A masked cell is missing and its hidden value is never read, for arrays and for a masked scalar assigned as a column. Nothing to change. |
| A pandas `uint64` Series as column data | It raised `TypeError` saying column values must be a 1-D array. | It is read like a NumPy `uint64` array: it widens to int64 when every value fits, else raises `OverflowError`. |
| Undocumented masked 3-tuples `(values, mask, dtype)` and non-`ndarray` `tolist()` / unsigned array-likes as column data | Public column entries intercepted `(values, mask, dtype)` 3-tuples (an internal `from_pandas` channel) and recursively re-entered column coercion on nested tuples, non-`ndarray` `tolist()` / `astype("int64")` returns and stateful list elements, which could overflow the native stack (`SIGSEGV`). | `DataFrame.from_pandas` builds nullable columns directly in Rust and public column entries treat any tuple as an ordinary sequence of cell values (use lists with `None` / `volas.NA`, `numpy.ma.MaskedArray`, `from_pandas` or `from_arrow` for masked columns). Non-`ndarray` `object` array-likes must return an exact `list` from `tolist()`, non-`ndarray` unsigned array-likes convert through `numpy.asarray` to a 1-D unsigned array instead of calling `.astype("int64")`, and list scalar / missing-symbol normalization runs at most once per call; invalid returns raise `TypeError`. |
| `np.asarray(df, dtype=...)` / `np.asarray(s, dtype=...)` with a subarray dtype such as `'(2,)f8'` | It raised `ValueError`, although `to_numpy` accepted the same dtype. | It returns what `to_numpy(dtype=...)` returns. |
| Aware `Timestamp` equality and hashing at a repeated wall clock | Equal instants in different zones could hash differently. | Aware `Timestamp` objects compare by instant and use its UTC hash at whole-microsecond precision. An ambiguous local `datetime` of either fold compares unequal. Convert it to UTC to use the same dict or set key. |
| `df.loc['2024-01', col] = value` and `s.loc['2024-01']` on a `DatetimeIndex` | The assignment raised `KeyError` (“invalid datetime label”) and `Series.loc` did not read a period, although `df.loc['2024-01', col]` did. | A year or month key selects its period's rows for reading and writing, on a frame and on a Series. |
| `df.drop(labels, errors='ignore')` with a label the index cannot hold (`'x'` on an integer index, `10**30`, text that is no date) | It raised `KeyError`. | Such a label is absent and is ignored; `errors='raise'` still raises `KeyError`. |
| `df.append({})` on a `RangeIndex` frame | It appended no row. | It appends one row whose data columns are all missing, as a dict leaving out some columns does. |
| `index=` labels mixing a plain `datetime.date` with aware instants | The date was ignored by the zone check, so naive and aware labels mixed silently. | A `date` is a naive wall clock: mixing it with aware labels raises `ValueError`, as a naive `datetime` does. Localize first. |
| `DataFrame(df)` or a Series operand while volas is reading or writing that object (from code volas calls, such as an operand's `__float__`) | Copying a frame being read raised `TypeError` (“data must be a dict…”); an object being written was misread as another kind. | A frame being read is copied. An object being written raises the borrow's `RuntimeError` (“Already mutably borrowed”). Avoid re-entering an object that is being modified. |
| `Series.reset_index(drop=False)` when index and Series names own the same directive identity (for example `MACD` and `macd`) | It could produce a frame with conflicting columns. | It raises `ValueError` naming the conflicting columns and the shared directive identity. Rename one before resetting, or use `drop=True` if the index values are unnecessary. |
| `requested_schema` passed to `Series.__arrow_c_array__` / `DataFrame.__arrow_c_stream__` (as `pa.array(s, type=...)` and `pa.table(df, schema=...)` do) | It was ignored: the native types were exported and the consumer's cast decided, so a frame request with another field count or other names failed later in pyarrow's cast, and a direct protocol call with such a request succeeded. | A request that is another representation of the same data is still served by the native types. An incompatible request raises `DTypeError` (a `TypeError`, "incompatible Arrow requested_schema: …"): a frame request with another field count, other names or another order, a non-struct frame request, or a type outside the column's value family (for example `string` for a number column, an integer for a bool or datetime column, a number for a `str` column, a nested type). Cast after export (`pa.table(df).cast(...)`, `pa.array(s).cast(...)`) for such conversions, and pass a schema capsule (not a `pyarrow` object) when calling the protocol directly. |
| `Series` unary minus, explicit float array conversion and pandas export | `-s`, `s.__array__(dtype=float)` and `s.__array__(dtype=np.float32)` could fail, and `Series.to_pandas` was unavailable. | These operations are available. `Series.to_pandas(dtype_backend='numpy_nullable')` is the default backend (`'numpy'` and `'pyarrow'` remain explicit choices). Use the direct methods where you previously constructed an array or a one-column frame first. |

#### NumPy operators, reductions and missing values

| Operation | Before | 4.0 and what to do |
| --- | --- | --- |
| Series binary operators with an ndarray, list or tuple | Operations such as `s + array`, `s == list` and `s & array` could raise. With a NumPy array or scalar on the left, the result could be an ndarray. | Operators pair array-like operands by position and return a Series. A different length raises `ValueError`. With `Series.__array_priority__ = 1000`, NumPy defers to Series even for `array > s` or `array == s`. Call `np.asarray` on the result if an ndarray is required. Direct ufunc calls such as `np.add(s, 1)` and `np.sqrt(s)` still return arrays. |
| Series arithmetic with a masked NumPy scalar | The hidden value could participate, or `np.ma.masked` could warn and become float NaN. | The scalar is treated as `volas.NA`. The result is all missing, with the same dtype as arithmetic with `volas.NA` (for example integer addition keeps its dtype, and true division produces floats). Fill missing operands explicitly if the result needs a value. |
| Series arithmetic with an integer outside int64 | A scalar could be silently rounded to float64. | A scalar such as `2**63` can be used as float64 when exact. Rounding a finite operand such as `2**63 + 1` raises `PrecisionLossError` (`ValueError`) with “not exactly representable”. Rescale or convert explicitly if approximation is intentional. |
| `np.sum`, `np.prod`, `np.mean`, `np.min`, `np.max`, `np.any`, `np.all`, `np.var` and `np.std` on a Series or frame | NumPy's reduction keywords could raise `TypeError`. | These call the matching method. On a frame the default NumPy reduction is over numeric and bool cells, skipping text and datetime columns. NumPy variance and standard deviation use `ddof=0`. Use the method for the sample form (`ddof=1` by default) or specify `ddof` explicitly. |
| Series reduction methods | NumPy-style keyword arguments were unavailable. | The nine methods in the preceding row accept `axis=0` or `None` and `keepdims=False`. The two logical methods accept `out=None`. The other seven also accept `dtype=None` and `out=None`, and `var` / `std` accept `ddof`. Supply the default keyword values when adapting generic NumPy callers. |
| DataFrame reduction methods | The methods reduced per column and generally rejected `axis=`. | `sum`, `prod`, `mean`, `median`, `var`, `std`, `sem`, `skew`, `kurt`, `min`, `max`, `any` and `all` take `axis=0` for a Series or `axis=None` for a scalar. The NumPy-dispatched methods also accept `keepdims=False` and `out=None`, and the seven numeric ones accept `dtype=None`. `var` and `std` take `ddof`. `count`, `nunique`, `idxmax`, `idxmin` and `quantile` take only `axis=0`. |
| Bool ndarray storage where a true byte is greater than 1 | Columns or masks could be misread. | Every nonzero byte is `True`. Rebuild any data or mask read with the old interpretation. |
| Explicit float or complex export from a Series or `exec` containing datetime NaT | The signed int64 epoch sentinel could appear as about `-9.22e18`. | NaT becomes NaN, as for a frame. Use `np.isnan` to detect it, or use `na_value` to supply a specific value. Integer targets can still use the integer sentinel where supported. |
| Explicit temporal export from a float or bool column (`to_numpy` or `exec`) | Non-finite float values could be cast inconsistently (for example `+inf` could become a date near the upper bound), and bool values were coerced as 0/1 ticks. | Exporting any floating-point or bool column to a `datetime64` or `timedelta64` target raises `DTypeError` (`TypeError`) because floating and bool values have no temporal unit; convert explicitly first (e.g. via `to_datetime` for float epochs, or `astype('int64')` for explicit integer ticks). Exporting a float64 Series with an explicit float64 target returns an owned array with the same values. |

#### CSV input and output

- Before: `index_col=False` could select column 0 and `True` could select column 1.
  Missing-value matching trimmed cell whitespace first.
- Now: `False` works like `None`, while `True` raises `ValueError`. Missing tokens
  are matched exactly. For example, `' '` and `' NA'` remain text unless listed in
  `na_values`. A whitespace-bearing token in a declared date column can now fail
  to parse. A whitespace cell in a numeric column can make it a text column.
- To do: use an integer position or column name to select an index, and normalize
  input whitespace or list the exact variants you want recognized as missing.

| Operation | Before | 4.0 and what to do |
| --- | --- | --- |
| A CSV record of one empty field | `to_csv` wrote a blank line, which readers skipped. An index-only export had a trailing separator and could read back with an extra empty column. | The lone empty field is written as `""`. Index-only records contain just the index field. Remove workarounds that inserted or removed separators, and update byte-level expectations. |
| CSV separators and records with no fields | `to_csv` could accept separators such as an empty string and produce blank records with `index=False` and zero selected columns. `read_csv` checked only the separator's byte length. | Both methods require one byte other than a double quote, CR or LF. An invalid separator raises `ValueError` with “sep / delimiter must be a single-byte character other than a quote or a line break”. Use a comma or tab, for example. For export, select a column or write the index, otherwise `ValueError` says “a record with no field cannot be read back”. |
| A CSV with a header and no data rows, read with `index_col` | An inferred empty float64 column could not become an index, and a missing name could be inserted silently. | An existing column gives an empty integer index, or an empty datetime index if parsed as dates. A missing name raises `KeyError`. |

### Errors and messages

| Operation | Before | 4.0 and what to do |
| --- | --- | --- |
| Reading a missing, inaccessible or directory path with `read_csv`, or failing to write `to_csv(path)` | File failures were commonly surfaced as `ValueError`. | Catch `OSError` or the corresponding subclass, such as `FileNotFoundError`. It carries `errno` and `filename`. Malformed CSV data can still raise `ValueError`. |
| Looking up an unknown bare name such as `df['Close']` | The error could say `unknown command "close"`. | `DirectiveValueError` keeps the original spelling and says that `"Close" is neither a column nor a built-in command`. Update literal message matches. |
| Constructing a datetime index that is out of order or contains NaT | Messages could blame `time_frame` on an ordinary frame. | Messages say the `DatetimeIndex` must be strictly increasing or must be without NaT. Sort by time and remove NaT labels before construction. |
| Invalid timezone keys, non-canonical case aliases, or unreadable zone files | Low-level errors could mention a local path or an embedded NUL; on case-insensitive file systems (such as macOS APFS), case aliases like `'america/new_york'` resolved and were cached permanently as separate zones. | Invalid, non-canonical-case, or unreadable zones raise `ValueError` naming the unknown timezone on every platform and data source. Named IANA keys use forward slashes and exact canonical case (`'America/New_York'`). |
| NumPy arrays as individual labels on an integer index | Non-scalar or non-integer arrays could leak NumPy's `TypeError`, even in `drop(errors='ignore')`. | Label-based entries (`.loc`, `.at`, `drop`, label slices) match labels by value equality and never call `__index__` or `__float__`: on integer indexes, Python `int` (excluding `bool`), Python `float`, NumPy integer/float scalars, and unmasked zero-dimensional integer/float arrays are numeric labels (finite integral floats inside `int64` match their equal integer label; ordered slices compare numeric bounds exactly without rounding large integer labels to `float64`). Other objects and arrays used as individual labels are absent and follow the ordinary `KeyError` rule (ignored by `drop(..., errors='ignore')`). |
| `datetime64` or `timedelta64` values outside the supported nanosecond range, or `Timestamp(10**20)` | Depending on the path the operation could wrap, panic or raise `TypeError`. | These raise `OverflowError`. Check the range and catch `OverflowError` when reading external timestamps or durations. |
| Comparing a Series (including `between`) or a DataFrame's cells with `None`, `volas.NA`, `pd.NA` or a masked NumPy scalar | A masked scalar could compare by its hidden value. Earlier versions raised `TypeError`. | Comparisons involving any missing operand follow three-valued logic and return a nullable `bool` result containing `volas.NA` (ordinary and directive comparisons alike); valid `NaN` compares per IEEE 754. Use `isna()` or `notna()` to test missingness directly. |
| Masked NumPy scalars in positions, slices or `read_csv(index_col=...)` | The hidden value could be used as an integer position, and a label slice such as `df.loc[::step]` used it as its step. | `TypeError` says “a masked value is not a position”. Supply an unmasked integer or omit an optional bound. |
| A bool as a slice bound or step (`df.iloc[True:]`, `s[::np.bool_(True)]`, `df.loc[::np.bool_(True)]`) | A positional slice read `True` as 1, and a label slice refused only a Python `bool` step. | `TypeError` says the slice bound or step “must be an integer, not a boolean”, for Python and NumPy bools alike. Pass an integer. |
| An integer position or slice step past the machine word (`df.iat[10**30, 0]`, `df.iloc[:, 1::10**30]`, `df.loc[::10**30]`) | A position raised `TypeError` or `KeyError`; a positional step could panic or select a wrong position, and a label step raised `TypeError`. | A position out of range raises `IndexError`, as any out-of-range position does. A step past the word selects what a Python list selects: the first position only. |
| A negative count argument: `ddof` of `var` / `std`, `window=`, `max_lookback=`, `max_rows=` / `min_rows=` of `to_string` | It raised `OverflowError` from the unsigned conversion. | `ValueError` names the argument (“ddof must be >= 0”; a window “must be a positive integer”). Update exception handlers. |
| Masked NumPy scalars in `Timestamp(...)`, integer or datetime `.loc` labels, or Timestamp addition/subtraction | The hidden value could be used as the label, epoch or duration. | Construction and label lookup raise `ValueError` with “a masked value is not a valid timestamp”. Arithmetic raises `TypeError` listing the accepted Timestamp operands. Pass a present label, instant or duration. |
| Booleans as epochs, offsets or positions | `Timestamp(True)` and `ts + True` could treat `True` as 1 ns. A boolean in a position list could be treated as 0 or 1. | Mixed position lists such as `df.iloc[[0, True]]` raise `TypeError` like a scalar bool position, with “a boolean is not a row position”. Use integer positions or a separate boolean mask. Datetime cell writes and datetime label lookup also reject bools. Use integer nanoseconds or an accepted duration for timestamp arithmetic. |
| `drop(axis=...)` or frame reductions with unsupported axes | `drop` could take an unsupported axis as a row operation, and reductions could reject the keyword itself. | Use `0` or `1` for `drop`. A row-wise reduction (`axis=1`) raises `ValueError` explaining supported axes. `count`, `nunique`, `idxmax`, `idxmin` and `quantile` reject `axis=None` with `No axis named None for object type DataFrame`. |
| Bytes, timedelta data, or non-1-D object arrays supplied as column data | Bytes could become integer byte values, timedeltas could become floats, and scalar or multidimensional object arrays could panic. | These inputs raise `TypeError`. Decode bytes or explicitly unpack the desired numbers, choose a numeric unit for duration columns, and pass a one-dimensional array for a column. |
| Unaligned or irregularly byte-strided input, or invalid `fill_into(out)` arrays | Reading or writing the memory could be invalid, including writes into a read-only output or into a view that reaches one element through two indices. | Inputs are read safely element by element where supported, otherwise raise `TypeError`. `fill_into` rejects read-only arrays with `ValueError`, and rejects unaligned or non-element-strided layouts and views with a zero or overlapping stride (`np.lib.stride_tricks.as_strided(buf, (3, 2), (0, 8))`). Use a writable, aligned float32 or float64 matrix of the requested shape that holds every cell once; C order, Fortran order and reversed or skipping views all work. |
| Malformed Arrow C-Data arrays: a negative or huge `offset` or `length`, a null count above the length or without a validity bitmap, missing buffer or child pointers, a buffer or child count that does not match the format and schema, a misaligned string offsets, string view or string view size buffer, a negative last string offset or string view buffer size, a string view outside its declared buffer, a schema that gives a column children, nests a dictionary or points back at itself, a validity bitmap with null cells under a declared null count of 0, a null or misaligned struct pointer (a capsule payload, stream, child or dictionary), or an array capsule overlapping its schema capsule | Some reached Python as `PanicException` (not an `Exception`), others were accepted as an empty or null-free column; a string view array with a negative buffer size could read memory outside the array or crash the process, and a self-referencing schema overflowed the stack. A null count of 0 over a bitmap with nulls imported the null cells as the values under them (and let a null stream row through); misaligned pointers were dereferenced, and an overlapping capsule pair crashed the process. | They raise `ValueError` naming the malformed field. The struct fields, and the values arrow-rs's import itself reads (a string array's last offset, a string view array's buffer sizes), are checked before arrow-rs reads anything; every other value is checked before it is used. How much memory backs each buffer cannot be checked and is the producer's guarantee: see the [Arrow import trust boundary](interop.md#arrow-import-trust-boundary). An Arrow type volas does not import (for example `fixed_size_binary`, `fixed_size_list` or `decimal64`) raises `UnsupportedDTypeError` (`TypeError`) naming its C format, `unsupported Arrow column format "w:64"`, before arrow-rs reads its buffers. Fix the producer; well-formed arrays, including zero-length slices of a larger string array, import as before. |
| Arrow C-Stream schema metadata, and dictionary-encoded string columns that expand past available memory | Stream imports parsed the schema metadata volas never uses, so a malformed metadata block raised `ValueError` and a huge declared entry count could abort the process; a string column whose expanded cells could not be allocated aborted the process. | Metadata is ignored: the stream imports by names, types and nullability. An expansion past the import's [memory budget](#arrow-imports-refuse-data-past-a-memory-budget) raises `ValueError` (`the Arrow import would materialize N bytes, over …`) before anything is allocated. Nothing to change for well-formed producers. |
| Arrow table batches with their own dictionaries, empty UTF8 or LargeUTF8 dictionary slices, out-of-range stream batch windows, or oversized bufferless null columns | Combining batches could exhaust the dictionary key type and raise `PanicException`. Empty dictionary slices could raise `ValueError`, while the invalid stream window and huge null column could panic. | Compatible batches can be read with their own dictionaries under the [new ownership rules](#choose-when-to-copy-imported-data). An empty string dictionary imports as missing values. A batch window outside a child raises `ValueError` with “the window … is outside child … of … cells”. A null column past the import's [memory budget](#arrow-imports-refuse-data-past-a-memory-budget) raises `ValueError` with “the Arrow import would materialize N bytes”. Fix invalid inputs at the Arrow producer and remove exception handling for panics. |
| A float or bool array as `index=` (`DataFrame`, `DataFrame.from_pandas`), a column or index of a dtype volas has no dtype for (complex, `timedelta64`, NumPy byte strings or void records), or a `dtype=` / `astype` cast the column dtypes refuse (datetime to float, float32, int32 or bool, text to bool, an int32, float32, float64 or bool column to an epoch `datetime64[unit]`) | Every column and the index were read in full, and earlier columns cast, before the dtype was refused, so an error of another input's values, the index length mismatch, or the `MemoryError` of an input past the host's memory could be reported instead. | The same `TypeError` is raised from the dtypes alone, before any value is read or any column cast, ahead of value errors, the index length check and the `MemoryError` an input past the host's memory raises. The dtype refused is the dtype the input is read as: a pandas int32 or float32 `Series` or `Index` keeps its width, as a NumPy array of it does, so `DataFrame({'a': s}, dtype='datetime64[s]')` refuses it as `astype` does ("cannot read a int32 column as an epoch timestamp …"). Cast it to int64 first, or use `to_datetime` for float epochs. Nothing else to change unless code matched the other error. |
| Re-entering the same DataFrame or Series in a conversion callback during assignment | A borrow panic could reach Python as `PanicException`. | Read-only access to the same DataFrame or Series is allowed during assignment conversion. A conflicting mutation raises `RuntimeError`. Move that mutation outside the callback. |
| Mutating a `dict` passed to `DataFrame(dict)` or `append(dict)` in a conversion callback or from another thread | PyO3's dict iterator panicked and surfaced `PanicException` (not an `Exception`), or read a torn mix of keys before and after the mutation. | Dict inputs are snapshotted once before converting values, so construction and append read one instant of the dict and never raise `PanicException`. |
| `head`, `tail`, `shift` and `diff` at the minimum signed machine integer | Negating the count could panic. | `head` and `tail` clamp the count as for other very large negative counts. Oversized shifts and differences produce missing values. Remove the special case for that integer. |
| `to_csv(float_format=...)` with precision above 1074 | It could attempt a huge allocation. | It raises `ValueError`. Cap the requested precision at 1074. |
| A directive with a lookback beyond `2^60 - 1` on a 64-bit build, or a period longer than the available data | Lookbacks could wrap, and a large period could panic, allocate by period size or produce a premature value. | An impossible lookback raises `DirectiveValueError`, including through `directive_lookback`. A valid period longer than the input yields NA until warm-up. Shorten the lookback or provide enough data. |
| Replay after discarding needed leading rows, or replay with zero rows | Replay could return an inexact answer, and an empty result could be float even for a different directive dtype. | A replay without the required history raises `cannot recompute ... exactly`. Supply the original history or declare the directive before truncating. Empty results retain the directive's dtype. |

#### Exceptions raised during conversion and fills

- Before: an exception raised by an input's conversion code could be swallowed or
  replaced with a generic `TypeError`, `IndexError` or `KeyError`. `fillna`, `where`
  and `mask` could ignore an invalid or misaligned fill when there was nothing to fill.
- Now: exceptions from conversion hooks such as `__float__`, `__index__` or
  `__iter__` propagate when raised during construction, writes, append, `isin`,
  `replace`, operators, positional selectors and slice steps, timestamp arithmetic, or
  CSV parameter parsing. Label lookups match by equality and never call `__index__`
  or `__float__`.
  Conversion probes can still reject incompatible values.
  `fillna`, `where` and `mask` validate the fill object and require alignment for
  Series operands even on a no-op. `Series.fillna` also checks the fill dtype
  with no missing cells or with `limit=0`, for both scalar and Series values.
  `DataFrame.fillna` checks dtype compatibility for columns that need filling.
  `where` and `mask` check the replacement dtype where the condition selects it.
- To do: handle the original exception and pass a supported fill value (a number,
  bool, string, instant, `volas.NA`, or — for `Series.fillna` / `where` / `mask` — an
  aligned `Series`). An unsupported fill now raises a `TypeError` that lists the
  categories accepted by that method and names the received type.
  A number in a datetime fill raises `fill for a datetime column must be a Timestamp,
  a datetime or a datetime string, not a number`. A one-dimensional array is no
  longer interpreted as an NA scalar, and single-cell writes reject arrays.

### Python integer arguments and time boundaries

- Counts, sizes and axes use `__index__` and propagate its exceptions. Python
  and NumPy bools and masked NumPy scalars raise `TypeError`. Pandas accepts
  `head(True)`; use `head(1)` for that count in volas. In `read_csv`,
  `index_col=np.bool_(False)` now works like `index_col=False`.
- Use `append` with indexed rows to populate an empty time-frame frame or an
  empty windowed frame with an explicit non-range index. A first column on an
  empty range-indexed windowed frame now compacts its history before returning.
- A time-frame rollover keeps the target's zone and index name on its open
  bars, including across pickle. Passing a zoned pandas Series as `index=`
  preserves its dtype's timezone.
- Pass a datetime scalar to `fillna` or `replace`, or an aligned volas Series to
  `Series.fillna`. NumPy time arrays and pandas containers are excluded from
  the scalar path. `Timestamp` compares Python datetimes at their exact
  offsets, across the Python year range, and propagates conversion errors.
- A DataFrame (volas or pandas) or any non-1-D array-like used as a column,
  sequence or one-dimensional selector raises `TypeError`. A volas boolean frame
  remains a cell mask for `df[mask] = value`.

### Pickle, copy and held snapshots

#### Copy and pickle support

- Before: `pickle.dumps`, `copy.copy` and `copy.deepcopy` could raise `TypeError`
  on volas objects, and class metadata reported `builtins`.
- Now: these entry points work on `DataFrame`, `Series`, `Row`, `Timestamp`,
  `TimeFrame` and `NA`. `NA` and `TimeFrame` keep their identity. A same-version
  frame round trip preserves its index, dtypes, time frame, window, cached columns
  and continuation state. Public classes report `volas_rs` as their module.
- To do: update code that matches qualified class names. For cross-version
  interchange, export the source data or drop the cached directive columns before
  pickling. A pickle from an incompatible format or schema version raises
  `ValueError` (`invalid volas pickle: format or schema version does not match`).
  Keep the original history if you need to rebuild the same indicators.
  See [Copying and pickling](dataframe-api.md#copying-and-pickling).
- The current pickle wire format (version 8) stores the live EMA and SMMA significands and their
  binary scales, including the EMA choice of `ma`, the Keltner middle line
  and EFI's force average.
  The binary scale occupies two 32-bit words. ATR, NATR, Keltner rails and
  width, and Supertrend snapshots also record their exact indicator parameters
  and the prior close used by true range. Time-frame snapshots record explicit
  aggregation overrides and the OHLCV defaults flag.
  Load older pickles with the version that wrote them and export the source
  columns before upgrading. The new reader raises `ValueError` for older formats.
- A pickled state is read like any other NumPy input: its arrays may arrive at any
  alignment or stride (protocol 5 buffers delivered at an odd offset by a transport)
  and bool bytes count by value. An array of the wrong dtype or a validity array whose
  length differs from the values raises `ValueError` ("invalid volas pickle: …").
- Before: a pickled continuation was trusted when read back, so an altered state
  could abort the process (a stage period sized an allocation), panic later
  (`PanicException`) or be kept. Now: each carried state, checkpoint, the rows before
  the frame and the `time_frame` state are admitted against the frame and the cached
  column's directive when read, and anything that is not the frame's own raises
  `ValueError` naming the field (`the frame's continuation is not its own: "state"
  of the cached column …`, `the time_frame state is not the frame's own: …`). This
  covers a variable-period average's shared input tail holding a non-finite value or
  fewer inputs than its widest stage reads, a stage whose complete-row count is not a
  whole number, a state that does not read every input its directive reads, a
  recursion's carried input rows holding a non-finite value, a
  cached column whose dtype is not the one its directive computes, a first present
  value outside `[since, frame end)`, positions past `2^53`, duplicate preceding rows
  for a column, and `checkpoint.raw` entries that duplicate a column, refer to
  a non-data column or have an incompatible dtype. Open bars must have a strictly
  increasing `DatetimeIndex` in the frame's zone. A `window` state is rejected if
  its margin is smaller than a cached column needs, it declares an uncached column
  or it holds rows at or past its drop bound (`the window state is not the frame's
  own: …`). For a cached dtype mismatch, the error is
  `invalid volas pickle: the cached column "…" holds X values, not the Y values its directive computes`.
  `pickle.dumps()` also raises this `ValueError` if a cached column has an
  inconsistent dtype. Rebuild from the original rows and re-pickle.

#### Live append while keeping a view

- Before: holding a Series, DLPack or Arrow export could force a copy of the
  whole column and index labels on each append, including nullable column masks
  and string index labels. Rewrites could repeatedly copy storage.
- Now: new rows are written after the held snapshot. For a nullable int, bool
  or string column the null mask needs at most one word copied on append. A rewrite
  of a held row copies the affected storage once until another snapshot is taken.
  Rewrites beyond a snapshot's rows are in place. A string column can also share
  storage with the string index when used in `set_index`, with snapshot semantics.
- To do: keep using held Series and exports as snapshots. Read again when you
  need fresh values. Workarounds that dropped snapshots before every append are
  optional. See [Interop](interop.md).

### Packaging, platforms and documentation links

| Area | Before | 4.0 and what to do |
| --- | --- | --- |
| x86-64 CPU support | Wheels built with a global FMA flag could fault with an illegal instruction on a CPU or VM without the feature. | Baseline x86-64 wheels run without FMA or AVX. On capable CPUs, runtime dispatch selects the FMA kernels, including captured-state SMA, triangular moving-average steps used by stochastic indicators and MAVP, supported rolling statistics and high-precision float32 rounding. The two paths use the same rounding and produce the same bits. Source builds use the same source and toolchain pin. |
| Release builds | Local upload targets could use local credentials. Workflows resolved actions from a branch or tag. The crate publishing order could put `volas-directive` before `volas-time`. | Local uploads are refused. The release workflow runs only on a tag push and pins Rust `1.96.0` and maturin `1.13.3`. The workflows pin actions to commit SHAs. When maintaining a fork, review the upstream revision and update the SHA and its source comment together. Crate publishing orders `volas-time` before its dependent `volas-directive`. The wheel smoke test uses the job's wheel, and the job checks artifacts for build-machine paths. Remove local upload steps from release tooling. |
| Wheel and source distribution contents | Wheels exposed build paths in some panic messages and SBOM references. Stubs could be duplicated. | Paths become `/cargo/registry/src/...` and `/volas/...`, with SBOM references under `path+file:///volas/...`. The wheel's type entry point is `volas_rs/__init__.pyi`, with `Timestamp` declarations in `volas/_timestamp.pyi`. The sdist carries `volas_rs.pyi`, `volas/_timestamp.pyi`, `rust-toolchain.toml` and `THIRD-PARTY-LICENSES.txt`. Wheels carry notices under `dist-info/licenses/` and list the license file in metadata. `volas-arrow` no longer declares `arrow-select` and the bundled notices drop it. Update tooling that checks the artifact or notice inventory. |
| Install metadata and build tools | Metadata marked the package OS-independent and exposed the `dev` and `benchmark` extras. Crates did not declare this Rust floor. | Classifiers name macOS, Windows and Linux. Use a source checkout with `pip install -e . --group dev` or `--group benchmark` (pip 25.1 or newer) for development or benchmarks. Use Rust 1.96 or newer for downstream crate builds. |
| Static types | Some stubs omitted supported inputs and result types, and typed `DirectiveError` as `Exception`. | `DirectiveError` subclasses `ValueError` and `volas.errors.VolasError`. Scalar types include NumPy scalars, datetime minima/maxima return `Timestamp`, Series assignment accepts scalars including datetime and `None`, `DataFrame.loc` accepts lists of labels, and `Timestamp.__str__` is declared. `fill_into(columns=...)` accepts string sequences and string/object `numpy.ndarray` inputs containing column names. Frame and Series fills annotate `None`, Python dates/datetimes and `np.datetime64`, and Series fills accept an aligned Series. Whole-frame reductions include `np.float32` when applicable, and `min` / `max` include `np.int32` and `NAType` (all-NA reductions return `volas.NA`). Re-run downstream type checks and remove casts or suppressions for the old stubs. |
| Documentation and tooling links | Python top-level functions lived in the DataFrame API page in the previous documentation layout. Indicator headings and some test names used earlier anchors or node names. Rust internals appeared on the PyPI home page. | Point links for `read_csv`, `to_datetime`, `directive_stringify`, `directive_lookback` and `tz_database` to [Top-level functions](functions.md). Use [Volas-exclusive indicators](indicators-volas.md) and [Built-in commands for statistics](indicators-statistics.md) in place of old `INDICATORS.md#user-content-indicator-*` links to those sections. Look up renamed headings or pytest nodes by behaviour. Rust internals are in the crate guide. |
| Developer and benchmark tools | The x86 FMA check lacked a standing local target. The benchmark suite had fewer held-view append cases, and a single-indicator report had a fixed list of phases. | `make x86-fma-check` is in the development guide. Benchmark selectors can pick up 28 more held-view append cases, and single-indicator reports list phases present in the measurements. Adjust tools that depend on the old node inventory or report shape. |

### Rust API and carried state

| Area | Before | 4.0 and what to do |
| --- | --- | --- |
| Indicator evaluation and resume | 3.x exposed low-level resume functions returning `(Vec<f64>, Vec<f64>)` and raw kernel modules. | Compute indicators in Rust through `volas::directive::{parse, execute}` with `volas::IndicatorOptions` for batch evaluation, and `volas::LiveFrame` for cached incremental continuation. Recapture persisted 3.x state before resuming. |
| Indicator zero-period checks | Some zero-period continuation calls still produced values or panicked. | Pass positive periods to `supertrend`, `stoch_momentum`, `adosc`, `kdj.k`, `kdj.d`, and `kdj.j`. The Rust facade rejects zero periods with `VolasError::Directive` when parsing, before any output is written. |
| Carried state layout and `ht_trendmode` | Older state used different layouts and invalid state could produce garbage or panic. | Discard persisted 3.x state and recapture from source data. `ht_trendmode` saturates its day count at `i32::MAX`. |
| Missing rows in ASI, HT_DCPERIOD, and MAMA continuations | A step could advance state on a missing row or use the wrong lag afterward. | A missing row outputs NA and preserves state under `Clock::Observations`. Later steps read the complete-row history. |
| Cached Rust state and checkpoints | Carried state could be read through a slice dereference. Constructors moved state words into shared storage without reporting allocation failure. | Cached directive state and incremental advancement moved from `DataFrame` to `volas::LiveFrame` (`LiveFrame::install_computed`, `LiveFrame::refresh_cached`), returning `Result` and charging allocations to the caller's `&mut MemoryBudget`. Internal checkpoint and state-buffer types are not part of the documented API. |
| Candle inputs and EMA cascades | Unequal OHLC lengths could panic or truncate, and an incomplete cascade could emit from an unseeded stage. | Candlestick directives validate equal OHLC column lengths and report a `VolasError::Shape` cause on mismatch. Multi-stage EMA directives wait for the final stage's first seed. |
| Empty MAXINDEX and MININDEX continuations | An expired absolute index could be moved to the current frame origin with its old extreme value. | An empty tail preserves the original state. The next row can rebuild the extreme from its window. |
| Missing extrema in `stoch_momentum` continuation | Continuation could emit a finite result at a row where the same high/low window gave NaN in batch. | Continuation propagates the window's missing extrema as batch does. Rebuild affected SMI outputs from the source inputs. |
| Price transforms and window dispersion | Price functions exposed separate complete-input variants, and generic EWM dispersion helpers were unavailable. | Compute price transforms (`avgprice`, `medprice`, `typprice`, `wclprice`, `pivot_points`, `cdp`) via `volas::directive::{parse, execute}`. Use `volas::compute::window` (`std`, `var`, `ewm_std`, `ewm_var`, `WindowRequest`) for generic rolling and EWM dispersion. |
| Command and subcommand spelling | Command names folded case but uppercase subcommands could fail to bind. | Commands and subcommands use the same ASCII case folding. For example, `MACD.SIGNAL` and `macd.signal` share a cached identity. Column names remain case-sensitive. |
| Legacy Rust directive helpers | `execute_refresh`, `execute_resume_one`, `execute_resume_one_node`, `execute_resume_default_series`, `execute_resume_default_series_one` and `execute_resume_value` were public. | Those helpers are removed. Use `volas::directive::execute` for batch execution and `volas::LiveFrame` for cached incremental updates. |
| `Buffer` and `IndexKind` storage | Explicit `IndexKind` labels were `Vec`s. | `IndexKind::Int64` and `IndexKind::Datetime` store `volas::Buffer<i64>` (`Buffer::from_vec` / `vec.into()`, `as_slice`, `len`, `is_empty`); `IndexKind::Str` stores `volas::StrBuffer` (`StrBuffer::from_vec` / `vec.into()` / `collect()`, `get`, `iter`, `len`, `is_empty`). `StrBuffer::iter` is exact-size. |
| Column validity reads | An out-of-bounds index could yield a bit or panic depending on the input and build. | `Column::is_valid` and masked `Validity::is_valid` panic on out-of-bounds reads in all builds, including for an all-valid column. An independent all-valid mask relies on its caller to provide the length. Check row bounds before reading. |
| Core table and error APIs | Column-less frames could admit wrong-length data, and file failures lacked a dedicated error variant. | `volas::DataFrame` is a pure tabular container (`DataFrame::set_column` checks existing row count). Add a `VolasError::Io(_)` arm to exhaustive matches. Live continuation and cached directive state live on `volas::LiveFrame`. `CombineOp::name` returns the canonical aggregator name. |
| Absolute frame positions | `DataFrame::with_origin` could change a frame's origin with cached directives or retained leading rows. | Absolute origin and carried history moved from `DataFrame` to `volas::LiveFrame` (read via `LiveFrame::origin` and `LiveFrame::logical_range`; construct bounded rolling frames via `LiveFrame::bounded`). Growing a frame past the representable end (`usize`, or `2^53` with cached directives) returns `VolasError::Overflow`. Python pickle uses integer positions for data-only frames and retains the 2^53 limit for frames with cached directive state. |
| Column roles and continuation | Marking or replacing a data column as computed could leave its raw input history in the continuation, which then failed to restore. | Column roles and continuation live on `volas::LiveFrame` (`LiveFrame::has_computed`, `LiveFrame::is_computed`, `LiveFrame::data_frame`). `LiveFrame::install_computed` releases the promoted column's raw lead history; if an active checkpoint or anchor reads the column, the operation returns `VolasError::Value` before making changes. |
| Forming-row and period folds | A fold could reuse a layout after computed roles were restored, or accept an interior row. An admitted period restart could change the running schema. | Rebuild fold layouts after restoring computed roles. Fold or refold only the last row. Use `volas::time::FormingBar` and `volas::time::Cumulator` for forming-bar state and period aggregation; reuse the aggregate's schema and operations when restarting a period, or build a new aggregate for a different schema. |
| Float export | Large int64 values could silently round in a floating-point export, and narrowing floats to `float32` / `float16` could overflow to `±inf`. | Python's default `DataFrame.to_numpy()` keeps native dtypes for homogeneous non-string matrices and exports mixed columns as `object`, preserving exact integers. An integer goes into a float target (`float64`, `float32`, `float16`) across `astype`, `to_numpy`, `exec(dtype=)`, `fill_into` and default exports — and a datetime value goes into a float export (`to_numpy`, `fill_into`, default exports; `astype` rejects datetime → float with `DTypeError`) — only if the target holds it exactly: every integer within `±2**53` (`float64`), `±2**24` (`float32`), or `±2**11` (`float16`) is exact; within the target's finite range, values needing more than 53 / 24 / 11 significant bits raise `PrecisionLossError` (a `ValueError`) unless the target holds them exactly (e.g. `2**60` → `float64` is accepted while `2**53 + 1` raises), whereas integers exceeding the `float16` finite range (`±65504`) raise `OutOfBoundsError` (`OverflowError`); pass `dtype='int64'` or `dtype='object'` for exact NumPy values. Finite floats past the `float32` or `float16` range raise `OutOfBoundsError` (`OverflowError`), while in-range floats round to nearest. In Rust, `Column::to_f64_vec` returns `Result`. |
| Rust computed columns | Registering a computed column on `DataFrame` took a name and a lookback and returned `()`. An unknown name could corrupt frame metadata. | Use `volas::LiveFrame`'s `LiveFrame::install_computed(&mut self, name, directive, options, budget) -> std::result::Result<(), ServiceError>` with a `volas::directive::Ast` to evaluate and install a directive column. Use `LiveFrame::bounded` to declare directives on a bounded window. An exclusive end beyond `2^53` reports a `VolasError::Overflow` cause. |
| Rust cached column refresh | `LiveFrame::refresh_cached` took `(only, window)` and allocated against an internal host-default memory budget. | `LiveFrame::refresh_cached(&mut self, only: Option<&str>, budget: &mut MemoryBudget) -> std::result::Result<RefreshOutcome, ServiceError>` uses the caller's budget. A whole-frame refresh publishes all changes together. `outcome.changed` is false when no change was published. |
| Rust continuation records | Callers could assemble individual state fields. | Use `LiveFrame::encode_continuation` and pass the returned `ContinuationBytes::as_bytes()` with the physical frame to `LiveFrame::restore`. The sole record format starts with `VOLASCT1`. |
| Rust live selections and forming periods | Callers assembled frame selection and period state independently. | Use `LiveFrame::select_rows` and `RowSelection` for visible positions. A contiguous selection continues from its source and a discontinuous selection starts at zero. `LiveFrame::with_forming_bar` attaches a forming period. The frame and period publish together when appending fine rows. |
| `LiveFrame` and `FormingBar` cloning | `LiveFrame` and `FormingBar` implemented `Clone` (infallible clones that could bypass caller memory budgets or panic on allocation failure). | `impl Clone for LiveFrame` and `impl Clone for FormingBar` are removed. Use `LiveFrame::try_clone(&self, budget: &mut MemoryBudget) -> Result<LiveFrame>` and `FormingBar::try_clone(&self, budget: &mut MemoryBudget) -> Result<FormingBar>` so every clone is fallible and charged to the caller's budget. |
| `Cumulator` streaming budget | `Cumulator::append` and its streaming siblings (`frame`, `last`, `into_parts`, `into_frame`) allocated against an internal host-default memory budget. | Start with `Cumulator::from_frame_in_budget(&fine, tf, spec, &mut budget)` to use the caller's ledger from the initial batch onward. `append`, `frame`, `last`, `into_parts`, and `into_frame` take `&mut MemoryBudget` explicitly. One-shot `Cumulator::from_frame`, `cumulate`, and `aggregate_period` use the host physical memory limit. |
| Memory-bounded allocations | Oversized allocations could be granted by an overcommitting host and kill the process when written. | Allocations whose quantized reservations exceed the active memory budget return `VolasError::Memory(Box<MemoryFailure>)` before reserving (with structured `origin: MemoryRefusalOrigin` — `ExplicitCap`, `HostCap`, or `Allocator` — plus `requested_bytes`, `additional_debit_bytes`, `available_bytes`, and `limit_bytes`). Clone `volas::MemoryBudget` (`tracked`, `with_cap`, `with_cap_and_quantum`, `try_tracked`, `try_with_cap`, `ledger_id`, `limit`, `quantum`, `report`, `reset_peak`, `try_reserve`) to share a ledger across threads or transactions; hold operator capacity in `volas::MemoryReservation`, backing-owner holds in `volas::MemoryHold`, and budgeted CSV text in `volas::HeldString`. One-shot construction and edits allocate against the host physical memory limit. |
| Rust CSV delimiters | The Rust CSV reader accepted reserved bytes as delimiters. | `volas::read_csv`, `volas::write_csv`, and `volas::write_csv_path` return `VolasError::Value` for a quote, carriage return, or newline delimiter. |
| Rust budgeted CSV I/O | CSV adapters assembled the index and date columns from intermediate tables. | Use `read_csv_path_in` or `read_csv_reader_in` with `CsvReadSelection` and a caller budget. Signed index positions resolve against the header width. An explicit index date parser takes precedence over a parser for that column in the date list. `write_csv_in` and `write_csv_path_in` accept a caller budget. A failed writer may have accepted bytes. |
| Wide `mavp` period ranges | Wide `mavp` ranges could consume memory in proportion to the requested period range or copy per-period history. | `mavp` bounds state by usable periods and stores the input tail once. Recursive stages advance using their kernel state, including the three sums per TRIMA stage. Cached recursive MAVP (including expressions that contain it) skips periodic anchors and builds its full state bank when a history boundary needs it. |

## NA and NaN migration

### Python data exchange

- `DataFrame.to_csv()` writes NA as an empty field by default (`na_rep=""`),
  including missing indicator warm-up rows. Valid floating-point NaN is written
  as `NaN`. `read_csv()` reads empty fields as NA and preserves valid NaN by
  default. Entries in `na_values` match the original field including whitespace.
  Use `nan_to_na=True` to import valid floating-point NaN as NA.
- NumPy datetime `NaT` imports as NA in plain arrays and in unmasked slots of
  masked arrays. Masked slots import as NA without reading their payloads.
- For a Series or DataFrame, `to_pandas(dtype_backend="numpy")` raises
  `PrecisionLossError` (a `ValueError`) when a nullable integer column must
  promote a value to float64 that `float64` cannot hold exactly (every integer
  within `±2**53` is exact; outside, values like `2**53 + 1` raise while exact
  values such as `2**60` are accepted). The default `numpy_nullable` backend
  keeps nullable integers and their precision.
- An empty time-aware DataFrame preserves its original fine-bar column order,
  dtypes and time index across derivation and pickle round trips. The first
  append is validated against that schema. Recreate stored frames from their
  original input data for pickle state version 9. [Copying and pickling](dataframe-api.md#copying-and-pickling)
- Use the Series, DataFrame and Row conversion methods directly. The
  `_export_plan` and `_export_catalog` methods have been removed.

### Rust column APIs and checked computation

- `volas::compute::window` exposes checked rolling, expanding, and EWM window
  functions and `WindowRequest`. For paired `WindowRequest` operations
  (covariance and correlation), pass the second column as `Some(other)` to
  `run`.
- Pass `volas::IndicatorOptions` as the third argument to
  `volas::directive::execute`. Its defaults propagate valid NaN and use
  observation clocks (`Clock::Observations`) for recursive indicators and finite
  windows.
- `volas::time::Cumulator::into_parts(self, &mut budget)` (along with `append`,
  `frame`, `last`, and `into_frame`) takes `&mut MemoryBudget` and returns
  `Result<(DataFrame, Option<FormingBar>)>` (the aggregated frame and the
  optional open-period forming bar). [Live cumulation](cumulation.md#live-cumulation-api)

## Exception taxonomy and `volas.errors`

- Conversion, import, export and argument failures now follow a first-principles
  exception taxonomy exposed through `volas.errors` (see [Errors](functions.md#errors)):
  every domain exception inherits both `volas.errors.VolasError` and its
  corresponding Python built-in exception (`TypeError`, `OverflowError`, or
  `ValueError`). The full `volas.errors` hierarchy is `VolasError`,
  `DTypeError`, `UnsupportedDTypeError`, `OutOfBoundsError`,
  `PrecisionLossError`, `InvalidCastValueError`, `DirectiveError`,
  `DirectiveSyntaxError`, and `DirectiveValueError`.
- **Static dtype / schema / argument-type mismatches (`DTypeError` / `UnsupportedDTypeError`, both `TypeError`)**:
  exporting a string column to a numeric, bool, or temporal target raises
  `DTypeError` (previously `ValueError` on some
  paths); exporting a datetime column to `timedelta64`, or a float or bool
  column to `datetime64` / `timedelta64`, raises `DTypeError`; an incompatible
  Arrow `requested_schema` on `Series.__arrow_c_array__` /
  `DataFrame.__arrow_c_stream__` raises `DTypeError`; passing a `str` `na_value`
  for a numeric or temporal target (such as `na_value='x'` for `datetime64`,
  previously `ValueError`) or an `int` `na_value` or cross-family `timedelta64`
  unit for a temporal target raises `DTypeError`; unsupported Arrow column types
  in `from_arrow` raise `UnsupportedDTypeError` (previously `ValueError`); bare
  NumPy exports of nullable integer or bool data raise `DTypeError`.
- **Magnitude / fixed-width range overflow (`OutOfBoundsError`, `OverflowError`)**:
  `±inf` converted to an integer dtype, fixed-width integer overflow, integers
  exceeding the `float16` finite range (`±65504`), finite floats past `float16`
  / `float32` range, and Arrow timestamp unit conversion overflow or valid
  timestamps hitting the `i64::MIN` `NaT` sentinel all raise `OutOfBoundsError`
  (an `OverflowError`).
- **Precision loss and illegal present values (`PrecisionLossError` / `InvalidCastValueError`, both `ValueError`)**:
  an in-range integer (across `astype`, cell writes and exports) or an exported
  datetime epoch nanosecond count goes into a float target (`float64`,
  `float32`, `float16`) only if the target holds it exactly — every integer
  within `±2**53` (`float64`), `±2**24` (`float32`), or `±2**11` (`float16`) is
  exact, and within the target's finite range a value needing more than 53 / 24
  / 11 significant bits raises `PrecisionLossError` unless the target holds it
  exactly (e.g. `2**60` → `float64` is accepted while `2**53 + 1` raises;
  integers exceeding `±65504` in `float16` raise `OutOfBoundsError`) — and
  non-integer floats (such as `1.5`) converted to an exact integer target also
  raise `PrecisionLossError` (previously `TypeError` or `OverflowError`);
  sub-unit remainder on NumPy `datetime64` / `timedelta64` input, export, or
  `na_value` (for example `Timestamp(np.datetime64(1001, 'ps'))`) now raises
  `PrecisionLossError` (previously plain `ValueError` on input); converting a
  valid `NaN` to an integer or `bool` target (including `astype('bool')` and
  `to_numpy(dtype='bool')`) or non-ASCII text to a NumPy `S` byte-string target
  raises `InvalidCastValueError` (previously `TypeError` on some paths).
- **Directive errors (`DirectiveError` / `DirectiveSyntaxError` / `DirectiveValueError`, all `ValueError`)**:
  `DirectiveError` joins the `VolasError` hierarchy while remaining a
  `ValueError` subclass, split into `DirectiveSyntaxError` (tokenizer / parse
  failures with line and column) and `DirectiveValueError` (unknown commands /
  columns or invalid directive binding / arguments). Errors raised while
  computing a bound directive keep their own class rather than being wrapped in
  `DirectiveValueError`.
- In Rust, update exhaustive matches on `VolasError` for the variants added since 3.0.4:
  - `VolasError` now carries core data-model errors only:
    `ColumnNotFound(String)`, `DType(String)`, `UnsupportedDType(String)`,
    `Shape(String)`, `Index(String)`, `Key(String)`, `Value(String)`,
    `Overflow(String)`, `PrecisionLoss(String)`, `InvalidCastValue(String)`,
    `Memory(Box<MemoryFailure>)`, and `DuplicateIndexLabel { label: String, position: usize }`.
    `VolasError::PlanExhausted` has been removed — delete any `PlanExhausted`
    match arm; inspect `MemoryFailure` (`message`, `explicit_cap`, `origin: MemoryRefusalOrigin`,
    `requested_bytes`, `additional_debit_bytes`, `available_bytes`, `limit_bytes`)
    on `VolasError::Memory`.
  - Standalone Arrow imports (`Series.from_arrow`, `DataFrame.from_arrow`) map
    `MemoryRefusalOrigin::ExplicitCap` and `MemoryRefusalOrigin::HostCap`
    refusals to `ValueError` (including quantized additional-debit wording when
    refused due to quantization or prior usage within the same import) and keep
    `MemoryRefusalOrigin::Allocator` OOM as `MemoryError`, while borrowed
    producer payloads (`copy=False`) charge `0` bytes.
  - Directive syntax and binding errors moved out of `VolasError` into
    `volas::directive::DirectiveError` (`Parse(String)` and `Directive(String)`).
  - File I/O errors moved out of `VolasError` (removing `VolasError::Io` and
    `IoFailure`) into `volas::IoError` (`Core(VolasError)` and
    `Io { path: Option<PathBuf>, source: std::io::Error }`), returned by
    `read_csv*` and `write_csv*`.
  - Time-frame and forming-bar errors live in `volas::time::TimeError`
    (including `CoarsenIncompatible` and `InvalidFormingBar`).
  - Directive execution and live services report `ServiceError` with typed
    `Core`, `Directive`, `Time`, `Bound`, `MissingInput`, `Conflict` (including
    `LiveConflict::StaleComputed`), and `Continuation` causes.
- **Duplicate index label error wording**: in Python, `DuplicateIndexLabel` now
  raises `ValueError` with the detail message directly (`cannot append a row
  labelled ...`) without a redundant `"value error: "` prefix.
- **Construction-time validation for datetime formats and frame options**:
  - In Rust, `Strftime::new_in_budget`, `Strptime::new_in_budget`,
    `datetime::strftime`, and `Column::dt_strftime` validate the format string
    eagerly and reject invalid formats immediately (including for `NaT` /
    all-missing columns or `DatetimeParseErrors::Coerce`); `Column::astype` /
    `Column::astype_in_budget` with `CastTarget::Ingest` defers constructing
    `Strptime` when a string column has no parseable value (empty, all-missing,
    blank/whitespace-only, or `NaT` text), returning an empty or all-missing
    datetime column. In Python, `Timestamp.strftime(fmt)` validates eagerly,
    while `Series.dt.strftime(fmt)` defers format validation on empty or
    all-missing batches and `to_datetime(..., format=fmt)` defers validation on
    batches with only missing, blank/whitespace, or `NaT` text (returning empty
    or all-missing output without raising); once a batch has at least one value
    to format or parse, both reject an invalid format immediately (including
    under `errors='coerce'`).
  - `DataFrame(data, cumulators=...)` without `time_frame=` and non-contiguous
    2-D selections naming cached directive columns now fail before materializing
    input data.
  - `drop_duplicates(keep='none')` and `duplicated(keep='none')` are now
    accepted via `DuplicateKeep::from_name`.
- **Removal of internal `_physical_height` hook and facade cleanup**:
  - `DataFrame._physical_height` has been removed from Python. Windowed frames
    expose their visible window through `len(df)` / `df.shape` (and in Rust via
    `LiveFrame::visible_view()` returning `volas::directive::VisibleView`, which
    replaces `LiveFrame::logical_range()`).
  - In `crates/volas`, duplicate re-exports (`directive::LiveFrame`,
    `time::CombineOp`, `time::TimeFrame`) were removed; `SharedIndex`,
    `MemoryBudget`, `MemoryReservation`, `MemoryHold`, `HeldString`,
    `MemoryReport`, `MemoryFailure`, `MemoryRefusalOrigin`, `IoError`,
    `directive::BoundedLookback`, `directive::BoundedOptions`,
    `directive::VisibleView`, `directive::ContinuationIndexKind`, and
    `directive::DirectiveError` are formally public without `#[doc(hidden)]`.
