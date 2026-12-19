# volas

English | [简体中文](https://github.com/kaelzhang/volas/blob/main/crates/volas/README.zh-CN.md)

A Rust-backed, OHLCV-shaped `DataFrame` for candlestick / market time-series, with a
technical-indicator **directive** engine.

volas is intentionally narrow — not a general-purpose DataFrame. It targets live OHLCV
pipelines: compute an indicator by naming its *directive* (`"ma:20"`, `"macd.signal"`,
`"close > open"`), and resample / cumulate bars to a coarser time frame.

```sh
cargo add volas
```

> There is also a Python package named `volas` — the same Rust kernels exposed via
> PyO3. See the [volas Python project on GitHub](https://github.com/kaelzhang/volas)
> and [`volas` on PyPI](https://pypi.org/project/volas/). It is a separate
> distribution from this crate; the directive vocabulary is identical across both.

## Quick start

```rust
use volas::{Column, DataFrame};
use volas::directive::{execute, parse};

// Build a frame from named columns (here just `close`).
let df = DataFrame::new(
    vec!["close".to_string()],
    vec![Column::f64(vec![1.0, 2.0, 3.0, 4.0])],
    None,
).unwrap();

// Compute an indicator by its directive string. `ma:2` is the 2-period SMA.
let directive = parse("ma:2").unwrap();
let ma = execute(&df, &directive, Default::default()).unwrap();

assert!(!ma.is_valid(0));             // the warm-up row is NA (no value yet)
assert_eq!(ma.to_f64_vec().unwrap()[3], 3.5);  // (3.0 + 4.0) / 2
```

## The data model

A `DataFrame` is a set of equal-length, named, typed `Column`s over a shared row
`Index`. A `Column` is a contiguous typed buffer; any cell can be `NA` (missing)
independently of its value — see [Missing values](https://github.com/kaelzhang/volas/blob/main/crates/volas/README.md#missing-values-na) below.

```rust
use volas::{Column, DataFrame, DType};

let df = DataFrame::new(
    vec!["open".to_string(), "close".to_string()],
    vec![
        Column::f64(vec![10.0, 11.0, 12.0]),
        Column::f64(vec![10.5, 10.5, 13.0]),
    ],
    None, // None => a default 0..n RangeIndex
).unwrap();

assert_eq!(df.height(), 3);
assert_eq!(df.width(), 2);
assert_eq!(df.names(), &["open".to_string(), "close".to_string()]);

let close = df.column("close").unwrap();   // -> &Column
assert_eq!(close.dtype(), DType::F64);
assert_eq!(close.to_f64_vec().unwrap()[2], 13.0);    // owned Vec<f64>
assert_eq!(close.as_f64(), Some(&[10.5, 10.5, 13.0][..])); // borrowed slice (F64 only)
```

Column constructors: `Column::f64`, `Column::i64`, `Column::bool`,
`Column::str`. Read values with `Column::to_f64_vec` (owned, checked float64 export), `Column::as_f64`
(borrowed, `None` for non-`f64`), `Column::is_valid` (per-cell NA check),
`Column::len`, and `Column::dtype`.
Checked float64 exports accept an integer or datetime epoch nanosecond count
only if `float64` holds it exactly (every integer within `±2**53` is exact;
outside, exact values such as `2**60` succeed while inexact values such as
`2**53 + 1` return `VolasError::PrecisionLoss`).
`Column::validity_mask(true)?` marks present rows in a dense boolean vector
(returning `Result<Vec<bool>>`). Use `Column::validity_mask(false)?` to mark
missing rows.

Origin tracking and cached directives live on `volas::directive::LiveFrame`
(also re-exported as `volas::LiveFrame`), keeping `DataFrame` a pure columnar
table. Create an unbounded live frame with `LiveFrame::new`, or a fixed rolling
window with `LiveFrame::bounded(frame, window, declared, options, budget)`.
Install additional cached directives with `LiveFrame::install_computed`, stream
new rows with `LiveFrame::append_rows` or `LiveFrame::append_folded`, and
advance stale cached columns with `LiveFrame::refresh_cached`. Inspect or fork
a live frame through `frame`, `into_frame`, `data_frame`, `height`, `width`,
`origin`, `logical_range`, `is_warmed`, `has_computed`, `is_computed`,
`has_stale_computed`, `slice_rows`, and `try_clone`.

Live streaming entries (`bounded`, `install_computed`, `append_rows`,
`append_folded`, `refresh_cached`, `slice_rows`, `try_clone`) take the caller's
`&mut MemoryBudget`, enforcing any cap across every live step; one-shot
construction and edits use the host physical memory limit. The exclusive end
`origin + height` must fit in a `usize`, and for a frame with cached directives
must also be at most `2^53`. `LiveFrame::append_rows` and
`LiveFrame::append_folded` reject a result past that limit with
`VolasError::Overflow` before publishing any row changes, and
`LiveFrame::install_computed` returns `VolasError::Overflow` if
`origin + height` exceeds `2^53`.

```rust
use volas::{Column, DataFrame, IndicatorOptions, LiveFrame, MemoryBudget};
use volas::directive::parse;

let mut budget = MemoryBudget::unbounded();
let initial = DataFrame::new(
    vec!["close".into()],
    vec![Column::f64(vec![1.0, 2.0, 3.0])],
    None,
).unwrap();
let mut live = LiveFrame::new(initial).unwrap();
let ast = (*parse("ma:2").unwrap()).clone();
live.install_computed("ma:2", ast, IndicatorOptions::default(), &mut budget).unwrap();

let more = DataFrame::new(
    vec!["close".into()],
    vec![Column::f64(vec![4.0, 5.0])],
    None,
).unwrap();
live.append_rows(&more, &mut budget).unwrap();
assert!(live.has_stale_computed());
live.refresh_cached(None, &mut budget).unwrap();
assert!(!live.has_stale_computed());

let ma = live.frame().column("ma:2").unwrap().to_f64_vec().unwrap();
assert_eq!(ma[4], 4.5); // (4.0 + 5.0) / 2
```

`DataFrame::series(name)` and `series_at(position)` carry the frame's checked
shape into a Series. `series_rows(name, start, end)` extracts only the final,
clamped row extent, without first cloning the full index. `series_at` panics for
an invalid column position, like indexing `columns()`. Arbitrary independent
parts still use checked `Series::new`.

`Column` storage and `Series` structure are opaque. Inspect a column with typed
slice accessors or its borrowed `ColumnView`; constructing that view cannot create
a `Column`. `Series::new` checks value / index lengths in every build, while
`name()`, `data()` and `index()` borrow its parts. Checked `Series::scatter`
writes selected values while preserving the structure and labels.

Explicit index labels are built with `Index::new(name, IndexKind::...)`. Datetime
labels must strictly increase and contain no NaT; integer and string labels must
be unique (their order is unrestricted). `DataFrame::new` validates its index too.
`Index::take`, `extend` and frame row selection return an error if the resulting
labels violate these rules. Sorting a datetime index backwards therefore fails.

`IndexKind::IntRange` is the compact stepped-integer representation that volas
can produce through row selection. Inspect it via `RangeLabels::parts` and use
`IndexKind::Int64` to supply explicit integer labels.

```rust
use volas::SharedIndex;
use volas::{Column, Index, IndexKind, Series, Tz};

let index = Index::new(Some("time".into()), IndexKind::Datetime(vec![1, 2].into(), Tz::Utc)).unwrap();
let series = Series::new(Some("close".into()), Column::f64(vec![10.0, 11.0]), SharedIndex::try_new(index).unwrap()).unwrap();
assert_eq!(series.name(), Some("close"));
assert_eq!(series.data().len(), series.index().len());
assert!(series.index().take(&[1, 0]).is_err());
assert!(Index::new(None, IndexKind::Int64(vec![1, 1].into())).is_err());
```

Rust writes validate the complete selection before publication: `Column::scatter`
checks positions and value counts, and `DataFrame::append` checks schema, values
and one index admission plan before committing. Live cumulation and forming-bar
updates are encapsulated in `volas::time::FormingBar` (`fold_bar` / `rollover` /
`refold`); internal fold layout and open-period helpers are crate-private.
Live cached-directive execution and bounded-window state live in
`volas::directive::LiveFrame` (re-exported at the facade root), keeping
`DataFrame` a pure columnar table.
`Series::from_column` and `DataFrame::from_columns` build checked positional
indexes from the admitted shape.
NumPy and DLPack exports dispatch the storage type once inside the Column owner.
DLPack tensors own shape and keepalive in the same allocation.
`Series::from_column` inherits the representable length of physical column
storage; arbitrary positional lengths remain checked.
Reduction admissions retain an immutable positions slice or an owned range.
`RowGroups::new` and `RowGroups::from_offsets` validate group counts, nonempty
groups and every position once; their immutable proof can reduce any column of
the admitted source height via `groups.reduce(&column, op)` or
`groups.reduce_with_spare(&column, op, spare_rows, spare_bytes)`. Arbitrary iterators
cannot supply either admission proof. Dense selections reuse finite-input facts;
sparse selections inspect only their selected values.

Grouped reductions go through `RowGroups::reduce` with a `volas::CombineOp`. Raw fold commits are private.

```rust
use volas::{Column, CombineOp, RowGroups};
let input = Column::i64(vec![2, 3]);
let buckets = [vec![0, 1]];
let groups = RowGroups::new(&buckets, input.len()).unwrap();
let sum = groups.reduce(&input, CombineOp::Sum).unwrap();
assert_eq!(sum.as_i64(), Some(&[5][..]));
```

### Missing values (NA)

Every column dtype uses a validity mask for missing cells. A fully valid column
needs no bitmap. Floating-point NaN and infinities can be valid values.
Use `is_valid` or `null_count` to inspect missing cells. Constructors such as
`Column::f64_with` and `Column::datetime_with` take values and a matching
`Validity`. Datetime constructors return `Result` and reject out-of-range valid
timestamps.

Extend a public column with `Column::append` and a typed missing column.
Raw missing-placeholder growth is internal to admitted frame writes.

```rust
use volas::Column;
use volas::Validity;

let mask = Validity::from_valid_iter(3, [true, false, true]).unwrap();
let prices = Column::f64_with(vec![1.0, 0.0, f64::NAN], mask).unwrap();
assert_eq!(prices.null_count(), 1);
assert!(prices.is_valid(0));
assert!(!prices.is_valid(1));
assert!(prices.is_valid(2) && prices.get_f64(2).is_nan());

// Every column dtype uses a validity mask; `from_options` builds one directly.
let volume = Column::i64_from_options([Some(100), None, Some(300)]); // cell 1 is NA
assert_eq!(volume.null_count(), 1);
assert!(!volume.is_valid(1));

// An explicit mask must cover exactly the values, else a shape error.
let checked = Column::i64_with(vec![100, 0, 300], Validity::from_valid_iter(3, [true, false, true]).unwrap());
assert_eq!(checked.unwrap(), volume);
assert!(Column::i64_with(vec![1], Validity::from_valid_iter(3, [true, false, true]).unwrap()).is_err());
```

In every build, out-of-range reads panic in `Column::is_valid`. A
`Validity::is_valid` read checks the backing bitmap's length when it has one. A
standalone dense mask has no length, so read it through its column to check bounds.

Indicator warm-up rows are NA too — e.g. a 2-period SMA has one NA row at the head:

```rust
use volas::{Column, DataFrame};
use volas::directive::{execute, parse};

let df = DataFrame::new(
    vec!["close".to_string()],
    vec![Column::f64(vec![1.0, 2.0, 3.0])],
    None,
).unwrap();
let ma = execute(&df, &parse("ma:2").unwrap(), Default::default()).unwrap();

assert!(!ma.is_valid(0));        // the warm-up row is NA
assert_eq!(ma.null_count(), 1);
```

## Indicators via directives

The directive engine is the primary way to compute indicators: `parse` a directive
string into an `Ast`, then `execute` it against a `DataFrame` to get a `Column`. This
covers **every** built-in indicator uniformly — see the full reference of all
directives in
[INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md).

```rust
use volas::{Column, DataFrame};
use volas::directive::{execute, parse, stringify};

let n = 40;
let df = DataFrame::new(
    vec!["open".to_string(), "close".to_string()],
    vec![
        Column::f64((1..=n).map(|x| x as f64).collect()),
        Column::f64((1..=n).map(|x| x as f64 + 0.5).collect()),
    ],
    None,
).unwrap();

// Single-output directive -> one Column.
let rsi = execute(&df, &parse("rsi:14").unwrap(), Default::default()).unwrap();
assert_eq!(rsi.len(), 40);

// Multi-output indicator: address each line by its sub-command.
let macd   = execute(&df, &parse("macd").unwrap(), Default::default()).unwrap();
let signal = execute(&df, &parse("macd.signal").unwrap(), Default::default()).unwrap();
let hist   = execute(&df, &parse("macd.histogram").unwrap(), Default::default()).unwrap();
assert_eq!((macd.len(), signal.len(), hist.len()), (40, 40, 40));

// A comparison directive -> a Bool column (usable as a row mask).
let bullish = execute(&df, &parse("close > open").unwrap(), Default::default()).unwrap();
assert_eq!(bullish.len(), 40);

// `@`-suffix picks input columns; canonical form drops a default input.
let ast = parse("ma:20@close").unwrap();
assert_eq!(stringify(&*ast), "ma:20");
```

A directive has the shape `name:arg0,arg1,...@col0,col1,...` — `name` is the indicator,
`:` arguments are its parameters, and `@` columns are the inputs (each with a sensible
default, e.g. `close`). Multi-output indicators expose each line as `name.subcommand`
(`macd.signal`, `boll.upper`, `kdj.k`). The exact arguments, defaults, and sub-commands
for all directives are in
[INDICATORS.md](https://github.com/kaelzhang/volas/blob/main/INDICATORS.md).

`volas::directive::parse` returns a validated, opaque `volas::directive::Ast`.
`execute`, `lookback`, and `stringify` all accept `&Ast`. `Render` is the sealed
input trait used by `stringify`.

A directive's lookback is available without executing it. Bounded frames use
it to size their retained history margin. For a 20-period SMA on complete data
the lookback is also its 19-row warm-up. The default KDJ lines use a 27-row
lookback and can publish starting with the first bar.

```rust
use volas::directive::{lookback, parse};

let ast = parse("ma:20").unwrap();
assert_eq!(lookback(&ast), 19); // a 20-period SMA has 19 warm-up rows
```

### Indicator options

The directive engine accepts independent validity and floating-point values.
`volas::IndicatorOptions` controls what each indicator does with valid `NaN`
(`NanPolicy`: `Propagate`, `Omit`, `Raise`) and whether missing rows advance its
`Clock` (`Observations` or `Positions`). On `Clock::Observations`, gaps leave the
recursive state unchanged. Positive and negative infinity participate as values.
See [Missing and non-finite inputs](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#missing-and-non-finite-inputs).

Direct int64 input to `increase` preserves exact integer order. These two
adjacent integers yield a missing Boolean followed by true in batch evaluation
and after a cached append.

```rust
use volas::{Column, DataFrame, DType, Index, IndexKind, LiveFrame, MemoryBudget};
use volas::directive::{execute, parse};

let prices = |start: i64, values: Vec<i64>| {
    let labels: Vec<i64> = (start..start + values.len() as i64).collect();
    let index = Index::new(None, IndexKind::Int64(labels.into())).unwrap();
    DataFrame::new(vec!["close".into()], vec![Column::i64(values)], Some(index)).unwrap()
};
let low = 1_i64 << 53;
let ast = parse("increase:1@close").unwrap();
let options = Default::default();
let batch = execute(&prices(0, vec![low, low + 1]), &ast, options).unwrap();

let mut budget = MemoryBudget::with_cap(1 << 20);
let mut live = LiveFrame::new(prices(0, vec![low])).unwrap();
live.install_computed("rising", (*ast).clone(), options, &mut budget).unwrap();
live.append_rows(&prices(1, vec![low + 1]), &mut budget).unwrap();
live.refresh_cached(Some("rising"), &mut budget).unwrap();
for column in [&batch, live.frame().column("rising").unwrap()] {
    assert_eq!(column.dtype(), DType::Bool);
    assert_eq!(column.len(), 2);
    assert!(!column.is_valid(0));
    assert!(column.is_valid(1));
    assert!(column.as_bool().unwrap()[1]);
}
```

## Generic rolling and EWM windows

`volas::compute::window` provides position-based rolling, expanding
(`window = usize::MAX`), and exponentially weighted (EWM) column statistics:

- **Typed requests**: `WindowRequest::Trailing` (with `WindowMetric` and
  `ReductionOptions`) and `WindowRequest::Ewm` (with `EwmMetric`, `Clock`, and
  `NanPolicy`). Execute on a column with `WindowRequest::run` (or `run_from`) or
  across every column of a `DataFrame` with `WindowRequest::run_frame`.
- **Convenience functions**: `count`, `sum`, `mean`, `min`, `max`, `median`,
  `mode`, `var`, `std`, `sem`, `dev`, `skew`, `kurt`, `nunique`, `quantile`,
  `rank`, `cov`, `corr`, `ewm_sum`, `ewm_mean`, `ewm_var`, `ewm_std`, `ewm_cov`,
  and `ewm_corr`.
- **Validation**: `validate_window`, `validate_alpha`, `validate_quantile`, and
  `validate_rank` check parameters independently of data. Invalid parameters
  (such as `window == 0`, `min_periods > window`, `alpha` outside `(0, 1]`, `q`
  outside `[0, 1]`, unsupported `RankMethod`, or mismatched pair lengths) are
  rejected before reading rows and returned as `Err(VolasError::Value(_))`.

```rust
use volas::compute::window::{self, ObsCount, RowSpan, WindowMetric, WindowRequest, WindowSpan};
use volas::{Column, MemoryBudget, ReductionOptions, VolasError};

let values = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
let mut budget = MemoryBudget::unbounded();

// Convenience function: 2-row trailing rolling mean.
let avg = window::mean(&values, 2, 2, ReductionOptions::default(), &mut budget).unwrap();
assert!(!avg.is_valid(0));
assert_eq!(avg.to_f64_vec().unwrap()[3], 3.5);

// Equivalent typed WindowRequest (supports centered windows and run_frame).
let req = WindowRequest::Trailing {
    span: WindowSpan::Fixed(RowSpan(2)),
    min_periods: ObsCount(2),
    center: false,
    metric: WindowMetric::Mean,
    options: ReductionOptions::default(),
};
let via_req = req.run(&values, None, &mut budget).unwrap();
assert_eq!(via_req.validity_mask(true).unwrap(), avg.validity_mask(true).unwrap());
assert_eq!(&via_req.to_f64_vec().unwrap()[1..], &avg.to_f64_vec().unwrap()[1..]);

// Invalid parameters fail before reading rows with VolasError::Value.
let err = window::mean(&values, 0, 1, ReductionOptions::default(), &mut budget).unwrap_err();
assert!(matches!(err, VolasError::Value(_)));
```

## Memory budgets

APIs that accept `&mut volas::MemoryBudget` (such as `volas::compute::window`
functions, `volas::LiveFrame`, `volas::time::FormingBar`, and
`volas::time::Cumulator` streaming methods) check covered allocations against
a ceiling and return `VolasError::Memory` before exceeding it.

- `MemoryBudget::unbounded()` — zero-allocation host-bounded convenience with
  no ledger (bounds allocations by the host's physical memory).
- `MemoryBudget::tracked()` — host-bounded budget with live accounting (inspect
  committed and peak bytes through its `BudgetLedgerHandle`).
- `MemoryBudget::with_cap(max_bytes: u64)` — caps allocations at
  `min(max_bytes, host_memory)` (never exceeding host physical memory).
- `BudgetLedgerHandle` — `MemoryBudget` is not `Clone`; construct or share a
  ledger across threads or concurrent transactions via
  `BudgetLedgerHandle::with_cap(max_bytes)`, `BudgetLedgerHandle::tracked()`,
  or `budget.shared_handle()`, then call `handle.open_budget()`.
- `handle.limit()`, `handle.committed()`, `handle.report()`, and
  `handle.reset_peak()` — inspect the effective ceiling, currently committed
  bytes, peak/refusal `MemoryReport`, and reset the recorded peak on a
  `BudgetLedgerHandle`.

In streaming sessions (`LiveFrame`, `FormingBar`, `Cumulator`), resident bytes
are the allocated capacity of data and state buffers, including spare capacity
in column, index, and continuation buffers. `handle.committed()` tracks that
capacity for objects attached to the ledger. Each live object, including derived
objects from `try_clone`, `slice_rows`, `bounded`, and `Cumulator::into_parts`,
holds its own reservation. Shared copy-on-write buffers are charged
conservatively at full capacity per holder. When head compaction or period
rollover releases capacity, the released bytes reduce `handle.committed()` and
become available again under the cap. Dropping an object refunds its
reservation.

Fixed per-object metadata, such as directive syntax trees, name tables, and
cached column descriptors, falls outside the reservation. Total heap use can
exceed the budget ceiling because it also includes those allocations.

Returned snapshots (`Cumulator::frame`, `Cumulator::last`, `Cumulator::into_frame`,
and emitted `FormingBar` rows) retain their charge on the supplied budget until
the last view of their storage drops. Shared backing capacity counts once per
ledger. Reservations are admitted before publishing state changes, so a failed
operation — including `LiveFrame::refresh_cached(None, budget)` — leaves both
the live object and `handle.committed()` unchanged.

```rust
use volas::BudgetLedgerHandle;

let handle = BudgetLedgerHandle::with_cap(64 * 1024 * 1024);
let _budget = handle.open_budget();
assert!(handle.limit() <= 64 * 1024 * 1024);
assert_eq!(handle.committed(), 0);
let report = handle.report();
assert_eq!(report.limit_bytes, handle.limit());
assert_eq!(report.committed_bytes, 0);
assert_eq!(report.peak_committed_bytes, 0);
assert_eq!(report.refusal_count, 0);
```

One-shot construction and edit methods such as `DataFrame::append`,
`Column::append`, `Index::new`, and `scatter` check covered allocations
against the host's physical memory. The caller's streaming cap applies to
methods that take its budget.

## Reading and writing CSV

```rust,no_run
use volas::{read_csv, ReadCsvOptions};

// Defaults: comma-separated, the first row is the header, standard NA tokens.
let df = read_csv("ohlcv.csv", &ReadCsvOptions::default()).unwrap();
println!("{} rows x {} cols", df.height(), df.width());
```

`path` is any `AsRef<Path>` (`&str`, `String`, `PathBuf`). Tune parsing via
`ReadCsvOptions` (`delimiter`, `has_header`, `na_values`, `keep_default_na`, and
`nan_to_na`). Empty fields are always missing. The defaults recognize built-in
missing markers, and `na_values` adds exact tokens. When writing a custom
`na_rep`, include it among the reader's active missing tokens to recover NA.
Floating NaN tokens are valid by default.

`read_csv` assigns a zero-based positional index. The writer defaults to
`index: true`, which emits the index as the leading CSV column. The reader
infers that column as data. To recover the original labels, reconstruct an
`Index` from the fields and supply it to `DataFrame::new`, parsing datetime
labels and restoring their zone as needed. Set `index: false` when the file
only needs data columns.

Stream a `DataFrame` to any `std::io::Write` with `volas::write_csv` or directly
to a file with `volas::write_csv_path`, configured via `volas::WriteCsvOptions`
and `volas::FloatFormat`:

```rust
use volas::{write_csv, Column, DataFrame, FloatFormat, WriteCsvOptions};

let df = DataFrame::new(
    vec!["close".to_string()],
    vec![Column::f64(vec![1.25, 2.5])],
    None,
).unwrap();
let opts = WriteCsvOptions {
    float_format: Some(FloatFormat::parse("%.2f").unwrap()),
    index: false,
    ..WriteCsvOptions::default()
};
let mut buf = Vec::new();
write_csv(&df, &mut buf, &opts).unwrap();
assert_eq!(String::from_utf8(buf).unwrap(), "close\n1.25\n2.50\n");
```

## Time-frame cumulation (OHLCV resampling)

Aggregate finer bars into a coarser `TimeFrame` (the source must have a
`DatetimeIndex`). The default OHLCV spec is `open`=first, `high`=max, `low`=min,
`close`=last, `volume`=sum.

Four one-minute OHLCV bars yield two five-minute bars labeled with the UTC
period starts, `00:00` and `00:05` on 1970-01-01. Both the one-shot call and
the budgeted constructor fold the input rows.

```rust
use volas::{Column, DataFrame, Index, IndexKind, MemoryBudget, TimeFrame, Tz};
use volas::time::{cumulate, AggSpec, Cumulator};

let index = Index::new(
    Some("time".into()),
    IndexKind::Datetime(vec![0, 60_000_000_000, 300_000_000_000, 360_000_000_000].into(), Tz::Utc),
).unwrap();
let fine = DataFrame::new(
    vec!["open".into(), "high".into(), "low".into(), "close".into(), "volume".into()],
    vec![
        Column::f64(vec![10.0, 11.0, 20.0, 21.0]),
        Column::f64(vec![12.0, 15.0, 24.0, 23.0]),
        Column::f64(vec![9.0, 8.0, 19.0, 18.0]),
        Column::f64(vec![11.0, 14.0, 22.0, 21.0]),
        Column::f64(vec![2.0, 3.0, 5.0, 7.0]),
    ],
    Some(index),
).unwrap();

let spec = AggSpec::ohlcv();
let batch = cumulate(&fine, TimeFrame::Min5, &spec).unwrap();
let mut budget = MemoryBudget::with_cap(1 << 20);
let live = Cumulator::from_frame_in_budget(&fine, TimeFrame::Min5, spec, &mut budget).unwrap();
let streamed = live.into_frame(&mut budget).unwrap();

for bars in [batch, streamed] {
    let IndexKind::Datetime(labels, Tz::Utc) = bars.index().kind() else {
        panic!("expected a UTC DatetimeIndex");
    };
    assert_eq!(labels.as_slice(), &[0, 300_000_000_000]);
    assert_eq!(bars.column("open").unwrap().as_f64().unwrap(), &[10.0, 20.0]);
    assert_eq!(bars.column("high").unwrap().as_f64().unwrap(), &[15.0, 24.0]);
    assert_eq!(bars.column("low").unwrap().as_f64().unwrap(), &[8.0, 18.0]);
    assert_eq!(bars.column("close").unwrap().as_f64().unwrap(), &[14.0, 21.0]);
    assert_eq!(bars.column("volume").unwrap().as_f64().unwrap(), &[5.0, 12.0]);
}
```

`TimeFrame` is an enum (`Min1`, `Min5`, `Hour1`, `Day1`, …) and also parses a label via
`TimeFrame::from_label("5m")`.

For incremental Rust input, `volas::time::Cumulator::append(&mut self, fine, &mut budget)`
retains the open period's fine bars inside a `volas::time::FormingBar`. Its streaming
materialization siblings — `frame(&self, &mut budget)`, `last(&self, &mut budget)`,
`into_parts(self, &mut budget)`, and `into_frame(self, &mut budget)` — also take the
caller's `&mut MemoryBudget`: `frame` returns an independent snapshot while the
cumulator remains usable, `into_frame` consumes the cumulator and returns a
detached frame, and `into_parts` additionally returns the open `FormingBar`
with its own retained reservation on the supplied budget. `FormingBar` exposes
`fold_bar`, `rollover`, `refold`, and `try_clone` for live forming-bar updates.

For streaming construction, use
`Cumulator::from_frame_in_budget(fine: &DataFrame, tf: TimeFrame, spec: AggSpec, budget: &mut MemoryBudget) -> Result<Self>`.
It ingests the initial batch and charges retained storage to the caller's ledger.
For a one-shot result, `Cumulator::from_frame(&fine, tf, spec)` uses the host
physical memory limit, as do `cumulate` and `aggregate_period`. Both constructors prepare
output capacity for consuming materialization and the first live append. A valid
empty datetime batch seeds the schema without opening a period. `append` requires
a nonempty batch. Errors in the open aggregate can be deferred until it is
requested or closed.

Starting from an empty datetime seed, `FormingBar::fold_bar` returns the first
coarse row in `FoldOutcome::Updated` with `replaced_last_fine: false`.
`FormingBar::rollover` can also open the first period and emit that row.

```rust
use volas::{Column, CombineOp, DataFrame, Index, IndexKind, MemoryBudget, TimeFrame, Tz, VolasError};
use volas::time::{cumulate, AggSpec, Cumulator, FoldOutcome, TimeError};

let bars = |labels: Vec<i64>, values: Vec<i64>| {
    let index = Index::new(None, IndexKind::Datetime(labels.into(), Tz::Utc)).unwrap();
    DataFrame::new(vec!["close".into()], vec![Column::i64(values)], Some(index)).unwrap()
};
let empty = bars(vec![], vec![]);
let first = bars(vec![60_000_000_000], vec![42]);
let tf = TimeFrame::Min5;
for use_rollover in [false, true] {
    let mut budget = MemoryBudget::with_cap(1 << 20);
    let spec = AggSpec::new(CombineOp::Replace, []);
    let cumulator = Cumulator::from_frame_in_budget(&empty, tf, spec, &mut budget).unwrap();
    let (coarse, forming) = cumulator.into_parts(&mut budget).unwrap();
    assert_eq!(coarse.height(), 0);
    let mut forming = forming.unwrap();
    let row = if use_rollover {
        forming.rollover(&first, 0, &mut budget).unwrap()
    } else {
        let FoldOutcome::Updated { row, replaced_last_fine: false } =
            forming.fold_bar(&first, 0, &mut budget).unwrap()
        else { panic!("expected first-bar publication") };
        row
    };
    assert_eq!(row.height(), 1);
    let IndexKind::Datetime(labels, Tz::Utc) = row.index().kind() else {
        panic!("expected a UTC DatetimeIndex");
    };
    assert_eq!(labels.as_slice(), &[0]);
    let close = row.column("close").unwrap();
    assert_eq!(close.as_i64(), Some(&[42][..]));
    assert!(close.is_valid(0));
}

let positions = DataFrame::from_columns(vec!["close".into()], vec![Column::i64(vec![42])], 1).unwrap();
assert!(matches!(cumulate(&positions, tf, &AggSpec::new(CombineOp::Replace, [])),
    Err(TimeError::Core(VolasError::DType(_)))));
```

Python's `DataFrame(data, time_frame=...)` displays already aggregated rows as
supplied. Folding a fresh or re-sent observation applies the aggregation options.
See [live cumulation](https://github.com/kaelzhang/volas/blob/main/docs/cumulation.md#live-cumulation-api).

`Column::reduce_selection` rejects out-of-range positions. An empty selection yields
`NA` by default. `CombineOp::Count` returns `0`, and `CombineOp::Sum` returns `0` when
`min_count=0`.
`time::aggregate_period` requires non-empty, strictly increasing, NaT-free datetime
bars within one period; ordinary `Index` and `DataFrame` construction always
enforce unique labels.


## Error handling

Fallible functions return `Result<_, VolasError>` (a single error enum; `RowGroups`
operations return `Result<_, (usize, VolasError)>` with the failing group index) — no
panics on bad input. Malformed syntax and unknown explicit commands are reported
at `parse`. Bare names are resolved against the frame during execution.

```rust
use volas::directive::{parse, DirectiveError};

let ok = parse("ma:2");
assert!(ok.is_ok());

assert!(matches!(parse("definitely_not_an_indicator:5"), Err(DirectiveError::Directive(_))));
assert!(matches!(parse("ma:)"), Err(DirectiveError::Parse(_))));
```

## Crate layout

- top level — the data model (`DataFrame`, `Series`, `Column`, `Index`,
  `RangeLabels`, `DType`, `Element`, `Scalar`, `Tz`, `ZoneRules`, `Validity`,
  `RowGroups`, `CombineOp`, `MemoryBudget`, `BudgetLedgerHandle`,
  `MemoryReport`, `IndicatorOptions`, `Clock`,
  `NanPolicy`, `ReductionOptions`, `LiveFrame`, `Result`, `VolasError`,
  `IoFailure`), CSV IO (`read_csv`, `ReadCsvOptions`, `write_csv`,
  `write_csv_path`, `WriteCsvOptions`, `FloatFormat`), and `TimeFrame`;
- `directive` — `parse` / `execute` / `stringify` / `lookback`, `Ast`,
  `Render`, `LiveFrame`, and `ServiceError`;
- `compute::window` — position-based rolling, expanding, and EWM window
  statistics (`WindowRequest`, `WindowMetric`, `EwmMetric`, window functions,
  and validators);
- `time` — time-frame cumulation (`cumulate`, `aggregate_period`, `Cumulator`,
  `FormingBar`, `CombineOp`, `AggSpec`, `TimeFrame`, `Span`, `FoldOutcome`,
  `TimeError`).

This crate is the sole user-facing entry point for the volas workspace behind
one dependency. Internal workspace crates and `#[doc(hidden)]` items are not
part of the documented API.

## License

[MIT](https://github.com/kaelzhang/volas/blob/main/LICENSE)
