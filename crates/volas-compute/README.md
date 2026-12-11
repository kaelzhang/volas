# volas-compute

Typed kernels accept a `Column` and return owned columns. Their validity marks
warm-up and missing results independently of the floating-point payload.

```rust
use volas_compute::kernels;
use volas_core::{Column, IndicatorOptions, MemoryBudget};

let close = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
let mean = kernels::sma(&close, 2, 0, IndicatorOptions::default(), &mut MemoryBudget::host_default()).unwrap();
assert!(!mean.is_valid(0));
assert_eq!(&mean.as_f64().unwrap()[1..], &[1.5, 2.5, 3.5]);
```

The interop layer gathers non-contiguous inputs. The `raw` module also exposes
slice kernels for callers working directly with contiguous numeric buffers.
For fallible batch resumes and how failed continuations preserve output buffers,
see the [Rust continuation rules](https://github.com/kaelzhang/volas/blob/main/docs/indicator-inputs.md#rust-indicator-continuations).

`rolling_mean_std` returns both columns when both are requested.
`rolling_dispersion_pass` projects the same mean/std arithmetic into one column,
with optional terminal-state publication through `StateSink`, which only `States`
(snapshots) and `()` (values only) implement. Regression kernels
likewise emit only the selected line. Exact sums retain their original arithmetic
and rounding; their common expansions stay inline and larger expansions spill to
heap storage without a precision limit.

`raw::indicators::midprice_with` can use a known input bound to omit overflow
recovery from its midpoint loop. Pass `true` only when the bound proves that
each pair of rolling extrema can be added without overflow.
`raw::indicators::willr_with` accepts a proof that all prices are finite and
each nonzero price magnitude is in the inclusive interval `[2^-400, 2^400]`.
`raw::indicators::aroonosc_with` can omit the missing-window scan when the caller
has already proved both inputs are finite. Pass `false` for unclassified inputs.

The `window` helpers validate parameters and operand shapes, including for
empty input. The typed request takes a budget for output and scratch storage.

```rust
use volas_compute::window;
use volas_core::{Clock, Column, MemoryBudget, NanPolicy, QuantileInterpolation, VolasError};

let data = Column::f64(vec![1.0, 3.0]);
let mut budget = MemoryBudget::host_default();
let mean = window::ewm_mean(&data, 0.5, false, Clock::Positions, 0, NanPolicy::Propagate, &mut budget).unwrap();
assert_eq!(mean.as_f64().unwrap(), &[1.0, 2.0]);
assert!(matches!(
    window::quantile(&data, 2, 1, f64::INFINITY, QuantileInterpolation::Linear, Default::default(), &mut budget),
    Err(VolasError::Value(_))
));
```
