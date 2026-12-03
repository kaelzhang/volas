# volas-compute

Numeric kernels accept `&[f64]` and return owned `Vec<f64>` buffers. Callers borrow
contiguous inputs directly and transfer output ownership without copying:

```rust
use volas_compute::kernels;

let close = [1.0, 2.0, 3.0, 4.0];
let mean: Vec<f64> = kernels::sma(&close, 2, 0);
assert_eq!(&mean[1..], &[1.5, 2.5, 3.5]);
```

Array adapters belong in the interop layer: gather a non-contiguous array there
before calling a kernel. Compute has no ndarray dependency or array-view adapters.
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

The published `window` helpers return `Result<_, window::WindowError>`. They
validate a positive rolling window (`usize::MAX` for expanding),
`min_periods <= window`, finite `0 < alpha <= 1`, `q` in `[0, 1]`, the quantile
interpolation and rank method, equal pairwise input lengths, and rank padding.
Validation applies even to empty inputs. Valid inputs retain the same arithmetic:

```rust
use volas_compute::window;
assert_eq!(window::ewm_mean(&[1.0, 3.0], 0.5, false, false, 0).unwrap(), vec![1.0, 2.0]);
assert_eq!(window::quantile(&[1.0, 3.0], 2, 1, f64::INFINITY, "linear"), Err(window::WindowError::Quantile));
```
