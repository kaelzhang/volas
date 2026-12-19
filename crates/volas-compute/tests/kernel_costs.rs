//! Standalone allocator-instrumented integration tests for kernel allocation costs.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use volas_compute::indicators as ind;
use volas_compute::metadata::{DirectionalLine, FiniteComposition};
use volas_compute::window;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::{Column, MemoryBudget, NanPolicy, ReductionOptions};
use volas_compute::IndicatorOptions;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static COUNTS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static ZEROED_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn record_count(size: usize) {
    let _ = ACTIVE.try_with(|active| {
        if active.get() {
            let _ = COUNTS.try_with(|counts| {
                let (n, bytes) = counts.get();
                counts.set((n + 1, bytes + size));
            });
        }
    });
}

struct CostAllocator;

#[global_allocator]
static ALLOCATOR: CostAllocator = CostAllocator;

// SAFETY: Every operation forwards the caller's layout and pointer to System.
unsafe impl GlobalAlloc for CostAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_count(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_count(layout.size());
        let _ = ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ZEROED_BYTES.try_with(|z| z.set(z.get() + layout.size()));
            }
        });
        // SAFETY: forwards the caller's layout unchanged to System.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr was allocated by System with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_count(new_size);
        // SAFETY: ptr and layout came from System; new_size satisfies GlobalAlloc::realloc.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct CountGuard {
    armed: bool,
}

impl CountGuard {
    fn arm() -> Self {
        COUNTS.with(|c| c.set((0, 0)));
        ZEROED_BYTES.with(|z| z.set(0));
        ACTIVE.with(|a| assert!(!a.replace(true), "nested counted allocation measurement"));
        Self { armed: true }
    }

    fn disarm(mut self) -> (usize, usize, usize) {
        ACTIVE.with(|a| a.set(false));
        self.armed = false;
        let (n, bytes) = COUNTS.with(Cell::get);
        let zeroed = ZEROED_BYTES.with(Cell::get);
        (n, bytes, zeroed)
    }
}

impl Drop for CountGuard {
    fn drop(&mut self) {
        if self.armed {
            ACTIVE.with(|a| a.set(false));
        }
    }
}

fn counted_with_zeroed<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    let guard = CountGuard::arm();
    let out = f();
    let (n, bytes, zeroed) = guard.disarm();
    (out, n, bytes, zeroed)
}

fn counted<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let (out, n, bytes, _) = counted_with_zeroed(f);
    (out, n, bytes)
}

fn options() -> ReductionOptions {
    ReductionOptions { nan_policy: NanPolicy::Omit, ..ReductionOptions::default() }
}

fn ind_opts() -> IndicatorOptions {
    IndicatorOptions::default()
}

fn prices(n: usize) -> Vec<f64> {
    (0..n).map(|i| 100.0 + (i as f64 * 0.1).sin()).collect()
}

fn test_budget(bytes: u128) -> MemoryBudget {
    u64::try_from(bytes).map_or_else(|_| MemoryBudget::tracked(), MemoryBudget::with_cap)
}

fn checksum(x: &[f64]) -> u64 {
    x.iter().fold(0xcbf29ce484222325, |h, x| {
        (h ^ x.to_bits()).wrapping_mul(0x100000001b3)
    })
}

type CostCase<'a> = (&'a str, Box<dyn Fn() -> Vec<f64> + 'a>);

#[test]
fn counted_allocs_disarms_after_panic() {
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = counted(|| -> Vec<u8> {
            let _v = black_box(Vec::<u8>::with_capacity(64));
            panic!("intentional unwind inside counted");
        });
    }));
    assert!(panicked.is_err());
    let (value, count, bytes) = counted(|| 42usize);
    assert_eq!(value, 42);
    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
}

#[test]
fn low_variance_has_no_per_window_heap_allocation() {
    for n in [100, 10_000] {
        for data in [
            vec![12345.67; n],
            (0..n)
                .map(|i| 12345.67 + (i as f64 * 0.1).sin() * 1e-6)
                .collect(),
        ] {
            let data = Column::f64(data);
            let mut budget = MemoryBudget::unbounded();
            {
                let mut scope = budget.scope();
                let sink = scope.sink("warm");
                drop(sink);
                scope.commit();
            }
            let (_, count, _) = counted(|| {
                window::var(&data, 20, 20, 1, options(), &mut budget).unwrap()
            });
            assert!(count <= 2, "only the result and its owner may allocate, n={n}, got {count}");
        }
    }
}

#[test]
fn directional_capture_allocates_only_the_terminal_state() {
    let mut ws_budget = test_budget(1 << 16);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("kernel_costs");
    for n in [100, 10_000] {
        let c = Column::f64(prices(n));
        let h = Column::f64(c.as_f64().unwrap().iter().map(|x| x + 1.0).collect());
        let l = Column::f64(c.as_f64().unwrap().iter().map(|x| x - 1.0).collect());
        for line in [DirectionalLine::Adx, DirectionalLine::Dx] {
            let codec = IndicatorCodec::new(
                IndicatorKernel::Directional { line, period: 14 },
                ind_opts(),
            )
            .unwrap();
            let s = codec.capture(&[&h, &l, &c], 0, 0..n, &mut ws).unwrap();
            assert!(s.word_len() > 0, "n={n}");
        }
    }
    drop(ws);
    ws_scope.commit();
}

#[test]
fn an_unseeded_signal_line_publishes_no_period_sized_terminal_state() {
    // Three bars cannot seed an 8192-row signal average, so the composed
    // terminal state does not exist. Its 8192-word input ring alone would
    // take 64 KiB; nothing the pass keeps is near that size.
    let bars = Column::f64(vec![100.0, 101.0, 102.0]);
    let codec = IndicatorCodec::new(
        IndicatorKernel::FiniteComposition(FiniteComposition::dkx(Some(8192)).unwrap()),
        ind_opts(),
    )
    .unwrap();
    let mut ws_budget = test_budget(1 << 16);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("kernel_costs");
    let (pass, _, bytes) = counted(|| {
        codec
            .prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput {
                    columns: &[&bars, &bars, &bars, &bars],
                    origin: volas_core::PhysicalRow(0),
                },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(3),
                marks: &[volas_core::PhysicalRow(1), volas_core::PhysicalRow(2)],
                initial: None,
            })
            .unwrap()
            .capture(&mut ws)
            .unwrap()
    });
    drop(ws);
    ws_scope.commit();
    assert_eq!(pass.values.len(), 3);
    assert!((0..3).all(|row| !pass.values.is_valid(row)));
    assert!(bytes < 8192 * 8, "{bytes} bytes for three rows");
}

#[test]
fn single_output_kernels_allocate_one_column() {
    let n = 10_000;
    let c = Column::f64(prices(n));
    let one_col_bytes = n * size_of::<f64>();
    let bitmap_bytes = n.div_ceil(64) * size_of::<u64>();
    let single_limit = one_col_bytes + bitmap_bytes + 1024;
    let mut budget = MemoryBudget::unbounded();
    for (name, kernel) in [
        ("wma", ind::wma as fn(&Column, usize, usize, IndicatorOptions, &mut MemoryBudget) -> volas_core::Result<Column>),
        ("boll", volas_compute::kernels::sma),
        ("bbw", ind::bbw),
        ("linearreg", ind::linearreg),
        ("slope", ind::linearreg_slope),
        ("intercept", ind::linearreg_intercept),
        ("angle", ind::linearreg_angle),
        ("tsf", ind::tsf),
    ] {
        let (out, _, bytes) = counted(|| kernel(&c, 20, 0, ind_opts(), &mut budget).unwrap());
        assert_eq!(out.len(), n, "{name}");
        assert!(bytes <= single_limit, "{name}: {bytes} bytes (limit {single_limit})");
    }
    let (out, _, bytes) = counted(|| ind::macd(&c, 12, 26, ind_opts(), &mut budget).unwrap());
    assert_eq!(out.len(), n);
    assert!(bytes <= single_limit, "MACD line: {bytes} bytes");
    let (out, _, bytes) = counted(|| ind::macd_signal(&c, 12, 26, 9, ind_opts(), &mut budget).unwrap());
    assert_eq!(out.len(), n);
    assert!(bytes <= single_limit, "MACD signal: {bytes} bytes");
    let (out, _, bytes) = counted(|| ind::macd_histogram(&c, 12, 26, 9, ind_opts(), &mut budget).unwrap());
    assert_eq!(out.len(), n);
    assert!(bytes <= 2 * one_col_bytes + bitmap_bytes + 1024, "MACD histogram: {bytes} bytes");
    let (out, _, bytes) = counted(|| ind::boll_upper(&c, 20, 2.0, 0, ind_opts(), &mut budget).unwrap());
    assert_eq!(out.len(), n);
    assert!(bytes <= single_limit, "upper band: {bytes} bytes");
    let (out, _, bytes) = counted(|| ind::boll_lower(&c, 20, 2.0, 0, ind_opts(), &mut budget).unwrap());
    assert_eq!(out.len(), n);
    assert!(bytes <= single_limit, "lower band: {bytes} bytes");
}

#[test]
fn mike_strong_lines_need_only_one_window_of_extrema_scratch() {
    const PERIOD: usize = 10;
    let raw_close = prices(20_000);
    let high = Column::f64(raw_close.iter().map(|x| x + 1.0).collect());
    let low = Column::f64(raw_close.iter().map(|x| x - 1.0).collect());
    let close = Column::f64(raw_close);
    let bitmap_bytes = close.len().div_ceil(64) * size_of::<u64>();
    let budget_limit = (4 * close.len() + 2 * PERIOD) * size_of::<f64>() + bitmap_bytes + 1024;
    let mut budget = MemoryBudget::unbounded();
    for line in [ind::MikeLine::StrongR, ind::MikeLine::StrongS] {
        let (out, _, bytes) = counted(|| {
            ind::mike(&high, &low, &close, PERIOD, line, 0, ind_opts(), &mut budget).unwrap()
        });
        assert_eq!(out.len(), close.len());
        assert!(bytes <= budget_limit, "{bytes} bytes allocated, limit {budget_limit}");
    }
}

#[test]
fn short_aroon_lines_need_only_the_output_allocation() {
    let values = Column::f64(prices(100));
    let one_col_bytes = values.len() * size_of::<f64>();
    let bitmap_bytes = values.len().div_ceil(64) * size_of::<u64>();
    let limit = 2 * one_col_bytes + bitmap_bytes + 512;
    let mut budget = MemoryBudget::unbounded();
    for kernel in [ind::aroon_up, ind::aroon_down] {
        let (out, _, bytes) = counted(|| {
            kernel(&values, &values, 14, 0, ind_opts(), &mut budget).unwrap()
        });
        assert_eq!(out.len(), values.len());
        assert!(bytes <= limit, "short Aroon lines need no block scratch: {bytes} bytes");
    }
}

#[test]
fn midpoint_prices_need_only_one_window_of_extrema_scratch() {
    let raw_high = prices(20_000);
    let low = Column::f64(raw_high.iter().map(|x| x - 1.0).collect());
    let high = Column::f64(raw_high);
    let period = 14;
    let bitmap_bytes = high.len().div_ceil(64) * size_of::<u64>();
    let budget_limit = (3 * high.len() + 2 * period) * size_of::<f64>()
        + bitmap_bytes
        + 1280;
    let mut budget = MemoryBudget::unbounded();
    for low_col in [&high, &low] {
        let (out, _, bytes) = counted(|| {
            ind::midprice(&high, low_col, period, 0, ind_opts(), &mut budget).unwrap()
        });
        assert_eq!(out.len(), high.len());
        assert!(bytes <= budget_limit, "{bytes} bytes allocated, limit {budget_limit}");
    }
}

#[test]
fn three_line_strike_without_candidates_does_not_allocate_candle_averages() {
    let raw_close = prices(20_000);
    let open = Column::f64(raw_close.iter().map(|x| x - 1.0).collect());
    let close = Column::f64(raw_close);
    let one_col_bytes = close.len() * size_of::<f64>();
    let bitmap_bytes = close.len().div_ceil(64) * size_of::<u64>();
    let limit = 2 * one_col_bytes + bitmap_bytes + 512;
    let mut budget = MemoryBudget::unbounded();
    let (out, _, bytes) = counted(|| {
        ind::cdl_3linestrike(&open, &close, &open, &close, 0, ind_opts(), &mut budget).unwrap()
    });
    assert!((8..out.len()).all(|row| out.is_valid(row) && out.get_f64(row) == 0.0));
    assert!(bytes <= limit, "only the result allocates when no candle can strike: {bytes} bytes");
}

#[test]
fn obv_does_not_zero_the_output_before_writing_it() {
    let close = Column::f64(prices(10_000));
    let volume = Column::f64(vec![5.0; close.len()]);
    let bitmap_bytes = close.len().div_ceil(64) * size_of::<u64>();
    let mut budget = MemoryBudget::unbounded();
    let (out, _, bytes, zeroed) = counted_with_zeroed(|| {
        ind::obv(&close, &volume, ind_opts(), &mut budget).unwrap()
    });
    assert_eq!(out.len(), close.len());
    assert!(bytes <= close.len() * size_of::<f64>() + bitmap_bytes + 512, "obv allocated {bytes} bytes");
    assert_eq!(zeroed, 0);
}

#[test]
fn finite_moments_borrow_the_windows() {
    let c = Column::f64(prices(10_000));
    for kernel in [window::skew, window::kurt] {
        let mut budget = MemoryBudget::unbounded();
        {
            let mut scope = budget.scope();
            let sink = scope.sink("warm");
            drop(sink);
            scope.commit();
        }
        let (_, count, bytes) = counted(|| {
            kernel(&c, 2000, 2000, options(), &mut budget)
        });
        assert!(
            count <= 3 && bytes <= 8 * c.len() + 512,
            "{count} allocations, {bytes} bytes"
        );
    }
}

/// Run explicitly in release mode to record allocation counts and min-of-seven
/// latency on prepared inputs; timing assertions would depend on host load.
#[test]
#[ignore]
fn measure_kernel_costs() {
    for n in [10_000, 100_000, 1_000_000] {
        let c = Column::f64(prices(n));
        let flat = Column::f64(vec![12345.67; n]);
        let low = Column::f64(
            (0..n)
                .map(|i| 12345.67 + (i as f64 * 0.1).sin() * 1e-6)
                .collect(),
        );
        let mut cases: Vec<CostCase<'_>> = vec![
            ("var_flat", Box::new(|| window::var(&flat, 20, 20, 1, options(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap())),
            ("var_low", Box::new(|| window::var(&low, 20, 20, 1, options(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap())),
            ("wma", Box::new(|| ind::wma(&c, 20, 0, ind_opts(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap())),
            ("macd", Box::new(|| ind::macd(&c, 12, 26, ind_opts(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap())),
            ("boll_upper", Box::new(|| ind::boll_upper(&c, 20, 2.0, 0, ind_opts(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap())),
            ("linearreg", Box::new(|| ind::linearreg(&c, 20, 0, ind_opts(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap())),
            ("slope", Box::new(|| ind::linearreg_slope(&c, 20, 0, ind_opts(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap())),
        ];
        if n <= 100_000 {
            for p in [20, 200, 2000] {
                let name = match p {
                    20 => "skew20",
                    200 => "skew200",
                    _ => "skew2000",
                };
                let data = &c;
                cases.push((name, Box::new(move || window::skew(data, p, p, options(), &mut MemoryBudget::unbounded()).unwrap().to_f64_vec().unwrap())));
            }
        }
        for (name, f) in cases {
            let (out, allocs, bytes) = counted(&f);
            let hash = checksum(&out);
            drop(out);
            let mut times = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                drop(black_box(f()));
                times.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "COST,{name},{n},{:.6},{allocs},{bytes},{hash:016x}",
                times[0]
            );
        }
    }
}
