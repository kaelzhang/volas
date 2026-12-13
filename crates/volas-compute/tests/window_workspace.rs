use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

use volas_compute::window::{self as w, WindowMetric, WindowRequest};
use volas_core::{Column, DType, DataFrame, MemoryBudget, NanPolicy, ReductionOptions, VolasError};
use volas_numeric::wide::{Wide, WideSum};

thread_local! {
    static LIVE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static REFUSE_WIDE_SPILL: Cell<bool> = const { Cell::new(false) };
}

struct MeasureLive;

#[global_allocator]
static ALLOCATOR: MeasureLive = MeasureLive;

fn allocated(bytes: usize) {
    let _ = LIVE.try_with(|state| {
        if let Some((live, peak)) = state.get() {
            let live = live + bytes;
            state.set(Some((live, live.max(peak))));
        }
    });
}

fn freed(bytes: usize) {
    let _ = LIVE.try_with(|state| {
        if let Some((live, peak)) = state.get() {
            state.set(Some((live - bytes, peak)));
        }
    });
}

unsafe impl GlobalAlloc for MeasureLive {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let first_spill = 2 * WideSum::INLINE_WORDS * size_of::<Wide>();
        if layout.size() == first_spill
            && layout.align() == align_of::<Wide>()
            && REFUSE_WIDE_SPILL
                .try_with(|refuse| refuse.replace(false))
                .unwrap_or(false)
        {
            return ptr::null_mut();
        }
        // SAFETY: forward the allocator's layout to System.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        freed(layout.size());
        // SAFETY: ptr was allocated by System with this layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // Count concurrent old and new blocks for a moving reallocation.
        let Ok(replacement) = Layout::from_size_align(size, layout.align()) else {
            return ptr::null_mut();
        };
        // SAFETY: the new layout carries the original alignment.
        let next = unsafe { self.alloc(replacement) };
        if !next.is_null() {
            // SAFETY: the blocks are disjoint and the copy fits both layouts.
            unsafe {
                ptr::copy_nonoverlapping(ptr, next, layout.size().min(size));
                self.dealloc(ptr, layout);
            }
        }
        next
    }
}

fn measure<T>(work: impl FnOnce() -> T) -> (T, u128) {
    LIVE.with(|state| assert!(state.replace(Some((0, 0))).is_none()));
    let value = work();
    let (_, peak) = LIVE.with(|state| state.replace(None)).unwrap();
    (value, peak as u128)
}

fn allocation_sample() -> (usize, usize) {
    LIVE.with(|state| state.get().unwrap())
}

fn window_options() -> ReductionOptions {
    ReductionOptions {
        nan_policy: NanPolicy::Omit,
        ..ReductionOptions::default()
    }
}

fn payload(column: &Column) -> Vec<f64> {
    (0..column.len())
        .map(|row| {
            if column.is_valid(row) {
                column.get_f64(row)
            } else {
                f64::NAN
            }
        })
        .collect()
}

fn check_values(actual: &Column, expected: &[f64]) {
    assert_eq!(actual.dtype(), DType::F64);
    assert_eq!(actual.len(), expected.len());
    for (row, &want) in expected.iter().enumerate() {
        let got = if actual.is_valid(row) {
            actual.get_f64(row)
        } else {
            f64::NAN
        };
        assert!(
            got.is_nan() && want.is_nan() || got.to_bits() == want.to_bits(),
            "row {row}: {got} vs {want}"
        );
    }
}

fn check_exact_cap(request: WindowRequest, x: &Column, y: Option<&Column>) -> (Column, u128, u128) {
    let plan = request.peak_bytes(x, y).unwrap();
    let cap = u64::try_from(plan).unwrap();
    let mut short = MemoryBudget::with_cap(Some(cap - 1));
    assert!(matches!(
        request.run(x, y, &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.committed(), 0);

    let mut exact = MemoryBudget::with_cap(Some(cap));
    let (output, measured) = measure(|| request.run(x, y, &mut exact));
    assert!(measured <= plan, "measured {measured}, planned {plan}");
    (output.unwrap(), plan, measured)
}

fn minimum_successful_cap(quote: u64, run: impl Fn(u64) -> bool) -> u64 {
    let mut low = quote;
    let mut high = 1 << 24;
    assert!(run(high));
    while low < high {
        let mid = low + (high - low) / 2;
        if run(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

#[test]
fn spill_refusal_returns_without_unwinding() {
    const CHILD: &str = "VOLAS_WINDOW_SPILL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "spill_refusal_returns_without_unwinding"])
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(
            status.success(),
            "spill refusal aborted the child: {status}"
        );
        return;
    }
    std::panic::set_hook(Box::new(|_| std::process::abort()));
    check_spill_refusal_in_child();
}

extern "C" fn check_spill_refusal_in_child() {
    let inline = WideSum::INLINE_WORDS;
    let bytes = (2 * inline * size_of::<Wide>()) as u128;
    use volas_numeric::wide::WideExpansion;

    let tiny = volas_numeric::SpillBudget::new(bytes - 1);
    let ample = volas_numeric::SpillBudget::new(bytes);
    let mut limited = WideExpansion::with_budget(Some(&tiny));
    let mut full = WideExpansion::with_budget(Some(&ample));
    let mut ordinary = WideSum::default();
    for i in 0..inline {
        let term = Wide::new(1.0, 60 * i as i64);
        limited.try_add(term).unwrap();
        full.try_add(term).unwrap();
        ordinary.add(term);
    }
    let next = Wide::new(1.0, 60 * inline as i64);
    assert_eq!(limited.try_add(next), Err(volas_numeric::SpillExhausted));
    assert_eq!(limited.word_count(), inline);
    assert_eq!(limited.try_csum_words().unwrap(), ordinary.csum_words());
    full.try_add(next).unwrap();
    ordinary.add(next);
    assert_eq!(full.word_count(), inline + 1);
    let divisor = Wide::of(7.0);
    assert_eq!(
        full.try_divided_by_wide(divisor).unwrap().to_bits(),
        ordinary.divided_by_wide(divisor).to_bits()
    );

    // Growth needs the previous buffer and its replacement at the same time.
    let short_growth = volas_numeric::SpillBudget::new(3 * bytes - 1);
    let exact_growth = volas_numeric::SpillBudget::new(3 * bytes);
    let mut short = WideExpansion::with_budget(Some(&short_growth));
    let mut exact = WideExpansion::with_budget(Some(&exact_growth));
    for i in 0..2 * inline {
        let term = Wide::new(1.0, 60 * i as i64);
        short.try_add(term).unwrap();
        exact.try_add(term).unwrap();
    }
    let next = Wide::new(1.0, 120 * inline as i64);
    assert_eq!(short.try_add(next), Err(volas_numeric::SpillExhausted));
    assert_eq!(short.word_count(), 2 * inline);
    exact.try_add(next).unwrap();
    assert_eq!(exact.word_count(), 2 * inline + 1);

    let values = (0..=inline)
        .map(|i| 2.0_f64.powi(60 * i as i32))
        .collect::<Vec<_>>();
    let frame = DataFrame::new(vec!["x".into()], vec![Column::f64(values.clone())], None).unwrap();
    let request = WindowRequest::Trailing {
        window: values.len(),
        min_periods: 1,
        center: false,
        metric: WindowMetric::Sum,
        options: window_options(),
    };
    let mut cap = MemoryBudget::host_default();
    { let mut scope = cap.scope(); scope.charge_persistent(1, 8, "resident data").unwrap(); scope.commit(); }
    REFUSE_WIDE_SPILL.with(|refuse| refuse.set(true));
    let failure = request.run_frame(&frame, &mut cap);
    assert!(
        !REFUSE_WIDE_SPILL.with(Cell::get),
        "the allocator did not see the spill"
    );
    assert!(matches!(failure, Err(VolasError::Memory(message))
        if message.contains("window expansion scratch") && message.contains("exceed")));
    assert_eq!(cap.committed(), 8);
    check_values(&frame.columns()[0], &values);
}

#[test]
fn full_span_growth_fits_its_admitted_layout() {
    use volas_numeric::exact::Exact;

    // Source invariant for the case where the original spill allowance happens
    // to be large enough despite excluding the other expansion buffers.
    let operation = include_str!("../src/window/operation.rs");
    assert!(!operation.contains("with_spill_workspace(expansion.spills,"));

    let spanning = (-1000..=1000)
        .step_by(57)
        .map(|e| 2.0_f64.powi(e))
        .chain([2.0_f64.powi(1000)])
        .collect::<Vec<_>>();
    let ((quotient, native_live, promotion_peak, division_growth), _) = measure(|| {
        let mut exact = Exact::default();
        for &value in &spanning {
            exact.add(value);
        }
        let (native_live, _) = allocation_sample();
        // Force native overflow while the old native capacity and the promoted
        // expansion are live, then retain the original words through division.
        for value in [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX] {
            exact.add(value);
        }
        let (wide_live, promotion_peak) = allocation_sample();
        LIVE.with(|state| state.set(Some((wide_live, wide_live))));
        let quotient = exact.divided_by(Wide::of(7.0));
        let (_, division_peak) = allocation_sample();
        (
            quotient,
            native_live,
            promotion_peak,
            division_peak - wide_live,
        )
    });
    let mut ordinary = WideSum::default();
    for &value in &spanning {
        ordinary.add_f64(value);
    }
    assert_eq!(
        quotient.to_bits(),
        ordinary.divided_by(Wide::of(7.0)).to_bits()
    );
    let initial_capacity = 2 * WideSum::INLINE_WORDS;
    assert!(native_live >= initial_capacity * size_of::<f64>());
    assert!(promotion_peak >= native_live + initial_capacity * size_of::<Wide>());
    assert!(division_growth >= initial_capacity * size_of::<Wide>());

    let x = (0_usize..4096)
        .map(|i| {
            let value = spanning[i % spanning.len()];
            if (i / spanning.len()).is_multiple_of(2) {
                value
            } else {
                -value
            }
        })
        .collect::<Vec<_>>();
    let y = x.iter().rev().copied().collect::<Vec<_>>();
    let source = Column::f64(x.clone());
    let other = Column::f64(y.clone());
    let window = 513;
    let minimum = 4;
    for (metric, right, expected) in [
        (
            WindowMetric::Mean,
            None,
            w::mean(
                &source,
                window,
                minimum,
                window_options(),
                &mut MemoryBudget::host_default(),
            ),
        ),
        (
            WindowMetric::Skew,
            None,
            w::skew(
                &source,
                window,
                minimum,
                window_options(),
                &mut MemoryBudget::host_default(),
            ),
        ),
        (
            WindowMetric::Kurt,
            None,
            w::kurt(
                &source,
                window,
                minimum,
                window_options(),
                &mut MemoryBudget::host_default(),
            ),
        ),
        (
            WindowMetric::Cov(1),
            Some(&other),
            w::cov(
                &source,
                &other,
                window,
                minimum,
                1,
                window_options(),
                &mut MemoryBudget::host_default(),
            ),
        ),
        (
            WindowMetric::Var(1),
            None,
            w::var(
                &source,
                window,
                minimum,
                1,
                window_options(),
                &mut MemoryBudget::host_default(),
            ),
        ),
    ] {
        let request = WindowRequest::Trailing {
            window,
            min_periods: minimum,
            center: false,
            metric,
            options: window_options(),
        };
        let quote = request.peak_bytes(&source, right).unwrap() as u64;
        let attempt = |cap| {
            let mut budget = MemoryBudget::with_cap(Some(cap));
            let (output, measured) = measure(|| request.run(&source, right, &mut budget));
            if output.is_err() {
                assert_eq!(budget.committed(), 0);
            }
            (output, measured)
        };
        let (refused, refusal_peak) = attempt(quote - 1);
        assert!(matches!(refused, Err(VolasError::Memory(_))));
        assert!(
            refusal_peak < 4096,
            "structural refusal allocated {refusal_peak} bytes"
        );
        let exact = minimum_successful_cap(quote, |cap| attempt(cap).0.is_ok());
        assert!(matches!(attempt(exact - 1).0, Err(VolasError::Memory(_))));
        let (actual, measured) = attempt(exact);
        assert!(
            measured <= u128::from(exact),
            "measured {measured}, admitted {exact}"
        );
        assert!(
            u128::from(exact) * 10 <= measured * 11,
            "measured {measured}, admitted {exact}"
        );
        check_values(&actual.unwrap(), &payload(&expected.unwrap()));
    }
}

#[test]
fn absolute_deviation_checks_quotient_midpoint() {
    let source = include_str!("../src/raw/kernels/dispersion.rs");
    let guard = source
        .split_once("fn certified_absolute_deviations(")
        .unwrap()
        .1;
    assert!(
        !guard.contains("* 0.125"),
        "the sum's ulp does not certify its quotient"
    );

    // With 9 above the mean and the other two cells below it, MAD is
    // (36 - 2*tail) / 9. Work in units of 2^-101 to compare that
    // rational to the exact midpoint between 4 and its successor.
    let tail = -9.0 * 2.0_f64.powi(-52);
    let midpoint = (4_i128 << 101) + (1_i128 << 50);
    for (value, units) in [
        (tail.next_up(), (-9_i128 << 49) + 1),
        (tail, -9_i128 << 49),
        (tail.next_down(), (-9_i128 << 49) - 1),
    ] {
        let reference = if (36_i128 << 101) - 2 * units > 9 * midpoint {
            4.0_f64.next_up()
        } else {
            4.0
        };
        let input = [0.0, 9.0, value];
        let ordinary = w::dev(
            &Column::f64(input.to_vec()),
            3,
            3,
            window_options(),
            &mut MemoryBudget::host_default(),
        )
        .unwrap();
        assert_eq!(ordinary.get_f64(2).to_bits(), reference.to_bits());
    }
    let control = w::dev(
        &Column::f64(vec![0.0, 1.0, 2.0, 3.0]),
        4,
        4,
        window_options(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    assert_eq!(control.get_f64(3).to_bits(), 1.0_f64.to_bits());
    let zero = w::dev(
        &Column::f64(vec![3.0; 3]),
        3,
        3,
        window_options(),
        &mut MemoryBudget::host_default(),
    )
    .unwrap();
    assert_eq!(zero.get_f64(2).to_bits(), 0.0_f64.to_bits());
}

#[test]
fn float64_deviation_runs_in_the_inspected_workspace() {
    let input = Column::f64(
        (0..1024)
            .map(|i| match i % 11 {
                0 => f64::NAN,
                1 => 2.0_f64.powi(-1000),
                2 => -2.0_f64.powi(1000),
                _ => (i % 31) as f64,
            })
            .collect(),
    );
    let request = WindowRequest::Trailing {
        window: 257,
        min_periods: 2,
        center: false,
        metric: WindowMetric::Dev,
        options: volas_core::ReductionOptions {
            nan_policy: volas_core::NanPolicy::Omit,
            ..Default::default()
        },
    };
    let resident = 127;
    let quote = request.peak_bytes(&input, None).unwrap();
    let extent = request
        .peak_bytes_for_extent(input.len(), input.dtype(), None)
        .unwrap();
    assert!(extent >= quote);
    let attempt = |cap| {
        let mut budget = MemoryBudget::with_cap(Some(cap));
        { let mut scope = budget.scope(); scope.charge_persistent(1, resident, "resident input")?; scope.commit(); }
        let result = request.run(&input, None, &mut budget);
        if result.is_err() {
            assert_eq!(budget.committed(), resident);
        }
        result
    };
    assert!(matches!(
        attempt((quote + resident - 1) as u64),
        Err(VolasError::Memory(_))
    ));
    let exact = minimum_successful_cap((quote + resident) as u64, |cap| attempt(cap).is_ok());
    assert!(matches!(attempt(exact - 1), Err(VolasError::Memory(_))));
    let expected = request
        .run(&input, None, &mut MemoryBudget::host_default())
        .unwrap();
    for result in [
        attempt(exact).unwrap(),
        attempt((extent + resident) as u64).unwrap(),
    ] {
        assert_eq!(result.validity_mask(true).unwrap(), expected.validity_mask(true).unwrap());
        check_values(&result, &expected.to_f64_vec().unwrap());
    }
}

#[test]
fn centered_pair_prices_both_padded_inputs_and_narrow_widening() {
    use volas_core::Validity;

    for (rows, window) in [(16_384_usize, 9_usize), (4096, 4101)] {
        let native = (0..rows).map(|i| (i % 4) as i32).collect::<Vec<_>>();
        let valid = (0..rows).map(|i| !i.is_multiple_of(17)).collect::<Vec<_>>();
        let x = Column::i32_with(native, Validity::from_valid_iter(rows, valid).unwrap()).unwrap();
        let values = x.to_f64_vec().unwrap();
        let others = (0..rows)
            .map(|i| {
                if i.is_multiple_of(13) {
                    f64::NAN
                } else {
                    (i % 3) as f64
                }
            })
            .collect::<Vec<_>>();
        let y = Column::f64(others.clone());
        let widened = Column::f64(values.clone());
        let forward = (window - window / 2 - 1).min(rows);
        let mut left = values;
        let mut right = others;
        left.resize(rows + forward, f64::NAN);
        right.resize(rows + forward, f64::NAN);
        let padded = ((rows + forward) * size_of::<f64>()) as u128;
        for metric in [WindowMetric::Corr, WindowMetric::Cov(1)] {
            let request = WindowRequest::Trailing {
                window,
                min_periods: 2,
                center: true,
                metric,
                options: window_options(),
            };
            let expected = |rhs: &[f64]| {
                match metric {
                    WindowMetric::Corr => w::corr(
                        &Column::f64(left.clone()),
                        &Column::f64(rhs.to_vec()),
                        window,
                        2,
                        window_options(),
                        &mut MemoryBudget::host_default(),
                    ),
                    WindowMetric::Cov(ddof) => w::cov(
                        &Column::f64(left.clone()),
                        &Column::f64(rhs.to_vec()),
                        window,
                        2,
                        ddof,
                        window_options(),
                        &mut MemoryBudget::host_default(),
                    ),
                    _ => unreachable!(),
                }
                .unwrap()
            };
            let (both, plan, measured) = check_exact_cap(request, &x, Some(&y));
            assert!(
                plan * 10 <= measured * 11,
                "measured {measured}, planned {plan}"
            );
            assert!(measured >= 3 * padded + (rows * size_of::<f64>()) as u128);
            check_values(&both, &payload(&expected(&right))[forward..]);

            let (same, same_plan, same_measured) = check_exact_cap(request, &x, Some(&x));
            assert!(
                same_plan * 10 <= same_measured * 11,
                "measured {same_measured}, planned {same_plan}"
            );
            assert_eq!(plan - same_plan, padded);
            check_values(&same, &payload(&expected(&left))[forward..]);

            let uncentered = WindowRequest::Trailing {
                window,
                min_periods: 2,
                center: false,
                metric,
                options: window_options(),
            };
            let (_, narrow_plan, narrow_measured) = check_exact_cap(uncentered, &x, Some(&y));
            let (_, wide_plan, wide_measured) = check_exact_cap(uncentered, &widened, Some(&y));
            let widening = (rows * size_of::<f64>()) as u128;
            assert_eq!(narrow_plan - wide_plan, widening);
            assert_eq!(narrow_measured - wide_measured, widening);
        }
    }
}

#[test]
fn named_window_operations_refuse_through_the_compute_request() {
    let source = Column::f64(vec![0.25, 4.0]);
    for metric in [WindowMetric::Mean, WindowMetric::Sum, WindowMetric::Count] {
        let request = WindowRequest::Trailing {
            window: 2,
            min_periods: 1,
            center: false,
            metric,
            options: window_options(),
        };
        let mut budget = MemoryBudget::with_cap(Some(0));
        let result = request.run(&source, None, &mut budget);
        assert!(
            matches!(result, Err(VolasError::Memory(message)) if message.contains("windowed column bytes"))
        );
        assert_eq!(budget.committed(), 0);
    }
}
