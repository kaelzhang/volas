use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

mod support;

use support::{ar7_capped_budget_with_quantum, assert_ar7_cap_bounded};
use volas_compute::window::{self as w, WindowMetric, WindowRequest};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DType, DataFrame, NanPolicy, ReductionOptions, VolasError};
use volas_numeric::wide::{Wide, WideExpansion};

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
        let first_spill = 2 * WideExpansion::INLINE_WORDS * size_of::<Wide>();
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
    let plan = request.planned_bytes(x, y);
    let cap = u64::try_from(plan).unwrap();
    let mut short = ar7_capped_budget_with_quantum(cap - 1, 1);
    assert!(matches!(
        request.run(x, y, &mut short),
        Err(VolasError::Memory(_))
    ));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);

    let mut exact = ar7_capped_budget_with_quantum(cap, 1);
    let (output, measured) = measure(|| request.run(x, y, &mut exact));
    assert_ar7_cap_bounded(&exact);
    // M20 (AR7 §2.2): Buffer/Bitmap control blocks are excluded from `plan`.
    const M20_CONTROL_BLOCKS: u128 = 256;
    assert!(
        measured <= plan + M20_CONTROL_BLOCKS,
        "measured {measured}, planned {plan} (+ {M20_CONTROL_BLOCKS} M20 control blocks)"
    );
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
    let inline = WideExpansion::INLINE_WORDS;
    let bytes = (2 * inline * size_of::<Wide>()) as u128;

    let tiny = volas_numeric::SpillBudget::new(bytes - 1);
    let ample = volas_numeric::SpillBudget::new(bytes);
    let mut limited = WideExpansion::with_budget(&tiny);
    let mut full = WideExpansion::with_budget(&ample);
    let oracle = volas_numeric::SpillBudget::new(1 << 20);
    let mut ordinary = WideExpansion::with_budget(&oracle);
    for i in 0..inline {
        let term = Wide::new(1.0, 60 * i as i64);
        limited.try_add(term).unwrap();
        full.try_add(term).unwrap();
        ordinary.try_add(term).unwrap();
    }
    let next = Wide::new(1.0, 60 * inline as i64);
    assert_eq!(limited.try_add(next), Err(volas_numeric::SpillExhausted));
    assert_eq!(limited.word_count(), inline);
    assert_eq!(limited.try_csum_words().unwrap(), ordinary.try_csum_words().unwrap());
    full.try_add(next).unwrap();
    ordinary.try_add(next).unwrap();
    assert_eq!(full.word_count(), inline + 1);
    let divisor = Wide::of(7.0);
    assert_eq!(
        full.try_divided_by_wide(divisor).unwrap().to_bits(),
        ordinary.try_divided_by_wide(divisor).unwrap().to_bits()
    );

    // Growth needs the previous buffer and its replacement at the same time.
    let short_growth = volas_numeric::SpillBudget::new(3 * bytes - 1);
    let exact_growth = volas_numeric::SpillBudget::new(3 * bytes);
    let mut short = WideExpansion::with_budget(&short_growth);
    let mut exact = WideExpansion::with_budget(&exact_growth);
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
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(values.len())),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Sum,
        options: window_options(),
    };
    let mut cap = MemoryBudget::tracked_with_quantum(1);
    let _resident = cap.try_reserve(8, "resident data").unwrap();
    let expected_resident = 8u64;
    assert_eq!(cap.report().reserved_bytes, expected_resident);
    REFUSE_WIDE_SPILL.with(|refuse| refuse.set(true));
    let failure = request.run_frame(&frame, &mut cap);
    assert!(
        !REFUSE_WIDE_SPILL.with(Cell::get),
        "the allocator did not see the spill"
    );
    assert!(matches!(failure, Err(VolasError::Memory(message))
        if message.message.contains("window expansion scratch") && message.message.contains("exceed")));
    assert_eq!(cap.report().reserved_bytes, expected_resident);
    check_values(&frame.columns()[0], &values);
}

#[test]
fn full_span_growth_fits_its_admitted_layout() {
    use volas_numeric::exact::ExactExpansion;

    let spanning = (-1000..=1000)
        .step_by(57)
        .map(|e| 2.0_f64.powi(e))
        .chain([2.0_f64.powi(1000)])
        .collect::<Vec<_>>();
    let ((quotient, native_live, promotion_peak, division_growth), _) = measure(|| {
        let exact_budget = volas_numeric::SpillBudget::new(1 << 20);
        let mut exact = ExactExpansion::with_budget(&exact_budget);
        for &value in &spanning {
            exact.try_add(value).unwrap();
        }
        let (native_live, _) = allocation_sample();
        // Force native overflow while the old native capacity and the promoted
        // expansion are live, then retain the original words through division.
        for value in [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX] {
            exact.try_add(value).unwrap();
        }
        let (wide_live, promotion_peak) = allocation_sample();
        LIVE.with(|state| state.set(Some((wide_live, wide_live))));
        let quotient = exact.try_divided_by(Wide::of(7.0)).unwrap();
        let (_, division_peak) = allocation_sample();
        (
            quotient,
            native_live,
            promotion_peak,
            division_peak - wide_live,
        )
    });
    let oracle = volas_numeric::SpillBudget::new(1 << 20);
    let mut ordinary = WideExpansion::with_budget(&oracle);
    for &value in &spanning {
        ordinary.try_add_f64(value).unwrap();
    }
    assert_eq!(
        quotient.to_bits(),
        ordinary.try_divided_by(Wide::of(7.0)).unwrap().to_bits()
    );
    let initial_capacity = 2 * WideExpansion::INLINE_WORDS;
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
                &mut MemoryBudget::tracked(),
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
                &mut MemoryBudget::tracked(),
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
                &mut MemoryBudget::tracked(),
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
                &mut MemoryBudget::tracked(),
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
                &mut MemoryBudget::tracked(),
            ),
        ),
    ] {
        let request = WindowRequest::Trailing {
            span: if window == usize::MAX {
                volas_compute::WindowSpan::Expanding
            } else {
                volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(window))
            },
            min_periods: volas_compute::ObsCount(minimum),
            center: false,
            metric,
            options: window_options(),
        };
        let output_floor = (source.len() * size_of::<f64>()) as u64;
        let attempt = |cap| {
            let mut budget = ar7_capped_budget_with_quantum(cap, 1);
            let (output, measured) = measure(|| request.run(&source, right, &mut budget));
            assert_ar7_cap_bounded(&budget);
            if output.is_err() {
                assert_eq!(budget.report().reserved_bytes, 0);
            }
            (output, measured)
        };
        let (refused, refusal_peak) = attempt(output_floor - 1);
        assert!(matches!(refused, Err(VolasError::Memory(_))));
        assert!(
            refusal_peak < 4096,
            "structural refusal allocated {refusal_peak} bytes"
        );
        let exact = minimum_successful_cap(output_floor, |cap| attempt(cap).0.is_ok());
        assert!(matches!(attempt(exact - 1).0, Err(VolasError::Memory(_))));
        let (actual, measured) = attempt(exact);
        assert!(
            measured <= u128::from(exact) + 4608,
            "measured {measured}, admitted {exact}"
        );
        assert!(
            u128::from(exact) * 10 <= (measured + 4608) * 11,
            "measured {measured}, admitted {exact}"
        );
        check_values(&actual.unwrap(), &payload(&expected.unwrap()));
    }
}

#[test]
fn absolute_deviation_checks_quotient_midpoint() {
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
            &mut MemoryBudget::tracked(),
        )
        .unwrap();
        assert_eq!(ordinary.get_f64(2).to_bits(), reference.to_bits());
    }
    let control = w::dev(
        &Column::f64(vec![0.0, 1.0, 2.0, 3.0]),
        4,
        4,
        window_options(),
        &mut MemoryBudget::tracked(),
    )
    .unwrap();
    assert_eq!(control.get_f64(3).to_bits(), 1.0_f64.to_bits());
    let zero = w::dev(
        &Column::f64(vec![3.0; 3]),
        3,
        3,
        window_options(),
        &mut MemoryBudget::tracked(),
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
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(257)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Dev,
        options: volas_core::ReductionOptions {
            nan_policy: volas_core::NanPolicy::Omit,
            ..Default::default()
        },
    };
    let resident_len = 127usize;
    let quote = request.planned_bytes(&input, None);
    let mut probe = MemoryBudget::tracked_with_quantum(1);
    let resident = {
        let _held = probe.try_reserve(resident_len as u128, "resident input").unwrap();
        let r = probe.report().reserved_bytes;
        let _ = request.run(&input, None, &mut probe).unwrap();
        r
    };
    let peak = probe.report().peak_reserved_bytes;
    let attempt = |cap| {
        let mut budget = ar7_capped_budget_with_quantum(cap, 1);
        let _held = budget.try_reserve(resident_len as u128, "resident input")?;
        let result = request.run(&input, None, &mut budget);
        if result.is_err() {
            assert_eq!(budget.report().reserved_bytes, resident);
        }
        result
    };
    assert!(matches!(
        attempt((quote + u128::from(resident) - 1) as u64),
        Err(VolasError::Memory(_))
    ));
    // 33 distinct finite values => 64-leaf tree; 5 extended ancestor nodes on the -2^1000 path
    // plus 1 replacement box live simultaneously during Total::join.
    let recovery_spill = (6 * size_of::<volas_numeric::wide::WideExpansion<'_>>()) as u128;
    assert_eq!(u128::from(peak), quote + u128::from(resident) + recovery_spill);
    assert!(matches!(attempt(peak - 1), Err(VolasError::Memory(_))));
    let expected = request
        .run(&input, None, &mut MemoryBudget::tracked())
        .unwrap();
    let (result, measured) = measure(|| attempt(peak));
    let result = result.unwrap();
    assert!(measured <= u128::from(peak) + 4096, "measured {measured}, cap {peak}");
    assert_eq!(result.validity_mask(true).unwrap(), expected.validity_mask(true).unwrap());
    check_values(&result, &expected.to_f64_vec().unwrap());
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
                span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(window)),
                min_periods: volas_compute::ObsCount(2),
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
                        &mut MemoryBudget::tracked(),
                    ),
                    WindowMetric::Cov(ddof) => w::cov(
                        &Column::f64(left.clone()),
                        &Column::f64(rhs.to_vec()),
                        window,
                        2,
                        ddof,
                        window_options(),
                        &mut MemoryBudget::tracked(),
                    ),
                    _ => unreachable!(),
                }
                .unwrap()
            };
            let (both, plan, measured) = check_exact_cap(request, &x, Some(&y));
            assert!(
                measured <= plan + 1024,
                "measured {measured}, planned {plan}"
            );
            assert!(
                measured >= 2 * padded + (rows * size_of::<f64>()) as u128,
                "measured {measured}, padded {padded}, rows {rows}"
            );
            check_values(&both, &payload(&expected(&right))[forward..]);

            let (same, same_plan, same_measured) = check_exact_cap(request, &x, Some(&x));
            assert!(
                same_measured <= same_plan + 1024,
                "measured {same_measured}, planned {same_plan}"
            );
            let x_copy = x.clone();
            let (_, distinct_x_plan, distinct_x_measured) =
                check_exact_cap(request, &x, Some(&x_copy));
            assert_eq!(distinct_x_plan - same_plan, padded);
            assert!(
                distinct_x_measured.abs_diff(same_measured + padded) <= 512,
                "distinct_x {distinct_x_measured}, same_x {same_measured}, padded {padded}"
            );
            check_values(&same, &payload(&expected(&left))[forward..]);

            let (_, same_y_plan, same_y_measured) = check_exact_cap(request, &y, Some(&y));
            let y_copy = y.clone();
            let (_, distinct_y_plan, distinct_y_measured) =
                check_exact_cap(request, &y, Some(&y_copy));
            assert_eq!(distinct_y_plan - same_y_plan, padded);
            assert!(
                distinct_y_measured.abs_diff(same_y_measured + padded) <= 512,
                "distinct_y {distinct_y_measured}, same_y {same_y_measured}, padded {padded}"
            );

            let uncentered = WindowRequest::Trailing {
                span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(window)),
                min_periods: volas_compute::ObsCount(2),
                center: false,
                metric,
                options: window_options(),
            };
            let (_, narrow_plan, narrow_measured) = check_exact_cap(uncentered, &x, Some(&y));
            let (_, wide_plan, wide_measured) = check_exact_cap(uncentered, &widened, Some(&y));
            let widening = (rows * size_of::<f64>()) as u128;
            assert_eq!(narrow_plan - wide_plan, widening);
            assert!(
                narrow_measured.abs_diff(wide_measured + widening) <= 512,
                "narrow {narrow_measured}, wide {wide_measured}, widening {widening}"
            );
        }
    }
}

#[test]
fn named_window_operations_refuse_through_the_compute_request() {
    let source = Column::f64(vec![0.25, 4.0]);
    for metric in [WindowMetric::Mean, WindowMetric::Sum, WindowMetric::Count] {
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(2)),
            min_periods: volas_compute::ObsCount(1),
            center: false,
            metric,
            options: window_options(),
        };
        let mut budget = ar7_capped_budget_with_quantum(0, 1);
        let result = request.run(&source, None, &mut budget);
        assert!(
            matches!(result, Err(VolasError::Memory(message)) if message.message.contains("windowed column bytes"))
        );
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(budget.report().refusal_count >= 1);
    }
}


mod least_squares_parameters {
    use volas_compute::indicators;
    use volas_compute::metadata::LinregLine;
    use volas_compute::resume::StepOutcome;
    use volas_compute::{IndicatorCodec, IndicatorKernel};
    use volas_core::budget::MemoryBudget;
    use volas_core::{Column, VolasError};
    use volas_compute::IndicatorOptions;

    fn budget() -> MemoryBudget {
        MemoryBudget::tracked()
    }

    fn to_opt_f64(col: &Column) -> Vec<Option<f64>> {
        (0..col.len()).map(|i| col.is_valid(i).then(|| col.get_f64(i))).collect()
    }

    #[test]
    fn linearreg_family_rejects_period_below_two() {
        let mut b = budget();
        let opts = IndicatorOptions::default();
        let col = Column::f64(vec![1.0, 2.0, 3.0]);
        type BatchLinregFn = fn(&Column, usize, usize, IndicatorOptions, &mut MemoryBudget) -> volas_core::Result<Column>;
        let batch_fns: [(&str, BatchLinregFn); 5] = [
            ("linearreg", indicators::linearreg),
            ("linearreg_slope", indicators::linearreg_slope),
            ("linearreg_intercept", indicators::linearreg_intercept),
            ("linearreg_angle", indicators::linearreg_angle),
            ("tsf", indicators::tsf),
        ];
        let lines = [
            LinregLine::Value,
            LinregLine::Slope,
            LinregLine::Intercept,
            LinregLine::Angle,
            LinregLine::Forecast,
        ];
        for period in [0usize, 1] {
            for (name, f) in batch_fns {
                assert!(
                    matches!(f(&col, period, 0, opts, &mut b), Err(VolasError::Value(_))),
                    "{name} batch must reject period {period}"
                );
            }
            for line in lines {
                assert!(
                    matches!(
                        IndicatorCodec::new(IndicatorKernel::LinearRegression { period, line }, opts),
                        Err(VolasError::Value(_))
                    ),
                    "resume codec for {line:?} must reject period {period}"
                );
            }
        }
        let ws_budget = MemoryBudget::with_cap(64 * 1024 * 1024);
        let mut ws = ws_budget.try_reserve(0, "indicator test").unwrap();
        for (line, (_, f)) in lines.into_iter().zip(batch_fns) {
            let batch = to_opt_f64(&f(&col, 2, 0, opts, &mut b).unwrap());
            let codec = IndicatorCodec::new(IndicatorKernel::LinearRegression { period: 2, line }, opts).unwrap();
            let mut state = codec.capture(&[&col], 0, 0..2, &mut ws).unwrap();
            let step = codec.advance_row(&mut state, 2, &[Some(3.0)], opts.window_clock, &mut ws).unwrap();
            assert_eq!(step, StepOutcome::Value(batch[2]), "period 2 {line:?}");
        }
    }
}


mod extent_and_operand_admission {
    use volas_compute::indicators::{self, CdpLine};
    use volas_compute::window::{EwmMetric, WindowMetric, WindowRequest};
    use volas_core::budget::MemoryBudget;
    use volas_core::{Column, DataFrame, NanPolicy, ReductionOptions, VolasError};
    use volas_compute::{Clock, IndicatorOptions};

    fn budget() -> MemoryBudget {
        MemoryBudget::tracked()
    }

    #[test]
    fn window_run_frame_supports_first_and_last_on_utf8_columns() {
        let mut b = budget();
        let col = Column::str(vec!["a".into(), "b".into(), "c".into()]);
        let frame = DataFrame::new(vec!["s".into()], vec![col], None).unwrap();
        for metric in [WindowMetric::First, WindowMetric::Last] {
            let req = WindowRequest::Trailing {
                span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(2)),
                min_periods: volas_compute::ObsCount(1),
                center: false,
                metric,
                options: ReductionOptions::default(),
            };
            let out = req.run_frame(&frame, &mut b).unwrap();
            assert_eq!(out.height(), 3);
            assert_eq!(out.width(), 1);
        }
    }

    #[test]
    fn window_peak_bytes_for_extent_does_not_overflow_on_huge_extent() {
        let col = Column::f64(vec![1.0, 2.0, 3.0]);
        for span in [
            volas_compute::WindowSpan::Expanding,
            volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(usize::MAX - 1)),
        ] {
            for metric in [WindowMetric::Median, WindowMetric::Dev] {
                let req = WindowRequest::Trailing {
                    span,
                    min_periods: volas_compute::ObsCount(1),
                    center: false,
                    metric,
                    options: ReductionOptions::default(),
                };
                let out = req.run(&col, None, &mut budget()).unwrap();
                let peak = req.planned_bytes(&col, None) as u64;
                let mut exact = super::ar7_capped_budget_with_quantum(peak, 1);
                let exact_out = req.run(&col, None, &mut exact).unwrap();
                assert!(exact.report().peak_reserved_bytes <= peak);
                assert!(out.equals(&exact_out));
                let mut tight = super::ar7_capped_budget_with_quantum(peak - 1, 1);
                assert!(matches!(req.run(&col, None, &mut tight), Err(VolasError::Memory(_))));
                assert_eq!(tight.report().reserved_bytes, 0);
            }
        }
    }

    #[test]
    fn window_run_frame_rejects_paired_metrics_on_empty_dataframe() {
        let mut b = budget();
        let empty = DataFrame::new(vec![], vec![], None).unwrap();
        for req in [
            WindowRequest::Trailing {
                span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
                min_periods: volas_compute::ObsCount(1), center: false, metric: WindowMetric::Corr,
                options: ReductionOptions::default(),
            },
            WindowRequest::Trailing {
                span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
                min_periods: volas_compute::ObsCount(1), center: false, metric: WindowMetric::Cov(1),
                options: ReductionOptions::default(),
            },
            WindowRequest::Ewm {
                alpha: 0.5, adjust: true, clock: Clock::Positions, min_periods: volas_compute::ObsCount(1),
                metric: EwmMetric::Corr, nan_policy: NanPolicy::Propagate,
            },
            WindowRequest::Ewm {
                alpha: 0.5, adjust: true, clock: Clock::Positions, min_periods: volas_compute::ObsCount(1),
                metric: EwmMetric::Cov { bias: false }, nan_policy: NanPolicy::Propagate,
            },
        ] {
            let err = req.run_frame(&empty, &mut b).unwrap_err();
            assert!(matches!(err, VolasError::Value(_)), "expected Value error, got {err:?}");
        }
    }

    #[test]
    fn origin_overflow_returns_value_error_instead_of_panicking() {
        let mut b = budget();
        let raise = IndicatorOptions { nan_policy: NanPolicy::Raise, ..Default::default() };
        let data = Column::f64(vec![1.0, f64::NAN]);
        assert!(matches!(
            indicators::sum(&data, 2, usize::MAX, raise, &mut b),
            Err(VolasError::Value(_))
        ));
        let h = Column::f64(vec![2.0, 3.0]);
        let l = Column::f64(vec![1.0, 2.0]);
        let c = Column::f64(vec![1.5, 2.5]);
        assert!(matches!(
            indicators::cdp_from(&h, &l, &c, CdpLine::Cdp, usize::MAX, raise, &mut b),
            Err(VolasError::Value(_))
        ));
    }
}

#[test]
fn centered_extent_overflow_precedes_window_allocation() {
    // Note: `peak_bytes_for_extent(usize::MAX, ...)` was removed in AR2-01/AR2-15;
    // `params::padded_len` overflow is unreachable for any real `Column` because
    // `source.len() <= isize::MAX` and `forward <= source.len()`, so `len + forward <= usize::MAX - 1`.
    // Verify that centered window validation still precedes memory admission under a 0-byte cap.
    let invalid = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(4),
        center: true,
        metric: WindowMetric::Mean,
        options: ReductionOptions::default(),
    };
    let source = Column::f64(vec![1.0, 2.0, 3.0]);
    let mut cap = ar7_capped_budget_with_quantum(0, 1);
    assert!(matches!(invalid.run(&source, None, &mut cap), Err(VolasError::Value(_))));
    assert_eq!(cap.report().reserved_bytes, 0);
}

#[test]
fn borrowed_kurtosis_uses_the_caller_sized_normalization_buffer() {
    let source = Column::f64(vec![0.0, 1.0, 2.0, 2.0_f64.powi(70)]);
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(4)),
        min_periods: volas_compute::ObsCount(4),
        center: false,
        metric: WindowMetric::Kurt,
        options: ReductionOptions::default(),
    };
    let cap = request.planned_bytes(&source, None) as u64;
    let mut budget = ar7_capped_budget_with_quantum(cap, 1);
    let kurt = request.run(&source, None, &mut budget).unwrap();
    assert_ar7_cap_bounded(&budget);
    assert!((0..3).all(|row| !kurt.is_valid(row)));
    assert!(kurt.is_valid(3));
    // At this scale the first three normalized observations approach zero.
    // The four-point adjusted Fisher estimate of [0,0,0,1] is 4.
    assert!((kurt.get_f64(3) - 4.0).abs() <= 2.0 * f64::EPSILON * 4.0);
}

#[test]
fn historical_volatility_history_counts_infinite_returns_and_skips_generated_nan() {
    use volas_compute::{IndicatorKernel, IndicatorOptions};

    let prices = Column::f64(vec![-1.0, 1.0, f64::INFINITY, f64::INFINITY, 2.0, 0.0, 4.0, 8.0]);
    let options = IndicatorOptions { nan_policy: NanPolicy::Omit, ..Default::default() };
    let mut budget = MemoryBudget::with_cap(1 << 20);
    let kernel = IndicatorKernel::HistoricalVolatility { period: 3, annualization: 1.0 };
    // Returns at rows 2 and 4 are +inf and -inf. Row 3 is inf - inf.
    assert_eq!(kernel.earliest_exact_row(&[&prices], 0..8, 2, options, &mut budget).unwrap(), 5);
    let codec = volas_compute::IndicatorCodec::new(kernel, options).unwrap();
    let output = codec.column(&[&prices], volas_core::PhysicalRow(0), &mut budget).unwrap();
    assert!((0..7).all(|row| !output.is_valid(row)));
    assert!(output.is_valid(7) && output.get_f64(7).is_nan());
}
