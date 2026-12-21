use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr;

mod support;

use support::{
    ar7_capped_budget_with_quantum, ar7_tracked_budget, assert_ar7_cap_bounded, assert_ar7_reclaimed,
};
use volas_compute::window::{self as w, EwmMetric, WindowMetric, WindowPlan, WindowRequest};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, DataFrame, DType, NanPolicy, ReductionOptions, Validity, VolasError};
use volas_compute::Clock;
use volas_numeric::wide::{Wide, WideExpansion};

fn assert_ar7_cap_boundary<T>(op: impl Fn(&mut MemoryBudget) -> volas_core::Result<T>) {
    let mut probe = MemoryBudget::tracked_with_quantum(1);
    let out = op(&mut probe).expect("tracked probe");
    let peak = probe.report().peak_reserved_bytes;
    drop(out);
    assert_ar7_reclaimed(&probe, 1);

    let mut exact = ar7_capped_budget_with_quantum(peak, 1);
    let out = op(&mut exact).expect("exact cap should succeed");
    assert_ar7_cap_bounded(&exact);
    drop(out);
    assert_ar7_reclaimed(&exact, peak);

    if peak > 0 {
        let mut short = ar7_capped_budget_with_quantum(peak - 1, 1);
        let err = op(&mut short).err().expect("cap - 1 must refuse");
        assert!(matches!(err, VolasError::Memory(_)), "expected Memory refusal, got {err:?}");
        assert_eq!(short.report().reserved_bytes, 0);
        assert_ar7_cap_bounded(&short);
        assert!(short.report().refusal_count >= 1);
    }
}

thread_local! {
    static LIVE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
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

fn check(
    request: WindowRequest, x: &Column, y: Option<&Column>, expected: &[f64], dtype: DType,
) {
    let peak = request.planned_bytes(x, y);
    let cap = u64::try_from(peak).unwrap();
    let mut short = ar7_capped_budget_with_quantum(cap - 1, 1);
    let (refused, refusal_peak) = measure(|| request.run(x, y, &mut short));
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert_eq!(short.report().reserved_bytes, 0);
    assert!(short.report().refusal_count >= 1);
    assert!(refusal_peak < 4096, "refusal allocated {refusal_peak} bytes");

    let mut exact = ar7_capped_budget_with_quantum(cap, 1);
    let (output, measured) = measure(|| request.run(x, y, &mut exact));
    let output = output.unwrap();
    assert_ar7_cap_bounded(&exact);
    assert!(measured <= peak + 640 && peak * 10 <= (measured + 640) * 12, "peak {peak}, measured {measured}");
    assert_eq!(output.dtype(), dtype);
    for (i, (&actual, &want)) in output.to_f64_vec().unwrap().iter().zip(expected).enumerate() {
        assert_eq!(output.is_valid(i), !want.is_nan(), "validity at row {i}");
        assert!(actual.is_nan() && want.is_nan() || actual.to_bits() == want.to_bits(), "row {i}: {actual} vs {want}");
    }
    assert_eq!(output.len(), expected.len());
    drop(output);
    assert_ar7_reclaimed(&exact, 1);
}

#[test]
fn trailing_windows_admit_result_and_kernel_workspace_at_the_measured_peak() {
    const N: usize = 65536;
    let mut values = (0..N).map(|i| ((i * 97) % N) as f64).collect::<Vec<_>>();
    values[9] = f64::NAN;
    let others = (0..N).map(|i| (i % 37) as f64).collect::<Vec<_>>();
    let x = Column::f64_with(values.clone(), Validity::from_valid_iter(N, values.iter().map(|v| !v.is_nan())).unwrap()).unwrap();
    let y = Column::f64(others.clone());
    let window = 32;
    let minimum = 4;
    use WindowMetric::*;
    let opts = ReductionOptions::default();
    let mut budget = MemoryBudget::tracked();
    let unpaired = [
        (Count, w::count(&x, window, minimum, false, &mut budget), DType::I64),
        (Sum, w::sum(&x, window, minimum, opts, &mut budget), DType::F64),
        (Mean, w::mean(&x, window, minimum, opts, &mut budget), DType::F64),
        (Var(1), w::var(&x, window, minimum, 1, opts, &mut budget), DType::F64),
        (Std(1), w::std(&x, window, minimum, 1, opts, &mut budget), DType::F64),
        (Sem(1), w::sem(&x, window, minimum, 1, opts, &mut budget), DType::F64),
        (Min, w::min(&x, window, minimum, opts, &mut budget), DType::F64),
        (Max, w::max(&x, window, minimum, opts, &mut budget), DType::F64),
        (Skew, w::skew(&x, window, minimum, opts, &mut budget), DType::F64),
        (Kurt, w::kurt(&x, window, minimum, opts, &mut budget), DType::F64),
        (Median, w::median(&x, window, minimum, opts, &mut budget), DType::F64),
        (Mode, w::mode(&x, window, minimum, opts, &mut budget), DType::F64),
        (Nunique, w::nunique(&x, window, minimum, opts, &mut budget), DType::I64),
        (
            Quantile { q: 0.3, interpolation: volas_numeric::QuantileMethod::Linear },
            w::quantile(&x, window, minimum, 0.3, volas_numeric::QuantileMethod::Linear, opts, &mut budget), DType::F64,
        ),
    ];
    for (metric, expected, dtype) in unpaired {
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(window)),
            min_periods: volas_compute::ObsCount(minimum),
            center: false,
            metric,
            options: opts,
        };
        check(request, &x, None, &expected.unwrap().to_f64_vec().unwrap(), dtype);
    }
    for (metric, last) in [(First, false), (Last, true)] {
        let expected = (0..values.len())
            .map(|row| {
                let start = (row + 1).saturating_sub(window);
                let mut valid_indices = (start..=row).filter(|&i| values[i].is_finite());
                let count = valid_indices.clone().count();
                if count < minimum {
                    return f64::NAN;
                }
                let idx = if last { valid_indices.next_back() } else { valid_indices.next() };
                idx.map_or(f64::NAN, |i| values[i])
            })
            .collect::<Vec<_>>();
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(window)),
            min_periods: volas_compute::ObsCount(minimum),
            center: false,
            metric,
            options: opts,
        };
        check(request, &x, None, &expected, DType::F64);
    }
    let pairs = [
        (Cov(1), w::cov(&x, &y, window, minimum, 1, opts, &mut budget)),
        (Corr, w::corr(&x, &y, window, minimum, opts, &mut budget)),
    ];
    for (metric, expected) in pairs {
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(window)),
            min_periods: volas_compute::ObsCount(minimum),
            center: false,
            metric,
            options: opts,
        };
        check(request, &x, Some(&y), &expected.unwrap().to_f64_vec().unwrap(), DType::F64);
    }

    let forward = N - N / 2 - 1;
    let trailing = w::rank(&x, N, minimum, volas_core::RankMethod::Average, true, false, opts, &mut budget)
        .unwrap().to_f64_vec().unwrap();
    let mut expected = trailing[forward..].to_vec();
    let target = values[N - 1];
    let mut rank = values.iter().filter(|&&v| v <= target).count();
    for &leaving in &values[..forward] {
        rank -= usize::from(leaving <= target);
        expected.push(rank as f64);
    }
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(N)),
        center: true,
        min_periods: volas_compute::ObsCount(minimum),
        metric: Rank { method: volas_core::RankMethod::Average, ascending: true, pct: false }, options: opts,
    };
    check(request, &x, None, &expected, DType::F64);
    for (metric, expected, dtype) in [
        (Median, w::median(&x, usize::MAX, minimum, opts, &mut budget), DType::F64),
        (Nunique, w::nunique(&x, usize::MAX, minimum, opts, &mut budget), DType::I64),
    ] {
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Expanding,
            min_periods: volas_compute::ObsCount(minimum),
            center: false,
            metric,
            options: opts,
        };
        check(request, &x, None, &expected.unwrap().to_f64_vec().unwrap(), dtype);
    }
}

#[test]
fn ewm_admits_an_output_and_only_the_needed_conversions() {
    let narrow = (0..8192).map(|i| if i == 4 { f32::NAN } else { (i % 97) as f32 }).collect::<Vec<_>>();
    let values = narrow.iter().copied().map(f64::from).collect::<Vec<_>>();
    let validity = Validity::from_valid_iter(values.len(), values.iter().map(|x| !x.is_nan())).unwrap();
    let x = Column::f32_with(narrow, validity.clone()).unwrap();
    let y = Column::f64_with(values.clone(), validity).unwrap();
    let alpha = 0.15;
    let minimum = 3;
    let mut budget = MemoryBudget::tracked();
    let metrics = [
        (EwmMetric::Sum, None, w::ewm_sum(&y, alpha, Clock::Observations, minimum, NanPolicy::Propagate, &mut budget)),
        (EwmMetric::Mean, None, w::ewm_mean(&y, alpha, true, Clock::Observations, minimum, NanPolicy::Propagate, &mut budget)),
        (EwmMetric::Var { bias: false }, None, w::ewm_var(&y, alpha, true, Clock::Observations, false, minimum, NanPolicy::Propagate, &mut budget)),
        (EwmMetric::Std { bias: true }, None, w::ewm_std(&y, alpha, true, Clock::Observations, true, minimum, NanPolicy::Propagate, &mut budget)),
        (EwmMetric::Cov { bias: true }, Some(&y), w::ewm_cov(&y, &y, alpha, true, Clock::Observations, true, minimum, NanPolicy::Propagate, &mut budget)),
        (EwmMetric::Corr, Some(&y), w::ewm_corr(&y, &y, alpha, true, Clock::Observations, minimum, NanPolicy::Propagate, &mut budget)),
    ];
    for (metric, other, expected) in metrics {
        let request = WindowRequest::Ewm { alpha, adjust: true, clock: Clock::Observations, nan_policy: NanPolicy::Propagate, min_periods: volas_compute::ObsCount(minimum), metric };
        check(request, &x, other, &expected.unwrap().to_f64_vec().unwrap(), DType::F64);
    }
}

#[test]
fn frame_admission_counts_all_results_before_materializing_a_column() {
    let rows = 8192;
    let source = Column::f64((0..rows).map(|i| i as f64).collect());
    let frame = DataFrame::new(vec!["x".into(), "y".into()], vec![source.clone(), source.clone()], None).unwrap();
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Expanding, min_periods: volas_compute::ObsCount(1), center: false, metric: WindowMetric::Median, options: ReductionOptions::default(),
    };
    let single = request.planned_bytes(&source, None) as u64;
    let mut budget = ar7_capped_budget_with_quantum(single, 1);
    let (refusal, allocated) = measure(|| request.run_frame(&frame, &mut budget));
    assert!(matches!(refusal, Err(VolasError::Memory(_))));
    assert_eq!(budget.report().reserved_bytes, 0);
    assert!(budget.report().refusal_count >= 1);
    assert!(allocated < 4096, "allocated {allocated} bytes before refusal");

    let planned_frame = request.planned_frame_bytes(&frame).unwrap();
    let expected_frame = single as u128
        + (rows * size_of::<f64>()) as u128
        + (2 * size_of::<Column>()) as u128;
    assert_eq!(planned_frame, expected_frame);
    let cap = u64::try_from(planned_frame).unwrap();
    let mut below_frame = ar7_capped_budget_with_quantum(cap - 1, 1);
    assert!(matches!(request.run_frame(&frame, &mut below_frame), Err(VolasError::Memory(_))));
    assert_eq!(below_frame.report().reserved_bytes, 0);
    assert!(below_frame.report().refusal_count >= 1);
    let mut out_budget = ar7_capped_budget_with_quantum(cap, 1);
    let output = request.run_frame(&frame, &mut out_budget).unwrap();
    assert_ar7_cap_bounded(&out_budget);
    assert_eq!(output.columns()[0], output.columns()[1]);
    // V-05: frame's admitted column directory owner stays live until output drops.
    assert!(u128::from(out_budget.report().reserved_bytes) >= (2 * size_of::<Column>()) as u128);
    drop(output);
    assert_ar7_reclaimed(&out_budget, cap);
}

#[test]
fn centered_frame_admits_the_typed_workset_of_unclassified_floats() {
    use volas_core::missing::JointCellFact;
    use volas_core::Scalar;

    #[allow(dead_code)]
    #[derive(Clone, Copy)]
    enum SlidingObservationLayout {
        Single(Scalar),
        Pair(Scalar, Scalar),
    }

    #[allow(dead_code)]
    #[derive(Clone, Copy)]
    struct SlidingEntryLayout {
        row: usize,
        original: SlidingObservationLayout,
        class: JointCellFact,
        x: f64,
        y: f64,
    }

    let rows = 8192;
    let input = || {
        let mut values = (0..rows).map(|row| row as f64).collect::<Vec<_>>();
        values[rows / 2] = f64::NAN;
        Column::f64(values)
    };
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(3),
        center: true,
        metric: WindowMetric::Mean,
        options: ReductionOptions::default(),
    };
    let dir_bytes = size_of::<Column>() as u128;
    let retained_col = (rows * size_of::<f64>() + rows.div_ceil(64) * size_of::<u64>()) as u128;
    let work_col = retained_col + (3 * size_of::<SlidingEntryLayout>()) as u128;

    let sample = input();
    let plan = WindowPlan::build(&request, &sample, None).unwrap();
    assert_eq!(plan.planned_bytes(), work_col);
    assert_eq!(plan.retained_bytes(), retained_col);

    let short_frame = DataFrame::new(vec!["x".into()], vec![input()], None).unwrap();
    let schema_index_lease = u128::from(short_frame.schema_storage_bytes_ar7());
    let work_peak = work_col + dir_bytes;
    let publish_peak = retained_col + dir_bytes + schema_index_lease;
    let cap = u64::try_from(work_peak.max(publish_peak)).unwrap();
    let mut short_budget = ar7_capped_budget_with_quantum(cap - 1, 1);
    assert!(matches!(request.run_frame(&short_frame, &mut short_budget), Err(VolasError::Memory(_))));
    assert_eq!(short_budget.report().reserved_bytes, 0);
    assert!(short_budget.report().refusal_count >= 1);
    let source = input();
    assert!(source.known_input_fact().is_none());
    let frame = DataFrame::new(vec!["x".into()], vec![source], None).unwrap();
    let mut exact_budget = ar7_capped_budget_with_quantum(cap, 1);
    let result = request.run_frame(&frame, &mut exact_budget).unwrap();
    assert_ar7_cap_bounded(&exact_budget);
    let output = &result.columns()[0];
    assert_eq!(output.get_f64(2).to_bits(), 2.0_f64.to_bits());
    assert!(output.is_valid(rows / 2) && output.get_f64(rows / 2).is_nan());
    drop(result);
    assert_ar7_reclaimed(&exact_budget, cap);
}

#[test]
fn exponent_spread_and_normalized_recovery_fit_the_admitted_workspace() {
    let x = (-1000..=1000).step_by(57).map(|e| 2.0_f64.powi(e)).collect::<Vec<_>>();
    let y = x.iter().rev().copied().collect::<Vec<_>>();
    let source = Column::f64(x.clone());
    let other = Column::f64(y.clone());
    let window = usize::MAX;
    let minimum = 4;
    use WindowMetric::*;
    let opts = ReductionOptions::default();
    let mut budget = MemoryBudget::tracked();

    for (metric, right, expected) in [
        (Sum, None, w::sum(&source, window, minimum, opts, &mut budget)),
        (Mean, None, w::mean(&source, window, minimum, opts, &mut budget)),
        (Std(1), None, w::std(&source, window, minimum, 1, opts, &mut budget)),
        (Skew, None, w::skew(&source, window, minimum, opts, &mut budget)),
        (Kurt, None, w::kurt(&source, window, minimum, opts, &mut budget)),
        (Cov(1), Some(&other), w::cov(&source, &other, window, minimum, 1, opts, &mut budget)),
        (Corr, Some(&other), w::corr(&source, &other, window, minimum, opts, &mut budget)),
    ] {
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Expanding,
            min_periods: volas_compute::ObsCount(minimum),
            center: false,
            metric,
            options: opts,
        };
        let quote = request.planned_bytes(&source, right) as u64;
        let attempt = |cap| {
            let mut budget = ar7_capped_budget_with_quantum(cap, 1);
            let (output, measured) = measure(|| request.run(&source, right, &mut budget));
            assert_ar7_cap_bounded(&budget);
            if output.is_err() {
                assert_eq!(budget.report().reserved_bytes, 0);
            }
            (output, measured)
        };
        assert!(matches!(attempt(quote - 1).0, Err(VolasError::Memory(_))));
        let mut low = quote;
        let mut high = 1 << 20;
        assert!(attempt(high).0.is_ok());
        while low < high {
            let mid = low + (high - low) / 2;
            if attempt(mid).0.is_ok() { high = mid; } else { low = mid + 1; }
        }
        assert!(matches!(attempt(high - 1).0, Err(VolasError::Memory(_))));
        let peak = u128::from(high);
        let (actual, measured) = attempt(high);
        assert!(measured <= peak + 1024, "measured {measured}, admitted {peak}");
        assert!(peak * 10 <= (measured + 1024) * 11, "measured {measured}, admitted {peak}");
        for (actual, expected) in actual.unwrap().to_f64_vec().unwrap().iter().zip(expected.unwrap().to_f64_vec().unwrap()) {
            assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits());
        }
    }
}

#[test]
fn spill_grant_covers_clones_and_releases_finished_expansions() {
    let words = WideExpansion::INLINE_WORDS + 1;
    let initial_spill = (2 * WideExpansion::INLINE_WORDS * size_of::<Wide>()) as u128;
    let copy = (words * size_of::<Wide>()) as u128;
    let kernel = |bytes| -> Result<_, volas_numeric::SpillExhausted> {
        use volas_numeric::SpillBudget;
        use volas_numeric::wide::WideExpansion;

        let budget = SpillBudget::new(bytes);
        let build = || -> Result<_, volas_numeric::SpillExhausted> {
            let mut sum = WideExpansion::with_budget(&budget);
            for i in 0..words {
                sum.try_add(Wide::new(1.0, i as i64 * 60))?;
            }
            Ok(sum)
        };
        {
            let sum = build()?;
            let cloned = sum.try_clone()?;
            assert_eq!(cloned.word_count(), words);
        }
        let rebuilt = build()?;
        Ok(rebuilt.word_count())
    };
    assert_eq!(kernel(initial_spill + copy - 1), Err(volas_numeric::SpillExhausted));
    assert_eq!(kernel(initial_spill + copy), Ok(words));
}

#[test]
fn sem_borrowed_sliding_reduction_uses_zero_extra_workspace() {
    const N: usize = 16_384;
    const PERIOD: usize = 37;
    let values = (0..N).map(|i| 100.0 + (i as f64) * 0.25).collect::<Vec<_>>();
    let validity = Validity::from_valid_iter(N, (0..N).map(|row| row != 40)).unwrap();
    let source = Column::f64_with(values, validity).unwrap();
    let options = ReductionOptions { min_count: PERIOD, ..Default::default() };
    let sem = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(PERIOD)),
        min_periods: volas_compute::ObsCount(PERIOD),
        center: false,
        metric: WindowMetric::Sem(1),
        options,
    };
    let output_only = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(PERIOD)),
        min_periods: volas_compute::ObsCount(PERIOD),
        center: false,
        metric: WindowMetric::Count,
        options,
    };
    let guessed = output_only.planned_bytes(&source, None);
    let actual = sem.planned_bytes(&source, None);
    assert_eq!(actual, guessed, "ordinary SEM over an F64 column needs zero workspace beyond output");
    let cap = u64::try_from(actual).unwrap();
    let (refused, refusal_peak) = measure(|| {
        sem.run(&source, None, &mut ar7_capped_budget_with_quantum(cap - 1, 1))
    });
    assert!(matches!(refused, Err(VolasError::Memory(_))));
    assert!(refusal_peak < guessed, "refusal must precede the output allocation");
    let mut exact = ar7_capped_budget_with_quantum(cap, 1);
    let (result, measured) = measure(|| sem.run(&source, None, &mut exact));
    let result = result.unwrap();
    assert_ar7_cap_bounded(&exact);
    assert!(measured <= actual + 640, "measured {measured} > actual {actual} + 640");
    assert!((0..PERIOD - 1).chain(40..40 + PERIOD).all(|row| !result.is_valid(row)));
}

#[test]
fn centered_dense_var_and_std_refuse_before_kernel_execution() {
    const N: usize = 16_384;
    const WINDOW: usize = 9;
    let forward = (WINDOW - WINDOW / 2 - 1).min(N);
    let padded = N + forward;
    let source = Column::f64((0..N).map(|i| (i as f64) * 0.25).collect());
    let short_cap = (padded * size_of::<f64>() + 1) as u64;

    for metric in [WindowMetric::Var(1), WindowMetric::Std(1)] {
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(WINDOW)),
            min_periods: volas_compute::ObsCount(WINDOW),
            center: true,
            metric,
            options: ReductionOptions::default(),
        };
        let planned = request.planned_bytes(&source, None);
        assert!(planned > u128::from(short_cap));

        let mut short = ar7_capped_budget_with_quantum(short_cap, 1);
        let (refused, refusal_peak) = measure(|| request.run(&source, None, &mut short));
        assert!(matches!(refused, Err(VolasError::Memory(_))), "{metric:?}: expected refusal");
        assert_eq!(short.report().reserved_bytes, 0);
        assert!(short.report().refusal_count >= 1);
        assert!(
            refusal_peak < 4096,
            "{metric:?}: refusal must precede kernel execution, allocated {refusal_peak} bytes"
        );

        let mut exact = ar7_capped_budget_with_quantum(u64::try_from(planned).unwrap(), 1);
        let out = request.run(&source, None, &mut exact).unwrap();
        assert_ar7_cap_bounded(&exact);
        assert_eq!(out.len(), N);
    }
}

#[test]
fn utf8_first_and_last_refuse_before_gather_copy() {
    const N: usize = 1024;
    const WINDOW: usize = 5;
    let payload = "x".repeat(512);
    let source = Column::str((0..N).map(|_| payload.clone()).collect());
    let offsets_only_cap = ((N + 1) * size_of::<i64>()) as u64;

    for metric in [WindowMetric::First, WindowMetric::Last] {
        let request = WindowRequest::Trailing {
            span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(WINDOW)),
            min_periods: volas_compute::ObsCount(1),
            center: false,
            metric,
            options: ReductionOptions::default(),
        };
        let planned = request.planned_bytes(&source, None);
        assert!(planned > u128::from(offsets_only_cap));

        let mut short = ar7_capped_budget_with_quantum(offsets_only_cap, 1);
        let (refused, refusal_peak) = measure(|| request.run(&source, None, &mut short));
        assert!(matches!(refused, Err(VolasError::Memory(_))), "{metric:?}: expected refusal");
        assert_eq!(short.report().reserved_bytes, 0);
        assert!(short.report().refusal_count >= 1);
        assert!(
            refusal_peak < 4096,
            "{metric:?}: refusal must precede gather copy, allocated {refusal_peak} bytes"
        );

        let mut exact = ar7_capped_budget_with_quantum(u64::try_from(planned).unwrap(), 1);
        let out = request.run(&source, None, &mut exact).unwrap();
        assert_ar7_cap_bounded(&exact);
        assert_eq!(out.len(), N);
        assert_eq!(out.str_at(0), Some(payload.as_str()));
    }
}

/// Critical test (V-04): `WindowPlan::build` binds operands into a non-`Copy` plan so
/// `execute_in(&mut budget)` cannot mismatch or panic on paired or dense routes.
#[test]
fn window_plan_owns_validated_operands_without_panic() {
    let x = Column::f64(vec![1.0, 2.0, 4.0, 8.0, 16.0]);
    let y = Column::f64(vec![2.0, 4.0, 6.0, 8.0, 10.0]);
    let opts = ReductionOptions::default();

    let paired_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Cov(1),
        options: opts,
    };
    assert!(WindowPlan::build(&paired_req, &x, None).is_err());
    let paired_plan = WindowPlan::build(&paired_req, &x, Some(&y)).unwrap();

    let dense_req = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Var(1),
        options: opts,
    };
    let dense_plan = WindowPlan::build(&dense_req, &x, None).unwrap();

    let ewm_req = WindowRequest::Ewm {
        alpha: 0.5,
        adjust: true,
        clock: Clock::Positions,
        min_periods: volas_compute::ObsCount(1),
        metric: EwmMetric::Mean,
        nan_policy: NanPolicy::Propagate,
    };
    let ewm_plan = WindowPlan::build(&ewm_req, &x, None).unwrap();

    let mut budget = ar7_tracked_budget();
    {
        let cov = paired_plan.execute_in(&mut budget).unwrap();
        let var = dense_plan.execute_in(&mut budget).unwrap();
        let ewm = ewm_plan.execute_in(&mut budget).unwrap();
        assert_eq!(cov.len(), x.len());
        assert_eq!(var.len(), x.len());
        assert_eq!(ewm.len(), x.len());
        drop((cov, var, ewm));
    }
    assert_ar7_reclaimed(&budget, 1);
}

/// Critical test (V-02 compute): `WindowRequest::run_frame` admits foreign schema and
/// index storage onto the caller's ledger and retains leases until drop.
#[test]
fn window_run_frame_leases_foreign_schema_and_index_until_drop() {
    let foreign_budget = ar7_tracked_budget();
    let frame = {
        let mut res = foreign_budget
            .try_reserve(0, "foreign frame columns")
            .unwrap();
        let mut x = volas_core::budget::try_alloc_exact_vec::<f64>(
            16,
            &mut res,
            "foreign frame columns",
        )
        .unwrap();
        let mut y = volas_core::budget::try_alloc_exact_vec::<f64>(
            16,
            &mut res,
            "foreign frame columns",
        )
        .unwrap();
        for i in 0..16 {
            x.push(i as f64);
            y.push((i * 2) as f64);
        }
        let x_res = res
            .carve_retained((x.capacity() * size_of::<f64>()) as u64, "foreign frame columns")
            .unwrap();
        let y_res = res
            .carve_retained((y.capacity() * size_of::<f64>()) as u64, "foreign frame columns")
            .unwrap();
        let col_x = Column::from_f64_buffer(
            volas_core::Buffer::try_from_vec_with_reservation(x, x_res).unwrap(),
            Validity::dense(),
        )
        .unwrap();
        let col_y = Column::from_f64_buffer(
            volas_core::Buffer::try_from_vec_with_reservation(y, y_res).unwrap(),
            Validity::dense(),
        )
        .unwrap();
        drop(res);
        DataFrame::try_new_funded(
            vec!["alpha_col".into(), "beta_col".into()],
            vec![col_x, col_y],
            Some(volas_core::Index::positional(16).unwrap()),
            None,
            &foreign_budget,
        )
        .unwrap()
    };
    assert!(foreign_budget.report().reserved_bytes > 0);

    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(1),
        center: false,
        metric: WindowMetric::Mean,
        options: ReductionOptions::default(),
    };
    let mut caller_budget = ar7_tracked_budget();
    let derived = request.run_frame(&frame, &mut caller_budget).unwrap();
    // Dropping the source frame must not drop foreign schema/index leases while derived lives.
    drop(frame);
    assert!(
        foreign_budget.report().reserved_bytes > 0,
        "foreign ledger must stay debited while derived window frame holds shared schema/index"
    );
    assert_eq!(derived.width(), 2);
    assert_eq!(derived.height(), 16);
    drop(derived);
    assert_eq!(
        foreign_budget.report().reserved_bytes,
        0,
        "foreign ledger must reclaim to 0 on derived drop"
    );
    assert_eq!(
        caller_budget.report().reserved_bytes,
        0,
        "caller ledger must reclaim to 0 on derived drop"
    );
}

/// Regression test (V-05 observation): `run_with_options` on observation clock holds a live
/// reservation capability and enforces exact cap boundaries without check-and-drop gaps.
#[test]
fn observation_window_holds_budget_capability_and_enforces_exact_cap() {
    let request = WindowRequest::Trailing {
        span: volas_compute::WindowSpan::Fixed(volas_compute::RowSpan(3)),
        min_periods: volas_compute::ObsCount(2),
        center: false,
        metric: WindowMetric::Mean,
        options: ReductionOptions::default(),
    };
    let options = volas_compute::IndicatorOptions {
        window_clock: Clock::Observations,
        nan_policy: NanPolicy::Omit,
        ..volas_compute::IndicatorOptions::default()
    };

    // Case 1: all-missing column (count == 0)
    let all_missing = Column::f64_with(
        vec![0.0; 64],
        Validity::missing_prefix(64, 64),
    )
    .unwrap();
    assert_ar7_cap_boundary(|budget| {
        request.run_with_options(&all_missing, None, 0, options, budget)
    });

    // Case 2: column with interior gaps (count > 0)
    let values: Vec<f64> = (0..64).map(|i| (i + 1) as f64).collect();
    let valid = Validity::from_valid_iter(64, (0..64).map(|i| i % 3 != 0)).unwrap();
    let gapped = Column::f64_with(values, valid).unwrap();
    assert_ar7_cap_boundary(|budget| {
        request.run_with_options(&gapped, None, 0, options, budget)
    });
}

#[test]
fn kernel_specs_uses_canonical_tr_name() {
    let tr = volas_compute::KERNEL_SPECS
        .iter()
        .find(|spec| matches!(spec.id, volas_compute::IndicatorKernel::TrueRange))
        .expect("TrueRange spec present");
    assert_eq!(tr.name, "tr");
    assert_eq!(tr.arity, 3);
}
