//! Checkpoint restoration, continuation, ring rollback, and workspace admission.

use volas_compute::metadata::{MaStage, RecursivePpo, SmoothingCodec};
use volas_compute::resume::{
    input_error_at_row, IndicatorCodec, IndicatorKernel, RetentionPolicy,
    StepOutcome,
};
use volas_core::materialization::MemoryBudget;
use volas_core::{Column, VolasError};
use volas_compute::IndicatorOptions;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[derive(Clone, Copy)]
struct AllocationTrace {
    live: usize,
    peak: usize,
    calls: usize,
    fail_at: Option<usize>,
    refusals: usize,
}

thread_local! {
    static TRACE: Cell<Option<AllocationTrace>> = const { Cell::new(None) };
}

struct TracedAllocation;

#[global_allocator]
static ALLOCATOR: TracedAllocation = TracedAllocation;

unsafe impl GlobalAlloc for TracedAllocation {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let refused = TRACE.try_with(|trace| {
            let Some(mut state) = trace.get() else { return false; };
            state.calls += 1;
            let refused = state.fail_at == Some(state.calls);
            if refused { state.refusals += 1; }
            trace.set(Some(state));
            refused
        }).unwrap_or(false);
        if refused { return std::ptr::null_mut(); }
        // SAFETY: preserve the allocator request and its layout.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            let _ = TRACE.try_with(|trace| {
                if let Some(mut state) = trace.get() {
                    state.live += layout.size();
                    state.peak = state.peak.max(state.live);
                    trace.set(Some(state));
                }
            });
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let _ = TRACE.try_with(|trace| {
            if let Some(mut state) = trace.get() {
                state.live = state.live.saturating_sub(layout.size());
                trace.set(Some(state));
            }
        });
        // SAFETY: pass the original allocation through unchanged.
        unsafe { System.dealloc(pointer, layout); }
    }
}

fn trace_allocations<T>(fail_at: Option<usize>, run: impl FnOnce() -> T) -> (T, AllocationTrace) {
    TRACE.set(Some(AllocationTrace { live: 0, peak: 0, calls: 0, fail_at, refusals: 0 }));
    let result = run();
    let trace = TRACE.replace(None).unwrap();
    (result, trace)
}

fn with_sink<R>(bytes: u128, f: impl FnOnce(&mut volas_core::materialization::AllocSink<'_, '_>) -> R) -> R {
    let mut budget = MemoryBudget::with_cap(bytes as u64);
    let mut scope = budget.scope();
    let mut sink = scope.sink("compute resume test");
    f(&mut sink)
}

#[test]
fn recursive_ppo_checkpoints_preserve_both_ema_legs_on_a_ramp() {
    // The slopes of the fast and slow EMA match the input ramp after seeding.
    let ppo = RecursivePpo::new(4, 6, 1).unwrap();
    let kernel = IndicatorKernel::RecursivePpo(ppo);
    assert!(kernel.is_variable_width());
    assert_ne!(kernel.retention_policy(), RetentionPolicy::CoveredPrefix);

    let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("compute resume test");
    let prices = Column::f64((0..12).map(|i| 100.0 + (i as f64) * 1.25).collect());

    // Capture on either side of the slow seed.
    let pass = codec
        .prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput {
                columns: &[&prices],
                origin: volas_core::PhysicalRow(0),
            },
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(10),
            marks: &[
                volas_core::PhysicalRow(2),
                volas_core::PhysicalRow(5),
                volas_core::PhysicalRow(8),
            ],
            initial: None,
        })
        .unwrap()
        .capture(&mut ws)
        .unwrap();
    assert_eq!(pass.marks.len(), 3);
    assert_eq!(pass.end.word_len(), codec.state_words_for_prefix(10).unwrap());

    // The ramp EMAs lag by 1.5 and 2.5 input steps, respectively.
    let mut after_words = vec![0.0; pass.end.word_len()];
    codec.write_words(&pass.end, &mut after_words).unwrap();
    let mut decoded = with_sink(1 << 20, |sink| codec.restore(&after_words, sink)).unwrap();
    let step = codec
        .advance_row(&mut decoded, 10, &[Some(112.5)], codec.clock(), &mut ws)
        .unwrap();
    let StepOutcome::Value(Some(val)) = step else {
        panic!("expected numeric value from resumed RecursivePpo");
    };
    assert!(val.is_finite());
    assert_eq!(val, (110.625 - 109.375) / 109.375 * 100.0);

    let mark5 = &pass.marks.as_slice().iter().find(|(row, _)| *row == 5).unwrap().1;
    let mut mark5_words = vec![0.0; mark5.word_len()];
    codec.write_words(mark5, &mut mark5_words).unwrap();
    let mut early = codec.restore(&mark5_words, &mut ws).unwrap();
    let step = codec.advance_row(&mut early, 5, &[Some(106.25)], codec.clock(), &mut ws).unwrap();
    assert_eq!(step, StepOutcome::Value(Some((104.375 - 103.125) / 103.125 * 100.0)));
}

fn price_block(block: i32, exponent: i32) -> f64 {
    let significand = 0x001a_5a5a_5a5a_5a5b_u64 ^ ((block as u64) << 7);
    significand as f64 * 2.0_f64.powi(exponent - 52)
}

fn ascending_binades() -> Vec<f64> {
    let floor = 2.0_f64.powi(-400);
    let mut prices = vec![floor, floor + 2.0_f64.powi(-452)];
    prices.extend((0..16).map(|block| price_block(block, -399 + 53 * block)));
    prices
}

fn alternating_binades() -> Vec<f64> {
    let mut prices = vec![0.0];
    for block in 0..16 {
        prices.extend([price_block(block, 399 - 53 * block), 0.0]);
    }
    let floor = 2.0_f64.powi(-400);
    let next = floor + 2.0_f64.powi(-452);
    prices.extend([floor, next]);
    prices.resize(40, next);
    prices.push(1.0);
    prices
}

fn naive_kama(prices: &[f64], period: usize) -> f64 {
    let mut average = prices[period - 1];
    for window in prices.windows(period + 1) {
        let change = (window[period] - window[0]).abs();
        let volatility: f64 = window.windows(2).map(|pair| (pair[1] - pair[0]).abs()).sum();
        let efficiency = if volatility == 0.0 { 1.0 } else { (change / volatility).min(1.0) };
        let alpha = (2.0 / 31.0 + efficiency * (2.0 / 3.0 - 2.0 / 31.0)).powi(2);
        average += alpha * (window[period] - average);
    }
    average
}

#[test]
fn recursive_ppo_column_recovers_kama_windows_spanning_many_binades() {
    for (period, mut prices) in [(17, ascending_binades()), (40, alternating_binades())] {
        // The complete windows have at least 17 nonoverlapping difference components.
        // The zero tail also drives the fast recurrence below the ordinary decay band.
        prices.resize(prices.len() + 4000, 0.0);
        let codec = IndicatorCodec::new(
            IndicatorKernel::RecursivePpo(RecursivePpo::new(2, period, 6).unwrap()),
            IndicatorOptions::default(),
        ).unwrap();
        let input = Column::f64(prices.clone());
        let output = codec.column(&[&input], volas_core::PhysicalRow(0), &mut MemoryBudget::with_cap(1 << 20)).unwrap();
        assert_eq!(output.len(), prices.len());
        assert!((0..period).all(|row| !output.is_valid(row)));
        for row in period..period + 8 {
            let fast = naive_kama(&prices[..=row], 2);
            let slow = naive_kama(&prices[..=row], period);
            let expected = (fast - slow) / slow * 100.0;
            let actual = output.get_f64(row);
            assert!(output.is_valid(row));
            assert!((actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "period {period}, row {row}: got {actual}, expected {expected}");
        }

        // The borrowed F64 input needs no gather buffer. Two dense result lines
        // and the workspace owner fit exactly, leaving no room during the slow pass.
        let cap = {
            use volas_core::materialization::{AllocLayout, VecLayout, WideSpillLayout};
            VecLayout::<f64>::new(prices.len()).exact_bytes().unwrap()
                + WideSpillLayout::new().exact_bytes().unwrap()
        };
        let (budget_h, mut budget) = volas_core::test_support::capped_budget(cap as u64);
        let error = codec.column(&[&input], volas_core::PhysicalRow(0), &mut budget).unwrap_err();
        assert!(matches!(&error, VolasError::Memory(_)),
            "period {period}: {error}");
        assert_eq!(budget_h.committed(), 0);
    }
}

#[test]
fn recursive_ppo_scaled_kama_seed_reports_spill_exhaustion() {
    let period = 36;
    let ppo = RecursivePpo::new(2, period, 6).unwrap();
    // Returning to zero after each isolated price prevents the volatility sum
    // from telescoping into a single difference.
    let mut prices = (0..18).flat_map(|block| [0.0, price_block(block, -500 + 53 * block)])
        .collect::<Vec<_>>();
    prices.push(2.0_f64.powi(-1000));

    use volas_core::materialization::{AllocLayout, VecLayout, WideSpillLayout};
    let words = ppo.state_len();
    let cap = VecLayout::<f64>::new(2 * words).exact_bytes().unwrap();
    let advance = |rows: &[f64], ceiling: u128| {
        let mut state = vec![0.0; words];
        let mut next = vec![0.0; words];
        let spill = volas_numeric::SpillBudget::new(
            ceiling - VecLayout::<f64>::new(state.capacity() + next.capacity()).exact_bytes().unwrap(),
        );
        for (row, &value) in rows.iter().enumerate() {
            assert!(ppo.step(value, row, &state, &mut next, &spill)?.is_some());
            std::mem::swap(&mut state, &mut next);
        }
        Ok(())
    };
    assert_eq!(advance(&prices[..period], cap), Ok(()));
    assert_eq!(advance(&prices, cap), Err(volas_numeric::SpillExhausted));
    assert_eq!(advance(&prices, 1 << 20), Ok(()));

    let codec = IndicatorCodec::new(IndicatorKernel::RecursivePpo(ppo), IndicatorOptions::default()).unwrap();
    let batch = |rows: &[f64], stage_bytes: u128| {
        let input = Column::f64(rows.to_vec());
        let output_bytes = VecLayout::<f64>::new(rows.len()).exact_bytes().unwrap();
        let admitted = stage_bytes + output_bytes + WideSpillLayout::new().exact_bytes().unwrap();
        let (budget_h, mut budget) = volas_core::test_support::capped_budget(admitted as u64);
        let output = codec.column(&[&input], volas_core::PhysicalRow(0), &mut budget);
        if output.is_err() {
            assert_eq!(budget_h.committed(), 0);
        }
        output
    };
    assert_eq!(batch(&prices[..period], cap).unwrap().len(), period);
    let error = batch(&prices, 0).unwrap_err();
    assert!(matches!(&error, VolasError::Memory(_)), "{error}");
    assert_eq!(batch(&prices, 1 << 20).unwrap().len(), prices.len());
}

#[test]
fn restore_rejects_malformed_words_without_panicking() {
    let mut ws_budget = MemoryBudget::with_cap(1 << 20);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("compute resume test");
    let prices = Column::f64((0..12).map(|i| 100.0 + (i as f64) * 1.25).collect());
    let options = IndicatorOptions::default();
    let cases: [(IndicatorCodec, Vec<&Column>); 3] = [
        (
            IndicatorCodec::new(IndicatorKernel::Smoothing(SmoothingCodec::ema(5)), options).unwrap(),
            vec![&prices],
        ),
        (
            IndicatorCodec::new(IndicatorKernel::MovingAverage(MaStage::new(4, 0).unwrap()), options)
                .unwrap(),
            vec![&prices],
        ),
        (
            IndicatorCodec::new(IndicatorKernel::CommodityChannel { period: 5 }, options).unwrap(),
            vec![&prices, &prices, &prices],
        ),
    ];

    for (codec, inputs) in &cases {
        let mut budget = MemoryBudget::with_cap(1 << 20);
        let mut scope = budget.scope();
        let mut sink = scope.sink("indicator checkpoint");
        // Empty and truncated slices must return Err, never panic.
        assert!(codec.restore(&[], &mut sink).is_err());
        assert!(codec.restore(&[0.0; 4], &mut sink).is_err());

        let state = codec.capture(inputs, 0, 0..8, &mut ws).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();

        // Valid round-trip succeeds.
        assert!(codec.restore(&words, &mut sink).is_ok());

        // Corrupted schema word returns Err.
        let mut bad_schema = words.clone();
        bad_schema[0] = -1.0;
        assert!(codec.restore(&bad_schema, &mut sink).is_err());

        // Negative zero injected into integer/count slots returns Err.
        let mut neg_zero = words.clone();
        for w in &mut neg_zero {
            if w.to_bits() == 0 {
                *w = -0.0;
                break;
            }
        }
        assert!(codec.restore(&neg_zero, &mut sink).is_err());

        // NaN payload injected across the whole slice returns Err.
        let all_nan = vec![f64::NAN; words.len()];
        assert!(codec.restore(&all_nan, &mut sink).is_err());
    }
}

#[test]
fn step_outcome_distinguishes_value_and_rescale_declined() {
    let value = StepOutcome::Value(Some(42.0));
    let missing = StepOutcome::Value(None);
    let declined = StepOutcome::RescaleDeclined;
    assert_ne!(value, declined);
    assert_ne!(missing, declined);

    let codec = IndicatorCodec::new(
        IndicatorKernel::Smoothing(SmoothingCodec::ema(2)),
        IndicatorOptions::default(),
    )
    .unwrap();
    let mut ws_budget = MemoryBudget::with_cap(64 * 1024);
    let mut ws_scope = ws_budget.scope();
    let mut ws = ws_scope.sink("compute resume test");
    let mut state = codec.start(0, &mut ws).unwrap();
    assert_eq!(
        codec
            .advance_row(&mut state, 0, &[Some(10.0)], codec.clock(), &mut ws)
            .unwrap(),
        StepOutcome::Value(None)
    );
    assert_eq!(
        codec
            .advance_row(&mut state, 1, &[Some(20.0)], codec.clock(), &mut ws)
            .unwrap(),
        StepOutcome::Value(Some(15.0))
    );
}

#[test]
fn row_offset_and_retention_helpers_expose_locked_contracts() {
    let err = input_error_at_row(VolasError::Value("bad input".into()), 13);
    assert_eq!(err.detail(), "bad input at row 13");

    let ema = IndicatorCodec::new(
        IndicatorKernel::Smoothing(SmoothingCodec::ema(4)),
        IndicatorOptions::default(),
    )
    .unwrap();
    assert_eq!(ema.retention_policy(), RetentionPolicy::Fixed);
    assert_eq!(
        ema.peak_state_bytes_for_prefix(32).unwrap(),
        ema.peak_state_bytes().unwrap()
    );
    let prices = Column::f64((1..=32).map(|i| i as f64).collect());
    let ema_peak = ema.peak_state_bytes_for_prefix(32).unwrap() as u64;
    let mut ema_exact = MemoryBudget::with_cap(ema_peak);
    let mut ema_exact_scope = ema_exact.scope();
    let mut ema_exact_sink = ema_exact_scope.sink("ema exact");
    let _ = ema.capture(&[&prices], 0, 0..32, &mut ema_exact_sink).unwrap();
    if ema_peak > 0 {
        let mut ema_tight = MemoryBudget::with_cap(ema_peak - 1);
        let mut ema_tight_scope = ema_tight.scope();
        let mut ema_tight_sink = ema_tight_scope.sink("ema tight");
        assert!(matches!(
            ema.capture(&[&prices], 0, 0..32, &mut ema_tight_sink),
            Err(VolasError::Memory(_))
        ));
    }
    assert_eq!(ema.retained_prefix_end(0, |_| 0.0).unwrap(), None);

    let mavp = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 5, matype: volas_compute::resume::MaKind::from_matype(0).unwrap() },
        IndicatorOptions::default(),
    )
    .unwrap();
    assert_eq!(mavp.retention_policy(), RetentionPolicy::CoveredPrefix);
    let periods = Column::f64(vec![3.0; 32]);
    let mavp_peak = mavp.peak_state_bytes_for_prefix(32).unwrap() as u64;
    let mut mavp_exact = MemoryBudget::with_cap(mavp_peak);
    let mut mavp_exact_scope = mavp_exact.scope();
    let mut mavp_exact_sink = mavp_exact_scope.sink("mavp exact");
    let _ = mavp.capture(&[&prices, &periods], 0, 0..32, &mut mavp_exact_sink).unwrap();
    let mut mavp_tight = MemoryBudget::with_cap(0);
    let mut mavp_tight_scope = mavp_tight.scope();
    let mut mavp_tight_sink = mavp_tight_scope.sink("mavp tight");
    assert!(matches!(
        mavp.capture(&[&prices, &periods], 0, 0..32, &mut mavp_tight_sink),
        Err(VolasError::Memory(_))
    ));
}


mod checkpoint_validation {
    use volas_compute::metadata::RecursivePpo;
    use volas_compute::{IndicatorCodec, IndicatorKernel};
    use volas_core::{Column, MemoryBudget, NanPolicy};
    use volas_compute::IndicatorOptions;

    #[test]
    fn tillson_checkpoint_roundtrips_underflowing_cascade_state() {
        let mut b = MemoryBudget::tracked();
        let mut b_scope = b.scope();
        let mut b_sink = b_scope.sink("indicator checkpoint");
        let codec = IndicatorCodec::new(
            IndicatorKernel::Tillson { period: 5, vfactor: 0.7 },
            IndicatorOptions::default(),
        )
        .unwrap();
        let data = Column::f64(vec![f64::from_bits(1), 0.0, 0.0, 0.0, 0.0]);
        let mut ws_budget = MemoryBudget::with_cap(64 * 1024 * 1024);
        let mut ws_scope = ws_budget.scope();
        let mut ws = ws_scope.sink("resume window test");
        let state = codec.capture(&[&data], 0, 0..5, &mut ws).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let decoded = codec.restore(&words, &mut b_sink);
        assert!(decoded.is_ok(), "Tillson checkpoint must roundtrip: {:?}", decoded.err());
    }

    #[test]
    fn smi_checkpoint_roundtrips_after_scale_switch() {
        let mut b = MemoryBudget::tracked();
        let mut b_scope = b.scope();
        let mut b_sink = b_scope.sink("indicator checkpoint");
        let codec = IndicatorCodec::new(
            IndicatorKernel::StochasticMomentum { period: 1, smoothing: 3, signal: None },
            IndicatorOptions::default(),
        )
        .unwrap();
        let high = Column::f64(vec![5e-324, 1e308]);
        let low = Column::f64(vec![0.0, -1e308]);
        let close = Column::f64(vec![5e-324, 0.0]);
        let mut ws_budget = MemoryBudget::with_cap(64 * 1024 * 1024);
        let mut ws_scope = ws_budget.scope();
        let mut ws = ws_scope.sink("resume window test");
        let state = codec.capture(&[&high, &low, &close], 0, 0..2, &mut ws).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();
        let decoded = codec.restore(&words, &mut b_sink);
        assert!(decoded.is_ok(), "SMI checkpoint must roundtrip: {:?}", decoded.err());
    }

    #[test]
    fn advance_words_multi_stage_error_leaves_candidate_untouched_without_raise() {
        let codec = IndicatorCodec::new(
            IndicatorKernel::RecursivePpo(RecursivePpo::new(2, 3, 7).unwrap()),
            IndicatorOptions { nan_policy: NanPolicy::Propagate, ..Default::default() },
        )
        .unwrap();
        let data = Column::f64(vec![1.0, 2.0, 3.0]);
        let mut ws_budget = MemoryBudget::with_cap(64 * 1024 * 1024);
        let mut ws_scope = ws_budget.scope();
        let mut ws = ws_scope.sink("resume window test");
        let state = codec.capture(&[&data], 0, 0..2, &mut ws).unwrap();
        let width = state.word_len();
        let mut current = vec![0.0; width];
        codec.write_words(&state, &mut current).unwrap();
        // Corrupt the last word (stage 1) so stage 0 succeeds and stage 1 fails.
        current[width - 1] = f64::NAN;
        let sentinel = vec![42.5; width];
        let mut candidate = sentinel.clone();
        let res = codec.restore(&current, &mut ws).and_then(|mut live| {
            codec.advance_row(&mut live, 2, &[Some(3.0)], codec.clock(), &mut ws)?;
            codec.write_words(&live, &mut candidate)?;
            Ok(())
        });
        assert!(res.is_err());
        assert_eq!(candidate, sentinel, "candidate must remain untouched when multi-stage advance fails");
    }
}

#[test]
fn regression_recovery_fits_the_admitted_column_peak_during_allocation() {
    use volas_compute::indicators::linearreg_slope;

    let input = Column::f64((0..16).map(|i| if i % 2 == 0 { f64::MAX } else { -f64::MAX }).collect());
    let cap = {
        use volas_core::materialization::{AllocLayout, VecLayout, WideSpillLayout};
        (VecLayout::<f64>::new(2 * 16).exact_bytes().unwrap()
            + WideSpillLayout::new().exact_bytes().unwrap()) as usize
    };
    let mut budget = MemoryBudget::with_cap(cap as u64);
    let (result, trace) = trace_allocations(None, || {
        linearreg_slope(&input, 4, 0, IndicatorOptions::default(), &mut budget)
    });
    let column = result.unwrap();
    assert!(trace.peak <= cap + 640, "{} > {cap} + 640", trace.peak);
    assert!(column.is_valid(3));
    // The centered dot product is -2·MAX and the squared abscissae sum to 5.
    assert_eq!(column.get_f64(3), -2.0 * (f64::MAX / 5.0));

    let (budget_h, mut budget) = volas_core::test_support::capped_budget(cap as u64);
    let (failure, trace) = trace_allocations(Some(1), || {
        linearreg_slope(&input, 4, 0, IndicatorOptions::default(), &mut budget)
    });
    assert!(matches!(failure, Err(VolasError::Memory(_))));
    assert_eq!(trace.refusals, 1);
    assert_eq!(budget_h.committed(), 0);
}

#[test]
fn wide_ppo_seeds_its_ordinary_prefix_within_the_admitted_peak() {
    let ppo = RecursivePpo::new(1, 15, 6).unwrap();
    let codec = IndicatorCodec::new(IndicatorKernel::RecursivePpo(ppo), Default::default()).unwrap();
    let mut prices: Vec<_> = (20..52).map(f64::from).collect();
    prices[31] = 2.0_f64.powi(-920);
    let input = Column::f64(prices);
    let cap = {
        use volas_core::materialization::{AllocLayout, VecLayout, WideSpillLayout};
        (VecLayout::<f64>::new(32 + 2 * ppo.state_len()).exact_bytes().unwrap()
            + WideSpillLayout::new().exact_bytes().unwrap()) as usize
    };
    let mut budget = MemoryBudget::with_cap(cap as u64);
    let (result, trace) = trace_allocations(None, || codec.column(&[&input], volas_core::PhysicalRow(0), &mut budget));
    let column = result.unwrap();
    assert!(trace.peak <= cap + 512, "{} > {cap} + 512", trace.peak);
    assert!(column.is_valid(15));
    // The monotone window has efficiency 1 and the initial slow state is 34.
    let slow = 34.0 + 4.0 / 9.0;
    let expected = (35.0 - slow) / slow * 100.0;
    assert!((column.get_f64(15) - expected).abs() < 1e-13);

    let (budget_h, mut budget) = volas_core::test_support::capped_budget(cap as u64);
    let (failure, trace) = trace_allocations(Some(2), || codec.column(&[&input], volas_core::PhysicalRow(0), &mut budget));
    assert!(matches!(failure, Err(VolasError::Memory(_))));
    assert_eq!(trace.refusals, 1);
    assert_eq!(budget_h.committed(), 0);
}

#[cfg(volas_test_work)]
#[test]
fn wide_ppo_updates_a_constant_number_of_tail_slots_and_retains_capture_words() {
    use volas_compute::resume::{CaptureRequest, IndicatorInput};
    use volas_core::PhysicalRow;

    const ROWS: usize = 768;
    let mut storage_budget = MemoryBudget::with_cap(1 << 20);
    let mut storage_scope = storage_budget.scope();
    let mut storage = storage_scope.sink("compute resume test");
    let normalized: Vec<_> = (0..ROWS).map(|row| 1.0 + (row % 2) as f64).collect();
    let prices = Column::f64(normalized.iter().map(|price| price * 2.0_f64.powi(-920)).collect());
    for period in [32, 256] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::RecursivePpo(RecursivePpo::new(2, period, 6).unwrap()),
            Default::default(),
        ).unwrap();
        let output = codec
            .column(&[&prices], PhysicalRow(0), &mut MemoryBudget::with_cap(1 << 20))
            .unwrap();
        let row = ROWS - 1;
        let fast = naive_kama(&normalized, 2);
        let slow = naive_kama(&normalized, period);
        let expect = (fast - slow) / slow * 100.0;
        assert!(output.is_valid(row));
        assert!((output.get_f64(row) - expect).abs() < 1e-12);

        let marks = [PhysicalRow(period + 1), PhysicalRow(2 * period + 1)];
        let pass = codec
            .prepare_capture(CaptureRequest {
                input: IndicatorInput { columns: &[&prices], origin: PhysicalRow(0) },
                rows: PhysicalRow(0)..PhysicalRow(ROWS),
                marks: &marks,
                initial: None,
            })
            .unwrap()
            .capture(&mut storage)
            .unwrap();
        assert_eq!(pass.marks.len(), marks.len());
        for (mark, (end, state)) in marks.iter().zip(pass.marks.as_slice().iter()) {
            assert_eq!(*end, mark.0);
            let mut words = vec![0.0; state.word_len()];
            codec.write_words(state, &mut words).unwrap();
            assert_eq!(words.len(), codec.state_words_for_prefix(*end).unwrap());
            assert_eq!(codec.restore(&words, &mut storage).unwrap().cursor().next_row, *end);
        }
    }
}
