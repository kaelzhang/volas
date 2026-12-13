//! Regression tests for compute-resume public contracts, ring rollback,
//! single-pass fallible checkpoint decoding, and workspace scratch pricing.

use volas_compute::metadata::{
    indicator_scratch_bytes, KdjLine, MaStage, RecursivePpo, SmoothingCodec,
};
use volas_compute::resume::{
    input_error_at_row, IndicatorCodec, IndicatorKernel, StepOutcome,
};
use volas_compute::ring::{RingBuffer, RingLayout, RingRow, RingSeed, RingSnapshot, RingTail};
use volas_compute::{decode_state_count, RetentionPolicy, StateWordArena, StateWords};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan, MemoryBudget, StateWorkspace};
use volas_core::{Column, VolasError};
use volas_compute::IndicatorOptions;

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("compute resume test", 1);
    let slot = plan.push_workspace(0, bytes);
    let mut budget = MemoryBudget::with_cap(Some(bytes as u64));
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let ws = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    ws
}

#[test]
fn decode_state_count_rejects_negative_zero_and_non_canonical_words() {
    assert_eq!(decode_state_count(0.0), Some(0));
    assert_eq!(decode_state_count(42.0), Some(42));
    assert_eq!(decode_state_count(-0.0), None);
    assert_eq!(decode_state_count(-1.0), None);
    assert_eq!(decode_state_count(1.5), None);
    assert_eq!(decode_state_count(f64::NAN), None);
    assert_eq!(decode_state_count(f64::INFINITY), None);
    assert_eq!(decode_state_count(f64::NEG_INFINITY), None);
    assert_eq!(decode_state_count(((1u64 << 53) as f64) * 2.0), None);
}

#[test]
fn recursive_ppo_is_variable_width_and_captures_and_resumes_cleanly() {
    // Mix a finite window leg (SMA) with a recursive leg (EMA) so checkpoint
    // width grows with prefix length until the window is full.
    let ppo = RecursivePpo::new(4, 6, 1).unwrap();
    let kernel = IndicatorKernel::RecursivePpo(ppo);
    assert!(kernel.is_variable_width());
    assert_ne!(kernel.retention_policy(), RetentionPolicy::CoveredPrefix);

    let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
    let ws = workspace(1 << 20);
    let prices = Column::f64((0..12).map(|i| 100.0 + (i as f64) * 1.25).collect());

    // Capture with early marks (before the window reaches full extent) and late marks.
    let pass = codec
        .capture_pass(&[&prices], 0, 0..10, &[2, 5, 8], &ws)
        .unwrap();
    assert_eq!(pass.points.len(), 3);
    assert_eq!(pass.after.len(), codec.state_words_for_prefix(10).unwrap());

    // Single-pass fallible decode and continuation must match fresh row-by-row stepping.
    let mut budget = MemoryBudget::with_cap(Some(1 << 20));
    let mut decoded = codec.decode_state(&pass.after, &mut budget).unwrap();
    let step = codec
        .advance_row(&mut decoded, 10, &[Some(112.5)], codec.clock(), &ws)
        .unwrap();
    let StepOutcome::Value(Some(val)) = step else {
        panic!("expected numeric value from resumed RecursivePpo");
    };
    assert!(val.is_finite());
}

#[test]
fn decode_state_rejects_malformed_words_without_panicking() {
    let ws = workspace(1 << 20);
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
        let mut budget = MemoryBudget::with_cap(Some(1 << 20));
        // Empty and truncated slices must return Err, never panic.
        assert!(codec.decode_state(&[], &mut budget).is_err());
        assert!(codec.decode_state(&[0.0; 4], &mut budget).is_err());

        let state = codec.capture(inputs, 0, 0..8, &ws).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();

        // Valid round-trip succeeds.
        assert!(codec.decode_state(&words, &mut budget).is_ok());

        // Corrupted schema word returns Err.
        let mut bad_schema = words.clone();
        bad_schema[0] = -1.0;
        assert!(codec.decode_state(&bad_schema, &mut budget).is_err());

        // Negative zero injected into integer/count slots returns Err.
        let mut neg_zero = words.clone();
        for w in &mut neg_zero {
            if w.to_bits() == 0 {
                *w = -0.0;
                break;
            }
        }
        assert!(codec.decode_state(&neg_zero, &mut budget).is_err());

        // NaN payload injected across the whole slice returns Err.
        let all_nan = vec![f64::NAN; words.len()];
        assert!(codec.decode_state(&all_nan, &mut budget).is_err());
    }
}

fn encode_copy_kernel(snapshot: RingSnapshot<'_>, out: &mut [f64]) -> volas_core::Result<()> {
    let node = snapshot.node(0).expect("single ring node");
    out.copy_from_slice(node.kernel);
    Ok(())
}

#[test]
fn ring_step_drop_without_prepare_rolls_back_and_commit_publishes() {
    let layouts = [RingLayout {
        reach: 4,
        slots: 1,
        kernel_words: 2,
    }];
    let required = RingBuffer::required_bytes(&layouts).unwrap();
    let mut state_ws = StateWorkspace::admit_host("ring rollback test", 0, required * 2).unwrap();
    let mut reservation = state_ws.claim(1, required).unwrap();

    let vals = [10.0, 20.0];
    let bits = [0b11_u32 as f64];
    let tail = RingTail::from_snapshot(&vals, &bits).unwrap();
    let mut tails = [None; 8];
    tails[0] = Some(tail);
    let seed = RingSeed {
        tails,
        positions: &[0.0, 1.0],
        kernel: &[1.5, 2.5],
    };

    let mut ring = RingBuffer::open(&layouts, &[seed], 2, encode_copy_kernel, &mut reservation)
        .unwrap()
        .unwrap();
    assert!(ring.matches_layouts(&layouts));
    assert!(!ring.has_previous());

    // Stage a row and mutate kernel words, then drop RingStep without prepare():
    // Drop must automatically roll back both the tail and the kernel.
    {
        let mut step = ring.step(RingRow::Last, 2);
        assert!(step.matches(&layouts));
        let mut row_vals = [None; 8];
        row_vals[0] = Some(99.0);
        step.push_row(0, 2, row_vals).unwrap();
        step.set_kernel_word(0, 0, 999.0).unwrap();
        step.set_kernel_word(0, 1, 888.0).unwrap();
        assert_eq!(step.kernel_word(0, 0), Some(999.0));
        assert_eq!(step.tail_value(0, 0, 0), Some(Some(99.0)));
    }

    let mut snap = [0.0; 2];
    ring.write_snapshot(RingRow::Last, &mut snap).unwrap();
    assert_eq!(snap, [1.5, 2.5]);
    assert_eq!(ring.snapshot(RingRow::Last).node(0).unwrap().count, 2);
    assert!(!ring.commit_staged());

    // Now prepare and commit: Last updates and Previous retains the prior endpoint.
    {
        let mut step = ring.step(RingRow::Last, 2);
        let mut row_vals = [None; 8];
        row_vals[0] = Some(30.0);
        step.push_row(0, 2, row_vals).unwrap();
        step.set_kernel_word(0, 0, 3.5).unwrap();
        assert!(step.prepare());
    }
    assert!(ring.commit_staged());
    assert!(ring.has_previous());

    ring.write_snapshot(RingRow::Last, &mut snap).unwrap();
    assert_eq!(snap, [3.5, 2.5]);
    ring.write_snapshot(RingRow::Previous, &mut snap).unwrap();
    assert_eq!(snap, [1.5, 2.5]);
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
    let ws = workspace(64 * 1024);
    let mut state = codec.start(0, &ws).unwrap();
    assert_eq!(
        codec
            .advance_row(&mut state, 0, &[Some(10.0)], codec.clock(), &ws)
            .unwrap(),
        StepOutcome::Value(None)
    );
    assert_eq!(
        codec
            .advance_row(&mut state, 1, &[Some(20.0)], codec.clock(), &ws)
            .unwrap(),
        StepOutcome::Value(Some(15.0))
    );
}

#[test]
fn indicator_scratch_bytes_scales_with_rows_and_kernel_complexity() {
    let ema = IndicatorKernel::Smoothing(SmoothingCodec::ema(14));
    let cci = IndicatorKernel::CommodityChannel { period: 14 };
    let kdj = IndicatorKernel::Kdj {
        period_rsv: 9,
        period_k: 3,
        period_d: 3,
        init: 50.0,
        line: KdjLine::K,
    };

    let rows = 1000;
    let ema_bytes = indicator_scratch_bytes(&ema, rows);
    let cci_bytes = indicator_scratch_bytes(&cci, rows);
    let kdj_bytes = indicator_scratch_bytes(&kdj, rows);

    assert!(ema_bytes > 2048);
    assert!(cci_bytes > ema_bytes);
    assert!(kdj_bytes > cci_bytes);
    assert!(indicator_scratch_bytes(&ema, rows * 2) > ema_bytes);
}

#[test]
fn state_words_arena_and_row_offset_helpers_expose_locked_contracts() {
    assert_eq!(StateWordArena::WORDS, 4096);
    let words = StateWords::from_vec_in(vec![1.0, 2.0], &mut volas_core::MemoryBudget::host_default()).unwrap();
    assert!(words.allocated_bytes() >= StateWords::OWNED_HEADER_BYTES + 16);
    assert_ne!(words.identity(), 0);

    let err = input_error_at_row(VolasError::Value("bad input".into()), 13);
    assert_eq!(err.detail(), "bad input at row 13");

    let ema = IndicatorCodec::new(
        IndicatorKernel::Smoothing(SmoothingCodec::ema(4)),
        IndicatorOptions::default(),
    )
    .unwrap();
    assert_eq!(ema.retention_policy(), volas_compute::RetentionPolicy::Fixed);
    assert_eq!(ema.planning_scratch_bytes(32, 32).unwrap(), ema.peak_state_bytes_for_prefix(32).unwrap());
    assert_eq!(ema.retained_prefix_end(0, |_| 0.0).unwrap(), None);

    let mavp = IndicatorCodec::new(
        IndicatorKernel::Mavp { min_period: 2, max_period: 5, matype: volas_compute::resume::MaKind::from_matype(0).unwrap() },
        IndicatorOptions::default(),
    )
    .unwrap();
    assert_eq!(mavp.retention_policy(), volas_compute::RetentionPolicy::CoveredPrefix);
    assert_eq!(mavp.planning_scratch_bytes(32, 32).unwrap(), mavp.mavp_quote_scratch_bytes(32).unwrap());
}
