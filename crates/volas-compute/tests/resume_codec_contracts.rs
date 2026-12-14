//! Checkpoint restoration, continuation, ring rollback, and workspace admission.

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
    let budget = MemoryBudget::with_cap(Some(1 << 20));
    let mut decoded = codec.restore(&pass.after, &budget.workspace("indicator checkpoint")).unwrap();
    let step = codec
        .advance_row(&mut decoded, 10, &[Some(112.5)], codec.clock(), &ws)
        .unwrap();
    let StepOutcome::Value(Some(val)) = step else {
        panic!("expected numeric value from resumed RecursivePpo");
    };
    assert!(val.is_finite());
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
        let output = codec.column(&[&input], 0, &mut MemoryBudget::with_cap(Some(1 << 20))).unwrap();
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
        let cap = 2 * prices.len() as u128 * size_of::<f64>() as u128 + AdmittedWorkspace::owner_bytes();
        let mut budget = MemoryBudget::with_cap(Some(cap as u64));
        let error = codec.column(&[&input], 0, &mut budget).unwrap_err();
        assert!(matches!(&error, VolasError::Memory(message) if message.contains("KAMA volatility")),
            "period {period}: {error}");
        assert_eq!(budget.committed(), 0);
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

    // Per KAMA stage: one count, three kernel words and period + 2 prices.
    // PPO additionally carries two scale words for each stage.
    let words = (2 + 6) + (period + 6) + 4;
    let cap = 2 * words as u128 * size_of::<f64>() as u128;
    let advance = |rows: &[f64], ceiling: u128| {
        let mut state = vec![0.0; words];
        let mut next = vec![0.0; words];
        let spill = volas_numeric::SpillBudget::new(
            ceiling - (state.capacity() + next.capacity()) as u128 * size_of::<f64>() as u128,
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
        let output_bytes = rows.len() as u128 * size_of::<f64>() as u128;
        let admitted = stage_bytes + output_bytes + AdmittedWorkspace::owner_bytes();
        let mut budget = MemoryBudget::with_cap(Some(admitted as u64));
        let output = codec.column(&[&input], 0, &mut budget);
        if output.is_err() {
            assert_eq!(budget.committed(), 0);
        }
        output
    };
    assert_eq!(batch(&prices[..period], cap).unwrap().len(), period);
    let error = batch(&prices, cap).unwrap_err();
    assert!(matches!(&error, VolasError::Memory(message) if message.contains("PPO stage recovery")), "{error}");
    assert_eq!(batch(&prices, 1 << 20).unwrap().len(), prices.len());
}

#[test]
fn ring_capacity_arithmetic_reports_overflow() {
    let cases = [
        RingLayout { reach: usize::MAX, slots: 1, kernel_words: 1 },
        RingLayout { reach: 1, slots: 1, kernel_words: usize::MAX },
    ];
    for layout in cases {
        assert!(matches!(layout.live_bytes(), Err(VolasError::Overflow(_))));
        assert!(matches!(RingBuffer::required_bytes(&[layout]), Err(VolasError::Overflow(_))));
    }

    let node = RingLayout { reach: usize::MAX / 3, slots: 0, kernel_words: 0 };
    assert!(node.live_bytes().is_ok());
    assert!(matches!(RingBuffer::required_bytes(&[node; 2]), Err(VolasError::Overflow(_))));
}

#[test]
fn restore_rejects_malformed_words_without_panicking() {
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
        let budget = MemoryBudget::with_cap(Some(1 << 20));
        // Empty and truncated slices must return Err, never panic.
        assert!(codec.restore(&[], &budget.workspace("indicator checkpoint")).is_err());
        assert!(codec.restore(&[0.0; 4], &budget.workspace("indicator checkpoint")).is_err());

        let state = codec.capture(inputs, 0, 0..8, &ws).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();

        // Valid round-trip succeeds.
        assert!(codec.restore(&words, &budget.workspace("indicator checkpoint")).is_ok());

        // Corrupted schema word returns Err.
        let mut bad_schema = words.clone();
        bad_schema[0] = -1.0;
        assert!(codec.restore(&bad_schema, &budget.workspace("indicator checkpoint")).is_err());

        // Negative zero injected into integer/count slots returns Err.
        let mut neg_zero = words.clone();
        for w in &mut neg_zero {
            if w.to_bits() == 0 {
                *w = -0.0;
                break;
            }
        }
        assert!(codec.restore(&neg_zero, &budget.workspace("indicator checkpoint")).is_err());

        // NaN payload injected across the whole slice returns Err.
        let all_nan = vec![f64::NAN; words.len()];
        assert!(codec.restore(&all_nan, &budget.workspace("indicator checkpoint")).is_err());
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
