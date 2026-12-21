//! Observable contracts of the checked indicator entry points.

use volas_compute::{IndicatorOptions, indicators};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::{
    ar7_capped_budget, ar7_capped_budget_with_quantum, assert_ar7_cap_bounded,
};
use volas_core::{Column, DType, VolasError};

#[test]
fn native_truth_output_respects_the_callers_allocation_budget() {
    let column = Column::i64(vec![0, (1_i64 << 53) + 1]);
    let mut tight = ar7_capped_budget_with_quantum(0, 1);
    assert!(matches!(indicators::repeat(&column, 1, &mut tight),
        Err(VolasError::Memory(_))));
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    let mut room = ar7_capped_budget_with_quantum(4096, 64);
    let output = indicators::repeat(&column, 1, &mut room).unwrap();
    assert_ar7_cap_bounded(&room);
    assert_eq!(output.dtype(), DType::Bool);
    assert_eq!(output.as_bool(), Some(&[false, true][..]));
    assert!(output.is_valid(0) && output.is_valid(1));
}

#[test]
fn money_flow_preserves_extreme_price_direction() {
    let base = 1e308_f64;
    let higher = base.next_up();
    let high = Column::f64(vec![higher; 3]);
    let low = Column::f64(vec![higher, higher, base]);
    let close = Column::f64(vec![base, higher, base]);
    let volume = Column::f64(vec![1.0, 1e6, 1.0]);
    let mut budget = MemoryBudget::tracked();
    let result = indicators::mfi(
        &high, &low, &close, &volume, 2, 30, IndicatorOptions::default(), &mut budget,
    ).unwrap();

    assert_eq!(result.dtype(), DType::F64);
    assert_eq!(result.len(), 3);
    assert_eq!((0..3).map(|row| result.is_valid(row)).collect::<Vec<_>>(), [false, false, true]);
    let expected = 100.0 * 1e6 / (1e6 + 1.0);
    assert!((result.as_f64().unwrap()[2] - expected).abs() < 1e-10);
}

#[test]
fn money_flow_retains_negative_zero_from_an_infinite_negative_subtotal() {
    let prices = Column::f64(vec![1.0, 2.0, 1.0]);
    let volume = Column::f64(vec![0.0, -1.0, f64::INFINITY]);
    let mut budget = MemoryBudget::tracked();
    let result = indicators::mfi(
        &prices, &prices, &prices, &volume, 2, 0, IndicatorOptions::default(), &mut budget,
    ).unwrap();

    assert_eq!((0..3).map(|row| result.is_valid(row)).collect::<Vec<_>>(), [false, false, true]);
    assert_eq!(result.as_f64().unwrap()[2].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn squeeze_applies_nan_policy_to_generated_true_range_under_both_clocks() {
    use volas_compute::{Clock, IndicatorOptions};
    use volas_compute::indicators::ttm_squeeze_on;
    use volas_core::{Column, NanPolicy, VolasError};

    let high = Column::f64(vec![1.0, f64::INFINITY, 4.0, 5.0]);
    let low = Column::f64(vec![1.0, f64::INFINITY, 0.0, 0.0]);
    let close = Column::f64(vec![1.0, 2.0, 3.0, 4.0]);
    for window_clock in [Clock::Positions, Clock::Observations] {
        for nan_policy in [NanPolicy::Raise, NanPolicy::Omit, NanPolicy::Propagate] {
            let mut budget = ar7_capped_budget(1 << 20);
            let options = IndicatorOptions { window_clock, nan_policy, ..Default::default() };
            let output = ttm_squeeze_on(&high, &low, &close, 2, 1.0, 1.0, 0, options, &mut budget);
            if nan_policy == NanPolicy::Raise {
                assert!(matches!(output, Err(VolasError::Value(_))));
                assert_eq!(budget.report().reserved_bytes, 0);
                continue;
            }
            let output = output.unwrap();
            assert!(!output.is_valid(0) && !output.is_valid(1));
            assert_eq!(output.is_valid(2), nan_policy == NanPolicy::Propagate);
            if output.is_valid(2) { assert!(output.get_f64(2).is_nan()); }
            // The last prices differ by 1 and their two ranges are 4 and 5.
            assert!(output.is_valid(3));
            assert_eq!(output.get_f64(3), 1.0);
        }
    }
}

#[test]
fn mavp_clips_fractional_and_extreme_selectors_across_a_checkpoint() {
    use volas_compute::metadata::MaKind;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
    use volas_core::Scalar;

    let prices = Column::f64((1..=9).map(f64::from).collect());
    let selectors = Column::f64(vec![
        2.0, 2.0, 2.0, -1e300, 3.9, 1e300, 2.1, 3.0, 4.0,
    ]);
    let clipped = Column::f64(vec![2.0, 2.0, 2.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0]);
    let codec = IndicatorCodec::new(IndicatorKernel::Mavp {
        min_period: 2,
        max_period: 4,
        matype: MaKind::from_matype(1).unwrap(),
    }, IndicatorOptions::default()).unwrap();

    let mut budget = MemoryBudget::tracked();
    let expected = codec.column(&[&prices, &clipped], volas_core::PhysicalRow(20), &mut budget).unwrap();
    let actual = codec.column(&[&prices, &selectors], volas_core::PhysicalRow(20), &mut budget).unwrap();
    for row in 0..prices.len() {
        assert_eq!(actual.is_valid(row), expected.is_valid(row));
        assert_eq!(actual.get_f64(row).to_bits(), expected.get_f64(row).to_bits());
    }

    let mut workspace = budget.try_reserve(0, "MAVP checkpoint test").unwrap();
    let checkpoint = codec.capture(&[&prices, &selectors], 20, 0..5, &mut workspace).unwrap();
    let mut record = Vec::new();
    codec.encode_state_funded(&checkpoint, &mut record, &mut workspace).unwrap();
    let mut state = codec.decode_state(record.as_slice(), &mut workspace).unwrap();
    let record_cap = record.capacity() as u64;
    drop(record);
    workspace.shrink(record_cap);
    let step_input = volas_compute::IndicatorInput { columns: &[&prices, &selectors], origin: volas_core::PhysicalRow(20) };
    for row in 5..prices.len() {
        assert_eq!(state.next_row(), 20 + row);
        let volas_compute::IndicatorStep::Value(Scalar::F64(value)) = codec.step(
            &mut state, step_input, volas_core::PhysicalRow(20 + row), &mut workspace,
        ).unwrap() else { panic!("dense MAVP checkpoint requires replay") };
        assert!(expected.is_valid(row));
        assert_eq!(value.to_bits(), expected.get_f64(row).to_bits());
    }
}

#[test]
fn ttm_squeeze_capture_history_and_replay_required_preserve_state_and_budget() {
    use volas_compute::resume::{
        CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep,
    };

    let high = Column::f64(vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
    let low = Column::f64(vec![9.0, 9.5, 10.0, 10.5, 11.0, 11.5]);
    let close = Column::f64(vec![9.5, 10.25, 11.0, 11.75, 12.5, 13.25]);
    let codec = IndicatorCodec::new(
        IndicatorKernel::TtmSqueeze { period: 3, bb_mult: 2.0, kc_mult: 1.5, on: true },
        IndicatorOptions::default(),
    ).unwrap();

    let mut budget = ar7_capped_budget_with_quantum(1 << 20, 1);
    let batch = codec.column(&[&high, &low, &close], volas_core::PhysicalRow(10), &mut budget).unwrap();

    let input = IndicatorInput { columns: &[&high, &low, &close], origin: volas_core::PhysicalRow(10) };
    let need = codec.required_history(input, volas_core::PhysicalRow(16), None, &mut budget).unwrap();
    assert_eq!(need.earliest_exact_row, Some(13));
    assert_eq!(need.retain_from, 13);
    assert_eq!(need.first_mark, Some(11));

    let mut ws = budget.try_reserve(0, "ttm squeeze capture").unwrap();
    let plan = codec.prepare_capture(CaptureRequest {
        input,
        rows: volas_core::PhysicalRow(10)..volas_core::PhysicalRow(15),
        marks: &[volas_core::PhysicalRow(12), volas_core::PhysicalRow(14)],
        initial: None,
    }).unwrap();
    let mut capture = plan.capture(&mut ws).unwrap();
    assert_eq!(capture.values.len(), 5);
    assert_eq!(capture.marks.len(), 2);
    for row in 0..5 {
        assert_eq!(capture.values.is_valid(row), batch.is_valid(row));
        if batch.is_valid(row) {
            assert_eq!(capture.values.get_f64(row).to_bits(), batch.get_f64(row).to_bits());
        }
    }

    let mut before = Vec::new();
    codec.encode_state_funded(&capture.end, &mut before, &mut ws).unwrap();
    let before_cap = before.capacity() as u64;
    let reserved_before = budget.report().reserved_bytes;
    let step = codec.step(&mut capture.end, input, volas_core::PhysicalRow(15), &mut ws).unwrap();
    assert_eq!(step, IndicatorStep::ReplayRequired);
    assert_eq!(capture.end.next_row(), 15);
    assert_eq!(budget.report().reserved_bytes, reserved_before);
    let mut after = Vec::new();
    codec.encode_state_funded(&capture.end, &mut after, &mut ws).unwrap();
    let after_cap = after.capacity() as u64;
    assert_eq!(before.as_slice(), after.as_slice());
    drop(before);
    ws.shrink(before_cap);
    drop(after);
    ws.shrink(after_cap);
    assert_ar7_cap_bounded(&budget);
}

#[test]
fn replay_required_on_rescale_decline_leaves_state_and_budget_unchanged() {
    use volas_compute::metadata::MaStage;
    use volas_compute::resume::{
        CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep,
    };

    // MovingAverageDifference with SMA(1) - TRIMA(3) and a MAMA signal stage:
    // 1. Subnormal oscillation drives MAMA's Hilbert discriminator spread past +1060.
    // 2. Trailing zeros underflow i2/q2 to 0.0 while re/im retain the high spread.
    // 3. One negative extreme bar (-1.79e308) has zero dot/cross with prev_i2=prev_q2=0,
    //    preserving the high spread; the next bar (+1.79e308) makes SMA(1) - TRIMA(3)
    //    exceed f64::MAX as a finite Wide value, forcing MAMA to request a -64 rescale
    //    that exceeds SPREAD_LIMIT and deterministically returns ReplayRequired.
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverageDifference {
            fast: MaStage::new(1, 0).unwrap(),
            slow: MaStage::new(3, 5).unwrap(),
            signal: Some(MaStage::new(2, 7).unwrap()),
            histogram: false,
        },
        IndicatorOptions::default(),
    ).unwrap();
    let tiny = 2.0_f64.powi(-1060);
    let mut series = Vec::with_capacity(122);
    for i in 0..50 {
        series.push(if (i / 2) % 2 == 0 { tiny } else { -tiny });
    }
    series.extend(std::iter::repeat_n(0.0, 70));
    series.push(-1.79e308);
    series.push(1.79e308);
    let step_row = series.len() - 1;

    let prices = Column::f64(series);
    let input = IndicatorInput { columns: &[&prices], origin: volas_core::PhysicalRow(0) };
    let budget = ar7_capped_budget_with_quantum(1 << 20, 1);
    let mut ws = budget.try_reserve(0, "rescale decline test").unwrap();

    let mut state = codec.prepare_capture(CaptureRequest {
        input,
        rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(step_row),
        marks: &[],
        initial: None,
    }).unwrap().capture(&mut ws).unwrap().end;

    let mut before = Vec::new();
    codec.encode_state_funded(&state, &mut before, &mut ws).unwrap();
    let before_cap = before.capacity() as u64;
    let reserved_before = budget.report().reserved_bytes;
    let outcome = codec.step(&mut state, input, volas_core::PhysicalRow(step_row), &mut ws).unwrap();
    assert_eq!(outcome, IndicatorStep::ReplayRequired);
    assert_eq!(state.next_row(), step_row);
    assert_eq!(budget.report().reserved_bytes, reserved_before);
    let mut after = Vec::new();
    codec.encode_state_funded(&state, &mut after, &mut ws).unwrap();
    let after_cap = after.capacity() as u64;
    assert_eq!(before.as_slice(), after.as_slice());
    drop(before);
    ws.shrink(before_cap);
    drop(after);
    ws.shrink(after_cap);
    assert_ar7_cap_bounded(&budget);
}

#[test]
fn mixed_ordinary_and_spill_allocation_rolls_back_atomically_on_budget_cap() {
    use volas_compute::metadata::RecursivePpo;
    use volas_compute::resume::{IndicatorCodec, IndicatorKernel};

    let period = 36;
    let ppo = RecursivePpo::new(2, period, 6).unwrap();
    let codec = IndicatorCodec::new(
        IndicatorKernel::RecursivePpo(ppo),
        IndicatorOptions::default(),
    ).unwrap();

    // Alternating zero and wide-binade prices force Numeric SpillBudget allocation
    // after ordinary output/workspace buffers are already admitted.
    let mut prices = (0..18)
        .flat_map(|block| {
            let sig = 0x001a_5a5a_5a5a_5a5b_u64 ^ ((block as u64) << 7);
            let value = sig as f64 * 2.0_f64.powi(-500 + 53 * block - 52);
            [0.0, value]
        })
        .collect::<Vec<_>>();
    prices.push(2.0_f64.powi(-1000));
    let input = Column::f64(prices.clone());

    let tight_cap = (prices.len() * size_of::<f64>() + 256) as u64;
    let mut tight = ar7_capped_budget_with_quantum(tight_cap, 1);
    let err = codec.column(&[&input], volas_core::PhysicalRow(0), &mut tight).unwrap_err();
    assert!(matches!(err, VolasError::Memory(_)), "expected Memory error, got {err:?}");
    assert_eq!(tight.report().reserved_bytes, 0);
    assert!(tight.report().refusal_count >= 1);

    let mut ample = ar7_capped_budget(1 << 20);
    let ok = codec.column(&[&input], volas_core::PhysicalRow(0), &mut ample).unwrap();
    assert_eq!(ok.len(), prices.len());
    assert_ar7_cap_bounded(&ample);
}

#[test]
fn mavp_required_history_and_step_track_dormant_periods() {
    use volas_compute::metadata::MaKind;
    use volas_compute::resume::{
        CaptureRequest, IndicatorCodec, IndicatorInput, IndicatorKernel, IndicatorStep,
    };
    use volas_core::Scalar;

    let prices = Column::f64(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    let periods = Column::f64(vec![2.0, 2.0, 2.0, 2.0, 4.0, 4.0]);
    let codec = IndicatorCodec::new(
        IndicatorKernel::Mavp {
            min_period: 2,
            max_period: 4,
            matype: MaKind::from_matype(1).unwrap(),
        },
        IndicatorOptions::default(),
    ).unwrap();

    let budget = ar7_capped_budget(1 << 20);
    let mut ws = budget.try_reserve(0, "mavp history and step").unwrap();
    let input = IndicatorInput { columns: &[&prices, &periods], origin: volas_core::PhysicalRow(100) };
    let mut capture = codec.prepare_capture(CaptureRequest {
        input,
        rows: volas_core::PhysicalRow(100)..volas_core::PhysicalRow(104),
        marks: &[volas_core::PhysicalRow(102)],
        initial: None,
    }).unwrap().capture(&mut ws).unwrap();
    assert_eq!(capture.marks.len(), 1);

    // At row 104, periods 3 and 4 are still dormant in Body::MavpCovered, so
    // prefix history from row 100 is required to replay them on first selection.
    let need = codec.required_history(input, volas_core::PhysicalRow(104), Some(&capture.end), &mut MemoryBudget::tracked()).unwrap();
    assert_eq!(need.retain_from, 100);
    assert_eq!(need.earliest_exact_row, Some(104));

    let step4 = codec.step(&mut capture.end, input, volas_core::PhysicalRow(104), &mut ws).unwrap();
    assert!(matches!(step4, IndicatorStep::Value(Scalar::F64(_))));
    assert_eq!(capture.end.next_row(), 105);
}
