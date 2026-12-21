use volas_compute::indicators::change;
use volas_compute::kernels;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_core::budget::MemoryBudget;
use volas_core::test_support::ar7_capped_budget_with_quantum;
#[cfg(volas_test_work)]
use volas_core::test_support::ar7_tracked_budget;
use volas_core::{Column, NanPolicy, Validity};
use volas_compute::{Clock, IndicatorOptions};

#[test]
fn historical_volatility_omit_consecutive_pos_inf_does_not_count_as_return() {
    let close = Column::f64(vec![f64::INFINITY, f64::INFINITY, 10.0, 20.0, 30.0]);
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Omit,
        window_clock: Clock::Observations,
        ..IndicatorOptions::default()
    };
    let kernel = IndicatorKernel::HistoricalVolatility { period: 2, annualization: 1.0 };
    let codec = IndicatorCodec::new(kernel.clone(), options).unwrap();
    let mut budget = MemoryBudget::tracked();

    // Row 0 -> Row 1 is (+inf, +inf) whose log-return is inf - inf = NaN (gap under Omit).
    // Row 1 -> Row 2 is (+inf, 10.0) -> 1st participating return (-inf).
    // Row 2 -> Row 3 is (10.0, 20.0) -> 2nd participating return (window full at row 3).
    let earliest = kernel.earliest_exact_row(&[&close], 0..4, 1, options, &mut budget).unwrap();
    assert_eq!(earliest, 3, "consecutive (+inf, +inf) must not count as a participating return");

    // Batch vs resumed must match bit-for-bit.
    let batch = codec.column(&[&close], volas_core::PhysicalRow(0), &mut budget).unwrap();
    let mut workspace = budget.try_reserve(0, "hv resume").unwrap();
    let pass = codec.prepare_capture(volas_compute::CaptureRequest {
        input: volas_compute::IndicatorInput { columns: &[&close], origin: volas_core::PhysicalRow(0) },
        rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(3),
        marks: &[],
        initial: None,
    }).unwrap().capture(&mut workspace).unwrap();
    let mut words = vec![0.0; pass.end.word_len()];
    codec.write_words(&pass.end, &mut words).unwrap();
    let mut state = codec.restore(&words, &mut workspace).unwrap();
    for i in 3..5 {
        let StepOutcome::Value(got) = codec.advance_row(&mut state, i, &[Some(close.get_f64(i))], codec.clock(), &mut workspace).unwrap() else {
            panic!("unexpected step outcome");
        };
        assert_eq!(batch.is_valid(i), got.is_some(), "validity mismatch at {i}");
        if let Some(v) = got {
            assert_eq!(batch.get_f64(i).to_bits(), v.to_bits(), "bit mismatch at {i}");
        }
    }
    drop(state);
    drop(pass);
    drop(workspace);
}

#[test]
fn diff_positions_clock_ignores_isolated_nan_like_change() {
    let col = Column::f64_with(
        vec![0.0, f64::NAN, 0.0],
        Validity::from_valid_iter(3, [false, true, false]).unwrap(),
    ).unwrap();
    let options = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    let mut budget = MemoryBudget::tracked();
    let expected = change(&col, 2, options, &mut budget).unwrap();
    let got = kernels::diff(&col, options, &mut budget).unwrap();
    assert_eq!(got.len(), expected.len());
    assert_eq!(got.null_count(), expected.null_count());
}

#[test]
fn bollinger_resume_refuses_tight_recovery_budget() {
    // 24 non-overlapping binades force spill in the wide Bollinger moment recovery.
    let mut vals = Vec::with_capacity(24);
    for k in 0..24 {
        vals.push(2.0_f64.powi(k * 60 - 700));
    }
    let close = Column::f64(vals.clone());
    let kernel = IndicatorKernel::Bollinger {
        period: 24,
        times: 2.0,
        line: volas_compute::metadata::BollLine::Upper,
    };
    let codec = IndicatorCodec::new(kernel, IndicatorOptions::default()).unwrap();
    let ample = MemoryBudget::tracked();
    let mut ws_ample = ample.try_reserve(0, "boll ample").unwrap();

    // Capture prefix 0..23, then advance row 23 under a tight workspace that fits live state
    // but cannot hold the WideSum recovery spill.
    let pass = codec.prepare_capture(volas_compute::CaptureRequest {
        input: volas_compute::IndicatorInput { columns: &[&close], origin: volas_core::PhysicalRow(0) },
        rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(23),
        marks: &[],
        initial: None,
    }).unwrap().capture(&mut ws_ample).unwrap();
    let mut words = vec![0.0; pass.end.word_len()];
    codec.write_words(&pass.end, &mut words).unwrap();
    let mut state = codec.restore(&words, &mut ws_ample).unwrap();
    drop(ws_ample);
    let live_bytes = codec.peak_state_bytes_for_prefix(24).unwrap();
    let cap = u64::try_from(live_bytes + 64).unwrap();
    let tight_budget = ar7_capped_budget_with_quantum(cap, 1);
    let mut ws_tight = tight_budget.try_reserve(0, "boll tight").unwrap();

    let res = codec.advance_row(&mut state, 23, &[Some(vals[23])], codec.clock(), &mut ws_tight);
    drop(ws_tight);
    assert!(matches!(res, Err(volas_core::VolasError::Memory(_))), "expected Memory error, got {res:?}");
    assert_eq!(tight_budget.report().reserved_bytes, 0);
    assert!(tight_budget.report().refusal_count >= 1);
}

#[test]
fn linreg_resume_matches_batch_across_wide_promotion() {
    use volas_compute::metadata::LinregLine;

    let vals = vec![1e-308, 2e-308, 3e-308, 1e-308, 2.5e307, 1.0, 1.0, 1.0];
    let col = Column::f64(vals.clone());
    for line in [LinregLine::Value, LinregLine::Slope, LinregLine::Intercept, LinregLine::Forecast] {
        let codec = IndicatorCodec::new(
            IndicatorKernel::LinearRegression { period: 4, line },
            IndicatorOptions::default(),
        ).unwrap();
        let mut budget = MemoryBudget::tracked();
        let batch = codec.column(&[&col], volas_core::PhysicalRow(0), &mut budget).unwrap();
        if matches!(line, LinregLine::Slope) {
            assert!(batch.get_f64(4).is_finite(), "Slope row 4 must be finite (~7.5e306), got {}", batch.get_f64(4));
        }

        let mut ws = budget.try_reserve(0, "linreg resume").unwrap();

        let pass = codec.prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput { columns: &[&col], origin: volas_core::PhysicalRow(0) },
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(3),
            marks: &[],
            initial: None,
        }).unwrap().capture(&mut ws).unwrap();
        let mut words = vec![0.0; pass.end.word_len()];
        codec.write_words(&pass.end, &mut words).unwrap();
        let mut state = codec.restore(&words, &mut ws).unwrap();
        for (i, &val) in vals.iter().enumerate().skip(3) {
            let StepOutcome::Value(got) =
                codec.advance_row(&mut state, i, &[Some(val)], codec.clock(), &mut ws).unwrap()
            else {
                panic!("unexpected step outcome");
            };
            assert_eq!(batch.is_valid(i), got.is_some(), "line={line:?} row={i}");
            if let Some(v) = got {
                assert_eq!(batch.get_f64(i).to_bits(), v.to_bits(), "line={line:?} row={i}: batch={} resume={}", batch.get_f64(i), v);
            }
        }
        drop(state);
        drop(pass);
        drop(ws);
    }
}

#[test]
fn swma_propagates_signed_infinities() {
    let mut budget = MemoryBudget::tracked();
    let col = Column::f64(vec![1.0, 2.0, 3.0, f64::INFINITY, f64::NEG_INFINITY]);
    let out = volas_compute::indicators::swma(&col, 0, IndicatorOptions::default(), &mut budget).unwrap();
    assert_eq!(out.get_f64(3), f64::INFINITY);
    assert!(out.get_f64(4).is_nan());
}

#[test]
fn sliding_reduction_mean_recovers_when_csum_sum_plus_comp_overflows() {
    use volas_core::ReductionOptions;

    let mut budget = MemoryBudget::tracked();
    let big = 2.0_f64.powi(969);
    let dense = Column::f64(vec![f64::MAX, big, big]);
    let with_na = Column::f64_with(
        vec![f64::MAX, big, big, 0.0],
        Validity::from_valid_iter(4, [true, true, true, false]).unwrap(),
    ).unwrap();
    let d_out = volas_compute::window::mean(&dense, 3, 3, ReductionOptions::default(), &mut budget).unwrap();
    let n_out = volas_compute::window::mean(&with_na, 3, 3, ReductionOptions::default(), &mut budget).unwrap();
    assert!(n_out.get_f64(2).is_finite(), "expected finite mean, got {}", n_out.get_f64(2));
    assert_eq!(d_out.get_f64(2).to_bits(), n_out.get_f64(2).to_bits());
}

#[test]
fn linearreg_period_one_is_rejected_even_with_infinities() {
    let mut budget = MemoryBudget::tracked();
    let col = Column::f64(vec![1.0, f64::INFINITY, f64::NEG_INFINITY, 2.0]);
    let opts = IndicatorOptions::default();
    assert!(matches!(
        volas_compute::indicators::linearreg(&col, 1, 0, opts, &mut budget),
        Err(volas_core::VolasError::Value(_))
    ));
    assert!(matches!(
        volas_compute::indicators::linearreg_slope(&col, 1, 0, opts, &mut budget),
        Err(volas_core::VolasError::Value(_))
    ));
}

#[test]
fn asi_propagates_infinite_open_without_poisoning_to_nan() {
    let mut budget = MemoryBudget::tracked();
    let open = Column::f64(vec![1.0, f64::INFINITY, 1.0]);
    let high = Column::f64(vec![2.0, 2.0, 2.0]);
    let low = Column::f64(vec![1.0, 1.0, 1.0]);
    let close = Column::f64(vec![1.0, 2.0, 2.0]);
    let out = volas_compute::indicators::asi(&open, &high, &low, &close, 1.0, IndicatorOptions::default(), &mut budget).unwrap();
    assert_eq!(out.get_f64(0), 0.0);
    assert_eq!(out.get_f64(1), f64::NEG_INFINITY);
    // At row 2, prior_open = +inf enters both N (-inf) and R (+inf), so IEEE N/R = NaN.
    assert!(out.get_f64(2).is_nan());
}

#[test]
fn ttm_squeeze_momentum_refuses_period_one_before_reading_the_prices() {
    let mut budget = MemoryBudget::tracked();
    let high = Column::f64(vec![f64::INFINITY]);
    let low = Column::f64(vec![1.0]);
    let close = Column::f64(vec![1.0]);
    let result = volas_compute::indicators::ttm_squeeze_momentum(&high, &low, &close, 1, 0, IndicatorOptions::default(), &mut budget);
    assert!(matches!(result, Err(volas_core::VolasError::Value(message)) if message == "ttm squeeze momentum period must be >= 2"));
}

#[test]
fn gain_loss_period_one_recovers_after_nan_in_batch_and_resume() {
    let mut budget = MemoryBudget::tracked();
    let vals = vec![1.0, f64::NAN, 2.0, 3.0];
    let col = Column::f64(vals.clone());
    let opts = IndicatorOptions::default();

    for (name, kernel) in [
        ("rsi", IndicatorKernel::GainLoss(volas_compute::metadata::GainLossCodec::rsi(1))),
        ("cmo", IndicatorKernel::GainLoss(volas_compute::metadata::GainLossCodec::cmo(1))),
    ] {
        let codec = IndicatorCodec::new(kernel, opts).unwrap();
        let batch = codec.column(&[&col], volas_core::PhysicalRow(0), &mut budget).unwrap();
        assert!(!batch.is_valid(0), "{name} row 0");
        assert!(batch.get_f64(1).is_nan(), "{name} row 1");
        assert!(batch.get_f64(2).is_nan(), "{name} row 2");
        assert_eq!(batch.get_f64(3), 100.0, "{name} row 3 must recover after NaN at period 1");

        // Also test resume right after the NaN row (split at row 2).
        let mut ws = budget.try_reserve(0, "gl resume").unwrap();
        let pass = codec.prepare_capture(volas_compute::CaptureRequest {
            input: volas_compute::IndicatorInput { columns: &[&col], origin: volas_core::PhysicalRow(0) },
            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(2),
            marks: &[],
            initial: None,
        }).unwrap().capture(&mut ws).unwrap();
        let mut words = vec![0.0; pass.end.word_len()];
        codec.write_words(&pass.end, &mut words).unwrap();
        let mut state = codec.restore(&words, &mut ws).unwrap();
        for (i, &val) in vals.iter().enumerate().skip(2) {
            let StepOutcome::Value(got) =
                codec.advance_row(&mut state, i, &[Some(val)], codec.clock(), &mut ws).unwrap()
            else {
                panic!("unexpected outcome");
            };
            assert_eq!(batch.get_f64(i).to_bits(), got.unwrap().to_bits(), "{name} resume mismatch at {i}");
        }
        drop(state);
        drop(pass);
        drop(ws);
    }
}

#[test]
fn positional_support_validates_before_admission_and_reports_earliest_row() {
    let opts = IndicatorOptions {
        nan_policy: NanPolicy::Raise,
        window_clock: Clock::Positions,
        ..IndicatorOptions::default()
    };
    // 1. Validation before memory admission (0-byte cap).
    let high = Column::f64_with(vec![0.0, 10.0, 12.0], Validity::from_valid_iter(3, [false, true, true]).unwrap()).unwrap();
    let low = Column::f64_with(vec![0.0, 8.0, 9.0], Validity::from_valid_iter(3, [false, true, true]).unwrap()).unwrap();
    let close = Column::f64(vec![f64::NAN, 9.0, 11.0]);
    let mut zero_budget = ar7_capped_budget_with_quantum(0, 1);
    let err = volas_compute::indicators::brar_br(&high, &low, &close, 2, 0, opts, &mut zero_budget).unwrap_err();
    assert!(
        matches!(&err, volas_core::VolasError::Value(msg) if msg.contains("row 0")),
        "expected Value error at row 0 before memory admission, got {err:?}"
    );

    // 2. Earliest participating error row for coppock.
    let mut budget = MemoryBudget::tracked();
    let col = Column::f64(vec![f64::NAN, 1.0, 2.0, 3.0, 4.0, f64::NAN, 6.0]);
    let err2 = volas_compute::indicators::coppock(&col, 2, 5, 2, 0, opts, &mut budget).unwrap_err();
    assert!(
        matches!(&err2, volas_core::VolasError::Value(msg) if msg.contains("row 0")),
        "expected earliest error at row 0, got {err2:?}"
    );
}

#[test]
fn ichimoku_and_mike_require_numeric_on_all_operand_columns() {
    use volas_compute::indicators::{IchimokuLine, MikeLine};

    let mut budget = MemoryBudget::tracked();
    let h = Column::f64(vec![10.0; 10]);
    let l = Column::f64(vec![8.0; 10]);
    let s = Column::str(vec!["x".to_string(); 10]);
    let opts = IndicatorOptions::default();

    let err1 = volas_compute::indicators::ichimoku(&h, &l, &s, 2, 3, 4, IchimokuLine::Tenkan, 0, opts, &mut budget).unwrap_err();
    assert!(matches!(err1, volas_core::VolasError::DType(_)), "ichimoku(Tenkan) expected DType, got {err1:?}");
    let err2 = volas_compute::indicators::ichimoku(&s, &l, &h, 2, 3, 4, IchimokuLine::Chikou, 0, opts, &mut budget).unwrap_err();
    assert!(matches!(err2, volas_core::VolasError::DType(_)), "ichimoku(Chikou) expected DType, got {err2:?}");
    let err3 = volas_compute::indicators::mike(&h, &l, &s, 2, MikeLine::StrongR, 0, opts, &mut budget).unwrap_err();
    assert!(matches!(err3, volas_core::VolasError::DType(_)), "mike(StrongR) expected DType, got {err3:?}");
}

#[test]
fn sma_in_band_recovers_exact_sum_without_panicking() {
    let vals: Vec<f64> = (0..60)
        .map(|i| {
            let scale = if (i / 13) % 2 == 0 { 1e12 } else { 1e-8 };
            (1000.0 + (i as f64) * std::f64::consts::PI) * scale
        })
        .collect();
    let col = Column::f64(vals);
    let mut budget = MemoryBudget::tracked();
    let got = kernels::sma(&col, 20, 0, IndicatorOptions::default(), &mut budget).unwrap();
    assert_eq!(got.len(), col.len());
    assert!(got.is_valid(19) && got.get_f64(19).is_finite());
}

#[test]
fn increase_batch_equals_resume_under_both_clocks() {
    let f64_col = Column::f64_with(
        vec![1.0, 2.0, 0.0, 3.0, 0.0, 0.0, 4.0, 3.0, 5.0, 6.0, 7.0, 0.0, 8.0],
        Validity::from_valid_iter(
            13,
            [true, true, false, true, false, false, true, true, true, true, true, false, true],
        )
        .unwrap(),
    )
    .unwrap();
    let i64_base = (1i64 << 54) + 1;
    let i64_col = Column::i64_from_options([
        Some(i64_base),
        Some(i64_base + 1),
        None,
        Some(i64_base + 2),
        Some(i64_base + 2),
        Some(i64_base + 3),
        Some(i64_base + 4),
    ]);
    let mut budget = MemoryBudget::tracked();

    for clock in [Clock::Observations, Clock::Positions] {
        for direction in [1, -1] {
            for repeat in [1, 2, 3] {
                let options = IndicatorOptions {
                    window_clock: clock,
                    nan_policy: NanPolicy::Propagate,
                    ..IndicatorOptions::default()
                };
                let codec = IndicatorCodec::new(
                    IndicatorKernel::Increase { repeat, direction },
                    options,
                )
                .unwrap();
                assert_eq!(codec.output_dtype(), volas_core::DType::Bool);
                for col in [&f64_col, &i64_col] {
                    let batch = volas_compute::indicators::increase(col, repeat, direction, options, &mut budget).unwrap();
                    let codec_col = codec.column(&[col], volas_core::PhysicalRow(0), &mut budget).unwrap();
                    assert!(batch.equals(&codec_col));
                    let mut workspace = budget.try_reserve(0, "increase resume").unwrap();
                    let marks = [volas_core::PhysicalRow(1), volas_core::PhysicalRow(col.len() / 2)];
                    let pass = codec.prepare_capture(volas_compute::CaptureRequest {
                        input: volas_compute::IndicatorInput { columns: &[col], origin: volas_core::PhysicalRow(0) },
                        rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(col.len()),
                        marks: &marks,
                        initial: None,
                    }).unwrap().capture(&mut workspace).unwrap();
                    assert!(batch.equals(&pass.values), "capture_pass mismatch for {clock:?} dir={direction} repeat={repeat}");
                    for split in 1..col.len() {
                        let prefix = codec.prepare_capture(volas_compute::CaptureRequest {
                            input: volas_compute::IndicatorInput { columns: &[col], origin: volas_core::PhysicalRow(0) },
                            rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(split),
                            marks: &[],
                            initial: None,
                        }).unwrap().capture(&mut workspace).unwrap();
                        let mut words = vec![0.0; prefix.end.word_len()];
                        codec.write_words(&prefix.end, &mut words).unwrap();
                        let mut state = codec.restore(&words, &mut workspace).unwrap();
                        for row in split..col.len() {
                            let volas_compute::IndicatorStep::Value(got) = codec
                                .step(
                                    &mut state,
                                    volas_compute::IndicatorInput { columns: &[col], origin: volas_core::PhysicalRow(0) },
                                    volas_core::PhysicalRow(row),
                                    &mut workspace,
                                )
                                .unwrap()
                            else {
                                panic!("unexpected step outcome");
                            };
                            let got_bool = match got {
                                volas_core::Scalar::Bool(b) => Some(b),
                                volas_core::Scalar::F64(v) => Some(v != 0.0),
                                volas_core::Scalar::NA(_) => None,
                                other => panic!("unexpected scalar {other:?}"),
                            };
                            assert_eq!(batch.is_valid(row), got_bool.is_some(), "validity mismatch at {row} split={split} {clock:?}");
                            if let Some(v) = got_bool {
                                assert_eq!(batch.get_f64(row) != 0.0, v, "value mismatch at {row} split={split} {clock:?}");
                            }
                        }
                    }
                    drop(pass);
                    drop(workspace);
                }
            }
        }
    }
}

#[test]
fn scalar_resume_admits_every_integer_before_participation_or_publication() {
    use volas_core::{DType, Scalar, VolasError};

    let budget = MemoryBudget::tracked_with_quantum(1);
    let mut workspace = budget.try_reserve(0, "scalar precision").unwrap();
    let bad_col = Column::i64(vec![(1_i64 << 53) + 1]);
    let exact_col = Column::i64(vec![1_i64 << 53]);
    let gap_col = Column::f64_with(vec![0.0], Validity::missing_prefix(1, 1)).unwrap();
    let is_precision_error = |error| matches!(error,
        VolasError::PrecisionLoss(message) if message.ends_with("at row 81"));
    let codec = IndicatorCodec::new(IndicatorKernel::MedianPrice, Default::default()).unwrap();
    let mut state = codec.start(81, &mut workspace).unwrap();
    let mut before = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut before).unwrap();
    let mut candidate = vec![-0.0; before.len()];
    assert!(is_precision_error(codec.step(
        &mut state,
        volas_compute::IndicatorInput { columns: &[&bad_col, &gap_col], origin: volas_core::PhysicalRow(81) },
        volas_core::PhysicalRow(81),
        &mut workspace,
    ).unwrap_err()));
    codec.write_words(&state, &mut candidate).unwrap();
    assert_eq!(candidate, before);
    assert_eq!(codec.step(
        &mut state,
        volas_compute::IndicatorInput { columns: &[&exact_col, &gap_col], origin: volas_core::PhysicalRow(81) },
        volas_core::PhysicalRow(81),
        &mut workspace,
    ).unwrap(), volas_compute::IndicatorStep::Value(Scalar::NA(DType::F64)));

    let codec = IndicatorCodec::new(IndicatorKernel::AccelerationBand { period: 2, upper: true }, Default::default()).unwrap();
    let mut state = codec.start(79, &mut workspace).unwrap();
    for row in 79..81 {
        codec.step(
            &mut state,
            volas_compute::IndicatorInput { columns: &[&exact_col, &exact_col], origin: volas_core::PhysicalRow(row) },
            volas_core::PhysicalRow(row),
            &mut workspace,
        ).unwrap();
    }
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    let reserved_before_refusal = budget.report().reserved_bytes;
    assert!(is_precision_error(codec.step(
        &mut state,
        volas_compute::IndicatorInput { columns: &[&gap_col, &bad_col], origin: volas_core::PhysicalRow(81) },
        volas_core::PhysicalRow(81),
        &mut workspace,
    ).unwrap_err()));
    assert_eq!(budget.report().reserved_bytes, reserved_before_refusal);
    let mut unchanged = vec![0.0; words.len()];
    codec.write_words(&state, &mut unchanged).unwrap();
    assert!(unchanged.iter().zip(words).all(|(a, b)| a.to_bits() == b.to_bits()));

    let increase = IndicatorCodec::new(IndicatorKernel::Increase { repeat: 1, direction: 1 }, Default::default()).unwrap();
    let mut live = increase.start(0, &mut workspace).unwrap();
    increase.step(
        &mut live,
        volas_compute::IndicatorInput { columns: &[&exact_col], origin: volas_core::PhysicalRow(0) },
        volas_core::PhysicalRow(0),
        &mut workspace,
    ).unwrap();
    assert_eq!(increase.step(
        &mut live,
        volas_compute::IndicatorInput { columns: &[&bad_col], origin: volas_core::PhysicalRow(1) },
        volas_core::PhysicalRow(1),
        &mut workspace,
    ).unwrap(), volas_compute::IndicatorStep::Value(Scalar::Bool(true)));
    drop((state, live));
    drop(workspace);
    assert_eq!(budget.report().reserved_bytes, 0);
}

#[test]
fn price_projections_validate_declared_inputs_even_when_the_formula_does_not_read_them() {
    use volas_compute::{indicators::{self as ind, IchimokuLine, MikeLine}, validate_f64_inputs_in_range};
    use volas_core::VolasError;

    let high = Column::i64(vec![8, 8, 8, 8]);
    let low = Column::i64(vec![2, 2, 2, 2]);
    let close = Column::i64(vec![4, 4, 4, 4]);
    let bad = Column::i64(vec![4, 4, (1_i64 << 53) + 1, 4]);
    let nan = Column::f64(vec![f64::NAN; 4]);
    let options = IndicatorOptions::default();
    let mut budget = MemoryBudget::tracked();
    let refused = |result: volas_core::Result<Column>| {
        assert!(matches!(result, Err(VolasError::PrecisionLoss(message)) if message.ends_with("at row 102")));
    };
    for line in [MikeLine::StrongR, MikeLine::StrongS] {
        refused(ind::mike(&high, &low, &bad, 2, line, 100, options, &mut budget));
        let result = ind::mike(&high, &low, &nan, 2, line, 100, options, &mut budget).unwrap();
        assert!(result.is_valid(3));
        let expected = if matches!(line, MikeLine::StrongR) { 14.0_f64 } else { -4.0 };
        assert_eq!(result.get_f64(3).to_bits(), expected.to_bits());
    }
    for line in [IchimokuLine::Tenkan, IchimokuLine::Kijun, IchimokuLine::SenkouA, IchimokuLine::SenkouB] {
        refused(ind::ichimoku(&high, &low, &bad, 2, 2, 2, line, 100, options, &mut budget));
        let result = ind::ichimoku(&high, &low, &nan, 2, 2, 2, line, 100, options, &mut budget).unwrap();
        let row = if matches!(line, IchimokuLine::SenkouA | IchimokuLine::SenkouB) { 3 } else { 1 };
        assert!(result.is_valid(row));
        assert_eq!(result.get_f64(row).to_bits(), 5.0_f64.to_bits());
    }
    refused(ind::ichimoku(&bad, &low, &close, 2, 2, 2, IchimokuLine::Chikou, 100, options, &mut budget));
    refused(ind::ichimoku(&high, &bad, &close, 2, 2, 2, IchimokuLine::Chikou, 100, options, &mut budget));
    refused(ind::ichimoku(&high, &low, &bad, 2, 2, 2, IchimokuLine::Chikou, 100, options, &mut budget));
    validate_f64_inputs_in_range(&[&bad], 0..2, 100).unwrap();
    assert!(matches!(validate_f64_inputs_in_range(&[&bad], 1..3, 100),
        Err(VolasError::PrecisionLoss(message)) if message.ends_with("at row 102")));
}

#[cfg(volas_test_work)]
#[test]
fn positional_batch_adapters_scan_each_declared_integer_operand_once() {
    use volas_compute::indicators::{self as ind, MikeLine};

    let high = Column::i64(vec![8, 9, 10, 11, 12]);
    let low = Column::i64(vec![2, 3, 4, 5, 6]);
    let close = Column::i64(vec![4, 5, 6, 7, 8]);
    let options = IndicatorOptions { window_clock: Clock::Positions, ..Default::default() };
    for adapter in 0..7 {
        let mut budget = ar7_tracked_budget();
        let result = match adapter {
            0 => ind::brar_br(&high, &low, &close, 2, 100, options, &mut budget),
            1 => ind::chop(&high, &low, &close, 2, 100, options, &mut budget),
            2 => ind::coppock(&close, 2, 2, 1, 100, options, &mut budget),
            3 => ind::mike(&high, &low, &close, 2, MikeLine::WeakR, 100, options, &mut budget),
            4 => ind::ttm_squeeze_on(&high, &low, &close, 2, 2.0, 1.5, 100, options, &mut budget),
            5 | 6 => ind::vortex(&high, &low, &close, 2, adapter == 5, 100, options, &mut budget),
            _ => unreachable!(),
        };
        assert!(result.unwrap().is_valid(4), "adapter {adapter}");
        assert_eq!(budget.report().reserved_bytes, 0, "adapter {adapter}");
    }
}

#[test]
fn finite_cumulative_money_flow_needs_no_spill_allowance() {
    use volas_compute::metadata::CumulativeVolume;

    let codec = IndicatorCodec::new(IndicatorKernel::CumulativeVolume(CumulativeVolume::Ad), Default::default()).unwrap();
    let budget = ar7_capped_budget_with_quantum(0, 1);
    {
        let mut workspace = budget.try_reserve(0, "finite money flow").unwrap();
        let mut state = codec.start(0, &mut workspace).unwrap();
        // The location inside [1, 4] is one third of the range above its midpoint.
        let value = codec.advance_row(&mut state, 0, &[Some(4.0), Some(1.0), Some(3.0), Some(6.0)], codec.clock(), &mut workspace);
        assert_eq!(value.unwrap(), StepOutcome::Value(Some(2.0)));
        drop(state);
        drop(workspace);
    }
    assert_eq!(budget.report().reserved_bytes, 0);
}
