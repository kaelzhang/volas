//! Regression tests for single-owner smoothing stage specifications.

use volas_compute::metadata::{MaStage, SmoothingCodec};
use volas_compute::resume::{IndicatorCodec, IndicatorKernel};
use volas_compute::{Clock, IndicatorOptions};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, MaterializationPlan, MemoryBudget, Scalar, VolasError};

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("smoothing stage checkpoint validation", 16);
    let slot = plan.push_workspace(0, bytes);
    let mut budget = MemoryBudget::host_default();
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let ws = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
    ws
}

fn assert_invalid_state<T>(result: volas_core::Result<T>, context: &str) {
    match result {
        Err(VolasError::Value(message)) => {
            assert_eq!(
                message, "invalid indicator state",
                "unexpected error message for {context}: {message}"
            );
        }
        Err(other) => panic!("expected invalid indicator state for {context}, got Err({other:?})"),
        Ok(_) => panic!("expected invalid indicator state for {context}, got Ok(_)"),
    }
}

fn assert_all_decode_paths_reject(codec: &IndicatorCodec, words: &[f64], ws: &AdmittedWorkspace, label: &str) {
    let budget = MemoryBudget::host_default();
    assert_invalid_state(codec.restore(words, &budget.workspace("indicator checkpoint")), &format!("{label}: restore"));
    assert_invalid_state(codec.restore(words, ws), &format!("{label}: restore"));
    assert_invalid_state(
        codec.inspect_words(words.len(), |i| words[i]),
        &format!("{label}: inspect_words"),
    );

    let mut candidate = vec![0.0; words.len()];
    assert_invalid_state(
        codec.advance_scalar_words(words, &mut candidate, 3, &[Some(104.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, ws),
        &format!("{label}: advance_words"),
    );
    assert_invalid_state(
        codec.advance_scalar_words(
            words,
            &mut candidate,
            3,
            &[Scalar::F64(104.0)],
            Clock::Observations,
            ws,
        ),
        &format!("{label}: advance_scalar_words"),
    );
}

#[test]
fn smoothing_malformed_seed_residual_rejected_on_every_decode_path() {
    let ws = workspace(1 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::Smoothing(SmoothingCodec::ema(5)),
        IndicatorOptions::default(),
    )
    .unwrap();
    let input = Column::f64(vec![100.0, 101.0, 102.0]);
    let captured = codec.capture_pass(&[&input], 0, 0..3, &[], &ws).unwrap();
    let words = captured.after;

    // Compact smoothing layout: 10-word header + (Stage::WORDS - 4) tail.
    // Stage seed residual sits at stage[10..13], i.e. words[16..19].
    const RESIDUAL_OFFSET: usize = 10 + (10 - 4);
    assert_eq!(&words[10..12], &[2.0, 0.0], "expected remaining=2 seeding stage");
    assert_eq!(&words[RESIDUAL_OFFSET..RESIDUAL_OFFSET + 3], &[0.0, 0.0, 0.0]);

    // Sanity-check: untampered checkpoint decodes and advances cleanly on every path.
    let budget = MemoryBudget::host_default();
    assert!(codec.restore(&words, &budget.workspace("indicator checkpoint")).is_ok());
    assert!(codec.restore(&words, &ws).is_ok());
    codec.inspect_words(words.len(), |i| words[i]).unwrap();
    let mut candidate = vec![0.0; words.len()];
    codec
        .advance_scalar_words(&words, &mut candidate, 3, &[Some(104.0)].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws)
        .unwrap();
    codec
        .advance_scalar_words(
            &words,
            &mut candidate,
            3,
            &[Scalar::F64(104.0)],
            Clock::Observations,
            &ws,
        )
        .unwrap();

    // Narrow seed range for plain f64 input: wide in -1074..=1088, residual in -1127..=1088.
    let malformed_residuals = [
        ("exp_above_narrow_max", [1.0, 1089.0, 0.0]),
        ("exp_below_narrow_min", [1.0, 2.0_f64.powi(32) - 1128.0, 2.0_f64.powi(32) - 1.0]),
        ("nan_significand", [f64::NAN, 0.0, 0.0]),
        ("inf_significand", [f64::INFINITY, 0.0, 0.0]),
        ("nonzero_exp_for_zero", [0.0, 1.0, 0.0]),
    ];
    for (label, invalid) in malformed_residuals {
        let mut bad = words.clone();
        bad[RESIDUAL_OFFSET..RESIDUAL_OFFSET + 3].copy_from_slice(&invalid);
        assert_all_decode_paths_reject(&codec, &bad, &ws, &format!("smoothing/{label}"));
    }
}

#[test]
fn moving_average_ema_malformed_seed_residual_rejected_on_every_decode_path() {
    let ws = workspace(1 << 20);
    let codec = IndicatorCodec::new(
        IndicatorKernel::MovingAverage(MaStage::new(5, 1).unwrap()),
        IndicatorOptions::default(),
    )
    .unwrap();
    let input = Column::f64(vec![100.0, 101.0, 102.0]);
    let captured = codec.capture_pass(&[&input], 0, 0..3, &[], &ws).unwrap();
    let words = captured.after;

    // Standard layout: 31-word header (BINDING=24 + cursor=7) + Stage::WORDS (13).
    // Stage seed residual sits at stage[10..13], i.e. words[41..44].
    const HEADER: usize = 31;
    const RESIDUAL_OFFSET: usize = HEADER + 10;
    assert_eq!(words[HEADER], 0.0, "expected seeding tag");
    assert_eq!(&words[HEADER + 4..HEADER + 6], &[2.0, 0.0], "expected remaining=2");
    assert_eq!(&words[RESIDUAL_OFFSET..RESIDUAL_OFFSET + 3], &[0.0, 0.0, 0.0]);

    for (label, invalid) in [
        ("exp_above_narrow_max", [1.0, 1089.0, 0.0]),
        ("exp_below_narrow_min", [1.0, 2.0_f64.powi(32) - 1128.0, 2.0_f64.powi(32) - 1.0]),
    ] {
        let mut bad = words.clone();
        bad[RESIDUAL_OFFSET..RESIDUAL_OFFSET + 3].copy_from_slice(&invalid);
        assert_all_decode_paths_reject(&codec, &bad, &ws, &format!("ma_ema/{label}"));
    }
}
