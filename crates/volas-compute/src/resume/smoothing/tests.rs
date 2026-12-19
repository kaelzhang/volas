//! Regression tests for single-owner smoothing stage specifications.

use crate::metadata::{MaStage, SmoothingCodec};
use crate::resume::{IndicatorCodec, IndicatorKernel};
use crate::IndicatorOptions;
use volas_core::materialization::AllocSink;
use volas_core::{Column, MemoryBudget, VolasError};

fn with_sink<R>(bytes: u128, f: impl FnOnce(&mut AllocSink<'_, '_>) -> R) -> R {
    let mut budget = match u64::try_from(bytes) {
        Ok(cap) => MemoryBudget::with_cap(cap),
        Err(_) => MemoryBudget::tracked(),
    };
    let mut scope = budget.scope();
    let mut sink = scope.sink("smoothing stage checkpoint validation");
    f(&mut sink)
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

fn assert_all_decode_paths_reject(codec: &IndicatorCodec, words: &[f64], ws: &mut AllocSink<'_, '_>, label: &str) {
    let mut budget = MemoryBudget::unbounded();
    let mut scope = budget.scope();
    let mut sink = scope.sink("indicator checkpoint");
    assert_invalid_state(codec.restore(words, &mut sink), &format!("{label}: restore"));
    assert_invalid_state(codec.restore(words, ws), &format!("{label}: restore"));
    assert_invalid_state(
        codec.inspect_words(words.len(), |i| words[i]),
        &format!("{label}: inspect_words"),
    );
}

#[test]
fn smoothing_malformed_seed_residual_rejected_on_every_decode_path() {
    with_sink(1 << 20, |ws| {
        let codec = IndicatorCodec::new(
            IndicatorKernel::Smoothing(SmoothingCodec::ema(5)),
            IndicatorOptions::default(),
        )
        .unwrap();
        let input = Column::f64(vec![100.0, 101.0, 102.0]);
        let state = codec.capture(&[&input], 0, 0..3, ws).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();

        // Compact smoothing layout: 10-word header + (Stage::WORDS - 4) tail.
        // Stage seed residual sits at stage[10..13], i.e. words[16..19].
        const RESIDUAL_OFFSET: usize = 10 + (10 - 4);
        assert_eq!(&words[10..12], &[2.0, 0.0], "expected remaining=2 seeding stage");
        assert_eq!(&words[RESIDUAL_OFFSET..RESIDUAL_OFFSET + 3], &[0.0, 0.0, 0.0]);

        // Sanity-check: untampered checkpoint decodes cleanly on every path.
        let mut budget = MemoryBudget::unbounded();
        let mut scope = budget.scope();
        let mut sink = scope.sink("indicator checkpoint");
        assert!(codec.restore(&words, &mut sink).is_ok());
        assert!(codec.restore(&words, ws).is_ok());
        codec.inspect_words(words.len(), |i| words[i]).unwrap();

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
            assert_all_decode_paths_reject(&codec, &bad, ws, &format!("smoothing/{label}"));
        }
    });
}

#[test]
fn moving_average_ema_malformed_seed_residual_rejected_on_every_decode_path() {
    with_sink(1 << 20, |ws| {
        let codec = IndicatorCodec::new(
            IndicatorKernel::MovingAverage(MaStage::new(5, 1).unwrap()),
            IndicatorOptions::default(),
        )
        .unwrap();
        let input = Column::f64(vec![100.0, 101.0, 102.0]);
        let state = codec.capture(&[&input], 0, 0..3, ws).unwrap();
        let mut words = vec![0.0; state.word_len()];
        codec.write_words(&state, &mut words).unwrap();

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
            assert_all_decode_paths_reject(&codec, &bad, ws, &format!("ma_ema/{label}"));
        }
    });
}
