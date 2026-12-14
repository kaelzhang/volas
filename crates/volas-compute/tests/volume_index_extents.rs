use volas_compute::metadata::CumulativeVolume;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_core::materialization::{AdmittedWorkspace, MaterializationPlan};
use volas_core::{Column, MemoryBudget};
use volas_compute::{Clock, IndicatorOptions};

fn cases() -> [([f64; 4], [f64; 4], [f64; 4]); 2] {
    let a = 2.0f64.powi(-600);
    let b = 2.0f64.powi(600);
    [
        ([a, b, b, a], [4.0, 3.0, 3.0, 2.0], [1000.0, f64::INFINITY, f64::INFINITY, 1000.0]),
        ([b, a, a, b], [1.0, 2.0, 2.0, 3.0], [1000.0, 0.0, 0.0, 1000.0]),
    ]
}

fn workspace(bytes: u128) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("volume index extents", 16);
    let slot = plan.push_workspace(0, bytes);
    let mut _b = MemoryBudget::host_default(); let mut _s = _b.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let ws = admitted.workspace(slot).unwrap();
    admitted.finish(); _s.commit();
    ws
}

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(
        actual.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
        expected.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
    );
}

#[test]
fn volume_index_recovers_after_projected_range_excursions() {
    let ws = workspace(1 << 16);
    let entries = [CumulativeVolume::Nvi, CumulativeVolume::Pvi];
    for ((close, volume, expected), kind) in cases().into_iter().zip(entries) {
        let codec = IndicatorCodec::new(
            IndicatorKernel::CumulativeVolume(kind),
            IndicatorOptions::default(),
        )
        .unwrap();
        let close_col = Column::f64(close.to_vec());
        let volume_col = Column::f64(volume.to_vec());
        let full = codec.column(&[&close_col, &volume_col], 0, &mut MemoryBudget::host_default()).unwrap();
        let got_full: Vec<f64> = (0..full.len()).map(|i| full.get_f64(i)).collect();
        assert_bits(&got_full, &expected);

        for cut in [2, 3] {
            let captured = codec.capture(&[&close_col, &volume_col], 0, 0..cut, &ws).unwrap();
            let mut state = vec![0.0; captured.word_len()];
            codec.write_words(&captured, &mut state).unwrap();
            let mut next = vec![42.0; state.len()];
            for (row, &value) in expected.iter().enumerate().skip(cut) {
                let StepOutcome::Value(Some(got)) = codec
                    .advance_scalar_words(
                        &state,
                        &mut next,
                        row,
                        &[Some(close[row]), Some(volume[row])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(),
                        Clock::Observations,
                        &ws)
                    .unwrap()
                else {
                    panic!("expected numeric value at row {row}");
                };
                assert_bits(&[got], &[value]);
                std::mem::swap(&mut state, &mut next);
            }
        }
    }
}

#[test]
fn volume_index_wide_snapshots_replay_and_validate_atomically() {
    let ws = workspace(1 << 16);
    let entries = [CumulativeVolume::Nvi, CumulativeVolume::Pvi];
    for ((close, volume, expected), kind) in cases().into_iter().zip(entries) {
        let codec = IndicatorCodec::new(
            IndicatorKernel::CumulativeVolume(kind),
            IndicatorOptions::default(),
        )
        .unwrap();
        let close_col = Column::f64(close.to_vec());
        let volume_col = Column::f64(volume.to_vec());

        for cut in [2, 3] {
            let captured = codec.capture(&[&close_col, &volume_col], 0, 0..cut, &ws).unwrap();
            let mut state = vec![0.0; captured.word_len()];
            codec.write_words(&captured, &mut state).unwrap();

            // Restoring and advancing reproduces every remaining row and matches full terminal state.
            let mut live = codec.restore(&state, &ws).unwrap();
            let mut resumed = Vec::new();
            for row in cut..close.len() {
                let StepOutcome::Value(Some(val)) = codec
                    .advance_row(&mut live, row, &[Some(close[row]), Some(volume[row])], Clock::Observations, &ws)
                    .unwrap()
                else {
                    panic!("expected value at row {row}");
                };
                resumed.push(val);
            }
            assert_bits(&resumed, &expected[cut..]);
            let mut terminal = vec![0.0; live.word_len()];
            codec.write_words(&live, &mut terminal).unwrap();
            let full_state = codec.capture(&[&close_col, &volume_col], 0, 0..close.len(), &ws).unwrap();
            let mut full_words = vec![0.0; full_state.word_len()];
            codec.write_words(&full_state, &mut full_words).unwrap();
            assert_bits(&terminal, &full_words);

            // Verify the wide-exponent payload words and corrupting them or truncating must fail atomically.
            let exponent = if expected[1].is_infinite() { 1209i64 } else { -1191i64 };
            let expected_payload = [
                1.953125,
                (exponent as u32) as f64,
                ((exponent as u64 >> 32) as u32) as f64,
                close[cut - 1],
                volume[cut - 1],
            ];
            let payload_start = state
                .windows(5)
                .position(|w| w[0].to_bits() == expected_payload[0].to_bits())
                .expect("wide volume-index payload in checkpoint");
            assert_bits(&state[payload_start..payload_start + 5], &expected_payload);
            for (offset, malformed) in [(0, 2.0), (0, 0.0), (1, 0.5), (2, 4294967296.0)] {
                let mut invalid = state.clone();
                invalid[payload_start + offset] = malformed;
                assert!(codec.restore(&invalid, &ws).is_err());
                let mut next = vec![42.0; state.len()];
                assert!(codec
                    .advance_scalar_words(
                        &invalid,
                        &mut next,
                        cut,
                        &[Some(close[cut]), Some(volume[cut])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(),
                        Clock::Observations,
                        &ws)
                    .is_err());
                assert_bits(&next, &vec![42.0; state.len()]);
            }
            let truncated = &state[..state.len() - 2];
            assert!(codec.restore(truncated, &ws).is_err());
            let mut next = vec![42.0; state.len()];
            assert!(codec
                .advance_scalar_words(
                    truncated,
                    &mut next,
                    cut,
                    &[Some(close[cut]), Some(volume[cut])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(),
                    Clock::Observations,
                    &ws)
                .is_err());
            assert_bits(&next, &vec![42.0; state.len()]);
        }
    }
}
