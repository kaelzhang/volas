use volas_compute::metadata::CumulativeVolume;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, StepOutcome};
use volas_core::budget::MemoryBudget;
use volas_core::Column;
use volas_compute::{Clock, IndicatorOptions};

fn cases() -> [([f64; 4], [f64; 4], [f64; 4]); 2] {
    let a = 2.0f64.powi(-600);
    let b = 2.0f64.powi(600);
    [
        ([a, b, b, a], [4.0, 3.0, 3.0, 2.0], [1000.0, f64::INFINITY, f64::INFINITY, 1000.0]),
        ([b, a, a, b], [1.0, 2.0, 2.0, 3.0], [1000.0, 0.0, 0.0, 1000.0]),
    ]
}

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(
        actual.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
        expected.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
    );
}

#[test]
fn volume_index_recovers_after_projected_range_excursions() {
    let ws_budget = MemoryBudget::with_cap(1 << 16);
    let mut res = ws_budget.try_reserve(0, "volume index extents").unwrap();
    let entries = [CumulativeVolume::Nvi, CumulativeVolume::Pvi];
    for ((close, volume, expected), kind) in cases().into_iter().zip(entries) {
        let codec = IndicatorCodec::new(
            IndicatorKernel::CumulativeVolume(kind),
            IndicatorOptions::default(),
        )
        .unwrap();
        let close_col = Column::f64(close.to_vec());
        let volume_col = Column::f64(volume.to_vec());
        let full = codec.column(&[&close_col, &volume_col], volas_core::PhysicalRow(0), &mut MemoryBudget::tracked()).unwrap();
        let got_full: Vec<f64> = (0..full.len()).map(|i| full.get_f64(i)).collect();
        assert_bits(&got_full, &expected);

        for cut in [2, 3] {
            let captured = codec.capture(&[&close_col, &volume_col], 0, 0..cut, &mut res).unwrap();
            let mut words = vec![0.0; captured.word_len()];
            codec.write_words(&captured, &mut words).unwrap();
            for (row, &value) in expected.iter().enumerate().skip(cut) {
                let mut live = codec.restore(&words, &mut res).unwrap();
                let volas_compute::IndicatorStep::Value(volas_core::Scalar::F64(got)) = codec
                    .step(
                        &mut live,
                        volas_compute::IndicatorInput { columns: &[&close_col, &volume_col], origin: volas_core::PhysicalRow(0) },
                        volas_core::PhysicalRow(row),
                        &mut res,
                    )
                    .unwrap()
                else {
                    panic!("expected numeric value at row {row}");
                };
                assert_bits(&[got], &[value]);
                words.resize(live.word_len(), 0.0);
                codec.write_words(&live, &mut words).unwrap();
            }
        }
    }
    drop(res);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
}

#[test]
fn volume_index_wide_snapshots_replay_and_validate_atomically() {
    let ws_budget = MemoryBudget::with_cap(1 << 16);
    let mut res = ws_budget.try_reserve(0, "volume index extents").unwrap();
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
            let captured = codec.capture(&[&close_col, &volume_col], 0, 0..cut, &mut res).unwrap();
            let mut state = vec![0.0; captured.word_len()];
            codec.write_words(&captured, &mut state).unwrap();

            // Restoring and advancing reproduces every remaining row and matches full terminal state.
            let mut live = codec.restore(&state, &mut res).unwrap();
            let mut resumed = Vec::new();
            for row in cut..close.len() {
                let StepOutcome::Value(Some(val)) = codec
                    .advance_row(&mut live, row, &[Some(close[row]), Some(volume[row])], Clock::Observations, &mut res)
                    .unwrap()
                else {
                    panic!("expected value at row {row}");
                };
                resumed.push(val);
            }
            assert_bits(&resumed, &expected[cut..]);
            let mut terminal = vec![0.0; live.word_len()];
            codec.write_words(&live, &mut terminal).unwrap();
            let full_state = codec.capture(&[&close_col, &volume_col], 0, 0..close.len(), &mut res).unwrap();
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
            let sentinel = vec![42.0; state.len()];
            for (offset, malformed) in [(0, 2.0), (0, 0.0), (1, 0.5), (2, 4294967296.0)] {
                let mut invalid = state.clone();
                invalid[payload_start + offset] = malformed;
                assert!(codec.restore(&invalid, &mut res).is_err());
                let mut next = sentinel.clone();
                let res_step = codec.restore(&invalid, &mut res).and_then(|mut live| {
                    codec.advance_row(&mut live, cut, &[Some(close[cut]), Some(volume[cut])], Clock::Observations, &mut res)?;
                    codec.write_words(&live, &mut next)?;
                    Ok(())
                });
                assert!(res_step.is_err());
                assert_bits(&next, &sentinel);
            }
            let truncated = &state[..state.len() - 2];
            assert!(codec.restore(truncated, &mut res).is_err());
            let mut next = sentinel.clone();
            let res_step = codec.restore(truncated, &mut res).and_then(|mut live| {
                codec.advance_row(&mut live, cut, &[Some(close[cut]), Some(volume[cut])], Clock::Observations, &mut res)?;
                codec.write_words(&live, &mut next)?;
                Ok(())
            });
            assert!(res_step.is_err());
            assert_bits(&next, &sentinel);
        }
    }
    drop(res);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
}
