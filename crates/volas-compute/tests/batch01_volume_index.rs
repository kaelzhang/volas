use volas_compute::raw::indicators as raw;

fn cases() -> [([f64; 4], [f64; 4], [f64; 4]); 2] {
    let a = 2.0f64.powi(-600);
    let b = 2.0f64.powi(600);
    [
        ([a, b, b, a], [4.0, 3.0, 3.0, 2.0], [1000.0, f64::INFINITY, f64::INFINITY, 1000.0]),
        ([b, a, a, b], [1.0, 2.0, 2.0, 3.0], [1000.0, 0.0, 0.0, 1000.0]),
    ]
}

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
        expected.iter().copied().map(f64::to_bits).collect::<Vec<_>>());
}

#[test]
fn volume_index_recovers_after_projected_range_excursions() {
    type Full = fn(&[f64], &[f64]) -> Vec<f64>;
    type Capture = fn(&[f64], &[f64]) -> Option<Vec<f64>>;
    type Step = fn(&[f64], &[f64], usize, &[f64], &mut [f64]) -> Option<f64>;
    let entries: [(Full, Capture, Step); 2] = [
        (raw::nvi, raw::nvi_final_state, raw::nvi_resume_one),
        (raw::pvi, raw::pvi_final_state, raw::pvi_resume_one),
    ];
    for ((close, volume, expected), (full, capture, step)) in cases().into_iter().zip(entries) {
        assert_bits(&full(&close, &volume), &expected);
        for cut in [2, 3] {
            let mut state = capture(&close[..cut], &volume[..cut]).unwrap();
            let mut next = vec![42.0; state.len()];
            for (row, &value) in expected.iter().enumerate().skip(cut) {
                assert_bits(&[step(&close, &volume, row, &state, &mut next).unwrap()], &[value]);
                std::mem::swap(&mut state, &mut next);
            }
        }
    }
}

#[test]
fn volume_index_wide_snapshots_replay_and_validate_atomically() {
    type Capture = fn(&[f64], &[f64]) -> Option<Vec<f64>>;
    type Resume = fn(&[f64], &[f64], usize, &[f64], &mut Vec<f64>) -> Option<Vec<f64>>;
    type Step = fn(&[f64], &[f64], usize, &[f64], &mut [f64]) -> Option<f64>;
    let entries: [(Capture, Resume, Step); 2] = [
        (raw::nvi_final_state,
            |close, volume, cut, state, out| raw::nvi_resume(close, volume, cut, state.try_into().ok()?, out),
            raw::nvi_resume_one),
        (raw::pvi_final_state,
            |close, volume, cut, state, out| raw::pvi_resume(close, volume, cut, state.try_into().ok()?, out),
            raw::pvi_resume_one),
    ];
    for ((close, volume, expected), (capture, resume, step)) in cases().into_iter().zip(entries) {
        for cut in [2, 3] {
            let state: [f64; 5] = capture(&close[..cut], &volume[..cut]).unwrap().try_into().unwrap();
            assert!(raw::volume_index_state_admits(&state));
            let exponent = if expected[1].is_infinite() { 1209i64 } else { -1191i64 };
            assert_bits(&state, &[1.953125, (exponent as u32) as f64,
                ((exponent as u64 >> 32) as u32) as f64, close[cut - 1], volume[cut - 1]]);
            let mut out = vec![-0.0];
            let terminal = resume(&close, &volume, cut, &state, &mut out).unwrap();
            assert_bits(&out[..1], &[-0.0]);
            assert_bits(&out[1..], &expected[cut..]);
            assert_bits(&terminal, &capture(&close, &volume).unwrap());

            for (word, malformed) in [(0, 2.0), (0, 0.0), (1, 0.5), (2, 4294967296.0)] {
                let mut invalid = state;
                invalid[word] = malformed;
                assert!(!raw::volume_index_state_admits(&invalid));
                let mut out = vec![-0.0, 42.0];
                assert!(resume(&close, &volume, cut, &invalid, &mut out).is_none());
                assert_bits(&out, &[-0.0, 42.0]);
                let mut next = [42.0; 5];
                assert!(step(&close, &volume, cut, &invalid, &mut next).is_none());
                assert_bits(&next, &[42.0; 5]);
            }
            assert!(!raw::volume_index_state_admits(&state[..3]));
            let mut next = [42.0; 5];
            assert!(step(&close, &volume, cut, &state[..3], &mut next).is_none());
            assert_bits(&next, &[42.0; 5]);
        }
    }
}
