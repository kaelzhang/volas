use super::*;
use volas_core::{MemoryBudget, NanPolicy, Validity};

#[test]
fn packed_scalar_capture_matches_owned_history_across_wrap_and_missing_values() {
    let rows = 145;
    let mut values: Vec<_> = (0..rows).map(|row| (row % 13) as f64).collect();
    values[80] = f64::NAN;
    let validity =
        Validity::from_valid_iter(rows, (0..rows).map(|row| !matches!(row, 10 | 81))).unwrap();
    let input = Column::f64_with(values, validity).unwrap();
    let inputs = [&input];
    let mut budget = MemoryBudget::unbounded();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("packed scalar checkpoint");
    let origin = 200;
    let marks = [64, 65, 66, 126];
    for rsi_period in [1, 2] {
        for clock in [Clock::Observations, Clock::Positions] {
            for nan_policy in [NanPolicy::Propagate, NanPolicy::Omit] {
                let options = IndicatorOptions {
                    nan_policy,
                    window_clock: clock,
                    recursive_clock: clock,
                };
                let kernel = IndicatorKernel::Stochastic {
                    period: 65,
                    stages: [None; 2],
                    rsi_period: Some(rsi_period),
                };
                let codec = super::super::IndicatorCodec::new(kernel, options).unwrap();
                let mark_rows = marks.map(|m| volas_core::PhysicalRow(origin + m));
                let captured = codec
                    .prepare_capture(crate::CaptureRequest {
                        input: crate::IndicatorInput { columns: &inputs, origin: volas_core::PhysicalRow(origin) },
                        rows: volas_core::PhysicalRow(origin)..volas_core::PhysicalRow(origin + rows),
                        marks: &mark_rows,
                        initial: None,
                    })
                    .unwrap()
                    .capture(&mut workspace)
                    .unwrap();
                for (end, mark_state) in captured.marks.as_slice() {
                    let mut actual = vec![0.0; mark_state.word_len()];
                    codec.write_words(mark_state, &mut actual).unwrap();
                    let fresh = codec
                        .capture(&inputs, origin, 0..*end - origin, &mut workspace)
                        .unwrap();
                    let mut expected = vec![0.0; fresh.word_len()];
                    codec.write_words(&fresh, &mut expected).unwrap();
                    assert_eq!(actual.len(), expected.len());
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "rsi={rsi_period} {clock:?} {nan_policy:?}, endpoint {end}"
                    );
                }
            }
        }
    }
}

#[test]
fn pipeline_decode_rejects_non_causal_stage_observations_matching_inspect() {
    let rows = 30;
    let values: Vec<_> = (0..rows).map(|row| 100.0 + (row as f64) * 0.5).collect();
    let input = Column::f64(values);
    let inputs = [&input];
    let options = IndicatorOptions::default();

    let mut budget = MemoryBudget::unbounded();
    let mut scope = budget.scope();
    let mut workspace = scope.sink("pipeline causal decode");

    let diff_kernel = IndicatorKernel::MovingAverageDifference {
        fast: MaStage::ema(3),
        slow: MaStage::ema(6),
        signal: Some(MaStage::ema(3)),
        histogram: false,
    };
    let diff = super::super::IndicatorCodec::new(diff_kernel.clone(), options).unwrap();
    let state_full = diff.capture(&inputs, 0, 0..rows, &mut workspace).unwrap();
    let state_prev = diff.capture(&inputs, 0, 0..rows - 1, &mut workspace).unwrap();
    let mut words = vec![0.0; state_full.word_len()];
    let mut prev_words = vec![0.0; state_prev.word_len()];
    diff.write_words(&state_full, &mut words).unwrap();
    diff.write_words(&state_prev, &mut prev_words).unwrap();
    assert!(diff.inspect_words(words.len(), |i| words[i]).is_ok());

    let spec = PipelineSpec::of(&diff_kernel).unwrap();
    let header = super::super::HEADER;
    let s0_offset = header;
    let s0_len = LOCAL + spec.at(0).for_prefix(rows).word_len().unwrap();
    let s1_offset = s0_offset + s0_len;
    let s1_len = LOCAL + spec.at(1).for_prefix(rows).word_len().unwrap();

    let mut bad_s0 = words.clone();
    bad_s0[s0_offset..s0_offset + s0_len]
        .copy_from_slice(&prev_words[s0_offset..s0_offset + s0_len]);
    assert!(
        diff.inspect_words(bad_s0.len(), |i| bad_s0[i]).is_err(),
        "inspect_words must reject stage 0 mismatch"
    );
    assert!(
        diff.restore(&bad_s0, &mut workspace).is_err(),
        "restore must reject stage 0 mismatch"
    );

    let mut bad_s1 = words.clone();
    bad_s1[s1_offset..s1_offset + s1_len]
        .copy_from_slice(&prev_words[s1_offset..s1_offset + s1_len]);
    assert!(
        diff.inspect_words(bad_s1.len(), |i| bad_s1[i]).is_err(),
        "inspect_words must reject stage 1 mismatch"
    );
    assert!(
        diff.restore(&bad_s1, &mut workspace).is_err(),
        "restore must reject stage 1 mismatch"
    );

    let stoch_kernel = IndicatorKernel::Stochastic {
        period: 5,
        stages: [Some(MaStage::ema(3)), Some(MaStage::ema(3))],
        rsi_period: Some(2),
    };
    let stoch = super::super::IndicatorCodec::new(stoch_kernel.clone(), options).unwrap();
    let s_full = stoch.capture(&inputs, 0, 0..rows, &mut workspace).unwrap();
    let s_prev = stoch.capture(&inputs, 0, 0..rows - 1, &mut workspace).unwrap();
    let mut s_words = vec![0.0; s_full.word_len()];
    let mut s_prev_words = vec![0.0; s_prev.word_len()];
    stoch.write_words(&s_full, &mut s_words).unwrap();
    stoch.write_words(&s_prev, &mut s_prev_words).unwrap();
    assert!(stoch.inspect_words(s_words.len(), |i| s_words[i]).is_ok());

    let s_spec = PipelineSpec::of(&stoch_kernel).unwrap();
    let t0_len = LOCAL + s_spec.at(0).for_prefix(rows).word_len().unwrap();
    let t1_off = header + t0_len;
    let t1_len = LOCAL + s_spec.at(1).for_prefix(rows).word_len().unwrap();
    let mut bad_monotone = s_words.clone();
    bad_monotone[t1_off..t1_off + t1_len]
        .copy_from_slice(&s_prev_words[t1_off..t1_off + t1_len]);
    assert!(
        stoch
            .inspect_words(bad_monotone.len(), |i| bad_monotone[i])
            .is_err(),
        "inspect_words must reject downstream > upstream"
    );
    assert!(
        stoch.restore(&bad_monotone, &mut workspace).is_err(),
        "restore must reject downstream > upstream"
    );
}
