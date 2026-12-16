//! Public typed extent-validation tests for cumulative volume codecs.
//! Raw OBV/AD slice alignment tests moved to inner unit tests in
//! `src/raw/indicators/complete_input_extents_tests.rs`.

use volas_compute::metadata::CumulativeVolume;
use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, MaterializationPlan, MemoryBudget, VolasError};
use volas_compute::{Clock, IndicatorOptions};

fn obv_codec() -> (IndicatorCodec, AdmittedWorkspace) {
    let codec = IndicatorCodec::new(
        IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv),
        IndicatorOptions::default(),
    )
    .unwrap();
    let mut plan = MaterializationPlan::new("OBV extent test", REAL.len());
    let scratch = plan.push_workspace(0, codec.peak_state_bytes().unwrap());
    let mut budget = MemoryBudget::host_default();
    let mut _s = budget.scope();
    let mut admitted = plan.admit(&mut _s).unwrap();
    let workspace = admitted.workspace(scratch).unwrap();
    admitted.finish(); _s.commit();
    (codec, workspace)
}

const REAL: [f64; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
const VOLUME: [f64; 8] = [10.0; 8];
const FROM: usize = 2;

fn obv_mismatches(mut check: impl FnMut(&[f64], &[f64])) {
    for value in [3.0, f64::NAN, f64::INFINITY] {
        let mut real = REAL;
        real[FROM] = value;
        check(&real, &VOLUME[..7]);

        let mut volume = VOLUME;
        volume[FROM] = value;
        check(&REAL[..7], &volume);
    }
    check(&REAL, &[]);
    check(&[], &VOLUME);
}

#[test]
fn obv_typed_gap_preserves_last_observation() {
    let (codec, workspace) = obv_codec();
    let prefix = [Column::f64(REAL[..FROM].to_vec()), Column::f64(VOLUME[..FROM].to_vec())];
    let mut state_with_gap = codec.capture(&[&prefix[0], &prefix[1]], 0, 0..FROM, &workspace).unwrap();
    let previous = state_with_gap.cursor();
    assert_eq!(
        codec
            .advance_row(&mut state_with_gap, FROM, &[None, Some(VOLUME[FROM])], Clock::Observations, &workspace)
            .unwrap(),
        StepOutcome::Value(None),
    );
    assert_eq!(state_with_gap.cursor().last_observation, previous.last_observation);
    assert_eq!(
        codec
            .advance_row(
                &mut state_with_gap,
                FROM + 1,
                &[Some(REAL[FROM]), Some(VOLUME[FROM])],
                Clock::Observations,
                &workspace,
            )
            .unwrap(),
        StepOutcome::Value(Some(30.0)),
    );
}

#[test]
fn typed_observation_rejects_unaligned_extents_before_reading_operands() {
    let (codec, workspace) = obv_codec();
    obv_mismatches(|real, volume| {
        let real = Column::f64(real.to_vec());
        let volume = Column::f64(volume.to_vec());
        let inputs = [&real, &volume];
        let mut budget = MemoryBudget::host_default();
        assert!(matches!(codec.column(&inputs, 0, &mut budget), Err(VolasError::Shape(_))));
        assert_eq!(budget.committed(), 0);
        assert!(matches!(codec.capture(&inputs, 0, 0..real.len(), &workspace), Err(VolasError::Shape(_))));
        assert!(matches!(codec.capture_pass(&inputs, 0, 0..real.len(), &[FROM], &workspace), Err(VolasError::Shape(_))));
    });

    let state = codec.start(0, &workspace).unwrap();
    let mut words = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut words).unwrap();
    let mut candidate = vec![42.0; words.len()];
    for operands in [&[None][..], &[Some(REAL[0])][..]] {
        assert!(matches!(
            codec.advance_scalar_words(&words, &mut candidate, 0, &(operands).iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &workspace),
            Err(VolasError::Shape(_)),
        ));
        assert!(candidate.iter().all(|&word| word == 42.0));
    }
}
