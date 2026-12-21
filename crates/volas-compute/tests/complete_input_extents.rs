//! Public typed extent-validation tests for cumulative volume codecs.
//! Raw OBV/AD slice alignment tests moved to inner unit tests in
//! `src/raw/indicators/complete_input_extents_tests.rs`.

use volas_compute::metadata::CumulativeVolume;
use volas_compute::resume::StepOutcome;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::budget::MemoryBudget;
use volas_core::{Column, Validity, VolasError};
use volas_compute::{Clock, IndicatorOptions};

fn obv_codec() -> IndicatorCodec {
    IndicatorCodec::new(
        IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv),
        IndicatorOptions::default(),
    )
    .unwrap()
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
    let codec = obv_codec();
    let ws_budget = MemoryBudget::tracked();
    let mut workspace = ws_budget.try_reserve(0, "OBV extent test").unwrap();
    let prefix = [Column::f64(REAL[..FROM].to_vec()), Column::f64(VOLUME[..FROM].to_vec())];
    let mut state_with_gap = codec.capture(&[&prefix[0], &prefix[1]], 0, 0..FROM, &mut workspace).unwrap();
    let previous = state_with_gap.cursor();
    assert_eq!(
        codec
            .advance_row(&mut state_with_gap, FROM, &[None, Some(VOLUME[FROM])], Clock::Observations, &mut workspace)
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
                &mut workspace,
            )
            .unwrap(),
        StepOutcome::Value(Some(30.0)),
    );
    drop(state_with_gap);
    drop(workspace);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
}

#[test]
fn typed_observation_rejects_unaligned_extents_before_reading_operands() {
    let codec = obv_codec();
    let ws_budget = MemoryBudget::tracked();
    let mut workspace = ws_budget.try_reserve(0, "OBV extent test").unwrap();
    obv_mismatches(|real, volume| {
        let real = Column::f64(real.to_vec());
        let volume = Column::f64(volume.to_vec());
        let inputs = [&real, &volume];
        let mut budget = volas_core::test_support::ar7_tracked_budget();
        assert!(matches!(codec.column(&inputs, volas_core::PhysicalRow(0), &mut budget), Err(VolasError::Shape(_))));
        assert_eq!(budget.report().reserved_bytes, 0);
        assert!(matches!(codec.capture(&inputs, 0, 0..real.len(), &mut workspace), Err(VolasError::Shape(_))));
        assert!(matches!(
            codec.prepare_capture(volas_compute::CaptureRequest {
                input: volas_compute::IndicatorInput { columns: &inputs, origin: volas_core::PhysicalRow(0) },
                rows: volas_core::PhysicalRow(0)..volas_core::PhysicalRow(real.len()),
                marks: &[volas_core::PhysicalRow(FROM)],
                initial: None,
            }),
            Err(VolasError::Shape(_))
        ));
    });

    let mut state = codec.start(0, &mut workspace).unwrap();
    let mut before = vec![0.0; state.word_len()];
    codec.write_words(&state, &mut before).unwrap();
    let one_na = Column::f64_with(vec![0.0], Validity::missing_prefix(1, 1)).unwrap();
    let one_val = Column::f64(vec![REAL[0]]);
    for col in [&one_na, &one_val] {
        assert!(matches!(
            codec.step(
                &mut state,
                volas_compute::IndicatorInput { columns: &[col], origin: volas_core::PhysicalRow(0) },
                volas_core::PhysicalRow(0),
                &mut workspace,
            ),
            Err(VolasError::Shape(_)),
        ));
        let mut after = vec![42.0; before.len()];
        codec.write_words(&state, &mut after).unwrap();
        assert_eq!(
            after.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            before.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
        );
    }
    drop(state);
    drop(workspace);
    assert_eq!(ws_budget.report().reserved_bytes, 0);
}
