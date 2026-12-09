use volas_compute::raw::indicators as ind;
use volas_compute::{IndicatorCodec, IndicatorKernel};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Clock, Column, IndicatorOptions, MaterializationPlan, MemoryBudget, VolasError};

fn obv_codec() -> (IndicatorCodec, AdmittedWorkspace) {
    let codec = IndicatorCodec::new(IndicatorKernel::CumulativeVolume(ind::CumulativeVolume::Obv),
        IndicatorOptions::default()).unwrap();
    let mut plan = MaterializationPlan::new("OBV extent test", REAL.len());
    let scratch = plan.push_workspace(0, codec.peak_state_bytes().unwrap());
    let mut budget = MemoryBudget::host_default();
    let mut admitted = plan.admit(&mut budget).unwrap();
    let workspace = admitted.workspace(scratch).unwrap();
    admitted.finish();
    (codec, workspace)
}

const REAL: [f64; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
const VOLUME: [f64; 8] = [10.0; 8];
const FROM: usize = 2;
const PREFIX: [f64; 2] = [-0.0, 42.0];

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
fn obv_batch_and_capture_reject_unaligned_inputs() {
    obv_mismatches(|real, volume| {
        assert!(ind::obv(real, volume).is_empty(), "{real:?}, {volume:?}");
        assert!(ind::obv_final_state(real, volume).is_none(), "{real:?}, {volume:?}");
    });
    assert!(ind::obv(&[], &[]).is_empty());
    assert!(ind::obv_final_state(&[], &[]).is_none());
    assert_eq!(ind::obv(&REAL, &VOLUME), [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
}

#[test]
fn obv_bulk_resume_rejects_unaligned_inputs_before_appending() {
    let state = ind::obv_final_state(&REAL[..FROM], &VOLUME[..FROM]).unwrap();
    obv_mismatches(|real, volume| {
        let mut out = PREFIX.to_vec();
        assert!(ind::obv_resume(real, volume, FROM, state.as_slice().try_into().unwrap(), &mut out).is_none(), "{real:?}, {volume:?}");
        assert_eq!(out, PREFIX);
        assert_eq!(out[0].to_bits(), PREFIX[0].to_bits());
    });
    let mut out = PREFIX.to_vec();
    assert!(ind::obv_resume(&[], &[], 0, state.as_slice().try_into().unwrap(), &mut out).is_none());
    assert_eq!(out, PREFIX);
    let next = ind::obv_resume(&REAL, &VOLUME, FROM, state.as_slice().try_into().unwrap(), &mut out).unwrap();
    assert_eq!(&out[2..], &ind::obv(&REAL, &VOLUME)[FROM..]);
    assert_eq!(Some(next), ind::obv_final_state(&REAL, &VOLUME));
}

#[test]
fn obv_scalar_resume_rejects_unaligned_inputs_before_writing_next() {
    let state = ind::obv_final_state(&REAL[..FROM], &VOLUME[..FROM]).unwrap();
    let sentinel = vec![42.0; state.len()];
    obv_mismatches(|real, volume| {
        let mut next = sentinel.clone();
        assert!(ind::obv_resume_one(real, volume, FROM, &state, &mut next).is_none(), "{real:?}, {volume:?}");
        assert_eq!(next, sentinel);
    });
    let mut next = sentinel.clone();
    assert!(ind::obv_resume_one(&[], &[], 0, &state, &mut next).is_none());
    assert_eq!(next, sentinel);

    let (codec, workspace) = obv_codec();
    let prefix = [Column::f64(REAL[..FROM].to_vec()), Column::f64(VOLUME[..FROM].to_vec())];
    let mut state_with_gap = codec.capture(&[&prefix[0], &prefix[1]], 0, 0..FROM, &workspace).unwrap();
    let previous = state_with_gap.cursor();
    assert_eq!(codec.advance_row(&mut state_with_gap, FROM, &[None, Some(VOLUME[FROM])],
        Clock::Observations, &workspace).unwrap(), None);
    assert_eq!(state_with_gap.cursor().last_observation, previous.last_observation);
    assert_eq!(codec.advance_row(&mut state_with_gap, FROM + 1, &[Some(REAL[FROM]), Some(VOLUME[FROM])],
        Clock::Observations, &workspace).unwrap(), Some(30.0));

    assert_eq!(ind::obv_resume_one(&REAL, &VOLUME, FROM, &state, &mut next), Some(30.0));
    assert_eq!(Some(next), ind::obv_final_state(&REAL[..=FROM], &VOLUME[..=FROM]));
}

#[test]
fn ad_rejects_a_longer_dirty_input_in_every_slot() {
    let high = REAL.map(|x| x + 1.0);
    let low = REAL.map(|x| x - 1.0);
    let full = [high, low, REAL, VOLUME];
    let state = ind::ad_final_state(&high[..FROM], &low[..FROM], &REAL[..FROM], &VOLUME[..FROM]).unwrap();
    for slot in 0..full.len() {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut dirty = full[slot];
            dirty[FROM] = bad;
            let mut inputs = full.each_ref().map(|input| &input[..7]);
            inputs[slot] = &dirty;
            let [h, l, c, v] = inputs;
            assert!(ind::ad(h, l, c, v).is_empty(), "slot {slot}, value {bad}");
            assert!(ind::ad_final_state(h, l, c, v).is_none(), "slot {slot}, value {bad}");
            let mut out = PREFIX.to_vec();
            assert!(ind::ad_resume(h, l, c, v, FROM, state.as_slice().try_into().unwrap(), &mut out).is_none());
            assert_eq!(out, PREFIX);
            let mut next = vec![42.0; state.len()];
            assert!(ind::ad_resume_one(h, l, c, v, FROM, &state, &mut next).is_none());
            assert!(next.iter().all(|&word| word == 42.0));
        }
    }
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
        assert!(matches!(codec.advance_words(&words, &mut candidate, 0, operands,
            Clock::Observations, &workspace), Err(VolasError::Shape(_))));
        assert!(candidate.iter().all(|&word| word == 42.0));
    }
}
