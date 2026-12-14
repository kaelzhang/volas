use crate::raw::codec_test_support::{capture_words, resume_batch, resume_one, workspace};
use crate::raw::indicators::test_support::{budget, col, obs_options, values};
use crate::raw::indicators::CumulativeVolume;
use crate::{IndicatorCodec, IndicatorKernel};
use crate::{Clock, IndicatorOptions};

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
fn obv_batch_and_capture_reject_unaligned_inputs() {
    let kernel = IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv);
    obv_mismatches(|real, volume| {
        assert!(crate::indicators::obv(&col(real), &col(volume), obs_options(), &mut budget()).is_err(), "{real:?}, {volume:?}");
        assert!(capture_words(kernel.clone(), &[real, volume], 0).is_err(), "{real:?}, {volume:?}");
    });
    assert!(values(crate::indicators::obv(&col(&[]), &col(&[]), obs_options(), &mut budget()).unwrap()).is_empty());
    assert!(capture_words(kernel, &[&[], &[]], 0).is_ok());
    assert_eq!(values(crate::indicators::obv(&col(&REAL), &col(&VOLUME), obs_options(), &mut budget()).unwrap()), [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
}

#[test]
fn obv_bulk_resume_rejects_unaligned_inputs_before_appending() {
    let kernel = IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv);
    let state = capture_words(kernel.clone(), &[&REAL[..FROM], &VOLUME[..FROM]], 0).unwrap();
    obv_mismatches(|real, volume| {
        assert!(resume_batch(kernel.clone(), &[real, volume], 0, FROM, &state).is_err(), "{real:?}, {volume:?}");
    });
    assert!(resume_batch(kernel.clone(), &[&[], &[]], 0, 1, &state).is_err());
    let (tail, next) = resume_batch(kernel.clone(), &[&REAL, &VOLUME], 0, FROM, &state).unwrap();
    let full = values(crate::indicators::obv(&col(&REAL), &col(&VOLUME), obs_options(), &mut budget()).unwrap());
    assert_eq!(tail, full[FROM..]);
    assert_eq!(next, capture_words(kernel, &[&REAL, &VOLUME], 0).unwrap());
}

#[test]
fn obv_scalar_resume_rejects_unaligned_inputs_before_writing_next() {
    let kernel = IndicatorKernel::CumulativeVolume(CumulativeVolume::Obv);
    let state = capture_words(kernel.clone(), &[&REAL[..FROM], &VOLUME[..FROM]], 0).unwrap();
    let codec = IndicatorCodec::new(kernel.clone(), IndicatorOptions::default()).unwrap();
    let ws = workspace();
    let sentinel = vec![42.0; state.len()];
    obv_mismatches(|real, volume| {
        assert!(resume_one(kernel.clone(), &[real, volume], 0, FROM, &state).is_err(), "{real:?}, {volume:?}");
    });
    let mut next = sentinel.clone();
    assert!(codec.advance_scalar_words(&state, &mut next, 0, &[Some(REAL[0]), Some(VOLUME[0])].iter().map(|v: &Option<f64>| v.map_or(volas_core::Scalar::NA(volas_core::DType::F64), volas_core::Scalar::F64)).collect::<Vec<_>>(), Clock::Observations, &ws).is_err());
    assert_eq!(next, sentinel);

    let (val, next) = resume_one(kernel.clone(), &[&REAL, &VOLUME], 0, FROM, &state).unwrap();
    assert_eq!(val, 30.0);
    assert_eq!(next, capture_words(kernel, &[&REAL[..=FROM], &VOLUME[..=FROM]], 0).unwrap());
}

#[test]
fn ad_rejects_a_longer_dirty_input_in_every_slot() {
    let kernel = IndicatorKernel::CumulativeVolume(CumulativeVolume::Ad);
    let high = REAL.map(|x| x + 1.0);
    let low = REAL.map(|x| x - 1.0);
    let full = [high, low, REAL, VOLUME];
    let state = capture_words(kernel.clone(), &[&high[..FROM], &low[..FROM], &REAL[..FROM], &VOLUME[..FROM]], 0).unwrap();
    for slot in 0..full.len() {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut dirty = full[slot];
            dirty[FROM] = bad;
            let mut inputs = full.each_ref().map(|input| &input[..7]);
            inputs[slot] = &dirty;
            let [h, l, c, v] = inputs;
            assert!(crate::indicators::ad(&col(h), &col(l), &col(c), &col(v), obs_options(), &mut budget()).is_err(), "slot {slot}, value {bad}");
            assert!(capture_words(kernel.clone(), &[h, l, c, v], 0).is_err(), "slot {slot}, value {bad}");
            assert!(resume_batch(kernel.clone(), &[h, l, c, v], 0, FROM, &state).is_err());
            assert!(resume_one(kernel.clone(), &[h, l, c, v], 0, FROM, &state).is_err());
        }
    }
}
