use volas_compute::indicators as ind;
use volas_compute::missing::{Input, on_complete_rows, state_on_complete_rows, step_on_complete_rows};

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
        assert!(ind::obv_resume(real, volume, FROM, &state, &mut out).is_none(), "{real:?}, {volume:?}");
        assert_eq!(out, PREFIX);
        assert_eq!(out[0].to_bits(), PREFIX[0].to_bits());
    });
    let mut out = PREFIX.to_vec();
    assert!(ind::obv_resume(&[], &[], 0, &state, &mut out).is_none());
    assert_eq!(out, PREFIX);
    let next = ind::obv_resume(&REAL, &VOLUME, FROM, &state, &mut out).unwrap();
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

    let mut dirty = REAL;
    dirty[FROM] = f64::NAN;
    assert!(ind::obv_resume_one(&dirty, &VOLUME, FROM, &state, &mut next).unwrap().is_nan());
    assert_eq!(next, state);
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
            assert!(ind::ad_resume(h, l, c, v, FROM, &state, &mut out).is_none());
            assert_eq!(out, PREFIX);
            let mut next = vec![42.0; state.len()];
            assert!(ind::ad_resume_one(h, l, c, v, FROM, &state, &mut next).is_none());
            assert!(next.iter().all(|&word| word == 42.0));
        }
    }
}

#[test]
fn complete_row_combinators_reject_unaligned_inputs_before_calling_their_closures() {
    obv_mismatches(|real, volume| {
        let pair: (Vec<f64>, Vec<f64>) = on_complete_rows(&[Input::new(real), Input::new(volume)], |_| {
            panic!("batch must decline unequal extents")
        });
        assert!(pair.0.is_empty() && pair.1.is_empty());
        let state: Option<Vec<f64>> = state_on_complete_rows(&[real, volume], |_| {
            panic!("capture must decline unequal extents")
        });
        assert!(state.is_none());
        let step = step_on_complete_rows::<f64>(
            &[real, volume], FROM,
            || panic!("missing row must decline unequal extents"),
            |_, _| panic!("complete row must decline unequal extents"),
        );
        assert!(step.is_none());
    });
}
