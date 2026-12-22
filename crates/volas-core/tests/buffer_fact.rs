//! Tracked writes preserve facts about untouched cells.
use volas_core::Buffer;

#[test]
fn writes_that_keep_an_old_nan_keep_its_fact() {
    let mut b = Buffer::from_vec(vec![1., f64::NAN, 2.]);
    assert!(b.has_nan());
    b.set(2, 3.);
    assert_eq!(b.known_has_nan(), Some(true));
    b.scatter(&[0, 0], |k| [f64::NAN, 4.][k]);
    assert_eq!(b.known_has_nan(), Some(true));
    b.scatter(&[], |_| unreachable!());
    assert_eq!(b.known_has_nan(), Some(true));
    b.set(1, 5.);
    assert_eq!(b.known_has_nan(), None);
    assert!(!b.has_nan());
}

#[test]
fn untouched_nan_fact_survives_copy_on_write_for_float32() {
    let original = Buffer::from_vec(vec![f32::NAN, 1., -0.]);
    assert!(original.has_nan());
    let mut copy = original.clone();
    copy.scatter(&[1, 1, 2], |k| [f32::NAN, 4., 5.][k]);
    assert_eq!(copy.known_has_nan(), Some(true));
    assert_eq!(original.known_has_nan(), Some(true));
    assert_eq!(original[1], 1.);
    assert_eq!(original[2].to_bits(), (-0f32).to_bits());
    copy.set(0, 6.);
    assert_eq!(copy.known_has_nan(), None);
    assert!(!copy.has_nan());
    assert!(original.has_nan());
}

#[test]
fn bounded_input_fact_follows_tracked_appends_and_copy_on_write() {
    use volas_core::missing::{InputFact::*, INPUT_MAGNITUDE_LIMIT as LIMIT};

    let mut values = Buffer::from_vec(vec![0.0, -0.0, LIMIT, -LIMIT]);
    assert_eq!(values.known_input_fact(), None);
    assert!(!values.has_nonfinite());
    assert_eq!(values.known_input_fact(), Some(Bounded));
    let snapshot = values.clone();
    values.append(&[3.0]);
    assert_eq!(values.known_input_fact(), Some(Bounded));
    values.append(&[LIMIT.next_up()]);
    assert_eq!(values.known_input_fact(), Some(Finite));
    values.append_repeated(f64::NEG_INFINITY, 0);
    assert_eq!(values.known_input_fact(), Some(Finite));
    values.append_repeated(f64::NEG_INFINITY, 1);
    assert_eq!(values.known_input_fact(), Some(NonFinite));
    assert_eq!(values.slice(0, 4).unwrap().known_input_fact(), None);
    values.set(6, 4.0);
    assert_eq!(values.known_input_fact(), None);
    assert_eq!(values.input_fact(), Finite);
    assert_eq!(snapshot.known_input_fact(), Some(Bounded));
    assert_eq!(snapshot.slice(1, 3).unwrap().known_input_fact(), Some(Bounded));

    let mut copy = snapshot.clone();
    copy.scatter(&[0, 0, 1], |k| [f64::INFINITY, 1.0, 2.0][k]);
    assert_eq!(copy.known_input_fact(), Some(Bounded));
    copy.set(0, -LIMIT.next_up());
    assert_eq!(copy.known_input_fact(), Some(Finite));
    copy.tail_mut(0)[0] = 7.0;
    assert_eq!(copy.known_input_fact(), None);
    assert_eq!(copy.input_fact(), Bounded);
    assert_eq!(snapshot[0].to_bits(), 0.0f64.to_bits());
}

#[test]
fn magnitude_scan_keeps_looking_for_nonfinite_values_after_a_wide_value() {
    use volas_core::missing::{input_fact, InputFact::*, INPUT_MAGNITUDE_LIMIT as LIMIT};

    for len in 1..=70 {
        let mut values = vec![LIMIT; len];
        assert_eq!(input_fact(&values), Bounded);
        for i in 0..len {
            values[i] = -LIMIT.next_up();
            assert_eq!(input_fact(&values), Finite, "len {len}, lane {i}");
            values[len - 1] = f64::NAN;
            assert_eq!(input_fact(&values), NonFinite, "len {len}, lane {i}");
            values[i] = LIMIT;
            values[len - 1] = LIMIT;
        }
    }
    assert_eq!(Buffer::from_vec(vec![f32::MAX; 70]).input_fact(), Bounded);
}
#[test]
fn interrupted_scatter_never_keeps_stale_input_facts() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use volas_core::Buffer;

    for out_of_bounds in [false, true] {
        let mut values = Buffer::from_vec(vec![1., 2., 3.]);
        assert!(!values.has_nonfinite());
        assert_eq!(values.known_has_nan(), Some(false));
        let positions = [0, 1, if out_of_bounds { 3 } else { 2 }];
        assert!(catch_unwind(AssertUnwindSafe(|| {
            values.scatter(&positions, |i| match i {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 if out_of_bounds => 0.,
                _ => panic!("value supplier failed"),
            });
        })).is_err());
        assert!(values[0].is_nan());
        assert_eq!(values[1], f64::INFINITY);
        assert!(values.has_nonfinite());
        assert!(values.has_nan());
    }
}

#[test]
fn frame_growth_from_immutable_range_tracks_appended_nan() {
    use std::sync::Arc;
    use volas_core::{Buffer, Column, DataFrame};

    let owner = Arc::new(vec![0., 1., 2.]);
    let ptr = std::ptr::NonNull::new(owner[1..3].as_ptr() as *mut f64).unwrap();
    let keepalive = volas_core::budget::KeepAlive::try_new(
        owner.clone(),
        volas_core::MemoryHold::empty(),
        volas_core::budget::LeaseBag::empty(),
        "test foreign",
    )
    .unwrap();
    // SAFETY: `keepalive` owns `owner` and keeps elements `[1..3]` alive and immutable.
    let values = unsafe { Buffer::try_from_foreign_excluded(ptr, 2, keepalive).unwrap() };
    let mut frame = DataFrame::new(vec!["x".into()], vec![Column::from_f64_buffer(values, volas_core::Validity::dense()).unwrap()], None).unwrap();
    let src = DataFrame::new(vec!["x".into()], vec![Column::f64(vec![f64::NAN])], None).unwrap();
    assert_eq!(frame.columns()[0].known_has_nan(), None);
    frame.append_in_window_funded(&src, 0, 0, &volas_core::MemoryBudget::tracked()).unwrap();
    assert_eq!(frame.columns()[0].known_has_nan(), Some(true));
    assert_eq!(frame.columns()[0].known_has_nonfinite(), Some(true));
    assert_eq!(owner.as_slice(), &[0., 1., 2.]);
}
