use volas_compute::pass::States;
use volas_compute::raw::indicators::{VolatilityCodec, VolatilityState};

fn seeded_range() -> VolatilityState {
    // A single price move seeds period-one ATR at four.
    let prices = [4.0, 8.0];
    VolatilityCodec::atr(1).capture([&prices; 3]).unwrap()
}

#[test]
#[should_panic(expected = "the codec owns the observer")]
fn a_width_codec_rejects_range_activity_during_a_scalar_step() {
    let mut live = seeded_range();
    VolatilityCodec::width(1, 1, 1.0).advance(&mut live, [12.0; 3]);
}

#[test]
#[should_panic(expected = "the codec owns the observer")]
fn a_width_codec_rejects_range_activity_during_a_block_step() {
    let mut live = seeded_range();
    VolatilityCodec::width(1, 1, 1.0).advance_block(&mut live, [&[12.0]; 3], &mut [0.0]);
}

#[test]
fn natr_projects_identically_when_capturing_a_seed_checkpoint() {
    // The first two true ranges seed Wilder at 6. Two more ranges of 8
    // advance it to 7 and 7.5 before division by their respective closes.
    let close = [4.0, 8.0, 16.0, 8.0, 16.0];
    let bars = [&close[..]; 3];
    let codec = VolatilityCodec::natr(2);
    let mut states = States::with_marks(vec![3]);
    for values in [
        codec.pass(bars, false, &mut ()),
        codec.pass(bars, true, &mut ()),
        codec.pass(bars, false, &mut states),
    ] {
        assert!(values[..2].iter().all(|value| value.is_nan()));
        assert_eq!(values[2..], [37.5, 87.5, 46.875]);
    }

    let seed = states.points.at(3).unwrap();
    let mut activity = codec.restore_bound(seed).unwrap();
    assert_eq!(codec.advance(&mut activity, [8.0; 3]), 87.5);
    let mut before_last = codec.restore_bound(states.before.as_deref().unwrap()).unwrap();
    assert_eq!(codec.advance(&mut before_last, [16.0; 3]), 46.875);
    let mut last = codec.restore_bound(states.after.as_deref().unwrap()).unwrap();
    assert_eq!(codec.advance(&mut last, [16.0; 3]), 23.4375);
}
