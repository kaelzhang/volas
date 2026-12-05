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
