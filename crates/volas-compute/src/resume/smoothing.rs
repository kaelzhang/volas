//! A single smoothing stage shares its last observation with the outer cursor.

use super::{
    Clock, IndicatorCursor, IndicatorOptions, NanPolicy, Result, SCHEMA, SmoothingCodec, Stage,
    Words, invalid_state, read_u32, write_optional_row,
};

const HEADER: usize = 10;
pub(super) const WORDS: usize = HEADER + Stage::WORDS - 4;

fn binding(codec: SmoothingCodec, options: IndicatorOptions) -> (u32, u64) {
    let (rule, period) = codec.parameters();
    let nan = match options.nan_policy {
        NanPolicy::Propagate => 0,
        NanPolicy::Omit => 1,
        NanPolicy::Raise => 2,
    };
    let clocks = u64::from(options.recursive_clock == Clock::Positions)
        + 2 * u64::from(options.window_clock == Clock::Positions);
    let config = u64::from(rule) * 12 + nan * 4 + clocks;
    let period = period as u64;
    // Thirty-two period bits, six configuration bits and two activity bits
    // fit in one exactly representable f64 integer.
    (period as u32, ((config << 32) | (period >> 32)) << 2)
}

pub(super) fn read(codec: SmoothingCodec, options: IndicatorOptions, words: Words<'_>)
    -> Result<(IndicatorCursor, Stage)>
{
    let (period_low, bound) = binding(codec, options);
    if words.len != WORDS || words.get(0).to_bits() != SCHEMA.to_bits()
        || read_u32(words.get(1)) != Some(period_low)
    {
        return Err(invalid_state());
    }
    let encoded = words.get(2);
    let code = encoded as u64;
    if (code as f64).to_bits() != encoded.to_bits() {
        return Err(invalid_state());
    }
    let tag = code.checked_sub(bound)
        .filter(|&tag| tag < 3)
        .ok_or_else(invalid_state)?;
    let cursor = IndicatorCursor::read(&words.array::<7>(3)).ok_or_else(invalid_state)?;
    let mut stage = [0.0; Stage::WORDS];
    stage[0] = tag as f64;
    write_optional_row(cursor.last_observation, &mut stage[1..4]);
    stage[4..].copy_from_slice(&words.array::<{ Stage::WORDS - 4 }>(HEADER));
    let stage = Stage::read(codec, &stage, &cursor.range(), false).ok_or_else(invalid_state)?;
    Ok((cursor, stage))
}

pub(super) fn write(codec: SmoothingCodec, options: IndicatorOptions, cursor: IndicatorCursor,
    stage: &Stage, words: &mut [f64])
{
    debug_assert_eq!(stage.last_observation(), cursor.last_observation);
    let mut payload = [0.0; Stage::WORDS];
    stage.write(&mut payload);
    let (period_low, bound) = binding(codec, options);
    words[0] = SCHEMA;
    words[1] = f64::from(period_low);
    words[2] = bound as f64 + payload[0];
    cursor.write(&mut words[3..HEADER]);
    words[HEADER..].copy_from_slice(&payload[4..]);
}
