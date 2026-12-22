//! Volatility warm-up and bound activity words.

use volas_core::budget::{try_alloc_exact_vec, MemoryReservation, OwnerDescriptor};

use crate::buf::{drop_vec, HeldVec};
use super::{IndicatorCursor, Result, VolatilityCodec, Words,
    capacity_error, invalid_state, read_integer, read_u32, write_integer};

pub(super) struct VolatilityActivity {
    seed: Option<HeldVec<[f64; 3]>>,
    live: Option<crate::raw::indicators::VolatilityState>,
    poisoned: bool,
    pub(super) seen: usize,
}

enum VolatilityStep {
    Poisoned { seen: usize, output: Option<f64> },
    Warmup { seen: usize },
    Bound { seen: usize, live: Option<crate::raw::indicators::VolatilityState>, output: f64 },
}

impl VolatilityActivity {
    pub(super) fn collect_owners(&self, out: &mut Vec<OwnerDescriptor>) -> Result<()> {
        if let Some(seed) = &self.seed {
            seed.collect_owner(out)?;
        }
        Ok(())
    }

    pub(super) fn copy_from(&mut self, src: &Self) -> bool {
        let src_slice = src.seed.as_ref().map_or(&[][..], HeldVec::as_slice);
        if src_slice.is_empty() {
            self.seed = None;
        } else {
            return false;
        }
        self.live = src.live;
        self.poisoned = src.poisoned;
        self.seen = src.seen;
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn step_transition(
        codec: VolatilityCodec,
        seen: usize,
        poisoned: bool,
        live: Option<crate::raw::indicators::VolatilityState>,
        values: [f64; 3],
        elapsed: usize,
        prior: &[ [f64; 3] ],
        res: &mut MemoryReservation,
    ) -> Result<VolatilityStep> {
        let minimum = codec.seed_rows();
        let next_seen = seen.saturating_add(1).min(minimum);
        if !codec.is_memoryless_tr() && poisoned {
            return Ok(VolatilityStep::Poisoned {
                seen: next_seen,
                output: (next_seen == minimum).then_some(f64::NAN),
            });
        }
        // Row 0 only supplies `close[0]` to TR[1]; `high[0]` and `low[0]` are never read.
        if seen == 0 {
            if !codec.is_memoryless_tr() && values[2].is_nan() {
                return Ok(VolatilityStep::Poisoned { seen: next_seen, output: None });
            }
            return Ok(VolatilityStep::Warmup { seen: next_seen });
        }
        // Warmup rows 1..period contribute [high, low, close] to TR[1..=period].
        if next_seen < minimum {
            if !codec.is_memoryless_tr() && values.iter().any(|v| v.is_nan()) {
                return Ok(VolatilityStep::Poisoned { seen: next_seen, output: None });
            }
            return Ok(VolatilityStep::Warmup { seen: next_seen });
        }
        // Output row: seed row when `live.is_none()`, bound row when `live.is_some()`.
        let is_seed = live.is_none();
        let row_reads_nan = values[0].is_nan()
            || values[1].is_nan()
            || (codec.reads_current_close(is_seed) && values[2].is_nan());
        if !codec.is_memoryless_tr() && row_reads_nan {
            return Ok(VolatilityStep::Poisoned { seen: next_seen, output: Some(f64::NAN) });
        }
        let carry_nan = !codec.is_memoryless_tr() && values[2].is_nan();
        if let Some(mut state) = live {
            let output = codec.advance_typed(&mut state, values, elapsed)?;
            let keep = !carry_nan && (codec.is_memoryless_tr() || !state.is_poisoned());
            return Ok(VolatilityStep::Bound {
                seen: next_seen,
                live: keep.then_some(state),
                output,
            });
        }
        let seeded = Self::seed(codec, values, prior, res)?;
        let output = seeded.map_or(f64::NAN, |state| codec.project(state, values[2]));
        let live = seeded.filter(|state| !carry_nan && (codec.is_memoryless_tr() || !state.is_poisoned()));
        Ok(VolatilityStep::Bound { seen: next_seen, live, output })
    }

    pub(super) fn admits_width(codec: VolatilityCodec, words: usize) -> bool {
        let Some(payload) = words.checked_sub(3) else { return false; };
        Self::word_len(codec, payload / 3).ok() == Some(words)
    }

    pub(super) fn word_len(codec: VolatilityCodec, rows: usize) -> Result<usize> {
        // The seed stores only the observations before the row that binds it.
        rows.min(codec.seed_rows() - 1).checked_mul(3)
            .and_then(|words| words.max(codec.bound_words()).checked_add(3)).ok_or_else(capacity_error)
    }

    pub(super) fn peak_bytes(codec: VolatilityCodec, rows: usize) -> u128 {
        let seed_rows = codec.seed_rows();
        let seed = rows.min(seed_rows - 1) as u128 * size_of::<[f64; 3]>() as u128;
        if rows >= seed_rows { seed + seed_rows as u128 * size_of::<[f64; 3]>() as u128 }
        else { seed }
    }

    pub(super) fn new(codec: VolatilityCodec, rows: usize, res: &mut MemoryReservation) -> Result<Self> {
        let cap = rows.min(codec.seed_rows() - 1);
        let seed = if cap > 0 { Some(HeldVec::try_alloc(cap, res, "volatility seed")?) } else { None };
        Ok(Self { seed, live: None, poisoned: false, seen: 0 })
    }

    pub(super) fn advance(&mut self, codec: VolatilityCodec, values: [f64; 3], elapsed: usize,
        res: &mut MemoryReservation,
    ) -> Result<Option<f64>> {
        let prior = self.seed.as_ref().map_or(&[][..], HeldVec::as_slice);
        let step = Self::step_transition(
            codec,
            self.seen,
            self.poisoned,
            self.live,
            values,
            elapsed,
            prior,
            res,
        )?;
        match step {
            VolatilityStep::Poisoned { seen, output } => {
                self.poisoned = true;
                self.seed = None;
                self.live = None;
                self.seen = seen;
                Ok(output)
            }
            VolatilityStep::Warmup { seen } => {
                let seed = match &mut self.seed {
                    Some(seed) => seed,
                    None => self.seed.insert(HeldVec::try_alloc(1, res, "volatility seed")?),
                };
                seed.try_push(values, res, "volatility seed")?;
                self.seen = seen;
                Ok(None)
            }
            VolatilityStep::Bound { seen, live, output } => {
                self.seed = None;
                self.seen = seen;
                self.live = live;
                self.poisoned = live.is_none();
                Ok(Some(output))
            }
        }
    }

    fn seed(
        codec: VolatilityCodec, values: [f64; 3], prior: &[[f64; 3]],
        res: &mut MemoryReservation,
    ) -> Result<Option<crate::raw::indicators::VolatilityState>> {
        let rows = codec.seed_rows();
        let capacity = rows.checked_mul(3).ok_or_else(capacity_error)?;
        let mut scratch = try_alloc_exact_vec(capacity, res, "volatility seed")?;
        for (slot, value) in values.into_iter().enumerate() {
            for bar in prior {
                scratch.push(bar[slot]);
            }
            scratch.push(value);
        }
        let slice = scratch.as_slice();
        let bars = std::array::from_fn(|slot| &slice[slot * rows..(slot + 1) * rows]);
        let captured = codec.capture(bars);
        drop_vec(scratch, res);
        Ok(captured)
    }

    pub(super) fn write(&self, codec: VolatilityCodec, words: &mut [f64]) {
        words.fill(0.0);
        words[0] = if self.poisoned { 2.0 } else if self.live.is_some() { 1.0 } else { 0.0 };
        write_integer(self.seen, &mut words[1..3]);
        if let Some(live) = self.live {
            codec.write_bound(live, &mut words[3..3 + codec.bound_words()]).expect("bound activity");
        } else if let Some(seed) = &self.seed {
            for (row, dest) in seed.as_slice().iter().zip(words[3..].chunks_exact_mut(3)) { dest.copy_from_slice(row); }
        }
    }

    fn parse(codec: VolatilityCodec, words: Words<'_>, cursor: IndicatorCursor) -> Option<(usize, u32, Option<crate::raw::indicators::VolatilityState>)> {
        let seen = read_integer(&words.array::<2>(1))?;
        let max_seen = cursor.last_observation.map_or(0, |row| row - cursor.history_start + 1);
        if seen > codec.seed_rows().min(max_seen) || (seen == 0) != cursor.last_observation.is_none() { return None; }
        let payload = words.sub(3, words.len - 3);
        match read_u32(words.get(0)) {
            Some(0) if seen < codec.seed_rows() => {
                let used = 3 * seen;
                // Row 0 only supplies `close[0]` (slot 2); `high[0]` and `low[0]` are unread.
                ((codec.is_memoryless_tr() || (2..used).all(|i| !payload.get(i).is_nan()))
                    && payload.sub(used, payload.len - used).is_zero())
                    .then_some((seen, 0, None))
            }
            Some(1) if seen == codec.seed_rows() => {
                let mut live = [0.0; VolatilityCodec::MAX_BOUND_WORDS];
                let width = codec.bound_words();
                payload.sub(0, width).copy(&mut live[..width]);
                let state = codec.restore_typed(&live[..width])?;
                payload.sub(width, payload.len - width).is_zero().then_some((seen, 1, Some(state)))
            }
            Some(2) if seen > 0 && payload.is_zero() => Some((seen, 2, None)),
            _ => None,
        }
    }

    pub(super) fn inspect(codec: VolatilityCodec, words: Words<'_>, cursor: IndicatorCursor) -> bool {
        Self::parse(codec, words, cursor).is_some()
    }

    pub(super) fn decode(
        codec: VolatilityCodec,
        words: Words<'_>,
        cursor: IndicatorCursor,
        res: &mut MemoryReservation,
    ) -> Result<Self> {
        let (seen, tag, live) = Self::parse(codec, words, cursor).ok_or_else(invalid_state)?;
        let rows = if !codec.channel() && tag == 0 { seen } else { 0 };
        let mut activity = Self::new(codec, rows, res)?;
        activity.seen = seen;
        match tag {
            0 => {
                if let Some(seed) = &mut activity.seed {
                    for row in 0..seen {
                        seed.try_push(words.array::<3>(3 + 3 * row), res, "volatility seed")?;
                    }
                }
            }
            1 => activity.live = live,
            2 => activity.poisoned = true,
            _ => return Err(invalid_state()),
        }
        Ok(activity)
    }
}
