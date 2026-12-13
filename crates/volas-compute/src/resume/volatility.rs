//! Volatility warm-up and bound activity words.

use super::{AdmittedWorkspace, IndicatorCursor, Result, VolatilityCodec, Words,
    capacity_error, invalid_state, read_integer, read_u32, write_integer};

pub(super) struct VolatilityActivity {
    seed: Vec<[f64; 3]>,
    live: Option<crate::raw::indicators::VolatilityState>,
    poisoned: bool,
    pub(super) seen: usize,
}

impl VolatilityActivity {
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

    pub(super) fn new(codec: VolatilityCodec, rows: usize, workspace: &AdmittedWorkspace) -> Result<Self> {
        let seed = workspace.alloc_vec(rows.min(codec.seed_rows() - 1), 0)?;
        Ok(Self { seed, live: None, poisoned: false, seen: 0 })
    }

    pub(super) fn advance(&mut self, codec: VolatilityCodec, values: [f64; 3], elapsed: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<Option<f64>> {
        let minimum = codec.seed_rows();
        let seen = self.seen.saturating_add(1).min(minimum);
        let immediate_nan = values[0].is_nan()
            || values[1].is_nan()
            || (values[2].is_nan() && (!codec.is_atr() || seen < minimum));
        if !codec.is_memoryless_tr() && (self.poisoned || immediate_nan) {
            self.poisoned = true;
            self.seed = Vec::new();
            self.live = None;
            self.seen = seen;
            return Ok((seen == minimum).then_some(f64::NAN));
        }
        let defer_poison = !codec.is_memoryless_tr() && codec.is_atr() && values[2].is_nan();
        if let Some(mut live) = self.live {
            let value = codec.advance_typed(&mut live, values, elapsed)?;
            if defer_poison {
                self.poisoned = true;
                self.live = None;
            } else {
                self.live = Some(live);
            }
            return Ok(Some(value));
        }
        if seen < minimum {
            workspace.reserve(&mut self.seed, 1, 0)?;
            self.seed.push(values);
            self.seen = seen;
            return Ok(None);
        }
        let resident = self.seed.capacity() as u128 * size_of::<[f64; 3]>() as u128;
        let seeded = Self::seed(codec, values, |slot, scratch| {
            scratch.extend(self.seed.iter().map(|bar| bar[slot]));
        }, workspace, resident)?;
        self.seed = Vec::new();
        self.seen = seen;
        let out = seeded.map_or(f64::NAN, |live| codec.project(live, values[2]));
        if defer_poison || seeded.is_none() {
            self.poisoned = true;
            self.live = None;
        } else {
            self.live = seeded;
            self.poisoned = false;
        }
        Ok(Some(out))
    }

    fn seed(
        codec: VolatilityCodec, values: [f64; 3], prior: impl Fn(usize, &mut Vec<f64>),
        workspace: &AdmittedWorkspace, resident: u128,
    ) -> Result<Option<crate::raw::indicators::VolatilityState>> {
        let rows = codec.seed_rows();
        let capacity = rows.checked_mul(3).ok_or_else(capacity_error)?;
        let mut scratch = workspace.alloc_vec(capacity, resident)?;
        for (slot, value) in values.into_iter().enumerate() {
            prior(slot, &mut scratch);
            scratch.push(value);
        }
        let bars = std::array::from_fn(|slot| &scratch[slot * rows..(slot + 1) * rows]);
        Ok(codec.capture(bars))
    }

    pub(super) fn advance_words(codec: VolatilityCodec, current: &[f64], candidate: &mut [f64],
        values: [f64; 3], elapsed: usize, workspace: &AdmittedWorkspace) -> Result<Option<f64>> {
        workspace.check(1, 0)?;
        let minimum = codec.seed_rows();
        let seen = read_integer(&current[1..3]).ok_or_else(invalid_state)?;
        let next_seen = seen.saturating_add(1).min(minimum);
        let immediate_nan = values[0].is_nan()
            || values[1].is_nan()
            || (values[2].is_nan() && (!codec.is_atr() || next_seen < minimum));
        let poisoned = !codec.is_memoryless_tr() && (current[0] == 2.0 || immediate_nan);

        if poisoned {
            candidate.fill(0.0);
            candidate[0] = 2.0;
            write_integer(next_seen, &mut candidate[1..3]);
            return Ok((next_seen == minimum).then_some(f64::NAN));
        }
        let defer_poison = !codec.is_memoryless_tr() && codec.is_atr() && values[2].is_nan();
        if current[0] == 0.0 && next_seen < minimum {
            candidate.fill(0.0);
            candidate[..3 + seen * 3].copy_from_slice(&current[..3 + seen * 3]);
            write_integer(next_seen, &mut candidate[1..3]);
            candidate[3 + seen * 3..3 + next_seen * 3].copy_from_slice(&values);
            return Ok(None);
        }

        let width = codec.bound_words();
        let (live, result) = if current[0] == 1.0 {
            let mut live = codec.restore_typed(&current[3..3 + width]).ok_or_else(invalid_state)?;
            let result = codec.advance_typed(&mut live, values, elapsed)?;
            (Some(live), result)
        } else {
            let live = Self::seed(codec, values, |slot, scratch| {
                scratch.extend(current[3..3 + seen * 3].chunks_exact(3).map(|bar| bar[slot]));
            }, workspace, 0)?;
            (live, live.map_or(f64::NAN, |state| codec.project(state, values[2])))
        };
        let keep_live = if defer_poison { None } else { live };
        // Encode into a fixed local buffer before touching the candidate.
        let mut words = [0.0; VolatilityCodec::MAX_BOUND_WORDS];
        if let Some(live) = keep_live {
            codec.write_bound(live, &mut words[..width])?;
        }
        candidate.fill(0.0);
        candidate[0] = if keep_live.is_some() { 1.0 } else { 2.0 };
        write_integer(next_seen, &mut candidate[1..3]);
        candidate[3..3 + width].copy_from_slice(&words[..width]);
        Ok(Some(result))
    }

    pub(super) fn write(&self, codec: VolatilityCodec, words: &mut [f64]) {
        words.fill(0.0);
        words[0] = if self.poisoned { 2.0 } else if self.live.is_some() { 1.0 } else { 0.0 };
        write_integer(self.seen, &mut words[1..3]);
        if let Some(live) = self.live {
            codec.write_bound(live, &mut words[3..3 + codec.bound_words()]).expect("bound activity");
        } else {
            for (row, dest) in self.seed.iter().zip(words[3..].chunks_exact_mut(3)) { dest.copy_from_slice(row); }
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
                ((codec.is_memoryless_tr() || (0..used).all(|i| !payload.get(i).is_nan()))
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
        workspace: &AdmittedWorkspace,
    ) -> Result<Self> {
        let (seen, tag, live) = Self::parse(codec, words, cursor).ok_or_else(invalid_state)?;
        let rows = if !codec.channel() && tag == 0 { seen } else { 0 };
        let mut activity = Self::new(codec, rows, workspace)?;
        activity.seen = seen;
        match tag {
            0 => activity.seed.extend((0..seen).map(|row| words.array::<3>(3 + 3 * row))),
            1 => activity.live = live,
            2 => activity.poisoned = true,
            _ => return Err(invalid_state()),
        }
        Ok(activity)
    }
}
