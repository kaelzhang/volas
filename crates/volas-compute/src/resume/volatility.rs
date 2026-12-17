//! Volatility warm-up and bound activity words.

use super::{AdmittedWorkspace, IndicatorCursor, Result, VolatilityCodec, Words,
    capacity_error, invalid_state, read_integer, read_u32, write_integer};

pub(super) struct VolatilityActivity {
    seed: Vec<[f64; 3]>,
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
    pub(super) fn copy_from(&mut self, src: &Self) -> bool {
        if self.seed.capacity() < src.seed.len() {
            return false;
        }
        self.seed.clear();
        self.seed.extend_from_slice(&src.seed);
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
        prior: impl Fn(usize, &mut Vec<f64>),
        workspace: &AdmittedWorkspace,
        resident: u128,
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
        let seeded = Self::seed(codec, values, prior, workspace, resident)?;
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

    pub(super) fn new(codec: VolatilityCodec, rows: usize, workspace: &AdmittedWorkspace) -> Result<Self> {
        let seed = workspace.alloc_vec(rows.min(codec.seed_rows() - 1), 0)?;
        Ok(Self { seed, live: None, poisoned: false, seen: 0 })
    }

    pub(super) fn advance(&mut self, codec: VolatilityCodec, values: [f64; 3], elapsed: usize,
        workspace: &AdmittedWorkspace,
    ) -> Result<Option<f64>> {
        let resident = self.seed.capacity() as u128 * size_of::<[f64; 3]>() as u128;
        let step = Self::step_transition(
            codec,
            self.seen,
            self.poisoned,
            self.live,
            values,
            elapsed,
            |slot, scratch| scratch.extend(self.seed.iter().map(|bar| bar[slot])),
            workspace,
            resident,
        )?;
        match step {
            VolatilityStep::Poisoned { seen, output } => {
                self.poisoned = true;
                self.seed = Vec::new();
                self.live = None;
                self.seen = seen;
                Ok(output)
            }
            VolatilityStep::Warmup { seen } => {
                let old = if self.seed.len() == self.seed.capacity() { resident } else { 0 };
                crate::admission::reserve_vec(&mut self.seed, 1, old, workspace)?;
                self.seed.push(values);
                self.seen = seen;
                Ok(None)
            }
            VolatilityStep::Bound { seen, live, output } => {
                self.seed = Vec::new();
                self.seen = seen;
                self.live = live;
                self.poisoned = live.is_none();
                Ok(Some(output))
            }
        }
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
        let seen = read_integer(&current[1..3]).ok_or_else(invalid_state)?;
        let width = codec.bound_words();
        let live = if current[0] == 1.0 {
            Some(codec.restore_typed(&current[3..3 + width]).ok_or_else(invalid_state)?)
        } else {
            None
        };
        let step = Self::step_transition(
            codec,
            seen,
            current[0] == 2.0,
            live,
            values,
            elapsed,
            |slot, scratch| {
                scratch.extend(current[3..3 + seen * 3].chunks_exact(3).map(|bar| bar[slot]));
            },
            workspace,
            0,
        )?;
        match step {
            VolatilityStep::Poisoned { seen: next_seen, output } => {
                candidate.fill(0.0);
                candidate[0] = 2.0;
                write_integer(next_seen, &mut candidate[1..3]);
                Ok(output)
            }
            VolatilityStep::Warmup { seen: next_seen } => {
                candidate.fill(0.0);
                candidate[..3 + seen * 3].copy_from_slice(&current[..3 + seen * 3]);
                write_integer(next_seen, &mut candidate[1..3]);
                candidate[3 + seen * 3..3 + next_seen * 3].copy_from_slice(&values);
                Ok(None)
            }
            VolatilityStep::Bound { seen: next_seen, live: keep_live, output } => {
                // Encode into a fixed local buffer before touching the candidate.
                let mut words = [0.0; VolatilityCodec::MAX_BOUND_WORDS];
                if let Some(live) = keep_live {
                    codec.write_bound(live, &mut words[..width])?;
                }
                candidate.fill(0.0);
                candidate[0] = if keep_live.is_some() { 1.0 } else { 2.0 };
                write_integer(next_seen, &mut candidate[1..3]);
                candidate[3..3 + width].copy_from_slice(&words[..width]);
                Ok(Some(output))
            }
        }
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
