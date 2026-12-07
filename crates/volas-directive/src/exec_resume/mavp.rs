//! Per-period moving-average stages for `mavp`.
//!
//! Live states keep stages selected at or before the cursor. An unseen recursive
//! period starts by replaying its input from the history's start. Before that
//! history is discarded, a checkpoint instead saves enough to start every
//! possible recursion: the kernel words per period and one shared input tail.
//! Before the common seed row, the complete inputs alone are sufficient.
//! Replay from the checkpoint can then admit a period never selected before it.
//!
//! Recursive state: `[rows seen, tail length, tail..., (period, kernel...)...]`.
//! In a boundary before warm-up, the tail contains all complete prices and
//! there are no entries. An empty boundary uses a negative zero tail length
//! to distinguish it from an empty live cursor.
//! A sealed entry's period is negative until selected; live states store only
//! selected periods. Period one reads the input directly. Every other MAMA
//! period has the same recursion and shares one entry.

use crate::exec::arg_usize;
use crate::types::ArgValue;
use volas_compute::decode_state_count;
use volas_compute::missing::is_missing;
use volas_compute::pass::{KernelPass, KernelPoints, States};
use volas_compute::raw::indicators::{self as ind, MaStage};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{reserve_rows, Result};

/// `mavp`'s bound limits and average type, and the facts every path derives from them.
#[derive(Clone)]
pub(super) struct Mavp {
    lo: usize,
    hi: usize,
    matype: usize,
    /// The warm-up: the widest average's lookback.
    lookback: usize,
    storage: Option<AdmittedWorkspace>,
}

const HEADER: usize = 2;

/// Evaluate each selected stage once and release its values before the next.
pub(crate) fn values(ops: &crate::operands::Operands, args: &[ArgValue]) -> Result<Vec<f64>> {
    let real = ops.f64(0, "close")?;
    let periods = ops.f64_required(1)?;
    let mavp = Mavp::new(args).with_storage(ops.frame().storage());
    let mut out = mavp.repeat(f64::NAN, real.len(), "directive output values", 0)?;
    let selected = mavp.selection(&periods, buffer_bytes(&out))?;
    for rows in selected.chunk_by(|left, right| left.0 == right.0) {
        let period = rows[0].0;
        let start = mavp.start(mavp.stage(period));
        let input = &real[start..];
        let frame = ops.frame().with_resident(buffer_bytes(&out) + buffer_bytes(&selected));
        let values = crate::exec::ma_complete(frame, input, period, mavp.matype, ops.origin() + start)?;
        for &(_, row) in rows {
            out[row] = values[row - start];
        }
    }
    Ok(out)
}

/// Decoded and validated recursive `mavp` state layout, shared by admission,
/// live/value retention, and boundary advancement so they cannot drift.
struct RecursiveLayout<'a> {
    seen: usize,
    at: usize,
    stride: usize,
    tail: &'a [f64],
    entries: &'a [f64],
}

#[cfg(test)]
thread_local! {
    pub(crate) static BOUNDARY_ADVANCES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Mavp {
    pub(super) fn new(args: &[ArgValue]) -> Self {
        let (lo, hi, matype) = (arg_usize(args, 0), arg_usize(args, 1), arg_usize(args, 2));
        Self { lo, hi, matype, lookback: ind::generic_ma_lookback(hi, matype), storage: None }
    }

    pub(super) fn with_storage(&self, storage: Option<AdmittedWorkspace>) -> Self {
        Self { storage, ..self.clone() }
    }

    fn alloc<T>(&self, count: usize, role: &'static str, live: u128) -> Result<Vec<T>> {
        match &self.storage {
            Some(storage) => storage.alloc_vec(count, live),
            None => reserve_rows(count, role),
        }
    }

    fn repeat<T: Copy>(&self, value: T, count: usize, role: &'static str, live: u128) -> Result<Vec<T>> {
        let mut values = self.alloc(count, role, live)?;
        values.resize(count, value);
        Ok(values)
    }

    fn reserve(&self, words: &mut Vec<f64>, additional: usize, role: &'static str, live: u128) -> Result<()> {
        match &self.storage {
            Some(storage) => storage.reserve(words, additional, live),
            None => volas_core::reserve_row_storage(words.len().saturating_add(additional), role, |_| words.try_reserve_exact(additional)),
        }
    }

    pub(super) fn recursive(&self) -> bool {
        ind::is_recursive_generic_ma(self.hi, self.matype)
    }

    fn period(&self, request: f64) -> Option<usize> {
        let period = ind::mavp_period(request, self.lo, self.hi)?;
        Some(if self.matype == 7 && period > 1 { self.lo.max(2) } else { period })
    }

    fn stage(&self, period: usize) -> MaStage {
        MaStage::new(period, self.matype).expect("a bound MA type")
    }

    fn own_len(stage: MaStage) -> usize {
        stage.state_len() - stage.carried_inputs()
    }

    fn start(&self, stage: MaStage) -> usize {
        self.lookback - stage.lookback()
    }

    fn selection(&self, periods: &[f64], live: u128) -> Result<Vec<(usize, usize)>> {
        let count = periods.len().saturating_sub(self.lookback);
        let mut selected = self.alloc(count, "mavp stage selection", live)?;
        for (row, &request) in periods.iter().enumerate().skip(self.lookback) {
            if let Some(period) = self.period(request) {
                selected.push((period, row));
            }
        }
        selected.sort_unstable();
        Ok(selected)
    }

    fn header(real: &[f64], end: usize, tail: usize, words: &mut Vec<f64>) {
        words.extend([end as f64, tail as f64]);
        let at = words.len();
        words.resize(at + tail, 0.0);
        let present = real[..end].iter().rev().filter(|x| !is_missing(**x)).take(tail);
        for (slot, &x) in words[at..].iter_mut().rev().zip(present) { *slot = x; }
    }

    fn stage_seen(&self, seen: usize, stage: MaStage) -> usize {
        seen.saturating_sub(self.start(stage)).min(stage.carried_inputs() - 1)
    }

    /// Decode and validate a recursive `mavp` state (`[rows seen, tail length, tail...,
    /// (period, stage_seen, kernel...)...]`). Every path — admission, live/value slicing,
    /// boundary advancement, and warm/live resume — validates through this single owner:
    /// `seen` and `tail_len` are counts, leading warm-up padding in `tail` is zero and
    /// filled inputs are finite, empty entries appear only as an empty live cursor or a
    /// pre-warmup checkpoint, and every entry is a distinct declared period `> 1` in
    /// ascending order whose `stage_seen` agrees with `seen` and whose own words are
    /// admitted by that stage.
    fn recursive_layout<'a>(&self, words: &'a [f64]) -> Option<RecursiveLayout<'a>> {
        let seen = decode_state_count(*words.first()?)?;
        let tail_len = decode_state_count(*words.get(1)?)?;
        let at = HEADER.checked_add(tail_len)?;
        let tail = words.get(HEADER..at)?;
        let leading = tail_len.saturating_sub(seen);
        if !tail[..leading].iter().all(|&x| x == 0.0) || !tail[leading..].iter().all(|x| x.is_finite()) {
            return None;
        }
        let stride = 1 + Self::own_len(self.stage(self.hi));
        let entries_slice = words.get(at..)?;
        let entries = entries_slice.chunks_exact(stride);
        if !entries.remainder().is_empty() || tail_len > self.stage(self.hi).carried_inputs() {
            return None;
        }
        if entries.len() == 0 {
            let empty_ok = tail_len == 0 || (tail_len == seen && seen < self.lookback);
            return empty_ok.then_some(RecursiveLayout {
                seen,
                at,
                stride,
                tail,
                entries: entries_slice,
            });
        }
        let mut last = 1;
        for entry in entries {
            let period = decode_state_count(entry[0].abs())
                .filter(|&p| p > last && self.period(p as f64) == Some(p))?;
            let stage = self.stage(period);
            if entry[1] != self.stage_seen(seen, stage) as f64 || !stage.admits_own(&entry[1..]) {
                return None;
            }
            last = period;
        }
        // stages read ever more inputs as their periods grow: the last reads the most
        (tail_len >= self.stage(last).carried_inputs()).then_some(RecursiveLayout {
            seen,
            at,
            stride,
            tail,
            entries: entries_slice,
        })
    }

    /// Validate that `words` is a full recursive boundary checkpoint covering every
    /// period in [`boundary_periods`](Self::boundary_periods).
    fn boundary_layout<'a>(&self, words: &'a [f64]) -> Option<RecursiveLayout<'a>> {
        let layout = self.recursive_layout(words)?;
        let range = self.boundary_periods();
        let lanes = range.end().checked_sub(*range.start())?.checked_add(1)?;
        let expected_tail = self.stage(*range.end()).carried_inputs();
        let entries = layout.entries.chunks_exact(layout.stride);
        (layout.tail.len() == expected_tail
            && entries.len() == lanes
            && entries.zip(range).all(|(entry, p)| entry[0].abs() == p as f64))
            .then_some(layout)
    }

    /// Upper bound on valid kernel word count for this `mavp` directive.
    pub(super) fn max_state_len(&self) -> usize {
        let entries = self.hi.saturating_sub(self.lo).saturating_add(1);
        if self.recursive() {
            let hi_stage = self.stage(self.hi);
            let stride = 1usize.saturating_add(Self::own_len(hi_stage));
            HEADER
                .saturating_add(hi_stage.carried_inputs())
                .saturating_add(entries.saturating_mul(stride))
        } else {
            let width = MaStage::new(self.hi, self.matype).map_or(0, |s| s.state_len());
            1usize.saturating_add(entries.saturating_mul(width.saturating_add(2)))
        }
    }

    /// Whether `words` are a state of this line: its recursive layout
    /// ([`recursive_layout`](Self::recursive_layout)) or, for a finite average,
    /// `[rows seen, (period, cursor, words...)...]` with distinct declared periods in
    /// ascending order and cursors in `[start(stage), seen]`.
    pub(super) fn admits(&self, words: &[f64]) -> bool {
        if self.recursive() { return self.recursive_layout(words).is_some(); }
        let Some(width) = MaStage::new(self.hi, self.matype).map(|stage| stage.state_len()) else { return false; };
        let Some(&seen_word) = words.first() else { return false; };
        let Some(seen) = decode_state_count(seen_word) else { return false; };
        let entries = words[1..].chunks_exact(width + 2);
        let mut last = 0;
        entries.remainder().is_empty() && entries.into_iter().all(|entry| {
            let period = decode_state_count(entry[0])
                .filter(|&p| p > last && ind::mavp_period(p as f64, self.lo, self.hi) == Some(p));
            period.inspect(|&p| last = p).is_some_and(|p| {
                MaStage::new(p, self.matype).is_some_and(|stage| {
                    let len = stage.state_len();
                    let first = self.start(stage);
                    decode_state_count(entry[1])
                        .is_some_and(|cursor| cursor >= first && cursor <= seen)
                        && stage.admits_state(&entry[2..2 + len])
                        && entry[2 + len..].iter().all(|&w| w == 0.0)
                })
            })
        })
    }

    fn retain(&self, words: &[f64], live: u128, keep: impl Fn(f64) -> bool) -> Result<Option<Vec<f64>>> {
        let layout = continued!(self.recursive_layout(words));
        let entries = layout.entries.chunks_exact(layout.stride).filter(|entry| keep(entry[0]));
        let (count, last) = entries.clone().fold((0usize, None), |(count, _), entry| (count + 1, Some(entry[0].abs() as usize)));
        let tail = last.map_or(0, |period| self.stage(period).carried_inputs());
        let start = continued!(layout.at.checked_sub(tail));
        let input = continued!(words.get(start..layout.at));
        let width = HEADER.saturating_add(tail).saturating_add(count.saturating_mul(layout.stride));
        let mut live = self.alloc(width, "mavp live stages", live + size_of_val(words) as u128)?;
        live.extend([words[0], tail as f64]);
        live.extend_from_slice(input);
        live.extend(entries.flatten().copied());
        Ok(Some(live))
    }

    /// A live cursor is independent of the checkpoint's dormant periods.
    pub(super) fn live(&self, words: &[f64]) -> Result<Option<Vec<f64>>> {
        self.retain(words, 0, |period| period > 0.0)
    }

    /// A value replay only advances stages that it will use. The boundary
    /// keeps its untouched dormant seeds for future replays or compactions.
    fn for_values(&self, words: &[f64], periods: &[f64]) -> Result<Option<Vec<f64>>> {
        let seen = continued!(words.first().and_then(|word| decode_state_count(*word)));
        let requested = self.requested_periods(seen, periods, size_of_val(words) as u128)?;
        self.retain(words, buffer_bytes(&requested), |period| period > 0.0 || requested.binary_search(&(-period as usize)).is_ok())
    }

    fn requested<'a>(&'a self, seen: usize, periods: &'a [f64]) -> impl Iterator<Item = usize> + 'a {
        periods.iter().skip(self.lookback.saturating_sub(seen))
            .filter_map(|&request| self.period(request)).filter(|&p| p > 1)
    }

    fn requested_periods(&self, seen: usize, periods: &[f64], live: u128) -> Result<Vec<usize>> {
        let skip = self.lookback.saturating_sub(seen);
        let mut requested = self.alloc(periods.len().saturating_sub(skip), "mavp requested stages", live)?;
        requested.extend(self.requested(seen, periods));
        requested.sort_unstable();
        requested.dedup();
        Ok(requested)
    }

    /// Whether complete new rows request a stage that the live cursor does not keep.
    pub(super) fn needs_stage(&self, words: &[f64], real: &[f64], periods: &[f64]) -> bool {
        let Some(layout) = self.recursive_layout(words) else { return false; };
        if self.is_warm_checkpoint(words) { return false; }
        real.iter().zip(periods)
            .filter(|(x, period)| x.is_finite() && period.is_finite())
            .skip(self.lookback.saturating_sub(layout.seen))
            .filter_map(|(_, &period)| self.period(period))
            .any(|period| period > 1 && !layout.entries.chunks_exact(layout.stride)
                .any(|entry| entry[0].abs() as usize == period))
    }

    /// Add newly requested stages directly to the admitted wire buffer. Existing
    /// stages are already sorted and retain their cursors.
    pub(super) fn admit(&self, words: &[f64], prior: &[f64], periods: &[f64], origin: usize) -> Result<Option<Vec<f64>>> {
        let layout = continued!(self.recursive_layout(words));
        let seen = layout.seen;
        if prior.len() != seen { return Ok(None); }
        let mut requested = self.requested_periods(seen, periods, size_of_val(words) as u128)?;
        let mut entries = layout.entries.chunks_exact(layout.stride).peekable();
        let mut existing = entries.clone().map(|entry| entry[0].abs() as usize).peekable();
        requested.retain(|period| {
            while existing.peek().is_some_and(|tag| tag < period) { existing.next(); }
            existing.peek() != Some(period)
        });
        let max_period = entries.clone().last().map_or(0, |entry| entry[0].abs() as usize)
            .max(requested.last().copied().unwrap_or(0));
        let tail = if max_period == 0 { 0 } else { self.stage(max_period).carried_inputs() };
        let count = entries.len().saturating_add(requested.len());
        let mut out = self.alloc(HEADER.saturating_add(tail).saturating_add(count.saturating_mul(layout.stride)), "mavp state", size_of_val(words) as u128 + buffer_bytes(&requested))?;
        Self::header(prior, seen, tail, &mut out);
        for period in requested {
            while entries.peek().is_some_and(|entry| (entry[0].abs() as usize) < period) {
                out.extend_from_slice(entries.next().unwrap());
            }
            let stage = self.stage(period);
            let start = self.start(stage);
            let input = prior.get(start..).unwrap_or_default();
            let mut states = States::try_with_workspace(Vec::new(), 0, self.storage.clone())?;
            let values = stage.pass(input, origin + start, &mut states);
            states.take_error()?;
            continued!(values);
            out.push(-(period as f64));
            let len = Self::own_len(stage);
            if let Some(state) = states.after {
                out.extend_from_slice(&state[..len]);
            } else {
                // Before a seed fits, its count and the shared inputs are all it owns.
                out.push(input.len() as f64);
                out.resize(out.len() + len - 1, 0.0);
            }
        }
        out.extend(entries.flatten().copied());
        Ok(Some(out))
    }

    /// The state after every row of `real` (row 0 at absolute position `origin`).
    pub(super) fn state(&self, real: &[f64], periods: &[f64], origin: usize) -> Result<Option<Vec<f64>>> {
        let pass = self.pass(real, periods, origin, &[])?;
        Ok(pass.map(|pass| pass.after))
    }

    pub(super) fn seal(&self, real: &[f64], periods: &[f64]) -> Result<Option<Vec<f64>>> {
        if real.len() < self.lookback {
            return Ok(Some(self.warm_checkpoint(&[], real)?));
        }
        self.advance_boundary(real, periods, None)
    }

    fn warm_checkpoint(&self, history: &[f64], real: &[f64]) -> Result<Vec<f64>> {
        let seen = history.len() + real.len();
        let mut words = self.alloc(HEADER + seen, "mavp checkpoint", size_of_val(history) as u128)?;
        words.extend([seen as f64, Self::warm_tail_word(seen)]);
        words.extend_from_slice(history);
        words.extend_from_slice(real);
        Ok(words)
    }

    fn warm_tail_word(seen: usize) -> f64 {
        if seen == 0 { -0.0 } else { seen as f64 }
    }

    fn is_warm_checkpoint(&self, words: &[f64]) -> bool {
        let [seen, tail, prices @ ..] = words else { return false; };
        prices.len() < self.lookback && *seen == prices.len() as f64
            && tail.to_bits() == Self::warm_tail_word(prices.len()).to_bits()
    }

    pub(super) fn warm_replay_rows(&self, state: &[f64], rows: usize) -> Option<usize> {
        if !self.is_warm_checkpoint(state) { return None; }
        let history = state.len() - HEADER;
        let joined = history.saturating_add(rows);
        (joined >= self.lookback).then_some(joined)
    }

    #[cold]
    #[inline(never)]
    fn resume_warm(
        &self, real: &[f64], periods: &[f64], state: &[f64], from: usize,
        mode: super::prefix::Use, out: &mut Vec<f64>,
    ) -> Result<Option<Vec<f64>>> {
        let layout = continued!(self.recursive_layout(state));
        let history = layout.tail;
        let periods = continued!(periods.get(from..real.len()));
        let real = continued!(real.get(from..));
        let seen = history.len() + real.len();
        self.reserve(out, real.len(), "directive output values", state.len() as u128 * 8)?;
        let resumed = self.with_storage(self.storage.as_ref().map(|storage| storage.with_resident(buffer_bytes(out))));
        if seen < self.lookback {
            let next = match mode {
                super::prefix::Use::Preserve => resumed.warm_checkpoint(history, real)?,
                super::prefix::Use::Values => {
                    let mut words = resumed.alloc(HEADER, "mavp checkpoint", state.len() as u128 * 8)?;
                    words.extend([seen as f64, 0.0]);
                    words
                }
            };
            out.resize(out.len() + real.len(), f64::NAN);
            return Ok(Some(next));
        }
        let mut joined = resumed.alloc(seen, "mavp checkpoint inputs", state.len() as u128 * 8)?;
        joined.extend_from_slice(history);
        joined.extend_from_slice(real);
        // Period requests before the common seed row never select a stage.
        let mut requests = resumed.alloc(seen, "mavp checkpoint periods", state.len() as u128 * 8 + buffer_bytes(&joined))?;
        requests.resize(history.len(), 0.0);
        requests.extend_from_slice(periods);
        let resumed = resumed.with_storage(resumed.storage.as_ref().map(|storage| storage.with_resident(
            state.len() as u128 * 8 + buffer_bytes(&joined) + buffer_bytes(&requests),
        )));
        let pass = continued!(resumed.recursive_pass(&joined, &requests, 0, &[])?);
        let next = match mode {
            super::prefix::Use::Preserve => {
                let live = buffer_bytes(&pass.values) + buffer_bytes(&pass.after) + buffer_bytes(&pass.before) + pass.points.allocated_bytes();
                let boundary = resumed.with_storage(resumed.storage.as_ref().map(|storage| storage.with_resident(live)));
                continued!(boundary.advance_boundary(&joined, &requests, None)?)
            }
            super::prefix::Use::Values => pass.after,
        };
        out.extend_from_slice(&pass.values[history.len()..]);
        Ok(Some(next))
    }

    fn boundary_periods(&self) -> std::ops::RangeInclusive<usize> {
        let lo = self.lo.max(2);
        lo..=if self.matype == 7 { lo } else { self.hi }
    }

    /// Publish one shared input tail and the terminal words for every period.
    /// All recursions first seed at the same complete row. Until then the
    /// shared tail still holds every input the seed bank could need.
    fn advance_boundary(&self, real: &[f64], periods: &[f64], prior: Option<&RecursiveLayout<'_>>) -> Result<Option<Vec<f64>>> {
        let range = self.boundary_periods();
        let lanes = range.end() - range.start() + 1;
        let stage = self.stage(*range.end());
        let tail = stage.carried_inputs();
        let width = Self::own_len(stage) - 1;
        let stride = width + 2;
        let prior_seen = prior.map_or(0, |layout| layout.seen);
        let seen = prior_seen + real.len();
        let history = prior.map_or(&[][..], |layout| layout.tail);
        let old = prior.map_or(&[][..], |layout| layout.entries);
        let mut selected = self.repeat(false, lanes, "mavp boundary", size_of_val(history) as u128 + size_of_val(old) as u128)?;
        for p in self.requested(prior_seen, periods) { selected[p - range.start()] = true; }
        let resident = size_of_val(history) as u128 + size_of_val(old) as u128 + buffer_bytes(&selected);
        let mut kernels = self.repeat(0.0, width.saturating_mul(lanes), "mavp boundary", resident)?;
        let resident = resident + buffer_bytes(&kernels);
        if seen > self.lookback {
            let seeded = prior_seen > self.lookback;
            if seeded {
                for (slot, entry) in kernels.chunks_exact_mut(width).zip(old.chunks_exact(stride)) {
                    slot.copy_from_slice(&entry[2..]);
                }
            }
            let held = if !seeded { prior_seen }
                else if matches!(self.matype, 6 | 7) { tail }
                else { 0 };
            let mut joined;
            let input = if held == 0 { real } else {
                joined = self.alloc(held + real.len(), "mavp checkpoint inputs", resident)?;
                joined.extend_from_slice(&history[history.len() - held..]);
                joined.extend_from_slice(real);
                &joined
            };
            #[cfg(test)]
            BOUNDARY_ADVANCES.set(BOUNDARY_ADVANCES.get() + lanes * real.len());
            continued!(stage.advance_periods(*range.start(), input, seeded.then_some(held), &mut kernels));
        }

        let out_cap = HEADER.saturating_add(tail).saturating_add(stride.saturating_mul(lanes));
        let mut out = self.alloc(out_cap, "mavp boundary", resident)?;
        out.extend([seen as f64, tail as f64]);
        let left = tail.saturating_sub(real.len());
        if prior.is_some() { out.extend_from_slice(&history[tail - left..]); }
        else { out.resize(HEADER + left, 0.0); }
        out.extend_from_slice(&real[real.len().saturating_sub(tail)..]);
        for (i, (p, kernel)) in range.zip(kernels.chunks_exact(width)).enumerate() {
            let active = selected[i] || old.get(i * stride).is_some_and(|&tag| tag > 0.0);
            let stage = self.stage(p);
            let complete = self.stage_seen(seen, stage);
            out.extend([if active { p as f64 } else { -(p as f64) }, complete as f64]);
            out.extend_from_slice(kernel);
        }
        Ok(Some(out))
    }

    /// Boundary replay needs all terminal states, but only requested averages
    /// produce values for the caller (including a parent node in a chain).
    pub(super) fn resume_preserved(&self, real: &[f64], periods: &[f64], state: &[f64], from: usize, out: &mut Vec<f64>) -> Result<Option<Vec<f64>>> {
        if self.is_warm_checkpoint(state) {
            return self.resume_warm(real, periods, state, from, super::prefix::Use::Preserve, out);
        }
        let Some(layout) = self.boundary_layout(state) else {
            return self.recursive_resume(real, periods, state, from, out);
        };
        let real = continued!(real.get(from..));
        let periods = continued!(periods.get(from..from + real.len()));
        let wanted = self.requested_periods(layout.seen, periods, size_of_val(state) as u128 + buffer_bytes(out))?;
        let selected = continued!(self.retain(state, buffer_bytes(&wanted) + buffer_bytes(out), |p| wanted.binary_search(&(p.abs() as usize)).is_ok())?);
        let next = continued!(self.advance_boundary(real, periods, Some(&layout))?);
        continued!(self.recursive_resume(real, periods, &selected, 0, out)?);
        Ok(Some(next))
    }

    pub(super) fn resume_values(&self, real: &[f64], periods: &[f64], state: &[f64], from: usize, out: &mut Vec<f64>) -> Result<Option<Vec<f64>>> {
        if self.is_warm_checkpoint(state) {
            return self.resume_warm(real, periods, state, from, super::prefix::Use::Values, out);
        }
        let selected = continued!(self.for_values(state, continued!(periods.get(from..)))?);
        self.recursive_resume(real, periods, &selected, from, out)
    }

    /// The batch kernel publishes compact snapshots for the requested live stages.
    fn recursive_pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> Result<Option<KernelPass>> {
        let n = real.len();
        let selected = self.selection(periods, size_of_val(marks) as u128)?;
        let live = size_of_val(marks) as u128 + buffer_bytes(&selected);
        let values = self.repeat(f64::NAN, n, "directive output values", live)?;
        let live = live + buffer_bytes(&values);
        let tail = selected.last().filter(|&&(period, _)| period != 1)
            .map_or(0, |&(period, _)| self.stage(period).carried_inputs());
        let head = |end, words: &mut Vec<f64>| Self::header(real, end, tail, words);
        let head_width = HEADER.saturating_add(tail);
        let stages = selected.chunk_by(|left, right| left.0 == right.0);
        let terminal_width = stages.clone().filter(|rows| rows[0].0 != 1).fold(head_width, |words, rows| {
            words.saturating_add(1 + Self::own_len(self.stage(rows[0].0)))
        });
        let mut points = KernelPoints::try_with_workspace(marks.len(), marks.len().saturating_mul(head_width), self.storage.as_ref().map(|storage| storage.with_resident(live)))?;
        for &end in marks { points.try_capture(end, head_width, |words| head(end, words))?; }
        let live = live + points.allocated_bytes();
        let mut after = self.alloc(terminal_width, "mavp terminal state", live)?;
        let mut before = self.alloc(terminal_width, "mavp terminal state", live + buffer_bytes(&after))?;
        head(n, &mut after);
        head(n.saturating_sub(1), &mut before);
        let mut result = KernelPass { values, after, before, points };
        for rows in stages {
            let (period, first) = rows[0];
            if period == 1 {
                for &(_, row) in rows { result.values[row] = real[row] + 0.0; }
                continue;
            }
            let stage = self.stage(period);
            let start = self.start(stage);
            let own = Self::own_len(stage);
            let live = result.points.allocated_bytes() + buffer_bytes(&result.values) + buffer_bytes(&result.after)
                + buffer_bytes(&result.before) + buffer_bytes(&selected) + size_of_val(marks) as u128;
            let mut own_marks = self.alloc(marks.len(), "mavp stage marks", live)?;
            own_marks.extend(marks.iter().filter_map(|&end| end.checked_sub(start).filter(|&end| end > 0)));
            let mut states = States::try_with_workspace(own_marks, marks.len().saturating_mul(stage.state_len()), self.storage.as_ref().map(|storage| storage.with_resident(live)))?;
            let values = stage.pass(real.get(start..).unwrap_or_default(), origin + start, &mut states);
            states.take_error()?;
            let Some(values) = values else { return Ok(None); };
            let push = |end, words: Option<&[f64]>, out: &mut Vec<f64>| -> Option<()> {
                if end > first {
                    let words = words?;
                    out.push(period as f64);
                    out.extend_from_slice(&words[..own]);
                }
                Some(())
            };
            continued!(push(n, states.after.as_deref(), &mut result.after));
            continued!(push(n.saturating_sub(1), states.before.as_deref(), &mut result.before));
            let mut cursor = states.points.cursor();
            let planned = result.points.words_len().saturating_add(result.points.len().saturating_mul(1 + own));
            result.points.try_transform(planned, |end, state, out| {
                out.extend_from_slice(state);
                let words = if end == n { states.after.as_deref() }
                    else if end + 1 == n { states.before.as_deref() }
                    else { end.checked_sub(start).and_then(|k| cursor.seek(k)) };
                push(end, words, out).is_some()
            })?;
            for &(_, row) in rows { result.values[row] = values[row - start]; }
        }
        self.trim_tail(&mut result.after, tail);
        self.trim_tail(&mut result.before, tail);
        let trim_words = result.points.words_len();
        result.points.try_transform(trim_words, |_, state, out| {
            let stride = 1 + Self::own_len(self.stage(self.hi));
            let keep = state[HEADER + tail..].chunks_exact(stride).last()
                .map_or(0, |entry| self.stage(entry[0].abs() as usize).carried_inputs());
            out.extend([state[0], keep as f64]);
            out.extend_from_slice(&state[HEADER + tail - keep..]);
            true
        })?;
        Ok(Some(result))
    }

    fn trim_tail(&self, words: &mut Vec<f64>, old_tail: usize) {
        let stride = 1 + Self::own_len(self.stage(self.hi));
        let keep = words[HEADER + old_tail..].chunks_exact(stride).last()
            .map_or(0, |entry| self.stage(entry[0].abs() as usize).carried_inputs());
        if keep < old_tail {
            words.drain(HEADER..HEADER + (old_tail - keep));
            words[1] = keep as f64;
        }
    }

    // Framing supplies only complete rows to a recursive resume.
    fn recursive_resume(&self, real: &[f64], periods: &[f64], state: &[f64], from: usize, out: &mut Vec<f64>) -> Result<Option<Vec<f64>>> {
        let layout = continued!(self.recursive_layout(state));
        let (at, stride, mut seen) = (layout.at, layout.stride, layout.seen);
        let appended = continued!(real.get(from..));
        let tail_len = layout.tail.len();
        let joined = if tail_len == 0 {
            std::borrow::Cow::Borrowed(appended)
        } else {
            #[cfg(test)]
            volas_numeric::exact::work::count_work(tail_len + appended.len());
            let mut values = self.alloc(tail_len.saturating_add(appended.len()), "mavp checkpoint inputs", size_of_val(state) as u128 + buffer_bytes(out))?;
            values.extend_from_slice(layout.tail);
            values.extend_from_slice(appended);
            std::borrow::Cow::Owned(values)
        };
        let joined_bytes = match &joined { std::borrow::Cow::Owned(values) => buffer_bytes(values), _ => 0 };
        let live = joined_bytes;
        let mut words = self.alloc(state.len(), "mavp stage state", live)?;
        words.extend_from_slice(state);
        let scratch_len = if layout.entries.is_empty() { 0 } else { stride - 1 };
        let requests = continued!(periods.get(from..real.len()));
        if requests.len() > out.capacity() - out.len() {
            self.reserve(out, requests.len(), "directive output values", live + buffer_bytes(&words))?;
        }
        let mut scratch = if scratch_len == 0 { Vec::new() } else {
            self.repeat(0.0, scratch_len, "mavp stage scratch", live + buffer_bytes(&words) + buffer_bytes(out))?
        };
        Ok(append_atomically(out, |out| {
            for (offset, &request) in requests.iter().enumerate() {
                let x = appended[offset];
                let want = (seen >= self.lookback).then(|| self.period(request)).flatten();
                let mut value = if want == Some(1) { x + 0.0 } else { f64::NAN };
                let entries = &mut words[at..];
                let end = offset + 1;
                let tail = &joined[end..end + tail_len];
                let mut found = false;
                for entry in entries.chunks_exact_mut(stride) {
                    let period = decode_state_count(entry[0].abs())?;
                    if period < 2 || period < self.lo || period > self.hi { return None; }
                    let stage = self.stage(period);
                    if seen < self.start(stage) { continue; }
                    let held = tail.len().checked_sub(stage.carried_inputs())?;
                    let v = stage.step_over(&entry[1..], &tail[held..], &mut scratch)?;
                    entry[1..].copy_from_slice(&scratch);
                    if want == Some(period) {
                        value = v;
                        entry[0] = period as f64;
                        found = true;
                    }
                }
                if want.is_some_and(|p| p != 1) && !found { return None; }
                out.push(value);
                seen += 1;
            }
            #[cfg(test)]
            volas_numeric::exact::work::count_work(tail_len);
            words[HEADER..at].copy_from_slice(&joined[appended.len()..]);
            words[0] = seen as f64;
            Some(words)
        }))
    }

    pub(super) fn pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> Result<Option<KernelPass>> {
        if self.recursive() {
            self.recursive_pass(real, periods, origin, marks)
        } else {
            self.finite_pass(real, periods, origin, marks)
        }
    }

    fn finite_pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> Result<Option<KernelPass>> {
        let n = real.len();
        let Some(width) = MaStage::new(self.hi, self.matype).map(|s| s.state_len()) else { return Ok(None); };
        let Some(before_row) = n.checked_sub(1) else { return Ok(None); };
        let mut points = KernelPoints::try_with_workspace(marks.len(), marks.len(), self.storage.clone())?;
        for &end in marks {
            points.try_capture(end, 1, |words| words.push(end as f64))?;
        }
        let selected = self.selection(periods, points.allocated_bytes() + size_of_val(marks) as u128)?;
        let live = size_of_val(marks) as u128 + buffer_bytes(&selected);
        let stages = selected.chunk_by(|left, right| left.0 == right.0);
        let terminal_width = 1usize.saturating_add(stages.clone().count().saturating_mul(width + 2));
        let live = live + points.allocated_bytes();
        let mut after = self.alloc(terminal_width, "mavp terminal state", live)?;
        let mut before = self.alloc(terminal_width, "mavp terminal state", live + buffer_bytes(&after))?;
        after.push(n as f64);
        before.push(before_row as f64);
        let mut result = KernelPass {
            values: self.repeat(f64::NAN, n, "directive output values", live + buffer_bytes(&after) + buffer_bytes(&before))?,
            after,
            before,
            points,
        };
        for rows in stages {
            let period = rows[0].0;
            let Some(stage) = MaStage::new(period, self.matype) else { return Ok(None); };
            let Some(start) = self.lookback.checked_sub(stage.lookback()) else { return Ok(None); };
            let selected_end = |end| {
                rows.partition_point(|&(_, row)| row < end).checked_sub(1).map(|i| rows[i].1 + 1)
            };
            let live = result.points.allocated_bytes() + buffer_bytes(&result.values) + buffer_bytes(&result.after)
                + buffer_bytes(&result.before) + buffer_bytes(&selected) + size_of_val(marks) as u128;
            let mut own_marks = self.alloc(marks.len().saturating_add(2), "mavp stage marks", live)?;
            own_marks.extend(marks.iter().copied().chain([before_row, n])
                .filter_map(selected_end).map(|end| end - start));
            own_marks.dedup();
            let own_words = own_marks.len().saturating_mul(width);
            let mut states = States::try_with_workspace(own_marks, own_words, self.storage.as_ref().map(|storage| storage.with_resident(live)))?;
            let values = real.get(start..).and_then(|slice| stage.pass(slice, origin + start, &mut states));
            states.take_error()?;
            let Some(values) = values else { return Ok(None); };
            let publish = |end, out: &mut Vec<f64>| {
                let Some(end) = selected_end(end) else { return Some(()); };
                let words = if end == n { states.after.as_deref() }
                    else if end + 1 == n { states.before.as_deref() }
                    else { states.points.at(end - start) }?;
                Self::push_finite(out, period, end, width, words);
                Some(())
            };
            if publish(n, &mut result.after).is_none() || publish(before_row, &mut result.before).is_none() { return Ok(None); }
            let planned = result.points.words_len().saturating_add(result.points.len().saturating_mul(width + 2));
            result.points.try_transform(planned, |end, state, out| {
                out.extend_from_slice(state);
                publish(end, out).is_some()
            })?;
            for &(_, row) in rows {
                result.values[row] = values[row - start];
            }
        }
        Ok(Some(result))
    }

    fn push_finite(out: &mut Vec<f64>, period: usize, end: usize, width: usize, words: &[f64]) {
        out.extend([period as f64, end as f64]);
        out.extend_from_slice(words);
        out.resize(out.len() + width - words.len(), 0.0);
    }

    /// Continue from the published stages — of a state of this line ([`admits`](Self::admits)),
    /// declined otherwise. A newly selected finite stage only needs its own window and
    /// guard rows, which are in the continuation's input tail.
    pub(super) fn resume(&self, real: &[f64], periods: &[f64], (origin, first_real): (usize, usize), state: &[f64], from: usize, out: &mut Vec<f64>) -> Result<Option<Vec<f64>>> {
        if self.recursive() {
            return self.recursive_resume(real, periods, state, from, out);
        }
        // Rebase the finite stages' source window once. Their per-row reads now
        // see only genuine inputs, while their carried cursors stay history-relative.
        let (real, periods) = (continued!(real.get(first_real..)), continued!(periods.get(first_real..)));
        let from = continued!(from.checked_sub(first_real));
        let origin = origin + first_real;
        if !self.admits(state) { return Ok(None); }
        let mut seen = state[0] as usize; // admitted: a count
        let width = continued!(MaStage::new(self.hi, self.matype)).state_len();
        let mut next = self.alloc(state.len(), "mavp stage state", buffer_bytes(out))?;
        next.extend_from_slice(state);
        let requests = continued!(periods.get(from..real.len()));
        self.reserve(out, requests.len(), "directive output values", buffer_bytes(&next))?;
        let at = out.len();
        let result = (|| {
            for (row, &requested) in (from..).zip(requests) {
                let want = if seen >= self.lookback { ind::mavp_period(requested, self.lo, self.hi) } else { None };
                let value = if let Some(period) = want {
                    continued!(self.finite_value(real, origin, (row, seen), period, &mut next, (width, buffer_bytes(out)))?)
                } else { f64::NAN };
                out.push(value);
                seen += 1;
            }
            next[0] = seen as f64;
            Ok(Some(next))
        })();
        if !matches!(result, Ok(Some(_))) { out.truncate(at); }
        result
    }

    /// Only the requested stage advances. A dormant finite stage can restart
    /// on its own retained window once catching up would need older rows.
    fn finite_value(&self, real: &[f64], origin: usize, (row, seen): (usize, usize), period: usize, words: &mut Vec<f64>, (width, live): (usize, u128)) -> Result<Option<f64>> {
        let stride = width + 2;
        let before = words[1..].chunks_exact(stride).take_while(|s| s[0] < period as f64).count();
        let at = 1 + before * stride;
        let stage = continued!(MaStage::new(period, self.matype));
        let first = continued!(self.lookback.checked_sub(stage.lookback()));
        let offset = continued!(seen.checked_sub(first));
        let len = stage.state_len();
        let present = words.get(at) == Some(&(period as f64));
        if present {
            let cursor = continued!(decode_state_count(words[at + 1]));
            let gap = continued!(seen.checked_sub(cursor));
            let seed = continued!(cursor.checked_sub(first));
            if gap + seed.min(stage.reach()) <= row {
                let visible = row.saturating_sub(offset);
                let dropped = offset.saturating_sub(row);
                let read = |j: usize| j.checked_sub(dropped).and_then(|i| real.get(visible + i)).copied().unwrap_or(f64::NAN);
                let mut scratch = self.repeat(0.0, len, "mavp stage scratch", live + buffer_bytes(words))?;
                let state = &mut words[at + 2..at + 2 + len];
                let mut value = f64::NAN;
                for i in seed..=offset {
                    value = continued!(stage.step(i, read, state, &mut scratch));
                    state.copy_from_slice(&scratch);
                }
                words[at + 1] = (seen + 1) as f64;
                return Ok(Some(value));
            }
        }
        if !present {
            self.reserve(words, stride, "mavp stage state", live)?;
        }
        let storage = self.storage.as_ref().map(|storage| storage.with_resident(live + buffer_bytes(words)));
        let (value, state) = continued!(restart_finite(stage, real, origin, row, offset, storage)?);
        if present {
            words[at + 1] = (seen + 1) as f64;
            words[at + 2..at + 2 + len].copy_from_slice(&state);
        } else {
            Self::push_finite(words, period, seen + 1, width, &state);
            words[at..].rotate_right(stride);
        }
        Ok(Some(value))
    }
}

#[cold]
#[inline(never)]
fn restart_finite(stage: MaStage, real: &[f64], origin: usize, row: usize, offset: usize, storage: Option<AdmittedWorkspace>) -> Result<Option<(f64, Vec<f64>)>> {
    let start = if offset <= row { row - offset } else { continued!(row.checked_sub(stage.reach())) };
    let input = &real[start..=row];
    if let Some(storage) = &storage {
        storage.check(input.len(), (input.len() as u128 + 2 * stage.state_len() as u128) * 8)?;
    }
    let mut state = States::try_with_workspace(Vec::new(), 0, storage)?;
    let values = stage.pass(input, origin + start, &mut state);
    state.take_error()?;
    Ok(values.and_then(|values| Some((*values.last()?, state.after?))))
}

fn buffer_bytes<T>(values: &Vec<T>) -> u128 {
    values.capacity() as u128 * size_of::<T>() as u128
}

// Each row can decline after earlier rows have appended values. The kernel owns
// that whole append and leaves the caller's prefix bit-for-bit intact on refusal.
fn append_atomically<T>(out: &mut Vec<f64>, append: impl FnOnce(&mut Vec<f64>) -> Option<T>) -> Option<T> {
    let at = out.len();
    let result = append(out);
    if result.is_none() { out.truncate(at); }
    result
}

#[cfg(test)]
#[path = "mavp_work_tests.rs"]
mod work_tests;

#[cfg(test)]
#[path = "mavp_tests.rs"]
mod tests;


#[cfg(test)]
#[path = "mavp_live_replay_tests.rs"]
mod live_replay_cost_tests;
