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

use std::collections::BTreeMap;
use crate::exec::arg_usize;
use crate::types::ArgValue;
use volas_compute::decode_state_count;
use volas_compute::missing::is_missing;
use volas_compute::pass::{KernelPass, KernelPoints, States};
use volas_compute::raw::indicators::{self as ind, MaStage};

/// `mavp`'s bound limits and average type, and the facts every path derives from them.
#[derive(Clone, Copy)]
pub(super) struct Mavp {
    lo: usize,
    hi: usize,
    matype: usize,
    /// The warm-up: the widest average's lookback.
    lookback: usize,
}

const HEADER: usize = 2;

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
        Self { lo, hi, matype, lookback: ind::generic_ma_lookback(hi, matype) }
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

    fn selection(&self, periods: &[f64]) -> BTreeMap<usize, Vec<usize>> {
        let mut selected = BTreeMap::<usize, Vec<usize>>::new();
        for (row, &request) in periods.iter().enumerate().skip(self.lookback) {
            if let Some(period) = self.period(request) {
                selected.entry(period).or_default().push(row);
            }
        }
        selected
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

    fn retain(&self, words: &[f64], keep: impl Fn(f64) -> bool) -> Option<Vec<f64>> {
        let layout = self.recursive_layout(words)?;
        let entries = layout.entries.chunks_exact(layout.stride).filter(|entry| keep(entry[0]));
        let tail = entries.clone().last().map_or(0, |entry| self.stage(entry[0].abs() as usize).carried_inputs());
        let mut live = vec![words[0], tail as f64];
        live.extend_from_slice(words.get(layout.at.checked_sub(tail)?..layout.at)?);
        live.extend(entries.flatten().copied());
        Some(live)
    }

    /// A live cursor is independent of the checkpoint's dormant periods.
    pub(super) fn live(&self, words: &[f64]) -> Option<Vec<f64>> {
        self.retain(words, |period| period > 0.0)
    }

    /// A value replay only advances stages that it will use. The boundary
    /// keeps its untouched dormant seeds for future replays or compactions.
    fn for_values(&self, words: &[f64], periods: &[f64]) -> Option<Vec<f64>> {
        let seen = decode_state_count(*words.first()?)?;
        let requested: std::collections::BTreeSet<_> = self.requested(seen, periods).collect();
        self.retain(words, |period| period > 0.0 || requested.contains(&(-period as usize)))
    }

    fn requested<'a>(&'a self, seen: usize, periods: &'a [f64]) -> impl Iterator<Item = usize> + 'a {
        periods.iter().skip(self.lookback.saturating_sub(seen))
            .filter_map(|&request| self.period(request)).filter(|&p| p > 1)
    }

    /// Add the newly requested stages from the complete input prefix. Stages
    /// already present keep their cursor and do not reprocess the prefix.
    pub(super) fn admit(&self, words: &[f64], prior: &[f64], periods: &[f64], origin: usize) -> Option<Vec<f64>> {
        use std::collections::btree_map::Entry;
        let layout = self.recursive_layout(words)?;
        let seen = layout.seen;
        if prior.len() != seen { return None; }
        // the layout checked every period: each a declared stage, at most `hi`
        let mut existing: BTreeMap<_, _> = layout.entries.chunks_exact(layout.stride)
            .map(|entry| (entry[0].abs() as usize, std::borrow::Cow::Borrowed(entry))).collect();
        for period in self.requested(seen, periods) {
            let Entry::Vacant(entry) = existing.entry(period) else { continue; };
            let stage = self.stage(period);
            let start = self.start(stage);
            let input = prior.get(start..).unwrap_or_default();
            let mut states = States::default();
            stage.pass(input, origin + start, &mut states)?;
            let mut record = vec![-(period as f64)];
            let len = Self::own_len(stage);
            if let Some(state) = states.after {
                record.extend_from_slice(&state[..len]);
            } else {
                // Before a seed fits, its count and the shared inputs are all it owns.
                record.resize(1 + len, 0.0);
                record[1] = input.len() as f64;
            }
            entry.insert(std::borrow::Cow::Owned(record));
        }
        let tail = existing.last_key_value().map_or(0, |(&period, _)| self.stage(period).carried_inputs());
        let mut out = Vec::with_capacity(HEADER + tail + existing.len() * layout.stride);
        Self::header(prior, seen, tail, &mut out);
        for entry in existing.into_values() { out.extend_from_slice(&entry); }
        Some(out)
    }

    /// The state after every row of `real` (row 0 at absolute position `origin`).
    pub(super) fn state(&self, real: &[f64], periods: &[f64], origin: usize) -> Option<Vec<f64>> {
        if !self.recursive() {
            return Some(self.finite_pass(real, periods, origin, &[]).ok()??.after);
        }
        Some(self.recursive_pass(real, periods, origin, &[]).ok()??.after)
    }

    pub(super) fn seal(&self, real: &[f64], periods: &[f64]) -> Option<Vec<f64>> {
        if real.len() < self.lookback {
            return Some(Self::warm_checkpoint(&[], real));
        }
        self.advance_boundary(real, periods, None)
    }

    fn warm_checkpoint(history: &[f64], real: &[f64]) -> Vec<f64> {
        let seen = history.len() + real.len();
        let mut words = Vec::with_capacity(HEADER + seen);
        words.extend([seen as f64, Self::warm_tail_word(seen)]);
        words.extend_from_slice(history);
        words.extend_from_slice(real);
        words
    }

    fn warm_tail_word(seen: usize) -> f64 {
        if seen == 0 { -0.0 } else { seen as f64 }
    }

    fn is_warm_checkpoint(&self, words: &[f64]) -> bool {
        let [seen, tail, prices @ ..] = words else { return false; };
        prices.len() < self.lookback && *seen == prices.len() as f64
            && tail.to_bits() == Self::warm_tail_word(prices.len()).to_bits()
    }

    #[cold]
    #[inline(never)]
    fn resume_warm(
        &self, real: &[f64], periods: &[f64], state: &[f64], from: usize,
        mode: super::prefix::Use, out: &mut Vec<f64>,
    ) -> Option<Vec<f64>> {
        let layout = self.recursive_layout(state)?;
        let history = layout.tail;
        let periods = periods.get(from..real.len())?;
        let real = real.get(from..)?;
        let seen = history.len() + real.len();
        if seen < self.lookback {
            out.resize(out.len() + real.len(), f64::NAN);
            return Some(match mode {
                super::prefix::Use::Preserve => Self::warm_checkpoint(history, real),
                super::prefix::Use::Values => vec![seen as f64, 0.0],
            });
        }
        let real = [history, real].concat();
        // Period requests before the common seed row never select a stage.
        let mut requests = Vec::with_capacity(seen);
        requests.resize(history.len(), 0.0);
        requests.extend_from_slice(periods);
        let pass = self.recursive_pass(&real, &requests, 0, &[]).ok()??;
        let next = match mode {
            super::prefix::Use::Preserve => self.advance_boundary(&real, &requests, None)?,
            super::prefix::Use::Values => pass.after,
        };
        out.extend_from_slice(&pass.values[history.len()..]);
        Some(next)
    }

    fn boundary_periods(&self) -> std::ops::RangeInclusive<usize> {
        let lo = self.lo.max(2);
        lo..=if self.matype == 7 { lo } else { self.hi }
    }

    /// Publish one shared input tail and the terminal words for every period.
    /// All recursions first seed at the same complete row. Until then the
    /// shared tail still holds every input the seed bank could need.
    fn advance_boundary(&self, real: &[f64], periods: &[f64], prior: Option<&RecursiveLayout<'_>>) -> Option<Vec<f64>> {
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
        let mut selected = vec![false; lanes];
        for p in self.requested(prior_seen, periods) { selected[p - range.start()] = true; }
        let mut kernels = volas_core::repeat_rows(0.0, width.checked_mul(lanes)?, "mavp boundary").ok()?;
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
            let joined;
            let input = if held == 0 { real } else {
                joined = [&history[history.len() - held..], real].concat();
                &joined
            };
            #[cfg(test)]
            BOUNDARY_ADVANCES.set(BOUNDARY_ADVANCES.get() + lanes * real.len());
            stage.advance_periods(*range.start(), input, seeded.then_some(held), &mut kernels)?;
        }

        let out_cap = HEADER.checked_add(tail)?.checked_add(stride.checked_mul(lanes)?)?;
        let mut out = volas_core::reserve_rows(out_cap, "mavp boundary").ok()?;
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
        Some(out)
    }

    /// Boundary replay needs all terminal states, but only requested averages
    /// produce values for the caller (including a parent node in a chain).
    pub(super) fn resume_preserved(&self, real: &[f64], periods: &[f64], state: &[f64], from: usize, out: &mut Vec<f64>) -> Option<Vec<f64>> {
        if self.is_warm_checkpoint(state) {
            return self.resume_warm(real, periods, state, from, super::prefix::Use::Preserve, out);
        }
        let Some(layout) = self.boundary_layout(state) else {
            return self.recursive_resume(real, periods, state, from, out);
        };
        let real = real.get(from..)?;
        let periods = periods.get(from..from + real.len())?;
        let wanted: std::collections::BTreeSet<_> = self.requested(layout.seen, periods).collect();
        let selected = self.retain(state, |p| wanted.contains(&(p.abs() as usize)))?;
        let next = self.advance_boundary(real, periods, Some(&layout))?;
        self.recursive_resume(real, periods, &selected, 0, out)?;
        Some(next)
    }

    pub(super) fn resume_values(&self, real: &[f64], periods: &[f64], state: &[f64], from: usize, out: &mut Vec<f64>) -> Option<Vec<f64>> {
        if self.is_warm_checkpoint(state) {
            return self.resume_warm(real, periods, state, from, super::prefix::Use::Values, out);
        }
        let selected = self.for_values(state, periods.get(from..)?)?;
        self.recursive_resume(real, periods, &selected, from, out)
    }

    /// The batch kernel publishes compact snapshots for the requested live stages.
    fn recursive_pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
        let n = real.len();
        let mut selected = self.selection(periods);
        let mut values = volas_core::repeat_rows(f64::NAN, n, "directive output values")?;
        if let Some(rows) = selected.remove(&1) {
            for row in rows { values[row] = real[row] + 0.0; }
        }
        let tail = selected.last_key_value().map_or(0, |(&period, _)| self.stage(period).carried_inputs());
        let head = |end, words: &mut Vec<f64>| Self::header(real, end, tail, words);
        let head_width = HEADER.saturating_add(tail);
        let mut points = KernelPoints::try_with_capacity(marks.len(), marks.len().saturating_mul(head_width))?;
        for &end in marks { points.try_capture(end, head_width, |words| head(end, words))?; }
        let (mut after, mut before) = (Vec::new(), Vec::new());
        head(n, &mut after);
        head(n.saturating_sub(1), &mut before);
        let mut result = KernelPass { values, after, before, points };
        for (period, rows) in selected {
            let stage = self.stage(period);
            let start = self.start(stage);
            let own = Self::own_len(stage);
            let own_marks: Vec<_> = marks.iter().filter_map(|&end| end.checked_sub(start).filter(|&end| end > 0)).collect();
            let mut states = States::try_with_marks(own_marks, marks.len().saturating_mul(stage.state_len()))?;
            let values = stage.pass(real.get(start..).unwrap_or_default(), origin + start, &mut states);
            states.take_error()?;
            let Some(values) = values else { return Ok(None); };
            let zero = vec![0.0; own];
            let first = rows.first().copied().unwrap_or(usize::MAX);
            let push = |end, words: Option<&[f64]>, out: &mut Vec<f64>| {
                if end > first {
                    out.push(period as f64);
                    out.extend_from_slice(&words.unwrap_or(&zero)[..own]);
                }
            };
            push(n, states.after.as_deref(), &mut result.after);
            push(n.saturating_sub(1), states.before.as_deref(), &mut result.before);
            let mut cursor = states.points.cursor();
            let planned = result.points.words_len().saturating_add(result.points.len().saturating_mul(1 + own));
            result.points.try_transform(planned, |end, state, out| {
                out.extend_from_slice(state);
                let words = if end == n { states.after.as_deref() }
                    else if end + 1 == n { states.before.as_deref() }
                    else { end.checked_sub(start).and_then(|k| cursor.seek(k)) };
                push(end, words, out);
                true
            })?;
            for row in rows { result.values[row] = values[row - start]; }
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
    fn recursive_resume(&self, real: &[f64], periods: &[f64], state: &[f64], from: usize, out: &mut Vec<f64>) -> Option<Vec<f64>> {
        let layout = self.recursive_layout(state)?;
        let (at, stride, mut seen) = (layout.at, layout.stride, layout.seen);
        let mut words = state.to_vec();
        let mut scratch = vec![0.0; stride - 1];
        append_atomically(out, |out| {
            for (row, &request) in (from..).zip(periods.get(from..real.len())?) {
                let x = real[row];
                let want = (seen >= self.lookback).then(|| self.period(request)).flatten();
                let mut value = if want == Some(1) { x + 0.0 } else { f64::NAN };
                let (head, entries) = words.split_at_mut(at);
                let tail = &mut head[HEADER..];
                if let Some(last) = tail.len().checked_sub(1) {
                    tail.copy_within(1.., 0);
                    tail[last] = x;
                }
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
            words[0] = seen as f64;
            Some(words)
        })
    }

    pub(super) fn pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
        if self.recursive() {
            self.recursive_pass(real, periods, origin, marks)
        } else {
            self.finite_pass(real, periods, origin, marks)
        }
    }

    fn finite_pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> volas_core::Result<Option<KernelPass>> {
        let n = real.len();
        let Some(width) = MaStage::new(self.hi, self.matype).map(|s| s.state_len()) else { return Ok(None); };
        let Some(before_row) = n.checked_sub(1) else { return Ok(None); };
        let mut points = KernelPoints::try_with_capacity(marks.len(), marks.len())?;
        for &end in marks {
            points.try_capture(end, 1, |words| words.push(end as f64))?;
        }
        let mut result = KernelPass {
            values: volas_core::repeat_rows(f64::NAN, n, "directive output values")?,
            after: vec![n as f64],
            before: vec![before_row as f64],
            points,
        };
        for (period, rows) in self.selection(periods) {
            let Some(stage) = MaStage::new(period, self.matype) else { return Ok(None); };
            let Some(start) = self.lookback.checked_sub(stage.lookback()) else { return Ok(None); };
            let selected_end = |end| {
                rows.partition_point(|&row| row < end).checked_sub(1).map(|i| rows[i] + 1)
            };
            let mut own_marks: Vec<_> = marks.iter().copied().chain([before_row, n])
                .filter_map(selected_end).map(|end| end - start).collect();
            own_marks.dedup();
            let mut states = States::try_with_marks(own_marks, marks.len().saturating_mul(width))?;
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
            for row in rows {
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
    pub(super) fn resume(&self, real: &[f64], periods: &[f64], (origin, first_real): (usize, usize), state: &[f64], from: usize, out: &mut Vec<f64>) -> Option<Vec<f64>> {
        if self.recursive() {
            return self.recursive_resume(real, periods, state, from, out);
        }
        // Rebase the finite stages' source window once. Their per-row reads now
        // see only genuine inputs, while their carried cursors stay history-relative.
        let (real, periods) = (real.get(first_real..)?, periods.get(first_real..)?);
        let from = from.checked_sub(first_real)?;
        let origin = origin + first_real;
        if !self.admits(state) { return None; }
        let mut seen = state[0] as usize; // admitted: a count
        let width = MaStage::new(self.hi, self.matype)?.state_len();
        let mut next = state.to_vec();
        append_atomically(out, |out| {
            for (row, &requested) in (from..).zip(periods.get(from..real.len())?) {
                let want = if seen >= self.lookback { ind::mavp_period(requested, self.lo, self.hi) } else { None };
                let value = if let Some(period) = want {
                    self.finite_value(real, origin, (row, seen), period, width, &mut next)?
                } else { f64::NAN };
                out.push(value);
                seen += 1;
            }
            next[0] = seen as f64;
            Some(next)
        })
    }

    /// Only the requested stage advances. A dormant finite stage can restart
    /// on its own retained window once catching up would need older rows.
    fn finite_value(&self, real: &[f64], origin: usize, (row, seen): (usize, usize), period: usize, width: usize, words: &mut Vec<f64>) -> Option<f64> {
        let stride = width + 2;
        let before = words[1..].chunks_exact(stride).take_while(|s| s[0] < period as f64).count();
        let at = 1 + before * stride;
        let stage = MaStage::new(period, self.matype)?;
        let first = self.lookback.checked_sub(stage.lookback())?;
        let offset = seen.checked_sub(first)?;
        let len = stage.state_len();
        let present = words.get(at) == Some(&(period as f64));
        if present {
            let cursor = decode_state_count(words[at + 1])?;
            let gap = seen.checked_sub(cursor)?;
            let seed = cursor.checked_sub(first)?;
            if gap + seed.min(stage.reach()) <= row {
                let visible = row.saturating_sub(offset);
                let dropped = offset.saturating_sub(row);
                let read = |j: usize| j.checked_sub(dropped).and_then(|i| real.get(visible + i)).copied().unwrap_or(f64::NAN);
                let state = &mut words[at + 2..at + 2 + len];
                let mut scratch = vec![0.0; len];
                let mut value = f64::NAN;
                for i in seed..=offset {
                    value = stage.step(i, read, state, &mut scratch)?;
                    state.copy_from_slice(&scratch);
                }
                words[at + 1] = (seen + 1) as f64;
                return Some(value);
            }
        }
        let (value, state) = restart_finite(stage, real, origin, row, offset)?;
        if present {
            words[at + 1] = (seen + 1) as f64;
            words[at + 2..at + 2 + len].copy_from_slice(&state);
        } else {
            Self::push_finite(words, period, seen + 1, width, &state);
            words[at..].rotate_right(stride);
        }
        Some(value)
    }
}

#[cold]
#[inline(never)]
fn restart_finite(stage: MaStage, real: &[f64], origin: usize, row: usize, offset: usize) -> Option<(f64, Vec<f64>)> {
    let start = if offset <= row { row - offset } else { row.checked_sub(stage.reach())? };
    let mut state = States::default();
    let values = stage.pass(&real[start..=row], origin + start, &mut state)?;
    Some((*values.last()?, state.after?))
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
mod tests {
    use super::*;

    #[test]
    fn a_declined_recursive_resume_keeps_earlier_output_words() {
        let mavp = Mavp::new(&[2, 3, 1].map(ArgValue::Usize));
        let real: Vec<_> = (1..=10).map(f64::from).collect();
        let mut periods = vec![2.0; real.len()];
        let from = real.len() - 2;
        periods[from + 1] = 3.0;
        let state = mavp.pass(&real[..from], &periods[..from], 0, &[]).unwrap().unwrap().after;
        let mut out = vec![-0.0, 42.0];
        assert!(mavp.resume(&real, &periods, (0, 0), &state, from, &mut out).is_none());
        assert_eq!(out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [(-0.0_f64).to_bits(), 42.0_f64.to_bits()]);
    }

    #[test]
    fn a_declined_finite_resume_keeps_earlier_output_words() {
        let mavp = Mavp::new(&[2, 3, 0].map(ArgValue::Usize));
        let real: Vec<_> = (1..=10).map(f64::from).collect();
        let mut periods = vec![2.0; real.len()];
        periods[5] = 3.0;
        let from = real.len() - 2;
        periods[from + 1] = 3.0;
        let mut state = mavp.pass(&real[..from], &periods[..from], 0, &[]).unwrap().unwrap().after;
        let stride = 2 + mavp.stage(3).state_len();
        state[2 + stride] = real.len() as f64;
        let mut out = vec![-0.0, 42.0];
        assert!(mavp.resume(&real, &periods, (0, 0), &state, from, &mut out).is_none());
        assert_eq!(out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [(-0.0_f64).to_bits(), 42.0_f64.to_bits()]);
    }

    #[test]
    fn finite_mavp_checkpoints_keep_only_periods_selected_before_the_mark() {
        let args = [2, 10, 0].map(ArgValue::Usize);
        let mavp = Mavp::new(&args);
        let real: Vec<_> = (1..=24).map(f64::from).collect();
        let mut periods = vec![2.0; real.len()];
        periods[16] = 7.0;
        periods[23] = 5.0;
        let pass = mavp.pass(&real, &periods, 10, &[12, 17]).unwrap().unwrap();
        let stage = mavp.stage(10);
        assert_eq!(stage.carried_inputs(), 0);
        let width = 2 + stage.state_len();
        let early = pass.points.at(12).unwrap();
        let late = pass.points.at(17).unwrap();
        assert_eq!(early.len(), 1 + width);
        assert_eq!(late.len(), 1 + 2 * width);
        assert_eq!(pass.before.len(), late.len());
        assert_eq!(pass.after.len(), late.len() + width);

        let mut out = Vec::new();
        mavp.resume(&real, &periods, (10, 0), early, 12, &mut out).unwrap();
        assert_eq!(out, pass.values[12..]);

        let duplicate: Vec<_> = early.iter().chain(&early[1..]).copied().collect();
        assert!(mavp.resume(&real, &periods, (10, 0), &duplicate, 12, &mut Vec::new()).is_none());
    }

    #[test]
    fn recursive_states_keep_selected_stages_and_one_shared_tail() {
        for matype in [1, 3, 4, 6, 7, 8] {
            let mavp = Mavp::new(&[1, 20, matype].map(ArgValue::Usize));
            let real: Vec<_> = (0..180).map(f64::from).collect();
            let mut periods = vec![2.0; real.len()];
            periods[160] = 7.0;
            let pass = mavp.pass(&real, &periods, 0, &[150, 161]).unwrap().unwrap();
            let stride = mavp.recursive_layout(&pass.after).unwrap().stride;
            let early = pass.points.at(150).unwrap();
            assert_eq!(early.len(), HEADER + mavp.stage(2).carried_inputs() + stride);
            let sealed = mavp.seal(&real[..150], &periods[..150]).unwrap();
            assert_eq!(mavp.live(&sealed).as_deref(), Some(early));
            let mut out = Vec::new();
            let advanced = mavp.resume(&real, &periods, (0, 0), &sealed, 150, &mut out).unwrap();
            assert_eq!(out, pass.values[150..]);
            assert_eq!(mavp.live(&advanced).as_deref(), Some(pass.after.as_slice()));
        }
    }

    #[test]
    fn a_live_mavp_without_complete_rows_does_not_carry_boundary_seeds() {
        let mavp = Mavp::new(&[2, 10, 1].map(ArgValue::Usize));
        let empty = mavp.state(&[], &[], 0).unwrap();
        let real = [101.0];
        let periods = [2.0];
        let mut values = Vec::new();
        let resumed = mavp.resume_preserved(&real, &periods, &empty, 0, &mut values).unwrap();
        assert_eq!(resumed, mavp.state(&real, &periods, 0).unwrap());
        assert!(values[0].is_nan());
    }

    #[test]
    fn sealed_kernels_match_scalar_pass_through_warmup_and_multiple_boundaries() {
        for matype in [1, 3, 4, 6, 7, 8] {
            let mavp = Mavp::new(&[2, 19, matype].map(ArgValue::Usize));
            for scale in [1.0, f64::MAX / 8.0] {
                let real: Vec<_> = (0..240)
                    .map(|i| scale * ((i as f64 * 0.271).cos() + 0.125))
                    .collect();
                let periods = vec![2.0; real.len()];
                let mut checkpoint = mavp.seal(&real[..1], &periods[..1]).unwrap();
                let mut from = 1;
                for end in [mavp.lookback, mavp.lookback + 1, mavp.lookback + 11, real.len()] {
                    checkpoint = mavp.resume_preserved(&real[..end], &periods[..end],
                        &checkpoint, from, &mut Vec::new()).unwrap();
                    let full = mavp.seal(&real[..end], &periods[..end]).unwrap();
                    let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
                    assert_eq!(checkpoint.len(), full.len());
                    assert!(checkpoint.iter().zip(&full).all(|(&a, &b)| same(a, b)),
                        "MA type {matype}, scale {scale}, boundary {end}");
                    let layout = mavp.recursive_layout(&full).unwrap();
                    let entries = layout.entries.chunks_exact(layout.stride);
                    let periods = mavp.boundary_periods();
                    assert_eq!(entries.len(), periods.clone().count());
                    for (p, entry) in periods.zip(entries) {
                        let stage = mavp.stage(p);
                        let mut states = States::default();
                        // At these boundaries every aligned input has at least its
                        // warm-up rows, so even an unseeded stage publishes state.
                        stage.pass(&real[mavp.start(stage)..end], 0, &mut states).unwrap();
                        let words = states.after.unwrap();
                        assert!(entry[1..].iter().zip(&words[..layout.stride - 1]).all(|(&a, &b)| same(a, b)),
                            "MA type {matype}, scale {scale}, period {p}, boundary {end}");
                    }
                    from = end;
                }
            }
        }
    }

    /// A boundary checkpoint before the warm-up carries the shared tail the seeds of every
    /// stage read: complete inputs, all finite. A tail word that is not (a pickle's) is
    /// no state of the line — refused before a stage seeds from it, never a panic.
    #[test]
    fn a_shared_tail_holding_a_non_finite_word_is_refused() {
        for matype in [1, 3, 4, 6, 7, 8] {
            let mavp = Mavp::new(&[2, 10, matype].map(ArgValue::Usize));
            let real: Vec<_> = (0..40).map(|i| 100.0 + (i as f64 * 0.37).sin()).collect();
            let periods = vec![5.0; real.len()];
            let early = mavp.seal(&real[..4], &periods[..4]).unwrap();
            assert!(mavp.admits(&early) && early[0] as usize <= mavp.lookback, "MA type {matype}");
            let filled = HEADER + early[1] as usize;
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for at in [filled - 1, filled - 4] {
                    let mut tampered = early.clone();
                    tampered[at] = bad;
                    assert!(!mavp.admits(&tampered), "MA type {matype}: word {at} = {bad}");
                    assert!(mavp.resume_preserved(&real, &periods, &tampered, 4, &mut Vec::new()).is_none());
                }
            }
        }
    }

    /// A finite average continues only a state of its own line ([`Mavp::admits`]): a
    /// stage whose period the line does not declare, or whose cursor is no count, is
    /// declined before a row is stepped — never carried on as a new stage beside it.
    #[test]
    fn a_finite_resume_declines_a_state_that_is_not_its_lines() {
        let mavp = Mavp::new(&[2, 10, 0].map(ArgValue::Usize));
        let real: Vec<_> = (1..=24).map(f64::from).collect();
        let periods = vec![2.0; real.len()];
        let pass = mavp.pass(&real, &periods, 0, &[12]).unwrap().unwrap();
        let own = pass.points.at(12).unwrap();
        assert!(mavp.admits(own) && mavp.resume(&real, &periods, (0, 0), own, 12, &mut Vec::new()).is_some());
        for (at, word) in [(1, f64::NAN), (1, -5.0), (1, 1.5), (1, 11.0), (2, f64::NAN), (2, -1.0)] {
            let mut bad = own.to_vec();
            bad[at] = word;
            assert!(!mavp.admits(&bad), "word {at} = {word}");
            assert!(mavp.resume(&real, &periods, (0, 0), &bad, 12, &mut Vec::new()).is_none(), "word {at} = {word}");
        }
    }

    /// A finite stage whose cursor is a valid count in `[start(stage), seen]` that has not
    /// yet filled its window (such as a TRIMA stage at `seen = 5, cursor = 4` for `hi = 6`)
    /// is admitted by its words alone and declined when `step` meets the rows; a cursor
    /// outside `[start(stage), seen]` or an invalid stage slide word is refused outright.
    #[test]
    fn finite_trima_stage_distinguishes_unfilled_cursor_from_invalid_words() {
        let mavp = Mavp::new(&[2, 6, 5].map(ArgValue::Usize));
        let real: Vec<f64> = (10..22).map(f64::from).collect();
        let periods = vec![5.0; real.len()];
        let own = mavp.pass(&real[..11], &periods[..11], 0, &[]).unwrap().unwrap().after;
        assert_eq!(own[1], 5.0);

        // `lookback = 5`, `stage.lookback() = 4`, so `start(stage) = 1`.
        // `seen = 5`, `cursor = 4` puts the stage at `seed = 3` (delayed window still unfilled).
        let mut unfilled = own.clone();
        unfilled[0] = 5.0;
        unfilled[2] = 4.0;
        unfilled[3 + 8..3 + 12].copy_from_slice(&[f64::INFINITY, 0.0, 0.0, 4.0]);
        assert!(mavp.admits(&unfilled), "unfilled stage cursor with valid counts must be admitted");
        let mut out = vec![99.0];
        assert!(mavp.resume(&real, &periods, (0, 0), &unfilled, 11, &mut out).is_none());
        assert_eq!(out, vec![99.0]);

        // Cursors before `start(stage) = 1`, past `seen = 5`, or non-counts are refused.
        for bad_cursor in [0.0, 6.0, -1.0, 1.5, f64::NAN, f64::INFINITY] {
            let mut bad = unfilled.clone();
            bad[2] = bad_cursor;
            assert!(!mavp.admits(&bad), "cursor={bad_cursor} must be refused");
            assert!(mavp.resume(&real, &periods, (0, 0), &bad, 11, &mut Vec::new()).is_none());
        }

        // Invalid delayed-slide counts (`bad > a = 3` or `bad > pos`) stay refused.
        for bad_slide in [[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 3.0, 2.0]] {
            let mut bad = unfilled.clone();
            bad[3 + 8..3 + 12].copy_from_slice(&bad_slide);
            assert!(!mavp.admits(&bad), "slide={bad_slide:?} must be refused");
            assert!(mavp.resume(&real, &periods, (0, 0), &bad, 11, &mut Vec::new()).is_none());
        }
    }

    /// The shared input tail holds at least what the widest stage it carries reads: a
    /// shorter one is no state of the line, and keeping only some stages never reads the
    /// rows seen and the tail length as inputs.
    #[test]
    fn a_shared_tail_shorter_than_its_widest_stage_reads_is_refused() {
        for matype in [1, 6, 8] {
            let mavp = Mavp::new(&[2, 10, matype].map(ArgValue::Usize));
            let real: Vec<_> = (0..60).map(|i| 100.0 + (i as f64 * 0.37).sin()).collect();
            let periods = vec![10.0; real.len()];
            let own = mavp.state(&real, &periods, 0).unwrap();
            let tail = own[1] as usize;
            assert!(tail == mavp.stage(10).carried_inputs() && mavp.admits(&own), "MA type {matype}");
            let mut short = own.clone();
            short.drain(HEADER..HEADER + 2);
            short[1] = (tail - 2) as f64;
            assert!(!mavp.admits(&short), "MA type {matype}");
            assert_eq!(mavp.live(&short), None, "MA type {matype}");
            // and a stage's complete count is a count
            for word in [f64::NAN, -1.0, 2.5] {
                let mut bad = own.clone();
                bad[HEADER + tail + 1] = word;
                assert!(!mavp.admits(&bad), "MA type {matype}: {word}");
            }
        }
    }

    #[test]
    fn mavp_state_length_matches_the_actual_stage_layout() {
        let real: Vec<_> = (1..=240).map(f64::from).collect();
        for matype in 0..=8 {
            for (lo, hi) in [(1, 1), (1, 30), (2, 30), (7, 7), (3, 2)] {
                let mavp = Mavp::new(&[lo, hi, matype].map(ArgValue::Usize));
                let periods: Vec<_> = real.iter().map(|&x| x % 30.0 + 1.0).collect();
                let pass = mavp.pass(&real, &periods, 0, &[]).unwrap().unwrap();
                let requested = mavp.selection(&periods).len();
                let width = if mavp.recursive() {
                    let stage = mavp.stage(hi);
                    let entries = requested - usize::from(mavp.selection(&periods).contains_key(&1));
                    HEADER + if entries == 0 { 0 } else { stage.carried_inputs() + (1 + Mavp::own_len(stage)) * entries }
                } else {
                    1 + requested * (2 + mavp.stage(hi).state_len())
                };
                assert_eq!(pass.after.len(), width, "{lo}..={hi}, MA type {matype}");
                assert_eq!(mavp.state(&real, &periods, 0), Some(pass.after));
            }
        }
    }
}

#[cfg(test)]
mod live_replay_cost_tests {
    use super::BOUNDARY_ADVANCES;
    use volas_core::{Column, DataFrame};

    fn check_terminal_replay_cost(text: &str, start: usize) {
        let node = crate::parse(text).unwrap();
        let mut frame = DataFrame::new(vec!["close".into(), "p".into()],
            vec![Column::f64((0..800).map(|x| 10. + f64::from(x).sin()).collect()),
                 Column::f64(vec![2.; 800])], None).unwrap();
        let (values, state, before, _) = crate::exec::execute_for_cache(&frame, &node).unwrap();
        frame.set_column(text, values).unwrap();
        frame.set_computed(text, std::sync::Arc::new((*node).clone()), crate::lookback::reach(&node)).unwrap();
        frame.set_computed_states(text, state, before);

        let slice = frame.rows(start, 700, &crate::Replayer).unwrap();
        let work = BOUNDARY_ADVANCES.replace(0);
        assert_eq!(work, 39 * start, "slice starting at {start}");
        let states = crate::replay::states_at(&slice, text, slice.height()).unwrap().unwrap();
        assert_eq!(BOUNDARY_ADVANCES.get(), 0, "terminal replay starting at {start}");
        let expected = crate::exec::execute_with_states(&frame.slice_data(0, 700).unwrap(), &node).unwrap();
        assert_eq!(Some(states.0), expected.1);
        assert_eq!(states.1, expected.2);
    }

    #[test]
    fn recovering_mavp_terminal_states_from_the_start_does_not_advance_the_boundary_bank() {
        check_terminal_replay_cost("mavp:2,40,1@close,p", 0);
    }

    #[test]
    fn recovering_mavp_terminal_states_from_a_checkpoint_does_not_advance_the_boundary_bank() {
        check_terminal_replay_cost("mavp:2,40,1@close,p", 550);
    }

    #[test]
    fn recovering_nested_mavp_terminal_states_only_advances_selected_periods() {
        check_terminal_replay_cost("ema:3@(mavp:2,40,1@close,p)", 550);
    }
}
