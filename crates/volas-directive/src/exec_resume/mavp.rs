//! `mavp`'s moving-average stages, indexed by the period each row selects.
//!
//! `mavp` reads, at each row past its warm-up, the average over that row's own period
//! ([`ind::mavp_period`]). Every period's average starts where its first value lands at
//! the output start (TA-Lib re-seeds each one there). A finite average can seed
//! on demand from the current window. Recursive averages carry their state across
//! compaction, which can remove the rows needed to seed a previously unseen period.
//!
//! The stages run over one series. A recursive average keeps the last inputs of its
//! warm-up beside its kernel ([`MaStage::carried_inputs`]) — and every stage's are the
//! same rows of that one series. The state therefore holds them **once**, as long as the
//! widest stage reads, and each stage only its own words: the whole state is linear in
//! the maximum period, where a tail per stage is quadratic.
//!
//! State words: finite `[rows seen, (period, stage cursor, stage words)…]`, recursive
//! `[rows seen, the series' last inputs, each stage's words…]`.

use std::collections::BTreeMap;
use crate::exec::arg_usize;
use crate::types::ArgValue;
use volas_compute::missing::is_missing;
use volas_compute::pass::{KernelPass, KernelPoints, States};
use volas_compute::raw::indicators::{self as ind, MaStage};

fn count(word: f64) -> Option<usize> {
    ((0.0..=9_007_199_254_740_992.0).contains(&word) && word.fract() == 0.0).then_some(word as usize)
}

/// `mavp`'s bound limits and average type, and the facts every path derives from them.
#[derive(Clone, Copy)]
pub(super) struct Mavp {
    lo: usize,
    hi: usize,
    matype: usize,
    /// The warm-up: the widest average's lookback.
    lookback: usize,
    /// The inputs the state holds for its stages: the widest stage's.
    inputs: usize,
}

/// One period's stage: where it starts, and how many words of its state are its own.
struct Stage {
    period: usize,
    start: usize,
    stage: MaStage,
    own: usize,
}

impl Stage {
    fn own_len(stage: MaStage) -> usize {
        stage.state_len() - stage.carried_inputs()
    }
}

impl Mavp {
    pub(super) fn new(args: &[ArgValue]) -> Self {
        let (lo, hi, matype) = (arg_usize(args, 0), arg_usize(args, 1), arg_usize(args, 2));
        let inputs = MaStage::new(hi, matype).map_or(0, |s| s.carried_inputs());
        Self { lo, hi, matype, lookback: ind::generic_ma_lookback(hi, matype), inputs }
    }

    /// The stages, periods ascending (`None` for a stage the limits do not form).
    fn stages(&self) -> impl Iterator<Item = Option<Stage>> + '_ {
        (self.lo..=self.hi).map(|period| {
            let stage = MaStage::new(period, self.matype)?;
            let start = self.lookback.checked_sub(stage.lookback())?;
            Some(Stage { period, start, stage, own: Stage::own_len(stage) })
        })
    }

    /// The length of the state. Every period of this type needs the same
    /// number of kernel words once the shared inputs are removed. Period 1
    /// can instead resolve to the identity stage.
    fn len(&self) -> Option<usize> {
        let header = 1 + self.inputs;
        if self.lo > self.hi {
            return Some(header);
        }
        let stage = MaStage::new(self.hi, self.matype)?;
        let has_identity = self.lo == 1;
        let uniform = self.hi - self.lo + 1 - usize::from(has_identity);
        let words = uniform.checked_mul(Stage::own_len(stage))?;
        let identity = if has_identity { Stage::own_len(MaStage::new(1, self.matype)?) } else { 0 };
        header.checked_add(words)?.checked_add(identity)
    }

    /// The series' last inputs as the state holds them as of `end` rows of `real`: its
    /// present values, oldest first, zero before the first.
    fn inputs_at(&self, real: &[f64], end: usize, words: &mut Vec<f64>) {
        let at = words.len();
        words.resize(at + self.inputs, 0.0);
        let present = real[..end].iter().rev().filter(|x| !is_missing(**x)).take(self.inputs);
        for (slot, &x) in words[at..].iter_mut().rev().zip(present) { *slot = x; }
    }

    /// The state before the first row, at absolute position `origin`.
    fn initial(&self, origin: usize) -> Option<Vec<f64>> {
        let mut words = vec![0.0; 1 + self.inputs];
        for stage in self.stages() {
            let stage = stage?;
            if stage.stage.carried_inputs() > 0 {
                // a recursive stage's own words start at zero (its inputs are the state's)
                words.resize(words.len() + stage.own, 0.0);
            } else {
                words.extend(stage.stage.initial(origin + stage.start));
            }
        }
        Some(words)
    }

    /// The state after every row of `real` (row 0 at absolute position `origin`).
    pub(super) fn state(&self, real: &[f64], periods: &[f64], origin: usize) -> Option<Vec<f64>> {
        if self.inputs == 0 {
            return Some(self.finite_pass(real, periods, origin, &[])?.after);
        }
        let mut prev = self.initial(origin)?;
        let mut next = prev.clone();
        for row in 0..real.len() {
            self.recursive_step(real, periods, &prev, row, &mut next)?;
            std::mem::swap(&mut prev, &mut next);
        }
        Some(prev)
    }

    /// Advance the recursive stages, including a period-one identity if declared,
    /// and read the stage selected by this row. Only used when the recursive stages
    /// hold inputs. `None` when `prev` is not a state of this line.
    fn recursive_step(&self, real: &[f64], periods: &[f64], prev: &[f64], row: usize, next: &mut [f64]) -> Option<f64> {
        if prev.len() != self.len()? || next.len() != prev.len() { return None; }
        let x = *real.get(row)?;
        let want = ind::mavp_period(*periods.get(row)?, self.lo, self.hi).unwrap_or(usize::MAX);
        let seen = prev[0] as usize;
        next[0] = seen.saturating_add(1) as f64;
        let held = self.inputs;
        let (kept, mut own) = prev[1..].split_at(held);
        let (keep, mut next_own) = next[1..].split_at_mut(held);
        let missing = is_missing(x);
        // a recursive stage reads the inputs before this row, then takes this one itself
        if missing {
            keep.copy_from_slice(kept);
        } else {
            keep[..held - 1].copy_from_slice(&kept[1..]);
            keep[held - 1] = x;
        }
        let mut value = f64::NAN;
        for stage in self.stages() {
            let Stage { period, start, stage, own: len } = stage?;
            let (s, rest) = own.split_at(len);
            let (n, next_rest) = next_own.split_at_mut(len);
            own = rest;
            next_own = next_rest;
            if seen < start {
                n.copy_from_slice(s);
                continue;
            }
            // the stage's own row `seen - start` is this frame's `row`
            let off = seen - start;
            let tail = stage.carried_inputs();
            let v = if tail == 0 {
                // a row a state names that the frame does not hold reads as missing
                let visible = &real[row.saturating_sub(off)..];
                let dropped = off.saturating_sub(row);
                stage.step(off, |j| j.checked_sub(dropped).and_then(|i| visible.get(i)).copied().unwrap_or(f64::NAN), s, n)?
            } else if missing {
                // a missing row is no row of a recursive stage
                n.copy_from_slice(s);
                f64::NAN
            } else {
                // its own words advance over the inputs the state holds once
                stage.step_over(s, &keep[held - tail..], n)?
            };
            if period == want { value = v; }
        }
        Some(if seen >= self.lookback { value } else { f64::NAN })
    }

    /// The whole computation over `real` with the states it ends on and those at `marks`
    /// (see [`super::batch`]): one pass per period, each state the stages' own words
    /// after the series' inputs.
    pub(super) fn pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> Option<KernelPass> {
        if self.inputs == 0 {
            return self.finite_pass(real, periods, origin, marks);
        }
        let n = real.len();
        let head = |end: usize, words: &mut Vec<f64>| { words.push(end as f64); self.inputs_at(real, end, words); };
        let mut points = KernelPoints::with_capacity(marks.len());
        for &end in marks { points.capture(end, |words| head(end, words)); }
        let (mut after, mut before) = (Vec::new(), Vec::new());
        head(n, &mut after);
        head(n.checked_sub(1)?, &mut before);
        let mut result = KernelPass { values: vec![f64::NAN; n], after, before, points };
        // Classify the output rows once. Each stage writes only its selected rows,
        // rather than re-reading and clamping every period for every stage.
        let mut selected = vec![Vec::new(); self.hi - self.lo + 1];
        for (row, &period) in periods.iter().enumerate().skip(self.lookback) {
            if let Some(q) = ind::mavp_period(period, self.lo, self.hi) { selected[q - self.lo].push(row); }
        }
        for stage in self.stages() {
            let Stage { period, start, stage, own } = stage?;
            let own_marks: Vec<usize> = marks.iter().filter_map(|&end| end.checked_sub(start).filter(|&end| end > 0)).collect();
            let mut states = States { marks: own_marks, points: KernelPoints::with_capacity(marks.len()), ..Default::default() };
            let values = stage.pass(real.get(start..)?, origin + start, &mut states)?;
            result.after.extend_from_slice(&states.after?[..own]);
            result.before.extend_from_slice(&states.before?[..own]);
            let mut cursor = states.points.cursor();
            // a mark its stage has no state for is no point of the whole line
            result.points.transform(|end, state, out| {
                let Some(words) = end.checked_sub(start).and_then(|end| cursor.seek(end)) else { return false; };
                out.extend_from_slice(state);
                out.extend_from_slice(&words[..own]);
                true
            });
            for &row in &selected[period - self.lo] { result.values[row] = values[row - start]; }
        }
        Some(result)
    }

    fn finite_pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> Option<KernelPass> {
        let n = real.len();
        let width = MaStage::new(self.hi, self.matype)?.state_len();
        let mut points = KernelPoints::with_capacity(marks.len());
        for &end in marks {
            points.capture(end, |words| words.push(end as f64));
        }
        let mut result = KernelPass {
            values: vec![f64::NAN; n], after: vec![n as f64],
            before: vec![n.checked_sub(1)? as f64], points,
        };
        let mut selected = BTreeMap::<usize, Vec<usize>>::new();
        for (row, &period) in periods.iter().enumerate().skip(self.lookback) {
            if let Some(period) = ind::mavp_period(period, self.lo, self.hi) {
                selected.entry(period).or_default().push(row);
            }
        }
        for (period, rows) in selected {
            let stage = MaStage::new(period, self.matype)?;
            let start = self.lookback.checked_sub(stage.lookback())?;
            let selected_end = |end| {
                rows.partition_point(|&row| row < end).checked_sub(1).map(|i| rows[i] + 1)
            };
            let mut own_marks: Vec<_> = marks.iter().copied().chain([n - 1, n])
                .filter_map(selected_end).map(|end| end - start).collect();
            own_marks.dedup();
            let mut states = States { marks: own_marks, ..Default::default() };
            let values = stage.pass(real.get(start..)?, origin + start, &mut states)?;
            let publish = |end, out: &mut Vec<f64>| {
                let Some(end) = selected_end(end) else { return Some(()); };
                let words = if end == n { states.after.as_deref() }
                    else if end + 1 == n { states.before.as_deref() }
                    else { states.points.at(end - start) }?;
                Self::push_finite(out, period, end, width, words);
                Some(())
            };
            publish(n, &mut result.after)?;
            publish(n - 1, &mut result.before)?;
            result.points.transform(|end, state, out| {
                out.extend_from_slice(state);
                publish(end, out).is_some()
            });
            for row in rows {
                result.values[row] = values[row - start];
            }
        }
        Some(result)
    }

    fn push_finite(out: &mut Vec<f64>, period: usize, end: usize, width: usize, words: &[f64]) {
        out.extend([period as f64, end as f64]);
        out.extend_from_slice(words);
        out.resize(out.len() + width - words.len(), 0.0);
    }

    /// Continue from the published stages. A newly selected finite stage only needs
    /// its own window and guard rows, which are in the continuation's input tail.
    pub(super) fn resume(&self, real: &[f64], periods: &[f64], origin: usize, state: &[f64], from: usize, out: &mut Vec<f64>) -> Option<Vec<f64>> {
        if self.inputs != 0 {
            let (mut prev, mut next) = (state.to_vec(), state.to_vec());
            for row in from..real.len() {
                out.push(self.recursive_step(real, periods, &prev, row, &mut next)?);
                std::mem::swap(&mut prev, &mut next);
            }
            return Some(prev);
        }
        let mut seen = count(*state.first()?)?;
        let width = MaStage::new(self.hi, self.matype)?.state_len();
        let stride = width + 2;
        let entries = state[1..].chunks_exact(stride);
        if !entries.remainder().is_empty() || !entries.map(|s| s[0]).is_sorted_by(|a, b| a < b) { return None; }
        let mut next = state.to_vec();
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
            let cursor = count(words[at + 1])?;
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
        let start = if offset <= row { row - offset } else { row.saturating_sub(stage.reach()) };
        let mut state = States::default();
        let values = stage.pass(&real[start..=row], origin + start, &mut state)?;
        let state = state.after?;
        if present {
            words[at + 1] = (seen + 1) as f64;
            words[at + 2..at + 2 + len].copy_from_slice(&state);
        } else {
            Self::push_finite(words, period, seen + 1, width, &state);
            words[at..].rotate_right(stride);
        }
        values.last().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_mavp_checkpoints_keep_only_periods_selected_before_the_mark() {
        let args = [2, 10, 0].map(ArgValue::Usize);
        let mavp = Mavp::new(&args);
        let real: Vec<_> = (1..=24).map(f64::from).collect();
        let mut periods = vec![2.0; real.len()];
        periods[16] = 7.0;
        periods[23] = 5.0;
        let pass = mavp.pass(&real, &periods, 10, &[12, 17]).unwrap();
        let width = 2 + MaStage::new(10, 0).unwrap().state_len();
        let early = pass.points.at(12).unwrap();
        let late = pass.points.at(17).unwrap();
        assert_eq!(early.len(), 1 + width);
        assert_eq!(late.len(), 1 + 2 * width);
        assert_eq!(pass.before.len(), late.len());
        assert_eq!(pass.after.len(), late.len() + width);

        let mut out = Vec::new();
        mavp.resume(&real, &periods, 10, early, 12, &mut out).unwrap();
        assert_eq!(out, pass.values[12..]);

        let duplicate: Vec<_> = early.iter().chain(&early[1..]).copied().collect();
        assert!(mavp.resume(&real, &periods, 10, &duplicate, 12, &mut Vec::new()).is_none());
    }

    #[test]
    fn mavp_state_length_matches_the_actual_stage_layout() {
        for matype in 0..=8 {
            for (lo, hi) in [(1, 1), (1, 30), (2, 30), (7, 7), (3, 2)] {
                let args = [lo, hi, matype].map(ArgValue::Usize);
                let mavp = Mavp::new(&args);
                assert_eq!(mavp.len(), mavp.initial(0).map(|state| state.len()), "{lo}..={hi}, MA type {matype}");
            }
        }
    }
}
