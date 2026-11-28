//! `mavp`'s continuation: one moving-average stage per period its limits admit.
//!
//! `mavp` reads, at each row past its warm-up, the average over that row's own period
//! ([`ind::mavp_period`]). Every period's average starts where its first value lands at
//! the output start (TA-Lib re-seeds each one there), and a later row may read any of
//! them, so the state carries them all.
//!
//! The stages run over one series. A recursive average keeps the last inputs of its
//! warm-up beside its kernel ([`MaStage::carried_inputs`]) — and every stage's are the
//! same rows of that one series. The state therefore holds them **once**, as long as the
//! widest stage reads, and each stage only its own words: the whole state is linear in
//! the maximum period, where a tail per stage is quadratic.
//!
//! State words: `[rows seen, the series' last inputs (none for a finite average),
//! each stage's own words…]`, the periods ascending.

use crate::exec::arg_usize;
use crate::types::ArgValue;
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
            Some(Stage { period, start, stage, own: stage.state_len() - stage.carried_inputs() })
        })
    }

    /// The length of the state.
    fn len(&self) -> Option<usize> {
        self.stages().try_fold(1 + self.inputs, |len, stage| len.checked_add(stage?.own))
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
        let mut prev = self.initial(origin)?;
        let mut next = prev.clone();
        for row in 0..real.len() {
            self.step(real, periods, &prev, row, &mut next)?;
            std::mem::swap(&mut prev, &mut next);
        }
        Some(prev)
    }

    /// One row at `row` (a row of `real`), from `prev` into `next`: every period's
    /// average advances (each from its own first row), and the row reads the one its
    /// period selects — none for a missing period. `None` when `prev` is not a state of
    /// this line.
    pub(super) fn step(&self, real: &[f64], periods: &[f64], prev: &[f64], row: usize, next: &mut [f64]) -> Option<f64> {
        if prev.len() != self.len()? || next.len() != prev.len() { return None; }
        let x = *real.get(row)?;
        let want = ind::mavp_period(*periods.get(row)?, self.lo, self.hi);
        let seen = prev[0] as usize;
        next[0] = seen.saturating_add(1) as f64;
        let held = self.inputs;
        let (kept, own) = prev[1..].split_at(held);
        let (keep, next_own) = next[1..].split_at_mut(held);
        // a recursive stage reads the inputs before this row, then takes this one itself
        if held > 0 {
            if is_missing(x) { keep.copy_from_slice(kept); } else { keep[..held - 1].copy_from_slice(&kept[1..]); keep[held - 1] = x; }
        }
        // one recursive stage's whole state at a time: its own words, then its inputs
        let widest = MaStage::new(self.hi, self.matype)?.state_len();
        let mut whole = vec![0.0; 2 * widest];
        let (mut at, mut value) = (0, f64::NAN);
        for stage in self.stages() {
            let Stage { period, start, stage, own: len } = stage?;
            let (s, n) = (&own[at..at + len], &mut next_own[at..at + len]);
            at += len;
            if seen < start {
                n.copy_from_slice(s);
                continue;
            }
            // the stage's own row `seen - start` is this frame's `row`
            let off = seen - start;
            let tail = stage.carried_inputs();
            let v = if tail == 0 {
                // a row a state names that the frame does not hold reads as missing
                stage.step(off, |j| (row + j).checked_sub(off).and_then(|i| real.get(i)).copied().unwrap_or(f64::NAN), s, n)?
            } else {
                let (before, after) = whole.split_at_mut(widest);
                let (before, after) = (&mut before[..len + tail], &mut after[..len + tail]);
                before[..len].copy_from_slice(s);
                before[len..].copy_from_slice(&kept[held - tail..]);
                let v = stage.step(off, |_| x, before, after)?;
                n.copy_from_slice(&after[..len]);
                v
            };
            if Some(period) == want { value = v; }
        }
        Some(if seen >= self.lookback { value } else { f64::NAN })
    }

    /// The whole computation over `real` with the states it ends on and those at `marks`
    /// (see [`super::batch`]): one pass per period, each state the stages' own words
    /// after the series' inputs.
    pub(super) fn pass(&self, real: &[f64], periods: &[f64], origin: usize, marks: &[usize]) -> Option<KernelPass> {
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
}
