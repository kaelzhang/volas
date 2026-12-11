//! The generic moving-average stage: finite sums and recursive kernels share one
//! compositional interface. Recursive warm-up retains only the seed window; after
//! seeding, the existing kernel resumes over a fixed complete tail.
use super::generic::{FiniteKind, MaKind, RecursiveKind};
use super::ma::{wma_initial, wma_row, Smoothed, SmoothingCodec, WMA_STATE};
use crate::guard::{ring_push, state_after, Order, Slide};
use crate::raw::kernels;

mod bank;
mod chained;
mod finite_ppo;
mod ppo;
mod snapshots;
mod wide_mean;
#[cfg(test)]
pub use finite_ppo::finite_ppo_in_place;
pub use ppo::RecursivePpo;
pub use wide_mean::FiniteMeanRecovery;

/// A moving average of any TA-Lib MA type (0 through 8) as a resumable stage over any series, for the commands composed of them
/// (`ma`, `apo`, `ppo`, `macdext`, `bias`, `dma`, `mavp`, the stochastics). Its step is
/// the kernel's own row ([`kernels::sma_row`], [`wma_row`], [`super::trima_row`]).
#[derive(Clone, Copy, Debug)]
pub struct MaStage {
    period: usize,
    kind: MaKind,
}

#[cfg(test)]
#[test]
fn finite_stage_initial_width_refuses_overflowing_absolute_positions() {
    for kind in [0, 5] {
        let stage = MaStage::new(2, kind).unwrap();
        assert_eq!(stage.initial_width(2, 0), Some(stage.state_len()));
        assert_eq!(stage.initial_width(2, usize::MAX), None);
    }
}

impl MaStage {
    /// The stage of `matype` over `period` — the type `TA_MA` runs there
    /// ([`super::generic_ma_type`]: any type at period 1 is the identity) — or `None` for
    /// an unknown type. Recursive stages carry their kernel and complete input tail.
    pub fn new(period: usize, matype: usize) -> Option<Self> {
        let kind = MaKind::new(period, matype)?;
        Some(Self { period, kind })
    }

    /// An EMA stage with the shared complete-input rule.
    pub fn ema(period: usize) -> Self { Self { period, kind: MaKind::Recursive(RecursiveKind::Ema) } }

    pub(crate) fn parameters(self) -> (usize, usize) {
        let kind = match self.kind {
            MaKind::Finite(FiniteKind::Sma) => 0,
            MaKind::Finite(FiniteKind::Wma) => 2,
            MaKind::Finite(FiniteKind::Trima) => 5,
            MaKind::Recursive(RecursiveKind::Ema) => 1,
            MaKind::Recursive(RecursiveKind::Dema) => 3,
            MaKind::Recursive(RecursiveKind::Tema) => 4,
            MaKind::Recursive(RecursiveKind::Kama) => 6,
            MaKind::Recursive(RecursiveKind::Mama) => 7,
            MaKind::Recursive(RecursiveKind::T3) => 8,
        };
        (self.period, kind)
    }

    pub(crate) fn project_cascade(period: usize, kind: usize, values: [f64; 6]) -> f64 {
        let [a, b, c, ..] = values;
        match kind {
            3 => super::cascade::dema_of(a, b),
            4 => super::cascade::tema_of(a, b, c),
            8 => super::cascade::t3_seed_value(period, &values),
            _ => a,
        }
    }

    pub(crate) fn project_cascade_wide(
        period: usize, kind: usize, values: [f64; 6], scaled: [volas_numeric::wide::Wide; 6], rounded: f64,
    ) -> volas_numeric::wide::Wide {
        use super::cascade::{dema_wide_value, t3_wide_value, tema_wide_value};
        use volas_numeric::wide::Wide;
        let [a, b, c, ..] = values;
        if kind == 1 { return scaled[0]; }
        if values.iter().all(|value| value.is_finite()) && rounded.is_infinite() {
            return match kind {
                3 => dema_wide_value(a, b),
                4 => tema_wide_value(a, b, c),
                8 => t3_wide_value(period, 0.7, &values),
                _ => Wide::of(rounded),
            };
        }
        let power = scaled.iter().filter_map(|value| value.exponent()).max().unwrap_or(0);
        if scaled.iter().all(|value| value.is_finite())
            && (power < -1000 || scaled.iter().zip(values).any(|(wide, value)| *wide != Wide::of(value)))
        {
            Wide::new(Self::project_cascade(period, kind, scaled.map(|value| value.at(power))), power)
        } else {
            Wide::of(rounded)
        }
    }

    /// The batch kernel publishes the exact states used by `step`, including
    /// partially seeded recursive stages.
    pub(crate) fn pass<S: crate::pass::StateSink>(&self, data: &[f64], origin: usize, states: &mut S) -> Option<Vec<f64>> {
        Some(match self.kind {
            MaKind::Finite(FiniteKind::Sma) => kernels::sma_pass(data, self.period, origin, states),
            MaKind::Finite(FiniteKind::Wma) => super::wma_pass(data, self.period, origin, states),
            MaKind::Finite(FiniteKind::Trima) => {
                super::trima_pass(data, self.period, origin, states)
            }
            MaKind::Recursive(kind) => return kind.pass(data, self.period, states),
        })
    }

    /// Peak storage of a value-only batch, including its result.
    pub(crate) fn contiguous_bytes(self, rows: usize) -> u128 {
        match self.kind {
            MaKind::Finite(FiniteKind::Trima) => {
                super::trima_workset(rows, self.period, None).peak_bytes
            }
            MaKind::Finite(_) | MaKind::Recursive(_) => rows as u128 * size_of::<f64>() as u128,
        }
    }

    /// The length of its state.
    pub fn state_len(&self) -> usize {
        match self.kind {
            MaKind::Finite(FiniteKind::Sma) => kernels::SMA_STATE,
            MaKind::Finite(FiniteKind::Wma) => WMA_STATE,
            MaKind::Finite(FiniteKind::Trima) => super::cascade::TRIMA_STATE_WORDS,
            MaKind::Recursive(kind) => kind.state_len(self.period),
        }
    }

    /// How many words its state ends with that are the series' own values: a recursive
    /// stage keeps the last present inputs of its warm-up (oldest first, zero before the
    /// first) after its kernel words; a finite one keeps none. Stages over one series
    /// keep the same rows, so their owner may hold them once.
    pub fn carried_inputs(&self) -> usize {
        match self.kind {
            MaKind::Finite(_) => 0,
            MaKind::Recursive(kind) => kind.seed_len(self.period).saturating_add(1),
        }
    }

    /// The rows before its first value ([`super::generic_ma_lookback`]).
    pub fn lookback(&self) -> usize {
        self.kind.lookback(self.period)
    }

    /// Whether a capture can allocate the seed from the rows it has read.
    pub(in crate::raw::indicators) fn can_capture(&self, rows: usize) -> bool {
        if self.period == 0 { return false; }
        match self.kind {
            MaKind::Finite(_) => true,
            MaKind::Recursive(kind) => kind.can_capture(self.period, rows),
        }
    }

    /// How many rows before the current one its step reads (a stage over another
    /// stage's output keeps that many of them).
    pub fn reach(&self) -> usize {
        match self.kind {
            MaKind::Finite(FiniteKind::Trima) => super::trima_reach(self.period),
            MaKind::Finite(FiniteKind::Sma | FiniteKind::Wma) => self.period,
            MaKind::Recursive(_) => 0,
        }
    }

    pub(super) fn finite_parts(self) -> Option<(FiniteKind, usize)> {
        let MaKind::Finite(kind) = self.kind else { return None; };
        Some((kind, self.period))
    }

    /// One row of the average of `term` at `row`, from `state` into `next`.
    /// A row whose exclusive end cannot be represented returns `None`.
    pub fn step(
        &self,
        row: usize,
        term: impl Fn(usize) -> f64,
        state: &[f64],
        next: &mut [f64],
    ) -> Option<f64> {
        if self.period == 0 || row == usize::MAX { return None; }
        match self.kind {
            MaKind::Finite(FiniteKind::Sma) => {
                kernels::sma_step(self.period, row, term, state, next)
            }
            MaKind::Finite(FiniteKind::Trima) => {
                super::trima_row(self.period, row, &term, state, next)
            }
            MaKind::Finite(FiniteKind::Wma) if state.len() == WMA_STATE && next.len() == WMA_STATE => {
                wma_row(self.period, row, &term, state, next)
            }
            MaKind::Recursive(kind) if state.len() == next.len() && next.len() == kind.state_len(self.period) => {
                kind.step_then(self.period, term(row), state, next, Some)
            }
            _ => None,
        }
    }

    /// Run a dependent calculation before publishing this stage's next state. Its caller
    /// has admitted `state` and `next` as this stage's words.
    pub(in crate::raw::indicators) fn step_then<T>(
        &self, row: usize, term: impl Fn(usize) -> f64, state: &[f64], next: &mut [f64],
        then: impl FnOnce(f64) -> Option<T>,
    ) -> Option<T> {
        debug_assert!(self.period > 0 && state.len() == self.state_len() && next.len() == state.len());
        match self.kind {
            MaKind::Recursive(kind) => kind.step_then(self.period, term(row), state, next, then),
            MaKind::Finite(_) => {
                let mut words = [0.0; super::cascade::TRIMA_STATE_WORDS];
                let staged = &mut words[..next.len()];
                let result = then(self.step(row, term, state, staged)?)?;
                next.copy_from_slice(staged);
                Some(result)
            }
        }
    }

    /// One complete row of a recursive stage whose inputs its owner holds: `own` is the
    /// stage's state without its [`carried_inputs`](Self::carried_inputs), `tail` those
    /// inputs as of this row (the row's own value last), and `next` receives the own
    /// words as of the row. What [`step`](Self::step) computes, without moving the
    /// inputs through the stage's state. `None` for a finite stage or words of another
    /// length.
    pub fn step_over(&self, own: &[f64], tail: &[f64], next: &mut [f64]) -> Option<f64> {
        let MaKind::Recursive(kind) = self.kind else { return None;
        };
        let len = kind.kernel_len() + 1;
        if self.period == 0 || own.len() != len || next.len() != len || tail.len() != self.carried_inputs() {
            return None;
        }
        if !self.admits_own(own) || !tail.iter().all(|w| w.is_finite()) {
            return None;
        }
        let seen = kind.seen(self.period, own[0])?;
        kind.advance(self.period, seen, own, StepRows::Contiguous(tail), next)
    }

    /// Its state before its first row, at absolute position `origin`.
    /// The available `rows` must be enough to hold any recursive seed.
    pub fn initial(&self, rows: usize, origin: usize) -> Option<Vec<f64>> {
        if !self.can_capture(rows) { return None; }
        Some(match self.kind {
            MaKind::Finite(FiniteKind::Sma) => {
                if !crate::guard::origin_in_range(origin, rows) { return None; }
                Slide::<1>::initial(origin)
            }
            MaKind::Finite(FiniteKind::Wma) => wma_initial(),
            MaKind::Finite(FiniteKind::Trima) => {
                if !crate::guard::origin_in_range(origin, rows) { return None; }
                let mut words = vec![0.0; self.state_len()];
                super::cascade::trima_write_initial(origin, &mut words);
                words
            }
            MaKind::Recursive(kind) => vec![0.0; kind.state_len(self.period)],
        })
    }

    /// Width of the initial state if it can seed within these rows.
    pub fn initial_width(&self, rows: usize, origin: usize) -> Option<usize> {
        if !self.can_capture(rows) { return None; }
        if matches!(self.kind, MaKind::Finite(FiniteKind::Sma | FiniteKind::Trima))
            && !crate::guard::origin_in_range(origin, rows)
        {
            return None;
        }
        Some(self.state_len())
    }

    /// Initialize an already reserved state of exactly this stage's width.
    pub fn write_initial(&self, rows: usize, origin: usize, state: &mut [f64]) -> Option<()> {
        if state.len() != self.initial_width(rows, origin)? { return None; }
        match self.kind {
            MaKind::Finite(FiniteKind::Sma) => Slide::<1>::at(origin).write_state(state),
            MaKind::Finite(FiniteKind::Trima) => super::cascade::trima_write_initial(origin, state),
            _ => state.fill(0.0),
        }
        Some(())
    }

    /// Its state as a stage over a series produced one row at a time, before its first
    /// row (at absolute position `origin`): [`initial`](Self::initial), then the
    /// series' previous values, initially zero. The ring must fit in `rows`.
    pub fn chained_initial(&self, rows: usize, origin: usize) -> Option<Vec<f64>> {
        if self.reach() > rows { return None; }
        let mut v = self.initial(rows, origin)?;
        v.resize(self.chained_len(), 0.0);
        Some(v)
    }

    /// The length of its state as a stage over a series produced one row at a time:
    /// its own state, then the last [`reach`](Self::reach) values of that series.
    pub fn chained_len(&self) -> usize {
        self.state_len().saturating_add(self.reach())
    }

    /// Validate a recursive stage's own words (`[seen, kernel...]`) without its shared tail.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn admits_own(&self, own: &[f64]) -> bool {
        let MaKind::Recursive(kind) = self.kind else { return false;
        };
        kind.admit_own(self.period, own).is_some()
    }

    /// Validate the carried words of a standalone moving-average stage.
    #[cold]
    #[inline(never)]
    pub(crate) fn admits_state(&self, state: &[f64]) -> bool {
        if self.period == 0 || state.len() != self.state_len() { return false; }
        match self.kind {
            MaKind::Finite(FiniteKind::Sma) => {
                Slide::<1>::from_state_for(Order::AddDrop, self.period, state).is_some()
            }
            MaKind::Finite(FiniteKind::Wma) => {
                super::ma::read_wma_state(self.period, state).is_some()
            }
            MaKind::Finite(FiniteKind::Trima) => super::cascade::trima_admits(self.period, state),
            MaKind::Recursive(kind) => {
                let (own, tail) = state.split_at(1 + kind.kernel_len());
                kind.admit_own_and_tail(self.period, own, tail).is_some()
            }
        }
    }

    /// Check the carried words even when no new stage input needs processing.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn admits_chained(&self, state: &[f64]) -> bool {
        state.len() == self.chained_len() && self.admits_state(&state[..self.state_len()])
    }

    /// Read the activity of a seeded EMA in the stage's input units.
    pub(crate) fn ema_activity(&self, state: &[f64]) -> Option<Smoothed> {
        if state.first().copied()? != self.period as f64 {
            return None;
        }
        SmoothingCodec::ema(self.period).restore(state.get(1..1 + SmoothingCodec::WORDS)?)
    }

    /// Rebase a price EMA without scaling its encoded exponent or seed count.
    pub(crate) fn rebase_ema(
        &self,
        state: &mut [f64],
        from: volas_numeric::scale::ScalePower,
        to: volas_numeric::scale::ScalePower,
    ) -> Option<()> {
        let end = 1 + SmoothingCodec::WORDS;
        if state[0] == self.period as f64 {
            let live = self.ema_activity(state)?;
            live.shifted(to.exponent() - from.exponent()).write_snapshot(&mut state[1..end]);
        }
        volas_numeric::scale::rescale_slice(&mut state[end..], from, to);
        Some(())
    }

    /// Seed a recursive PPO leg in common units selected from the completed
    /// activities. Its input tail remains in price units until seeding.
    #[cold]
    fn seed_wide_ppo(
        self, kind: RecursiveKind, prior: &[f64], input: f64, kernel: &mut [f64],
    ) -> Option<(f64, volas_numeric::scale::ScalePower)> {
        use volas_numeric::scale::ScaledState;
        use volas_numeric::wide::Wide;

        let inputs = prior.iter().copied().chain(std::iter::once(input)).map(Wide::of);
        let p = self.period;
        Some(match kind {
            RecursiveKind::Ema => {
                let (_, values) = crate::raw::kernels::cascade_warmup_wide(inputs, [p], false)?;
                let seeded = ScaledState::from_wide_decay(values);
                let [value] = seeded.words();
                Smoothed::plain(value).write_snapshot(kernel);
                (value, seeded.scale())
            }
            RecursiveKind::Dema => {
                let (_, values) = crate::raw::kernels::cascade_warmup_wide(inputs, [p; 2], false)?;
                let seeded = ScaledState::from_wide_decay(values);
                let [a, b] = seeded.words();
                kernel.copy_from_slice(&[a, b]);
                (super::cascade::dema_of(a, b), seeded.scale())
            }
            RecursiveKind::Tema => {
                let (_, values) = crate::raw::kernels::cascade_warmup_wide(inputs, [p; 3], false)?;
                let seeded = ScaledState::from_wide_decay(values);
                let [a, b, c] = seeded.words();
                kernel.copy_from_slice(&[a, b, c]);
                (super::cascade::tema_of(a, b, c), seeded.scale())
            }
            RecursiveKind::T3 => {
                let (_, values) = crate::raw::kernels::cascade_warmup_wide(inputs, [p; 6], true)?;
                let seeded = ScaledState::from_wide_decay(values);
                let words = seeded.words();
                kernel.copy_from_slice(&words);
                (super::cascade::t3_seed_value(p, &words), seeded.scale())
            }
            _ => return None,
        })
    }

    /// Evaluate this stage's current output as a `Wide` value from its carried state,
    /// avoiding spurious `±inf` when an overshooting MA (DEMA/TEMA/T3) exceeds `f64::MAX`.
    /// Returns `None` if `state` does not have this stage's admitted shape and domain.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn read_wide(&self, state: &[f64], plain: f64) -> Option<volas_numeric::wide::Wide> {
        if !self.admits_state(state) {
            return None;
        }
        Some(self.read_wide_admitted(state, plain))
    }

    fn read_wide_admitted(&self, state: &[f64], plain: f64) -> volas_numeric::wide::Wide {
        use volas_numeric::wide::Wide;
        if !plain.is_infinite() {
            return Wide::of(plain);
        }
        let MaKind::Recursive(kind) = self.kind else {
            return Wide::of(plain);
        };
        if state[0] != kind.seed_len(self.period) as f64 {
            return Wide::of(plain);
        }
        match (kind, state) {
            (RecursiveKind::Dema, [_, e1, e2, ..]) => super::cascade::dema_wide_value(*e1, *e2),
            (RecursiveKind::Tema, [_, e1, e2, e3, ..]) => {
                super::cascade::tema_wide_value(*e1, *e2, *e3)
            }
            (RecursiveKind::T3, [_, e0, e1, e2, e3, e4, e5, ..]) => {
                super::cascade::t3_wide_value(self.period, 0.7, &[*e0, *e1, *e2, *e3, *e4, *e5])
            }
            _ => Wide::of(plain),
        }
    }

    /// Evaluate a finite stage's current window average in `Wide` precision from its unit-scale
    /// `ring` and the `2^shift`-lowered values stored in `wide_ring` for slots where `ring` holds `±inf`.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn wide_finite_mean_in(
        &self,
        ring: &[f64],
        wide_ring: &[f64],
        shift: i32,
        workspace: Option<volas_core::materialization::AdmittedWorkspace>,
        resident: u128,
    ) -> volas_core::Result<Option<volas_numeric::wide::Wide>> {
        if ring.len() != self.period || wide_ring.len() != self.period {
            return Ok(None);
        }
        let Some(mut recovery) = FiniteMeanRecovery::try_new_in(*self, workspace, resident)? else {
            return Ok(None);
        };
        let mut value = None;
        for (&plain, &wide) in ring.iter().zip(wide_ring) {
            if plain.is_nan() || (plain.is_infinite() && (!wide.is_finite() || wide == 0.0)) {
                return Ok(None);
            }
            value = recovery.try_push(plain, wide, shift)?;
        }
        Ok(value)
    }

    /// Whether every price-valued word in an admitted recursive stage's state lies strictly
    /// below `limit`, so it can safely return to unit scale.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn recursive_within_magnitude(&self, state: &[f64], limit: f64) -> bool {
        let MaKind::Recursive(kind) = self.kind else { return false; };
        if !self.admits_state(state) {
            return false;
        }
        match kind {
            RecursiveKind::Mama => {
                let seed = RecursiveKind::Mama.seed_len(self.period);
                let end = 1 + crate::raw::indicators::MAMA_STATE_LEN;
                let kernel_ok = state[0] != seed as f64
                    || crate::raw::indicators::hilbert::mama_within_magnitude(&state[1..end], limit);
                kernel_ok && state[end..].iter().all(|w| w.abs() < limit)
            }
            RecursiveKind::Ema => {
                let end = 1 + SmoothingCodec::WORDS;
                self.ema_activity(state).is_none_or(|live| live.value().abs() < limit)
                    && state[end..].iter().all(|w| w.abs() < limit)
            }
            RecursiveKind::Kama => state[1..].iter().enumerate()
                .all(|(i, w)| (i == 2 && w.is_nan()) || w.abs() < limit),
            _ => state[1..].iter().all(|w| w.abs() < limit),
        }
    }

    /// Shift every price-valued word in a recursive stage's state by `2^shift`, keeping counts,
    /// positions, and dimensionless filter parameters unchanged.
    #[cold]
    #[inline(never)]
    pub(crate) fn scale_chained_state(&self, state: &[f64], shift: i32) -> Option<Vec<f64>> {
        let MaKind::Recursive(kind) = self.kind else { return None; };
        if !self.admits_chained(state) {
            return None;
        }
        let mut out = state.to_vec();
        let desired = volas_numeric::scale::ScalePower::from_exponent(i64::from(shift));
        let scale = |slice: &mut [f64]| {
            volas_numeric::scale::rescale_slice(slice, volas_numeric::scale::ScalePower::PLAIN, desired);
        };
        let own = self.state_len();
        match kind {
            RecursiveKind::Mama => {
                let seed = RecursiveKind::Mama.seed_len(self.period);
                let seen = RecursiveKind::Mama.seen(self.period, out[0])?;
                let end = 1 + crate::raw::indicators::MAMA_STATE_LEN;
                if seen == seed {
                    crate::raw::indicators::hilbert::mama_scale_state(&mut out[1..end], shift)?;
                }
                scale(&mut out[end..own]);
            }
            RecursiveKind::Kama => {
                let sum = volas_numeric::exact::Csum::from_state(&state[2..4])?;
                out[1] = volas_numeric::ieee::shift(out[1], shift);
                out[2..4].copy_from_slice(&sum.scaled(shift).state());
                scale(&mut out[4..own]);
            }
            RecursiveKind::Ema => {
                self.rebase_ema(&mut out[..own], volas_numeric::scale::ScalePower::PLAIN, desired)?;
            }
            _ => scale(&mut out[1..own]),
        }
        Some(out)
    }

    /// One row of the average of a series produced one row at a time — `newest` is its
    /// value at `row` — from `state` into `next` (both [`chained_len`](Self::chained_len)
    /// long: the stage's state, then the series' previous values, oldest first).
    pub fn step_chained(&self, row: usize, newest: f64, state: &[f64], next: &mut [f64]) -> Option<f64> {
        let (len, reach) = (self.state_len(), self.reach());
        if state.len() != len.checked_add(reach)? || next.len() != state.len() {
            return None;
        }
        let (own, ring) = state.split_at(len);
        let (n_own, n_ring) = next.split_at_mut(len);
        // the series at row j: `ring` holds rows `row-reach .. row-1`, oldest first
        let at = |j: usize| {
            if j == row { newest } else { ring[reach - (row - j)]
            }
        };
        let value = self.step(row, at, own, n_own)?;
        ring_push(ring, newest, n_ring);
        Some(value)
    }

    /// The state after the rows `0..n` of `term`, row 0 at absolute position `origin`.
    /// A period-sized seed is allocated only when those rows can hold it.
    pub fn state(&self, n: usize, origin: usize, term: impl Fn(usize) -> f64) -> Option<Vec<f64>> {
        state_after(self.initial(n, origin)?, n, |row, prev, next| {
            self.step(row, &term, prev, next)
        })
    }
}

/// A shared contiguous tail, or a stage's retained rows followed by its new input.
enum StepRows<'a> {
    Contiguous(&'a [f64]),
    Append(&'a [f64], f64),
}

impl StepRows<'_> {
    fn newest(&self) -> f64 {
        match self {
            Self::Contiguous(data) => data[data.len() - 1],
            Self::Append(_, newest) => *newest,
        }
    }

    fn seed(&self) -> std::borrow::Cow<'_, [f64]> {
        match self {
            Self::Contiguous(data) => std::borrow::Cow::Borrowed(&data[1..]),
            Self::Append(prior, newest) => std::borrow::Cow::Owned(prior[1..].iter().copied().chain(std::iter::once(*newest)).collect()),
        }
    }
}

impl RecursiveKind {
    fn is_ema_identity(self, period: usize) -> bool {
        self == Self::Ema && period == 1
    }

    fn kernel_len(self) -> usize {
        match self {
            Self::Ema => SmoothingCodec::WORDS,
            Self::Dema => 2,
            Self::Tema | Self::Kama => 3,
            Self::Mama => crate::raw::indicators::MAMA_STATE_LEN,
            Self::T3 => 6,
        }
    }

    fn admits_kernel(self, kernel: &[f64]) -> bool {
        match self {
            Self::Ema => super::ema_state_admits(kernel),
            Self::Dema => super::dema_state_admits(kernel),
            Self::Tema => super::tema_state_admits(kernel),
            Self::Kama => super::kama_state_admits(kernel),
            Self::Mama => crate::raw::indicators::mama_state_admits(kernel),
            Self::T3 => super::t3_state_admits(kernel),
        }
    }
    /// Whether the raw kernel can consume a leading NaN warm-up prefix directly.
    /// Raw EMA admits its first physical seed, so this adapter gathers its suffix.
    fn skips_leading_nan(self) -> bool {
        !matches!(self, Self::Ema | Self::Kama | Self::Mama)
    }
    fn seed_len(self, period: usize) -> usize { self.lookback(period).saturating_add(1) }
    fn state_len(self, period: usize) -> usize { self.seed_len(period).saturating_add(self.kernel_len() + 2) }

    fn can_capture(self, period: usize, rows: usize) -> bool {
        // MAMA's state is fixed. Other seeds include the next input in addition to
        // the rows before it, so a capture at the lookback can prepare that next row.
        self == Self::Mama || self.lookback(period) <= rows
    }

    fn admit_own(self, period: usize, own: &[f64]) -> Option<usize> {
        if period == 0 || own.len() != 1 + self.kernel_len() {
            return None;
        }
        let seen = self.seen(period, own[0])?;
        let kernel_ok = if seen < self.seed_len(period) {
            own[1..].iter().all(|&w| w == 0.0)
        } else {
            self.admits_kernel(&own[1..])
        };
        kernel_ok.then_some(seen)
    }

    fn admit_own_and_tail(self, period: usize, own: &[f64], tail: &[f64]) -> Option<usize> {
        let seen = self.admit_own(period, own)?;
        let seed = self.seed_len(period);
        debug_assert_eq!(tail.len(), seed + 1);
        let tail_ok = if seen < seed {
            let leading = tail.len() - seen;
            tail[..leading].iter().all(|&w| w == 0.0) && tail[leading..].iter().all(|w| w.is_finite())
        } else {
            tail.iter().all(|w| w.is_finite())
        };
        tail_ok.then_some(seen)
    }

    // [complete count (saturated), kernel..., complete tail + newest scratch].
    // The seed uses exactly the same rows and kernels as generic_ma. NaN stage
    // inputs are skipped, matching ma_typed's complete-row evaluation.
    fn step_then<T>(self, p: usize, x: f64, state: &[f64], next: &mut [f64],
                    then: impl FnOnce(f64) -> Option<T>) -> Option<T> {
        let head_len = 1 + self.kernel_len();
        let (own, prior) = state.split_at(head_len);
        let seen = self.admit_own_and_tail(p, own, prior)?;
        if crate::missing::is_nan(x) {
            let result = then(f64::NAN)?;
            next.copy_from_slice(state);
            return Some(result);
        }
        let mut words = [0.0; 1 + crate::raw::indicators::MAMA_STATE_LEN];
        let staged = &mut words[..head_len];
        let value = self.advance(p, seen, own, StepRows::Append(&prior[1..], x), staged)?;
        let result = then(value)?;
        let (head, tail) = next.split_at_mut(head_len);
        head.copy_from_slice(staged);
        tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
        tail[prior.len() - 1] = x;
        Some(result)
    }

    /// One complete row from the stage's own words `own` (`[complete count, kernel…]`)
    /// into `next`, reading the series' last `seed + 1` complete values `tail`, this
    /// row's last. The tail is only read: an owner of several stages over one series
    /// holds it once and advances each stage in the time of its kernel, not of its seed.
    fn seen(self, period: usize, count: f64) -> Option<usize> {
        crate::guard::decode_state_count(count).filter(|&seen| seen <= self.seed_len(period))
    }

    fn advance(self, p: usize, seen: usize, own: &[f64], rows: StepRows<'_>, next: &mut [f64]) -> Option<f64> {
        let seed = self.seed_len(p);
        let kernel = &mut next[1..];
        let newest = rows.newest();
        let value = if seen + 1 < seed {
            kernel.copy_from_slice(&own[1..]);
            f64::NAN
        } else if self.is_ema_identity(p) {
            Smoothed::plain(newest).write_snapshot(kernel);
            newest
        } else if seen < seed {
            self.seed(p, &rows.seed(), kernel)?
        } else {
            let prev = &own[1..];
            match self {
                Self::Ema => super::ema_resume_one(&[newest], p, 0, prev, kernel),
                Self::Dema => super::dema_resume_one(&[newest], p, 0, prev, kernel),
                Self::Tema => super::tema_resume_one(&[newest], p, 0, prev, kernel),
                Self::T3 => super::t3_resume_one(&[newest], p, 0.7, 0, prev, kernel),
                Self::Kama => match rows {
                    StepRows::Contiguous(tail) => {
                        super::kama_resume_one(tail, p, seed, prev, kernel)
                    }
                    StepRows::Append(prior, newest) => {
                        super::kama::kama_append(prior, newest, prev, kernel)
                    }
                },
                Self::Mama => {
                    use crate::raw::indicators::hilbert::{mama_resume_one, MAMA_LOOKBACK};
                    let mut prices = [0.0; MAMA_LOOKBACK + 2];
                    let tail = match rows {
                        StepRows::Contiguous(tail) => tail,
                        StepRows::Append(prior, newest) => {
                            prices[..seed].copy_from_slice(prior);
                            prices[seed] = newest;
                            &prices
                        }
                    };
                    mama_resume_one(tail, 0.5, 0.05, false, seed, prev, kernel)
                }
            }?
        };
        next[0] = (seen + 1).min(seed) as f64;
        Some(value)
    }

    #[cold]
    #[inline(never)]
    fn seed(self, period: usize, data: &[f64], kernel: &mut [f64]) -> Option<f64> {
        let captured = match self {
            Self::Ema => super::ema_final_state(data, period),
            Self::Dema => super::dema_final_state(data, period),
            Self::Tema => super::tema_final_state(data, period),
            Self::Kama => super::kama_final_state(data, period, 0),
            Self::Mama => crate::raw::indicators::mama_state(data, 0.5, 0.05),
            Self::T3 => super::t3_final_state(data, period),
        }?;
        let value = self.compute(data, period, 0).last().copied()?;
        kernel.copy_from_slice(&captured);
        Some(value)
    }
}

impl RecursiveKind {
    fn pass<S: crate::pass::StateSink>(self, data: &[f64], p: usize, states: &mut S) -> Option<Vec<f64>> {
        use snapshots::NaNRows;
        if S::CAPTURE && !self.can_capture(p, data.len()) {
            return states.output(data.len(), f64::NAN);
        }
        let identity = self.is_ema_identity(p);
        if !S::CAPTURE {
            let space = states.workspace();
            let rows = match &space {
                Some(space) => match NaNRows::try_of(data, space) {
                    Ok(rows) => rows,
                    Err(err) => { states.allocation_failed(err); return None; }
                },
                None => NaNRows::of(data),
            };
            if identity {
                let res = match space {
                    Some(space) => rows.try_gather(data, space.clone()).and_then(|gathered| {
                        let values = match gathered {
                            std::borrow::Cow::Owned(v) => v,
                            std::borrow::Cow::Borrowed(s) => {
                                let mut v = space.alloc_vec(s.len(), rows.allocated_bytes())?;
                                v.extend_from_slice(s);
                                v
                            }
                        };
                        rows.try_scatter(data.len(), values, space.with_resident(rows.allocated_bytes()))
                    }),
                    None => Ok(rows.scatter(data.len(), rows.gather(data).into_owned())),
                };
                return res.map_err(|err| states.allocation_failed(err)).ok();
            }
            // A value-only pass needs no terminal-state publications. Preserve the
            // raw kernel's NaN warm-up prefix without a second output allocation — for
            // a kernel that skips such a prefix itself. Other kernels borrow
            // the suffix and restore the warm-up positions.
            if let NaNRows::After(start) = &rows {
                if self.skips_leading_nan() && data[..*start].iter().all(|v| v.is_nan()) {
                    return Some(self.compute_in(data, p, 0, states));
                }
            }
            let gathered = match &space {
                Some(space) => match rows.try_gather(data, space.clone()) {
                    Ok(gathered) => gathered,
                    Err(err) => { states.allocation_failed(err); return None; }
                },
                None => rows.gather(data),
            };
            let gathered_bytes = match &gathered {
                std::borrow::Cow::Borrowed(_) => 0,
                std::borrow::Cow::Owned(v) => v.capacity() as u128 * 8,
            };
            let values = states.with_resident(rows.allocated_bytes() + gathered_bytes, |states| {
                self.compute_in(&gathered, p, 0, states)
            });
            if values.len() != gathered.len() {
                return None;
            }
            drop(gathered);
            return match space {
                Some(space) => rows.try_scatter(data.len(), values, space.with_resident(rows.allocated_bytes()))
                    .map_err(|err| states.allocation_failed(err))
                    .ok(),
                None => Some(rows.scatter(data.len(), values)),
            };
        }
        let marks = states.marks();
        let terminal = data.len().saturating_sub(1);
        let requested_count = marks.iter().filter(|&&end| end > 0 && end < terminal).count();
        let width = self.state_len(p);
        if !states.reserve_points(requested_count, requested_count.saturating_mul(width)) {
            return None;
        }
        let (values, snapshots) = match self.capture_pass(data, p, states.marks(), states.workspace()) {
            Ok(pass) => pass,
            Err(err) => {
                states.allocation_failed(err);
                return None;
            }
        };
        let requested = snapshots.requested.iter().copied();
        for end in requested.chain(terminal.max(1)..=data.len()) {
            if !snapshots.has(end) { return None; }
            states.with_resident(values.capacity() as u128 * 8 + snapshots.allocated_bytes(), |states| {
                let mut result = Ok(());
                states.record_sized(end - 1, data.len(), width, |out| {
                    result = crate::state_words::StateWordWriter::new(out, width)
                        .and_then(|mut writer| snapshots.write(end, &mut writer));
                });
                if let Err(err) = result { states.allocation_failed(err); }
            });
        }
        // The freshly scattered output is already in original row coordinates.
        Some(values)
    }
}

#[cfg(test)]
mod nonfinite_tests {
    use super::*;

    #[test]
    fn stage_inputs_preserve_infinity_and_nan_in_batch_and_step() {
        use crate::resume::{IndicatorCodec, IndicatorKernel};
        use volas_core::{Clock, Column, IndicatorOptions, MaterializationPlan, MemoryBudget};

        let mut budget = MemoryBudget::host_default();
        let mut plan = MaterializationPlan::new("EMA continuation test", 8);
        let slot = plan.push_workspace(0, 65536);
        let mut admitted = plan.admit(&mut budget).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        let options = IndicatorOptions::default();
        let kernels = [IndicatorKernel::MovingAverage(MaStage::new(3, 1).unwrap()),
            IndicatorKernel::Smoothing(SmoothingCodec::ema(3))];
        for kernel in kernels {
            let codec = IndicatorCodec::new(kernel, options).unwrap();
            for nonfinite in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                for lane in [0, 1, 6] {
                    let mut prices = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
                    prices[lane] = nonfinite;
                    let input = Column::f64(prices.clone());
                    let column = codec.column(&[&input], 0, &mut budget).unwrap();
                    let mut state = codec.capture(&[&input], 0, 0..0, &workspace).unwrap();
                    for (row, price) in prices.into_iter().enumerate() {
                        let got = codec.advance_row(&mut state, row, &[Some(price)], Clock::Observations, &workspace).unwrap();
                        match (column.is_valid(row), got) {
                            (true, crate::resume::StepOutcome::Value(Some(value))) => {
                                let batch = column.get_f64(row);
                                assert!(batch.to_bits() == value.to_bits() || batch.is_nan() && value.is_nan());
                                if row >= lane.max(2) {
                                    assert!(value == nonfinite || value.is_nan() && nonfinite.is_nan());
                                }
                            }
                            (false, crate::resume::StepOutcome::Value(None)) => assert!(row < 2),
                            response => panic!("unexpected row {row}: {response:?}"),
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod leading_missing_tests {
    use super::*;
    use crate::pass::States;

    /// A recursive stage advanced over inputs its owner holds reads the bits its own
    /// step does, from its own words alone; a finite stage, or words of another length,
    /// are declined.
    #[test]
    fn a_stage_advanced_over_shared_inputs_is_its_own_step() {
        let data: Vec<f64> = (0..90).map(|i| 50.0 + 7.0 * (i as f64 * 0.61).sin() + (i % 5) as f64).collect();
        for matype in [1, 3, 4, 6, 7, 8] {
            let stage = MaStage::new(4, matype).unwrap();
            let held = stage.carried_inputs();
            let own = stage.state_len() - held;
            let mut state = stage.initial(data.len(), 0).unwrap();
            let mut next = state.clone();
            let (mut words, mut after) = (vec![0.0; own], vec![0.0; own]);
            let mut inputs = vec![0.0; held];
            for (row, &x) in data.iter().enumerate() {
                let want = stage.step(row, |i| data[i], &state, &mut next).unwrap();
                std::mem::swap(&mut state, &mut next);
                inputs.rotate_left(1);
                inputs[held - 1] = x;
                let got = stage.step_over(&words, &inputs, &mut after).unwrap();
                std::mem::swap(&mut words, &mut after);
                assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "matype {matype} row {row}: {got} != {want}");
                assert_eq!(words, state[..own], "matype {matype} row {row}");
            }
            assert!(stage.step_over(&words[1..], &inputs, &mut after).is_none());
            assert!(stage.step_over(&words, &inputs[1..], &mut after).is_none());
        }
        assert!(MaStage::new(4, 0).unwrap().step_over(&[], &[], &mut []).is_none());
    }

    /// A stage over a series that starts with missing rows publishes the same values by
    /// every path: the value-only pass, the pass that captures its states, and the step.
    #[test]
    fn a_leading_missing_prefix_is_skipped_by_every_path_of_every_type() {
        let rest: Vec<f64> = (0..80).map(|i| 50.0 + 7.0 * (i as f64 * 0.61).sin() + (i % 5) as f64).collect();
        for matype in 0..9 {
            for period in [2, 3, 6] {
                let stage = MaStage::new(period, matype).unwrap();
                for prefix in [1, 2, 5] {
                    let mut data = vec![f64::NAN; prefix];
                    data.extend_from_slice(&rest);
                    let plain = stage.pass(&data, 0, &mut ()).unwrap();
                    let captured = stage.pass(&data, 0, &mut States::default()).unwrap();
                    let mut state = stage.initial(data.len(), 0).unwrap();
                    let mut next = state.clone();
                    let mut stepped = Vec::new();
                    for row in 0..data.len() {
                        stepped.push(stage.step(row, |i| data[i], &state, &mut next).unwrap());
                        std::mem::swap(&mut state, &mut next);
                    }
                    let bits = |v: &[f64]| {
                        v.iter().map(|x| if x.is_nan() { None } else { Some(x.to_bits()) }).collect::<Vec<_>>()
                    };
                    assert!(stepped.iter().any(|x| !x.is_nan()), "matype {matype} period {period}: no value");
                    assert_eq!(bits(&plain), bits(&stepped), "matype {matype} period {period} prefix {prefix}: value-only pass");
                    assert_eq!(bits(&captured), bits(&stepped), "matype {matype} period {period} prefix {prefix}: capturing pass");
                }
            }
        }
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::{MaStage, RecursiveKind, StepRows};

    #[test]
    fn a_recursive_seed_without_enough_values_leaves_the_kernel_untouched() {
        let mut kernel = [7.0];
        assert_eq!(RecursiveKind::Ema.seed(2, &[1.0], &mut kernel), None);
        assert_eq!(kernel, [7.0]);
    }

    #[test]
    fn advancing_a_stage_without_its_seeded_kernel_writes_no_words() {
        let mut next = [7.0, 8.0];
        let rows = StepRows::Contiguous(&[1.0, 2.0, 3.0]);
        assert_eq!(RecursiveKind::Ema.advance(2, 2, &[2.0], rows, &mut next), None);
        assert_eq!(next, [7.0, 8.0]);
    }

    #[test]
    fn scaling_rejects_a_truncated_recursive_stage() {
        let stage = MaStage::ema(2);
        let initial = stage.initial(2, 0).unwrap();
        assert!(stage.admits_chained(&initial));
        assert!(stage.scale_chained_state(&initial[..initial.len() - 1], 1).is_none());
    }
}
