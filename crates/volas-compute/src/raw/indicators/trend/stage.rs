//! The generic moving-average stage: finite sums and recursive kernels share one
//! compositional interface. Recursive warm-up retains only the seed window; after
//! seeding, the existing kernel resumes over a fixed complete tail.
use super::generic::{FiniteKind, MaKind, RecursiveKind};
use super::ma::{wma_initial, wma_row_in, Smoothed, SmoothingCodec, WMA_STATE};
use crate::guard::{Order, Slide};
use crate::raw::kernels;

mod ppo;
mod snapshots;
pub use ppo::RecursivePpo;

/// A moving average of any TA-Lib MA type (0 through 8) as a resumable stage over any series, for the commands composed of them
/// (`ma`, `apo`, `ppo`, `macdext`, `bias`, `dma`, `mavp`, the stochastics). Its step is
/// the kernel's own row ([`kernels::sma_row`], [`wma_row`], [`super::trima_row`]).
#[derive(Clone, Copy, Debug)]
pub struct MaStage {
    period: usize,
    kind: MaKind,
}

impl MaStage {
    /// The stage of `matype` over `period` — the type `TA_MA` runs there
    /// ([`super::generic_ma_type`]: any type at period 1 is the identity) — or `None` for
    /// an unknown type. Recursive stages carry their kernel and complete input tail.
    pub fn new(period: usize, matype: usize) -> Option<Self> {
        let kind = MaKind::new(period, matype)?;
        Some(Self { period, kind })
    }

    /// The stage of a validated [`MaKind`] over `period`, applying the period-1 identity rule.
    pub fn from_kind(period: usize, kind: MaKind) -> Option<Self> {
        if period == 0 {
            return None;
        }
        let kind = if period == 1 { MaKind::Finite(FiniteKind::Sma) } else { kind };
        Some(Self { period, kind })
    }

    /// An EMA stage with the shared complete-input rule.
    pub fn ema(period: usize) -> Self { Self { period, kind: MaKind::Recursive(RecursiveKind::Ema) } }

    pub(crate) fn parameters(self) -> (usize, usize) {
        (self.period, self.kind.to_matype())
    }

    pub(crate) fn kind(self) -> MaKind {
        self.kind
    }

    pub(crate) fn project_cascade(period: usize, kind: RecursiveKind, values: [f64; 6]) -> f64 {
        let [a, b, c, ..] = values;
        match kind {
            RecursiveKind::Dema => super::cascade::dema_of(a, b),
            RecursiveKind::Tema => super::cascade::tema_of(a, b, c),
            RecursiveKind::T3 => super::cascade::t3_seed_value(period, &values),
            _ => a,
        }
    }

    pub(crate) fn project_cascade_wide(
        period: usize, kind: RecursiveKind, values: [f64; 6], scaled: [volas_numeric::wide::Wide; 6], rounded: f64,
    ) -> volas_numeric::wide::Wide {
        use super::cascade::{dema_wide_value, t3_wide_value, tema_wide_value};
        use volas_numeric::wide::Wide;
        let [a, b, c, ..] = values;
        if kind == RecursiveKind::Ema { return scaled[0]; }
        if values.iter().all(|value| value.is_finite()) && rounded.is_infinite() {
            return match kind {
                RecursiveKind::Dema => dema_wide_value(a, b),
                RecursiveKind::Tema => tema_wide_value(a, b, c),
                RecursiveKind::T3 => t3_wide_value(period, 0.7, &values),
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

    /// Evaluate the batch kernel admitted under `res`.
    pub(crate) fn pass(
        &self,
        data: &[f64], res: &mut volas_core::budget::MemoryReservation,
    ) -> volas_core::Result<Option<Vec<f64>>> {
        Ok(Some(match self.kind {
            MaKind::Finite(FiniteKind::Sma) => kernels::sma_pass(data, self.period, res)?,
            MaKind::Finite(FiniteKind::Wma) => super::wma_pass(data, self.period, res)?,
            MaKind::Finite(FiniteKind::Trima) => super::trima_pass(data, self.period, res)?,
            MaKind::Recursive(kind) => return kind.pass(data, self.period, res).map(Some),
        }))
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

    /// One row of the average of `term` at `row`, from `state` into `next`, bounded by `budget`.
    /// A row whose exclusive end cannot be represented returns `Ok(None)`.
    pub fn step(
        &self,
        row: usize,
        term: impl Fn(usize) -> f64,
        state: &[f64],
        next: &mut [f64],
        budget: &volas_numeric::SpillBudget,
    ) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
        if self.period == 0 || row == usize::MAX { return Ok(None); }
        match self.kind {
            MaKind::Finite(FiniteKind::Sma) => {
                kernels::sma_step(self.period, row, term, state, next, budget)
            }
            MaKind::Finite(FiniteKind::Trima) => {
                super::trima_row(self.period, row, &term, state, next, budget)
            }
            MaKind::Finite(FiniteKind::Wma) if state.len() == WMA_STATE && next.len() == WMA_STATE => {
                wma_row_in(self.period, row, &term, state, next, budget)
            }
            MaKind::Recursive(kind) if state.len() == next.len() && next.len() == kind.state_len(self.period) => {
                kind.step_then(self.period, term(row), state, next, budget, |value| Ok(Some(value)))
            }
            _ => Ok(None),
        }
    }

    /// State before the first row, at absolute position `origin`.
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

    /// The length of its state as a stage over a series produced one row at a time:
    /// its own state, then the last [`reach`](Self::reach) values of that series.
    pub fn chained_len(&self) -> usize {
        self.state_len().saturating_add(self.reach())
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
        self, kind: RecursiveKind, prior: &[f64], input: f64, kernel: &mut [f64], spill: &volas_numeric::SpillBudget,
    ) -> Result<Option<(f64, volas_numeric::scale::ScalePower)>, volas_numeric::SpillExhausted> {
        use volas_numeric::scale::ScaledState;
        use volas_numeric::wide::Wide;

        let inputs = prior.iter().copied().chain(std::iter::once(input)).map(Wide::of);
        let p = self.period;
        Ok(Some(match kind {
            RecursiveKind::Ema => {
                let Some((_, values)) = crate::raw::kernels::cascade_warmup_wide(inputs, [p], false, spill)? else { return Ok(None); };
                let seeded = ScaledState::from_wide_decay(values);
                let [value] = seeded.words();
                Smoothed::plain(value).write_snapshot(kernel);
                (value, seeded.scale())
            }
            RecursiveKind::Dema => {
                let Some((_, values)) = crate::raw::kernels::cascade_warmup_wide(inputs, [p; 2], false, spill)? else { return Ok(None); };
                let seeded = ScaledState::from_wide_decay(values);
                let [a, b] = seeded.words();
                kernel.copy_from_slice(&[a, b]);
                (super::cascade::dema_of(a, b), seeded.scale())
            }
            RecursiveKind::Tema => {
                let Some((_, values)) = crate::raw::kernels::cascade_warmup_wide(inputs, [p; 3], false, spill)? else { return Ok(None); };
                let seeded = ScaledState::from_wide_decay(values);
                let [a, b, c] = seeded.words();
                kernel.copy_from_slice(&[a, b, c]);
                (super::cascade::tema_of(a, b, c), seeded.scale())
            }
            RecursiveKind::T3 => {
                let Some((_, values)) = crate::raw::kernels::cascade_warmup_wide(inputs, [p; 6], true, spill)? else { return Ok(None); };
                let seeded = ScaledState::from_wide_decay(values);
                let words = seeded.words();
                kernel.copy_from_slice(&words);
                (super::cascade::t3_seed_value(p, &words), seeded.scale())
            }
            _ => return Ok(None),
        }))
    }

    /// Evaluate this stage's current output as a `Wide` value from its carried state,
    /// avoiding spurious `±inf` when an overshooting MA (DEMA/TEMA/T3) exceeds `f64::MAX`.
    /// Returns `None` if `state` does not have this stage's admitted shape and domain.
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


}

/// A shared contiguous tail, or a stage's retained rows followed by its new input.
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
    fn step_then<T>(
        self, p: usize, x: f64, state: &[f64], next: &mut [f64],
        budget: &volas_numeric::SpillBudget,
        then: impl FnOnce(f64) -> Result<Option<T>, volas_numeric::SpillExhausted>,
    ) -> Result<Option<T>, volas_numeric::SpillExhausted> {
        let head_len = 1 + self.kernel_len();
        let (own, prior) = state.split_at(head_len);
        let Some(seen) = self.admit_own_and_tail(p, own, prior) else { return Ok(None); };
        if crate::missing::is_nan(x) {
            let Some(result) = then(f64::NAN)? else { return Ok(None); };
            next.copy_from_slice(state);
            return Ok(Some(result));
        }
        let mut words = [0.0; 1 + crate::raw::indicators::MAMA_STATE_LEN];
        let staged = &mut words[..head_len];
        let seed = self.seed_len(p);
        let needs_tail = !(seen + 1 < seed
            || self.is_ema_identity(p)
            || (seen >= seed && !matches!(self, Self::Kama | Self::Mama)));
        if !needs_tail {
            let Some(value) = self.advance(p, seen, own, &[x], staged, budget)? else { return Ok(None); };
            let Some(result) = then(value)? else { return Ok(None); };
            let (head, tail) = next.split_at_mut(head_len);
            head.copy_from_slice(staged);
            tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
            tail[prior.len() - 1] = x;
            return Ok(Some(result));
        }
        if prior.len() <= 64 {
            let mut scratch = [0.0; 64];
            let scratch = &mut scratch[..prior.len()];
            scratch[..prior.len() - 1].copy_from_slice(&prior[1..]);
            scratch[prior.len() - 1] = x;
            let Some(value) = self.advance(p, seen, own, scratch, staged, budget)? else { return Ok(None); };
            let Some(result) = then(value)? else { return Ok(None); };
            let (head, tail) = next.split_at_mut(head_len);
            head.copy_from_slice(staged);
            tail.copy_from_slice(scratch);
            return Ok(Some(result));
        }
        let (head, tail) = next.split_at_mut(head_len);
        tail[..prior.len() - 1].copy_from_slice(&prior[1..]);
        tail[prior.len() - 1] = x;
        let Some(value) = self.advance(p, seen, own, tail, staged, budget)? else { return Ok(None); };
        let Some(result) = then(value)? else { return Ok(None); };
        head.copy_from_slice(staged);
        Ok(Some(result))
    }

    fn seen(self, period: usize, count: f64) -> Option<usize> {
        crate::guard::decode_state_count(count).filter(|&seen| seen <= self.seed_len(period))
    }

    /// Advance the kernel using its carried words and the tail ending at the new row.
    fn advance(
        self, p: usize, seen: usize, own: &[f64], tail: &[f64], next: &mut [f64],
        budget: &volas_numeric::SpillBudget,
    ) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
        let seed = self.seed_len(p);
        let kernel = &mut next[1..];
        let newest = tail[tail.len() - 1];
        let value = if seen + 1 < seed {
            kernel.copy_from_slice(&own[1..]);
            f64::NAN
        } else if self.is_ema_identity(p) {
            Smoothed::plain(newest).write_snapshot(kernel);
            newest
        } else if seen < seed {
            let Some(value) = self.seed(p, &tail[1..], kernel, budget)? else { return Ok(None); };
            value
        } else {
            let prev = &own[1..];
            let stepped = match self {
                Self::Ema => super::ema_resume_one(&[newest], p, 0, prev, kernel),
                Self::Dema => super::dema_resume_one(&[newest], p, 0, prev, kernel),
                Self::Tema => super::tema_resume_one(&[newest], p, 0, prev, kernel),
                Self::T3 => super::t3_resume_one(&[newest], p, 0.7, 0, prev, kernel),
                Self::Kama => super::kama_resume_one(tail, p, seed, prev, kernel, budget)?,
                Self::Mama => {
                    crate::raw::indicators::hilbert::mama_resume_one(tail, 0.5, 0.05, false, seed, prev, kernel)
                }
            };
            let Some(value) = stepped else { return Ok(None); };
            value
        };
        next[0] = (seen + 1).min(seed) as f64;
        Ok(Some(value))
    }

    #[cold]
    #[inline(never)]
    fn seed(
        self, period: usize, data: &[f64], kernel: &mut [f64],
        budget: &volas_numeric::SpillBudget,
    ) -> Result<Option<f64>, volas_numeric::SpillExhausted> {
        let value = match self {
            Self::Ema => {
                let Some(state) = SmoothingCodec::ema(period).capture(data) else { return Ok(None); };
                state.live.write_snapshot(kernel);
                state.value()
            }
            Self::Dema => {
                let Some(state) = crate::raw::kernels::ema_cascade_final::<2>(data, period) else { return Ok(None); };
                kernel.copy_from_slice(&state);
                super::cascade::dema_of(state[0], state[1])
            }
            Self::Tema => {
                let Some(state) = crate::raw::kernels::ema_cascade_final::<3>(data, period) else { return Ok(None); };
                kernel.copy_from_slice(&state);
                super::cascade::tema_of(state[0], state[1], state[2])
            }
            Self::Kama => {
                let Some(state) = super::kama_final_state(data, period, budget)? else { return Ok(None); };
                kernel.copy_from_slice(&state);
                state[0]
            }
            Self::Mama => {
                use crate::raw::indicators::hilbert::mama_seed_scaled;
                let Ok(prices) = data.try_into() else { return Ok(None); };
                let Ok(words) = kernel.try_into() else { return Ok(None); };
                let (value, scale) = mama_seed_scaled(prices, 0.5, 0.05, words);
                scale.unscale(value)
            }
            Self::T3 => {
                let Some(state) = t3_activity(data, period) else { return Ok(None); };
                kernel.copy_from_slice(&state);
                super::cascade::t3_of(period, 0.7, &state)
            }
        };
        Ok(Some(value))
    }
}

/// Fixed-size T3 activity used by the ordinary recursive seed.
pub(crate) fn t3_activity(data: &[f64], period: usize) -> Option<[f64; 6]> {
    use crate::raw::smoothing::{ema_k, weighted_prices_in_range, Weighted};
    let stage = Weighted::new(ema_k(period));
    if weighted_prices_in_range(data.iter().copied()) {
        kernels::cascade_final(data, period, move |prev, price| stage.plain(prev, price))
    } else {
        kernels::cascade_final(data, period, move |prev, price| stage.step(prev, price))
    }
}

impl RecursiveKind {
    fn pass(
        self,
        data: &[f64],
        p: usize, res: &mut volas_core::budget::MemoryReservation,
    ) -> volas_core::Result<Vec<f64>> {
        use snapshots::NaNRows;
        let rows = NaNRows::try_of(data, res)?;
        if self.is_ema_identity(p) {
            let gathered = match rows.try_gather(data, res) {
                Ok(gathered) => gathered,
                Err(err) => {
                    rows.drop_in(res);
                    return Err(err);
                }
            };
            let values = match gathered {
                std::borrow::Cow::Owned(v) => v,
                std::borrow::Cow::Borrowed(s) => {
                    match volas_core::budget::try_alloc_exact_vec::<f64>(s.len(), res, "moving average stage") {
                        Ok(mut v) => {
                            v.extend_from_slice(s);
                            v
                        }
                        Err(err) => {
                            rows.drop_in(res);
                            return Err(err);
                        }
                    }
                }
            };
            let out = rows.try_scatter(data.len(), values, res);
            rows.drop_in(res);
            return out;
        }
        // Preserve the raw kernel's NaN warm-up prefix without a second output
        // allocation for a kernel that skips such a prefix itself.
        if let NaNRows::After(start) = &rows {
            if self.skips_leading_nan() && data[..*start].iter().all(|v| v.is_nan()) {
                return self.compute_in(data, p, res);
            }
        }
        let gathered = match rows.try_gather(data, res) {
            Ok(gathered) => gathered,
            Err(err) => {
                rows.drop_in(res);
                return Err(err);
            }
        };
        let values = self.compute_in(&gathered, p, res);
        if let std::borrow::Cow::Owned(v) = gathered {
            crate::buf::drop_vec(v, res);
        }
        let values = match values {
            Ok(values) => values,
            Err(err) => {
                rows.drop_in(res);
                return Err(err);
            }
        };
        let out = rows.try_scatter(data.len(), values, res);
        rows.drop_in(res);
        out
    }
}

#[cfg(test)]
mod nonfinite_tests {
    use super::*;

    #[test]
    fn stage_inputs_preserve_infinity_and_nan_in_batch_and_step() {
        use crate::resume::{IndicatorCodec, IndicatorKernel};
        use volas_core::Column;
        use crate::IndicatorOptions;

        let mut budget = volas_core::test_support::ar7_tracked_budget();
        let ws_budget = volas_core::test_support::ar7_tracked_budget();
        let mut workspace = ws_budget.try_reserve(0, "EMA continuation test").unwrap();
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
                    let cols = [&input];
                    let column = codec.column(&cols, volas_core::PhysicalRow(0), &mut budget).unwrap();
                    let mut state = codec.capture(&cols, 0, 0..0, &mut workspace).unwrap();
                    for row in 0..prices.len() {
                        let step = codec.step(
                            &mut state,
                            crate::IndicatorInput { columns: &cols, origin: volas_core::PhysicalRow(0) },
                            volas_core::PhysicalRow(row),
                            &mut workspace,
                        ).unwrap();
                        let step_val = match step {
                            crate::IndicatorStep::Value(volas_core::Scalar::F64(v)) => Some(v),
                            crate::IndicatorStep::Value(volas_core::Scalar::NA(_)) => None,
                            other => panic!("unexpected step {other:?}"),
                        };
                        match (column.is_valid(row), step_val) {
                            (true, Some(value)) => {
                                let batch = column.get_f64(row);
                                assert!(batch.to_bits() == value.to_bits() || batch.is_nan() && value.is_nan());
                                if row >= lane.max(2) {
                                    assert!(value == nonfinite || value.is_nan() && nonfinite.is_nan());
                                }
                            }
                            (false, None) => assert!(row < 2),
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

    #[test]
    fn a_leading_missing_prefix_is_skipped_by_every_path_of_every_type() {
        use crate::raw::indicators::test_support::{col, obs_options, values};
        use crate::{IndicatorCodec, IndicatorKernel};
        let ws_budget = volas_core::test_support::ar7_tracked_budget();
        let mut ws = ws_budget.try_reserve(0, "indicator codec test").unwrap();
        let rest: Vec<f64> = (0..80).map(|i| 50.0 + 7.0 * (i as f64 * 0.61).sin() + (i % 5) as f64).collect();
        for matype in 0..9 {
            for period in [2, 3, 6] {
                let stage = MaStage::new(period, matype).unwrap();
                let codec = IndicatorCodec::new(IndicatorKernel::MovingAverage(stage), obs_options()).unwrap();
                for prefix in [1, 2, 5] {
                    let mut data = vec![f64::NAN; prefix];
                    data.extend_from_slice(&rest);
                    let dc = col(&data);
                    let plain = stage.pass(&data, &mut ws).unwrap().unwrap();
                    let mut budget = volas_core::test_support::ar7_tracked_budget();
                    let captured = values(codec.column(&[&dc], volas_core::PhysicalRow(0), &mut budget).unwrap());
                    let mut state = stage.initial(data.len(), 0).unwrap();
                    let mut next = state.clone();
                    let mut stepped = Vec::new();
                    let budget = volas_numeric::SpillBudget::new(1 << 20);
                    for row in 0..data.len() {
                        stepped.push(stage.step(row, |i| data[i], &state, &mut next, &budget).unwrap().unwrap());
                        std::mem::swap(&mut state, &mut next);
                    }
                    let bits = |v: &[f64]| {
                        v.iter().map(|x| if x.is_nan() { None } else { Some(x.to_bits()) }).collect::<Vec<_>>()
                    };
                    assert!(stepped.iter().any(|x| !x.is_nan()), "matype {matype} period {period}: no value");
                    assert_eq!(bits(&plain), bits(&stepped), "matype {matype} period {period} prefix {prefix}: value-only pass");
                    assert_eq!(bits(&captured), bits(&stepped), "matype {matype} period {period} prefix {prefix}: capturing pass");
                    crate::buf::drop_vec(plain, &mut ws);
                }
            }
        }
        drop(ws);
        volas_core::test_support::assert_ar7_reclaimed(&ws_budget, 0);
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::RecursiveKind;

    #[test]
    fn a_recursive_seed_without_enough_values_leaves_the_kernel_untouched() {
        let mut kernel = [7.0];
        let inline = volas_numeric::SpillBudget::new(0);
        assert_eq!(RecursiveKind::Ema.seed(2, &[1.0], &mut kernel, &inline), Ok(None));
        assert_eq!(kernel, [7.0]);
    }

    #[test]
    fn advancing_a_stage_without_its_seeded_kernel_writes_no_words() {
        let mut next = [7.0, 8.0];
        let inline = volas_numeric::SpillBudget::new(0);
        assert_eq!(RecursiveKind::Ema.advance(2, 2, &[2.0], &[1.0, 2.0, 3.0], &mut next, &inline), Ok(None));
        assert_eq!(next, [7.0, 8.0]);
    }

    #[test]
    fn finite_stage_initial_state_refuses_overflowing_absolute_positions() {
        for kind in [0, 5] {
            let stage = super::MaStage::new(2, kind).unwrap();
            assert_eq!(stage.initial(2, 0).map(|words| words.len()), Some(stage.state_len()));
            assert_eq!(stage.initial(2, usize::MAX), None);
        }
    }
}
