//! Hilbert-transform machinery and every indicator derived from it.
//!
//! TA-Lib's "Cycle Indicators" group (`HT_DCPERIOD`, `HT_DCPHASE`, `HT_PHASOR`,
//! `HT_SINE`, `HT_TRENDMODE`) and two overlap studies (`MAMA`/`FAMA`,
//! `HT_TRENDLINE`) all run one identical core: a 4-bar weighted moving-average
//! price smoother feeding a quadrature Hilbert transform (the `a=0.0962`,
//! `b=0.5769` 7-tap), a homodyne discriminator that estimates the dominant cycle
//! `period`, and a smoothed period. They differ only in (a) where output begins
//! (lookback 32 vs 63) and (b) the per-bar value they emit.
//!
//! We run the shared core once ([`ht_core`]) and each public function derives its
//! output from it, porting the recurrences verbatim from `ta_HT_*.c` / `ta_MAMA.c` in
//! plain (unfused) arithmetic, so results are bit-identical to a TA-Lib 0.6.4 build that
//! does not contract `x*y + z` into FMA, on every platform. Warm-up entries are `NaN`.

mod engine;
pub(crate) use engine::*;

/// The projection of the Hilbert core and its line-specific activity.
#[derive(Clone, Copy)]
pub enum HilbertLine {
    DcPeriod,
    DcPhase,
    Phasor,
    Sine,
    TrendLine,
    TrendMode,
    Mama { fast_limit: f64, slow_limit: f64 },
}

impl HilbertLine {
    pub(crate) fn start_and_lookback(self) -> (usize, usize) {
        match self {
            Self::DcPeriod | Self::Phasor | Self::Mama { .. } => (PERIOD_START, LB_PERIOD),
            _ => (PHASE_START, LB_PHASE),
        }
    }

    pub(crate) fn has_pair(self) -> bool {
        matches!(self, Self::Phasor | Self::Sine | Self::Mama { .. })
    }

    pub(crate) fn parameters(self) -> volas_core::Result<(usize, [f64; 2])> {
        let (kind, limits) = match self {
            Self::DcPeriod => (0, [0.0; 2]),
            Self::DcPhase => (1, [0.0; 2]),
            Self::Phasor => (2, [0.0; 2]),
            Self::Sine => (3, [0.0; 2]),
            Self::TrendLine => (4, [0.0; 2]),
            Self::TrendMode => (5, [0.0; 2]),
            Self::Mama { fast_limit, slow_limit } => (6, [fast_limit, slow_limit]),
        };
        if limits.iter().any(|value| !value.is_finite()) {
            return Err(volas_core::VolasError::Value("indicator parameters must be finite".into()));
        }
        Ok((kind, limits))
    }
}

/// Serialized MAMA kernel words, owned by the Hilbert family.
pub const MAMA_STATE_LEN: usize = CORE_STATE_LEN + MamaState::WORDS;
pub(crate) const MAMA_LOOKBACK: usize = LB_PERIOD;
use crate::raw::smoothing::Weighted;
use volas_numeric::scale::{ScalePower, ScaledState};

/// `HT_DCPERIOD`: the smoothed dominant-cycle period.
#[cfg(test)]
pub fn ht_dcperiod(price: &[f64]) -> Vec<f64> {
    let n = price.len();
    if n <= LB_PERIOD {
        return vec![f64::NAN; n];
    }
    let mut out = Vec::with_capacity(n);
    out.resize(LB_PERIOD, f64::NAN);
    let mut core = HtCoreState::seed(price, PERIOD_START);
    core.steps(price, PERIOD_START..LB_PERIOD, |_, _, _| {});
    // TA-Lib's HT_DCPERIOD writes the smoothed period directly from the Hilbert loop;
    // streaming here avoids materialising the shared HtBar vector.
    core.steps(price, LB_PERIOD..n, |_, _, b| out.push(b.smooth_period));
    out
}

/// `HT_PHASOR`: the in-phase and quadrature components `(inPhase, quadrature)`.
#[cfg(test)]
pub fn ht_phasor(price: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = price.len();
    let mut inphase = vec![f64::NAN; n];
    let mut quad = vec![f64::NAN; n];
    if n <= PERIOD_START {
        return (inphase, quad);
    }
    let mut core = HtCoreState::seed(price, PERIOD_START);
    // PHASOR is also a direct TA-Lib Hilbert-loop output; keep both lines in the same
    // pass but skip the full-history HtBar scratch vector.
    core.steps(price, PERIOD_START..n, |_, i, b| {
        if i >= LB_PERIOD {
            inphase[i] = b.price_units.unscale(b.i1);
            quad[i] = b.price_units.unscale(b.q1);
        }
    });
    (inphase, quad)
}

/// Single-line `HT_PHASOR` used by directive execution. TA-Lib exposes both
/// arrays, but a directive requests one line at a time; avoid allocating and
/// writing the sibling line on that hot path.
#[cfg(test)]
pub fn ht_phasor_line(price: &[f64], quadrature: bool) -> Vec<f64> {
    if price.len() <= LB_PERIOD {
        return vec![f64::NAN; price.len()];
    }
    let n = price.len();
    let mut out = crate::buf::OutBuf::warmup(n, LB_PERIOD);
    let mut core = HtCoreState::seed(price, PERIOD_START);
    core.steps(price, PERIOD_START..n, |_, i, b| {
        if i >= LB_PERIOD {
            // SAFETY: `steps` checked its span against `price`, so `i < n`, the buffer's length.
            unsafe { out.set(i, b.price_units.unscale(if quadrature { b.q1 } else { b.i1 })) };
        }
    });
    out.finish()
}

/// `HT_DCPHASE`: the dominant-cycle phase in degrees.
#[cfg(test)]
pub fn ht_dcphase(price: &[f64]) -> Vec<f64> {
    let core = ht_core(price, PHASE_START);
    let phase = dcphase_all(&core);
    let mut out = vec![f64::NAN; price.len()];
    if price.len() > LB_PHASE {
        out[LB_PHASE..].copy_from_slice(&phase[LB_PHASE..price.len()]);
    }
    out
}

/// `HT_SINE`: `(sine, leadSine)` where `sine = sin(DCPhase)` and
/// `leadSine = sin(DCPhase + 45°)`.
#[cfg(test)]
pub fn ht_sine(price: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let core = ht_core(price, PHASE_START);
    let phase = dcphase_all(&core);
    let n = price.len();
    let mut sine = vec![f64::NAN; n];
    let mut lead = vec![f64::NAN; n];
    for i in LB_PHASE..n {
        sine[i] = (phase[i] * DEG2RAD).sin();
        lead[i] = ((phase[i] + 45.0) * DEG2RAD).sin();
    }
    (sine, lead)
}

/// `HT_TRENDLINE`: the instantaneous trendline (a dominant-cycle-window average).
#[cfg(test)]
pub fn ht_trendline(price: &[f64]) -> Vec<f64> {
    let n = price.len();
    let mut out = vec![f64::NAN; n];
    if n <= PHASE_START {
        return out;
    }
    let mut core = HtCoreState::seed(price, PHASE_START);
    let mut itrend = ITrend::default();
    core.steps(price, PHASE_START..n, |_, today, b| {
        // TA-Lib's iTrend recurrence is per-bar, but only bars >= LB_PHASE are visible.
        let v = itrend.push(price, today, b);
        if today >= LB_PHASE {
            out[today] = b.price_units.unscale(v);
        }
    });
    out
}

/// `HT_TRENDMODE`: `1.0` when the market is trending, `0.0` when cycling.
#[cfg(test)]
pub fn ht_trendmode(price: &[f64]) -> Vec<f64> {
    let n = price.len();
    let mut out = vec![f64::NAN; n];
    if n <= PHASE_START {
        return out;
    }
    let mut run = TrendModeRun::seed(price);
    for (today, slot) in out.iter_mut().enumerate().skip(PHASE_START) {
        let trend = run.step(price, today);
        if today >= LB_PHASE {
            *slot = trend;
        }
    }
    out
}

/// `MAMA`/`FAMA`: the MESA Adaptive Moving Average and its following adaptive MA,
/// returned as `(mama, fama)`. `fast_limit`/`slow_limit` bound the adaptive alpha
/// (TA-Lib defaults 0.5 / 0.05).
#[cfg(test)]
pub fn mama(price: &[f64], fast_limit: f64, slow_limit: f64) -> (Vec<f64>, Vec<f64>) {
    let n = price.len();
    let mut mama_out = vec![f64::NAN; n];
    let mut fama_out = vec![f64::NAN; n];
    if n <= PERIOD_START {
        return (mama_out, fama_out);
    }
    let mut average = MamaState::default();
    let mut core = HtCoreState::seed(price, PERIOD_START);
    // TA-Lib advances the Hilbert core and MAMA recurrence in one pass; keeping that
    // order avoids the temporary `HtBar` vector without changing the per-bar state
    // transition used by parity and resume.
    core.steps(price, PERIOD_START..n, |_, i, b| {
        mama_step(
            &b,
            price[i],
            fast_limit,
            slow_limit,
            &mut average,
        );
        if i >= LB_PERIOD {
            mama_out[i] = average.value(false);
            fama_out[i] = average.value(true);
        }
    });
    (mama_out, fama_out)
}

/// Single-line `MAMA`/`FAMA` used by directive execution.
#[cfg(test)]
pub fn mama_line(price: &[f64], fast_limit: f64, slow_limit: f64, want_fama: bool) -> Vec<f64> {
    mama_pass(price, fast_limit, slow_limit, want_fama, &mut ())
}

/// MAMA batch values and the same terminal state used by row continuation.
pub fn mama_pass(price: &[f64], fast_limit: f64, slow_limit: f64, want_fama: bool, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    let n = price.len();
    let Some(values) = states.reserve_output(n) else {
        return Vec::new();
    };
    let mut out = crate::buf::OutBuf::from_reserved(values, n, LB_PERIOD);
    if n <= PERIOD_START {
        return out.finish();
    }
    let mut average = MamaState::default();
    let mut core = HtCoreState::seed(price, PERIOD_START);
    let mut from = PERIOD_START;
    while from < n {
        let end = states.next_end(from + 1, n);
        core.steps(price, from..end, |_, i, b| {
            mama_step(&b, price[i], fast_limit, slow_limit, &mut average);
            if i >= LB_PERIOD {
                // SAFETY: `steps` checked its span against `price`, so `i < n`, the buffer's length.
                unsafe { out.set(i, average.value(want_fama)) };
            }
        });
        states.record(end - 1, n, |out| { out.extend(core.serialize()); out.extend(average.words()); });
        from = end;
    }
    out.finish()
}

// --- state-carry: resume the Hilbert core (additive; fallback stays correct) ----
//
// Every HT output's whole history compresses into the shared [`HtCoreState`]
// (`CORE_STATE_LEN` words) plus a tiny per-output tail (a DC-phase ring, the
// trendline `iTrend` triple, MAMA/FAMA accumulators, …). `*_final_state` captures
// that state after a full compute; `*_resume` reconstructs it and steps the
// recurrence over only the new bars `[from, n)`, emitting values bit-identical to a
// fresh full recompute (the per-bar math is the single shared [`HtCoreState::step`]
// and the same post-pass body). A resume at or before the core warm-up
// (`from <=` the family's first recurrence bar) — or, for the price-windowed trendline / trendmode, before
// a full dominant-cycle window is visible (`from < SMOOTH_PRICE_SIZE`) — returns
// `None`, so the caller transparently keeps the correct full-recompute fallback.

/// A resumed bar's output under its full-compute mask: `NaN` below `mask`, else `v`.
/// The bar index is that of the complete (gathered) rows, so missing rows can shift
/// a resumed bar under the mask that a gap-free history would have passed.
#[inline]
fn masked(today: usize, mask: usize, v: f64) -> f64 {
    if today >= mask {
        v
    } else {
        f64::NAN
    }
}

/// Reconstruct [`HtCoreState`] for a resume at `from` (state as of bar `from-1`),
/// stepping no bars. `None` when `from <= start` (the family's first recurrence bar:
/// the carried state would predate the warm-up) or the state shape is different.
fn ht_core_resume_setup<const COMPLETE: bool>(state: &[f64], from: usize, len: usize, start: usize, tail: usize) -> Option<HtCoreState> {
    let (core, rest) = state.split_first_chunk::<CORE_STATE_LEN>()?;
    if from <= start || from > len || rest.len() != tail {
        return None;
    }
    HtCoreState::deserialize_in::<COMPLETE>(core)
}

/// `HT_TRENDMODE`'s trend / cycle decision state: the days since the last SineWave
/// crossing, the previous bar's DC phase, and the previous bar's sine / lead sine —
/// carried as values, as TA-Lib carries them (both start at `0`, so the first
/// recurrence bar compares against `0 / 0`, not against `sin(0°) / sin(45°)`).
#[derive(Clone, Copy, Default)]
pub(crate) struct TrendMode {
    pub(crate) days_in_trend: i32,
    pub(crate) prev_phase: f64,
    pub(crate) sine: f64,
    pub(crate) lead: f64,
}

impl TrendMode {
    pub(crate) const STATE_LEN: usize = 4;

    /// One bar's decision from its DC phase, smoothed period, smoothed price and
    /// trendline (TA-Lib `HT_TRENDMODE`). Assume trend; demote to cycle on a fresh
    /// SineWave crossing, when too few days have elapsed since the last crossing, or
    /// when the phase advances at roughly the dominant-cycle rate; a strong
    /// price / trendline divergence forces trend mode.
    #[inline]
    pub(crate) fn decide(&mut self, phase: f64, smooth_period: f64, smoothed: f64, trend_line: f64) -> i32 {
        let (prev_sine, prev_lead) = (self.sine, self.lead);
        self.sine = (phase * DEG2RAD).sin();
        self.lead = ((phase + 45.0) * DEG2RAD).sin();
        let (sine, lead, sp) = (self.sine, self.lead, smooth_period);
        let mut trend = 1i32;
        if (sine > lead && prev_sine <= prev_lead) || (sine < lead && prev_sine >= prev_lead) {
            self.days_in_trend = 0;
            trend = 0;
        }
        // past `i32::MAX` days without a crossing, the count stays the largest it holds
        self.days_in_trend = self.days_in_trend.saturating_add(1);
        if (self.days_in_trend as f64) < 0.5 * sp {
            trend = 0;
        }
        let dphase = phase - self.prev_phase;
        self.prev_phase = phase;
        if sp != 0.0 && dphase > 0.67 * 360.0 / sp && dphase < 1.5 * 360.0 / sp {
            trend = 0;
        }
        if trend_line != 0.0 && ((smoothed - trend_line) / trend_line).abs() >= 0.015 {
            trend = 1;
        }
        trend
    }
}

/// The whole `HT_TRENDMODE` recurrence — core, [`DcPhase`], [`ITrend`] and
/// [`TrendMode`] — stepped one bar at a time by the full compute, the final state and
/// the resume alike. Serialised as core ‖ `DcPhase` ‖ `ITrend` ‖
/// `[days_in_trend, prev_phase, sine, lead]`.
#[allow(dead_code)]
pub(crate) struct TrendModeRun {
    core: HtCoreState,
    dc: DcPhase,
    itrend: ITrend,
    mode: TrendMode,
}

impl TrendModeRun {
    pub(crate) const STATE_LEN: usize = CORE_STATE_LEN + DCPHASE_STATE_LEN + ITrend::STATE_LEN + TrendMode::STATE_LEN;

    /// The recurrence positioned at bar [`PHASE_START`]; requires `price.len() > PHASE_START`.
    #[cfg(test)]
    fn seed(price: &[f64]) -> Self {
        TrendModeRun {
            core: HtCoreState::seed(price, PHASE_START),
            dc: DcPhase::new(),
            itrend: ITrend::default(),
            mode: TrendMode::default(),
        }
    }

    /// Bar `today`'s trend mode (`1.0` / `0.0`), advancing every part.
    #[cfg(test)]
    fn step(&mut self, price: &[f64], today: usize) -> f64 {
        let bar = self.core.step(price, today);
        self.read(price, today, bar)
    }

    #[inline]
    #[cfg(test)]
    fn read(&mut self, price: &[f64], today: usize, b: HtBar) -> f64 {
        let phase = self.dc.bar(b);
        let trend_line = self.itrend.push(price, today, b);
        self.mode.decide(phase, b.smooth_period, b.smoothed, trend_line) as f64
    }
}

/// Final state for `MAMA`/`FAMA`: core ‖ `[mama, fama, prev_phase, scale]`. The adaptive
/// `alpha` is a pure function of the (carried) core's `i1`/`q1`, so only the two
/// running averages and the previous phase are carried. `None` under the warm-up.
fn mama_final_state(price: &[f64], fast_limit: f64, slow_limit: f64) -> Option<Vec<f64>> {
    let n = price.len();
    if n <= PERIOD_START {
        return None;
    }
    let mut core = HtCoreState::seed(price, PERIOD_START);
    let mut average = MamaState::default();
    for today in PERIOD_START..n {
        let b = core.step(price, today);
        mama_step(
            &b,
            price[today],
            fast_limit,
            slow_limit,
            &mut average,
        );
    }
    Some(core.serialize_with_tail(&average.words()))
}

/// Final state for `MAMA`/`FAMA` (alias used by the dispatch table).
pub(crate) fn mama_state(price: &[f64], fast_limit: f64, slow_limit: f64) -> Option<Vec<f64>> {
    mama_final_state(price, fast_limit, slow_limit)
}

/// Dimensionless adaptive smoothing factor `alpha` from the Hilbert core's
/// `q1 / i1` ratio and previous phase; never depends on the price scale.
#[inline(always)]
fn mama_alpha(b: &HtBar, fast_limit: f64, slow_limit: f64, prev_phase: &mut f64) -> f64 {
    let phase = if b.i1 != 0.0 {
        (b.q1 / b.i1).atan() * RAD2DEG
    } else {
        0.0
    };
    let mut delta = *prev_phase - phase;
    *prev_phase = phase;
    if delta < 1.0 {
        delta = 1.0;
    }
    if delta > 1.0 {
        (fast_limit / delta).max(slow_limit)
    } else {
        fast_limit
    }
}

/// Advance the MAMA/FAMA recurrence by one bar (the verbatim body of [`mama`]'s
/// loop), mutating `mama`/`fama`/`prev_phase`. Shared by the full compute,
/// `*_final_state`, and the resume so continuation is bit-identical.
#[inline]
pub(crate) fn mama_step(
    b: &HtBar,
    price_today: f64,
    fast_limit: f64,
    slow_limit: f64,
    average: &mut MamaState,
) {
    let alpha = mama_alpha(b, fast_limit, slow_limit, &mut average.phase);
    let mut carry = ScaledState::scaled([average.mama, average.fama], average.scale);
    let primary = Weighted::new(alpha);
    let follower = Weighted::new(0.5 * alpha);
    carry.advance_signed_decay_between_blocks(price_today, |[mama, fama], price| {
        let mama = primary.step(mama, price);
        [mama, follower.step(fama, mama)]
    });
    [average.mama, average.fama] = carry.words();
    average.scale = carry.scale();
}

#[derive(Clone, Default)]
pub(crate) struct MamaState {
    pub(crate) mama: f64,
    pub(crate) fama: f64,
    pub(crate) phase: f64,
    pub(crate) scale: ScalePower,
}

impl MamaState {
    pub(crate) const WORDS: usize = 3 + ScalePower::WORDS;

    #[inline]
    pub(crate) fn value(&self, following: bool) -> f64 {
        self.scale.unscale(if following { self.fama } else { self.mama })
    }

    pub(crate) fn words(&self) -> [f64; Self::WORDS] {
        let [lo, hi] = self.scale.encode();
        [self.mama, self.fama, self.phase, lo, hi]
    }

    pub(crate) fn read_in<const COMPLETE: bool>(tail: &[f64]) -> Option<Self> {
        let &[mama, fama, phase, lo, hi] = tail else { return None; };
        let finite = !COMPLETE || (mama.is_finite() && fama.is_finite() && phase.is_finite());
        let scale = ScalePower::decode(&[lo, hi])?;
        if !finite || !(scale.is_fine_decay() || scale == ScalePower::LOWERED || scale == ScalePower::RAISED) { return None; }
        Some(Self { mama, fama, phase, scale })
    }
}

pub(super) fn mama_continue_state(
    price: &[f64], fast: f64, slow: f64, from: usize, state: &[f64],
) -> Option<Vec<f64>> {
    mama_continue::<true>(price, fast, slow, from, state, |_, _| {})
}

fn mama_continue<const COMPLETE: bool>(
    price: &[f64], fast_limit: f64, slow_limit: f64, from: usize, state: &[f64],
    mut emit: impl FnMut(usize, &MamaState),
) -> Option<Vec<f64>> {
    let mut core = ht_core_resume_setup::<COMPLETE>(state, from, price.len(), PERIOD_START, MamaState::WORDS)?;
    let mut average = MamaState::read_in::<COMPLETE>(state.get(CORE_STATE_LEN..)?)?;
    let n = price.len();
    for today in from..n {
        let b = core.step(price, today);
        mama_step(
            &b,
            price[today],
            fast_limit,
            slow_limit,
            &mut average,
        );
        emit(today, &average);
    }
    Some(core.serialize_with_tail(&average.words()))
}

/// One MAMA/FAMA row written into caller-owned state, with no allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mama_resume_one(price: &[f64], fast: f64, slow: f64, fama_line: bool, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if state.len() != MAMA_STATE_LEN || next.len() != MAMA_STATE_LEN || row >= price.len() { return None; }
    let mut core = ht_core_resume_setup::<false>(state, row, price.len(), PERIOD_START, MamaState::WORDS)?;
    let mut average = MamaState::read_in::<false>(&state[CORE_STATE_LEN..])?;
    let bar = core.step(price, row);
    mama_step(&bar, price[row], fast, slow, &mut average);
    core.write_state(&mut next[..CORE_STATE_LEN]);
    next[CORE_STATE_LEN..].copy_from_slice(&average.words());
    Some(masked(row, LB_PERIOD, average.value(fama_line)))
}

pub fn ht_core_state_admits(state: &[f64]) -> bool {
    <&[f64; CORE_STATE_LEN]>::try_from(state).ok().and_then(HtCoreState::deserialize_in::<true>).is_some()
}
pub fn mama_state_admits(state: &[f64]) -> bool {
    state.len() == MAMA_STATE_LEN
        && ht_core_state_admits(&state[..CORE_STATE_LEN])
        && MamaState::read_in::<true>(&state[CORE_STATE_LEN..]).is_some()
}

/// The scale of the MAMA value when the adaptive PPO leg projects its result.
pub(crate) fn mama_decay_scale(state: &[f64]) -> Option<ScalePower> {
    Some(MamaState::read_in::<true>(state.get(CORE_STATE_LEN..)?)?.scale)
}

/// Shift every price-valued word in a serialized MAMA kernel by `2^shift`.
#[cold]
#[inline(never)]
pub(crate) fn mama_scale_state(kernel: &mut [f64], shift: i32) -> Option<()> {
    let core_slice: &[f64; CORE_STATE_LEN] = kernel.get(..CORE_STATE_LEN)?.try_into().ok()?;
    let mut core = HtCoreState::deserialize_in::<true>(core_slice)?;
    let mut average = MamaState::read_in::<true>(&kernel[CORE_STATE_LEN..])?;
    core.rescale_units(shift)?;
    average.mama = volas_numeric::ieee::shift(average.mama, shift);
    average.fama = volas_numeric::ieee::shift(average.fama, shift);
    core.write_state(&mut kernel[..CORE_STATE_LEN]);
    kernel[CORE_STATE_LEN..].copy_from_slice(&average.words());
    Some(())
}

/// Whether every stored price-valued word in a serialized MAMA kernel lies below `limit`.
#[cold]
#[inline(never)]
pub(crate) fn mama_within_magnitude(kernel: &[f64], limit: f64) -> bool {
    let Some(core) = kernel.get(..CORE_STATE_LEN).and_then(|s| s.try_into().ok()).and_then(HtCoreState::deserialize_in::<true>) else { return false;
    };
    let Some(average) = MamaState::read_in::<true>(&kernel[CORE_STATE_LEN..]) else { return false;
    };
    core.within_magnitude(limit)
        && average.value(false).abs() < limit
        && average.value(true).abs() < limit
}

/// Seed MAMA over its 33-row window with `mama` carried under `ScalePower`.
#[cold]
#[inline(never)]
pub(crate) fn mama_seed_scaled(
    price: &[f64; MAMA_LOOKBACK + 1], fast_limit: f64, slow_limit: f64,
    kernel: &mut [f64; MAMA_STATE_LEN],
) -> (f64, ScalePower) {
    let mut core = HtCoreState::seed(price, PERIOD_START);
    let mut average = MamaState::default();
    for today in PERIOD_START..price.len() {
        let bar = core.step(price, today);
        mama_step(&bar, price[today], fast_limit, slow_limit, &mut average);
    }
    core.write_state(&mut kernel[..CORE_STATE_LEN]);
    kernel[CORE_STATE_LEN..].copy_from_slice(&average.words());
    (average.mama, average.scale)
}

/// Step one MAMA row with `mama` carried under `ScalePower`, staging into `next`.
#[cold]
#[inline(never)]
pub(crate) fn mama_step_one_scaled(
    price: &[f64], fast_limit: f64, slow_limit: f64, row: usize,
    state: &[f64], next: &mut [f64],
) -> Option<(f64, ScalePower)> {
    let mut core = ht_core_resume_setup::<true>(state, row, price.len(), PERIOD_START, MamaState::WORDS)?;
    let mut average = MamaState::read_in::<true>(&state[CORE_STATE_LEN..])?;
    let bar = core.step(price, row);
    mama_step(&bar, price[row], fast_limit, slow_limit, &mut average);
    core.write_state(&mut next[..CORE_STATE_LEN]);
    next[CORE_STATE_LEN..].copy_from_slice(&average.words());
    Some((average.mama, average.scale))
}


#[cfg(test)]
#[path = "hilbert_tests.rs"]
mod hilbert_tests;
