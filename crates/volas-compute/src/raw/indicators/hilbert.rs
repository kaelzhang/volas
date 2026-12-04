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
use engine::*;

/// Ordinary inputs prove that every bar can use the plain loop. Otherwise
/// the careful loop changes the scale only on the bar that needs it.
macro_rules! ht_pass {
    ($price:expr, $pass:ident($($arg:expr),*)) => {{
        let price: &[f64] = $price;
        if crate::range::ordinary(price) {
            $pass::<false>(price $(, $arg)*)
        } else {
            $pass::<true>(price $(, $arg)*)
        }
    }};
}

/// Serialized MAMA kernel words, owned by the Hilbert family.
pub const MAMA_STATE_LEN: usize = CORE_STATE_LEN + MamaState::WORDS;
pub(crate) const MAMA_LOOKBACK: usize = LB_PERIOD;
use crate::range::decay::{DecayScale, Magnitude};
use crate::raw::smoothing::Weighted;

/// `HT_DCPERIOD`: the smoothed dominant-cycle period.
pub fn ht_dcperiod(price: &[f64]) -> Vec<f64> {
    ht_pass!(price, ht_dcperiod_as())
}

fn ht_dcperiod_as<const CAREFUL: bool>(price: &[f64]) -> Vec<f64> {
    let n = price.len();
    if n <= LB_PERIOD {
        return vec![f64::NAN; n];
    }
    let mut out = Vec::with_capacity(n);
    out.resize(LB_PERIOD, f64::NAN);
    let mut core = HtCoreState::seed::<CAREFUL>(price, PERIOD_START);
    core.steps::<CAREFUL>(price, PERIOD_START..LB_PERIOD, |_, _, _| {});
    // TA-Lib's HT_DCPERIOD writes the smoothed period directly from the Hilbert loop;
    // streaming here avoids materialising the shared HtBar vector.
    core.steps::<CAREFUL>(price, LB_PERIOD..n, |_, _, b| out.push(b.smooth_period));
    out
}

/// `HT_PHASOR`: the in-phase and quadrature components `(inPhase, quadrature)`.
pub fn ht_phasor(price: &[f64]) -> (Vec<f64>, Vec<f64>) {
    ht_pass!(price, ht_phasor_as())
}

fn ht_phasor_as<const CAREFUL: bool>(price: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = price.len();
    let mut inphase = vec![f64::NAN; n];
    let mut quad = vec![f64::NAN; n];
    if n <= PERIOD_START {
        return (inphase, quad);
    }
    let mut core = HtCoreState::seed::<CAREFUL>(price, PERIOD_START);
    // PHASOR is also a direct TA-Lib Hilbert-loop output; keep both lines in the same
    // pass but skip the full-history HtBar scratch vector.
    core.steps::<CAREFUL>(price, PERIOD_START..n, |_, i, b| {
        if i >= LB_PERIOD {
            inphase[i] = raise(b.i1, b.lowered);
            quad[i] = raise(b.q1, b.lowered);
        }
    });
    (inphase, quad)
}

/// Single-line `HT_PHASOR` used by directive execution. TA-Lib exposes both
/// arrays, but a directive requests one line at a time; avoid allocating and
/// writing the sibling line on that hot path.
pub fn ht_phasor_line(price: &[f64], quadrature: bool) -> Vec<f64> {
    if price.len() <= LB_PERIOD {
        return vec![f64::NAN; price.len()];
    }
    if crate::range::ordinary(price) {
        ht_phasor_line_as::<false>(price, quadrature)
    } else {
        ht_phasor_line_wide(price, quadrature)
    }
}

#[cold]
#[inline(never)]
fn ht_phasor_line_wide(price: &[f64], quadrature: bool) -> Vec<f64> {
    ht_phasor_line_as::<true>(price, quadrature)
}

fn ht_phasor_line_as<const CAREFUL: bool>(price: &[f64], quadrature: bool) -> Vec<f64> {
    let n = price.len();
    let mut out = crate::buf::OutBuf::warmup(n, LB_PERIOD);
    let mut core = HtCoreState::seed::<CAREFUL>(price, PERIOD_START);
    core.steps::<CAREFUL>(price, PERIOD_START..n, |_, i, b| {
        if i >= LB_PERIOD {
            // SAFETY: `steps` checked its span against `price`, so `i < n`, the buffer's length.
            unsafe { out.set(i, raise(if quadrature { b.q1 } else { b.i1 }, b.lowered)) };
        }
    });
    out.finish()
}

/// `HT_DCPHASE`: the dominant-cycle phase in degrees.
pub fn ht_dcphase(price: &[f64]) -> Vec<f64> {
    ht_pass!(price, ht_dcphase_as())
}

fn ht_dcphase_as<const CAREFUL: bool>(price: &[f64]) -> Vec<f64> {
    let core = ht_core::<CAREFUL>(price, PHASE_START);
    let phase = dcphase_all::<CAREFUL>(&core);
    let mut out = vec![f64::NAN; price.len()];
    if price.len() > LB_PHASE {
        out[LB_PHASE..].copy_from_slice(&phase[LB_PHASE..price.len()]);
    }
    out
}

/// `HT_SINE`: `(sine, leadSine)` where `sine = sin(DCPhase)` and
/// `leadSine = sin(DCPhase + 45°)`.
pub fn ht_sine(price: &[f64]) -> (Vec<f64>, Vec<f64>) {
    ht_pass!(price, ht_sine_as())
}

fn ht_sine_as<const CAREFUL: bool>(price: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let core = ht_core::<CAREFUL>(price, PHASE_START);
    let phase = dcphase_all::<CAREFUL>(&core);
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
pub fn ht_trendline(price: &[f64]) -> Vec<f64> {
    ht_pass!(price, ht_trendline_as())
}

fn ht_trendline_as<const CAREFUL: bool>(price: &[f64]) -> Vec<f64> {
    let n = price.len();
    let mut out = vec![f64::NAN; n];
    if n <= PHASE_START {
        return out;
    }
    let mut core = HtCoreState::seed::<CAREFUL>(price, PHASE_START);
    let mut itrend = ITrend::default();
    core.steps::<CAREFUL>(price, PHASE_START..n, |_, today, b| {
        // TA-Lib's iTrend recurrence is per-bar, but only bars >= LB_PHASE are visible.
        let v = itrend.push::<CAREFUL>(price, today, b);
        if today >= LB_PHASE {
            out[today] = raise(v, b.lowered);
        }
    });
    out
}

/// `HT_TRENDMODE`: `1.0` when the market is trending, `0.0` when cycling.
pub fn ht_trendmode(price: &[f64]) -> Vec<f64> {
    ht_pass!(price, ht_trendmode_as())
}

fn ht_trendmode_as<const CAREFUL: bool>(price: &[f64]) -> Vec<f64> {
    let n = price.len();
    let mut out = vec![f64::NAN; n];
    if n <= PHASE_START {
        return out;
    }
    let mut run = TrendModeRun::seed::<CAREFUL>(price);
    for (today, slot) in out.iter_mut().enumerate().skip(PHASE_START) {
        let trend = run.step_as::<CAREFUL>(price, today);
        if today >= LB_PHASE {
            *slot = trend;
        }
    }
    out
}

/// `MAMA`/`FAMA`: the MESA Adaptive Moving Average and its following adaptive MA,
/// returned as `(mama, fama)`. `fast_limit`/`slow_limit` bound the adaptive alpha
/// (TA-Lib defaults 0.5 / 0.05).
pub fn mama(price: &[f64], fast_limit: f64, slow_limit: f64) -> (Vec<f64>, Vec<f64>) {
    ht_pass!(price, mama_as(fast_limit, slow_limit))
}

fn mama_as<const CAREFUL: bool>(price: &[f64], fast_limit: f64, slow_limit: f64) -> (Vec<f64>, Vec<f64>) {
    let n = price.len();
    let mut mama_out = vec![f64::NAN; n];
    let mut fama_out = vec![f64::NAN; n];
    if n <= PERIOD_START {
        return (mama_out, fama_out);
    }
    let mut average = MamaState::default();
    let mut core = HtCoreState::seed::<CAREFUL>(price, PERIOD_START);
    // TA-Lib advances the Hilbert core and MAMA recurrence in one pass; keeping that
    // order avoids the temporary `HtBar` vector without changing the per-bar state
    // transition used by parity and resume.
    core.steps::<CAREFUL>(price, PERIOD_START..n, |_, i, b| {
        mama_step::<CAREFUL, true>(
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

/// Single-line `MAMA`/`FAMA` used by directive execution. The MAMA line only
/// advances the following average when the continuation state needs it.
pub fn mama_line(price: &[f64], fast_limit: f64, slow_limit: f64, want_fama: bool) -> Vec<f64> {
    mama_pass(price, fast_limit, slow_limit, want_fama, &mut ())
}

/// MAMA batch values and the same terminal state used by row continuation.
pub fn mama_pass(price: &[f64], fast_limit: f64, slow_limit: f64, want_fama: bool, states: &mut impl crate::pass::StateSink) -> Vec<f64> {
    match (crate::range::ordinary(price), want_fama) {
        (true, false) => mama_pass_as::<false, false, _>(price, fast_limit, slow_limit, states),
        (true, true) => mama_pass_as::<false, true, _>(price, fast_limit, slow_limit, states),
        (false, false) => mama_pass_as::<true, false, _>(price, fast_limit, slow_limit, states),
        (false, true) => mama_pass_as::<true, true, _>(price, fast_limit, slow_limit, states),
    }
}

fn mama_pass_as<const CAREFUL: bool, const FAMA: bool, S: crate::pass::StateSink>(price: &[f64], fast_limit: f64, slow_limit: f64, states: &mut S) -> Vec<f64> {
    let n = price.len();
    let mut out = crate::buf::OutBuf::warmup(n, LB_PERIOD);
    if n <= PERIOD_START {
        return out.finish();
    }
    let mut average = MamaState::default();
    let mut core = HtCoreState::seed::<CAREFUL>(price, PERIOD_START);
    let mut from = PERIOD_START;
    while from < n {
        let end = states.next_end(from + 1, n);
        core.steps::<CAREFUL>(price, from..end, |_, i, b| {
            if CAREFUL || FAMA || S::CAPTURE {
                mama_step::<CAREFUL, true>(&b, price[i], fast_limit, slow_limit, &mut average);
            } else {
                mama_step::<CAREFUL, false>(&b, price[i], fast_limit, slow_limit, &mut average);
            }
            if i >= LB_PERIOD {
                // SAFETY: `steps` checked its span against `price`, so `i < n`, the buffer's length.
                unsafe { out.set(i, average.value(FAMA)) };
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

/// Capture [`HtCoreState`] after a full core pass over `price` (state as of bar
/// `n-1`). `None` for a series at/under the warm-up (no resumable state). Shared by
/// the core-only outputs (DCPERIOD / PHASOR) whose state is exactly the core.
fn ht_core_final_state(price: &[f64]) -> Option<Vec<f64>> {
    ht_pass!(price, ht_core_final_state_as())
}

fn ht_core_final_state_as<const CAREFUL: bool>(price: &[f64]) -> Option<Vec<f64>> {
    let n = price.len();
    if n <= PERIOD_START {
        return None;
    }
    let mut core = HtCoreState::seed::<CAREFUL>(price, PERIOD_START);
    core.steps::<CAREFUL>(price, PERIOD_START..n, |_, _, _| {});
    Some(core.serialize())
}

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

/// Final state for `HT_DCPERIOD` / `HT_PHASOR` (both read only the core's per-bar
/// outputs): exactly [`HtCoreState`].
pub fn ht_core_state(price: &[f64]) -> Option<Vec<f64>> {
    ht_core_final_state(price)
}

/// Resume `HT_DCPERIOD` over `[from, n)`: step the core, emit `smooth_period`,
/// masked under `LB_PERIOD` like the full compute (a bar index there is reachable
/// once missing rows shift the warm-up).
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn ht_dcperiod_resume(
    price: &[f64],
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let mut core = ht_core_resume_setup::<false>(state, from, price.len(), PERIOD_START, 0)?;
    let n = price.len();
    out.reserve(n.saturating_sub(from));
    for today in from..n {
        let p = core.step(price, today).smooth_period;
        out.push(masked(today, LB_PERIOD, p));
    }
    Some(core.serialize())
}

/// Continue `HT_DCPERIOD` for one row, writing the new core state into `next`.
pub fn ht_dcperiod_resume_one(price: &[f64], row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if row >= price.len() || next.len() != CORE_STATE_LEN {
        return None;
    }
    let mut core = ht_core_resume_setup::<false>(state, row, price.len(), PERIOD_START, 0)?;
    let bar = core.step(price, row);
    core.write_state(next);
    Some(masked(row, LB_PERIOD, bar.smooth_period))
}

/// Resume `HT_PHASOR` over `[from, n)`, emitting the in-phase (`quad == false`) or
/// quadrature (`quad == true`) component.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn ht_phasor_resume(
    price: &[f64],
    quad: bool,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let mut core = ht_core_resume_setup::<false>(state, from, price.len(), PERIOD_START, 0)?;
    let n = price.len();
    out.reserve(n.saturating_sub(from));
    for today in from..n {
        let b = core.step(price, today);
        out.push(masked(today, LB_PERIOD, raise(if quad { b.q1 } else { b.i1 }, b.lowered)));
    }
    Some(core.serialize())
}

/// Final state for `HT_DCPHASE` / `HT_SINE`: the core followed by the [`DcPhase`]
/// accumulator (`DCPHASE_STATE_LEN` words). `None` under the warm-up.
fn ht_dcphase_final_state(price: &[f64]) -> Option<Vec<f64>> {
    ht_pass!(price, ht_dcphase_final_state_as())
}

fn ht_dcphase_final_state_as<const CAREFUL: bool>(price: &[f64]) -> Option<Vec<f64>> {
    let n = price.len();
    if n <= PHASE_START {
        return None;
    }
    let mut core = HtCoreState::seed::<CAREFUL>(price, PHASE_START);
    let mut dc = DcPhase::new();
    let mut v = Vec::with_capacity(CORE_STATE_LEN + DCPHASE_STATE_LEN);
    for today in PHASE_START..n {
        let b = core.step_as::<CAREFUL>(price, today);
        let _ = dc.bar::<CAREFUL>(b);
    }
    v.extend(core.serialize());
    dc.push_state(&mut v);
    Some(v)
}

/// Final state for `HT_DCPHASE` (alias used by the dispatch table).
pub fn ht_dcphase_state(price: &[f64]) -> Option<Vec<f64>> {
    ht_dcphase_final_state(price)
}

/// Resume `HT_DCPHASE` over `[from, n)`: step the core, push each smoothed bar
/// through the carried [`DcPhase`], emit the phase (masked under `LB_PHASE`).
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn ht_dcphase_resume(
    price: &[f64],
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let mut core = ht_core_resume_setup::<false>(state, from, price.len(), PHASE_START, DCPHASE_STATE_LEN)?;
    let mut off = CORE_STATE_LEN;
    let mut dc = DcPhase::from_state_in::<false>(state, &mut off)?;
    let n = price.len();
    out.reserve(n.saturating_sub(from));
    for today in from..n {
        let b = core.step(price, today);
        out.push(masked(today, LB_PHASE, dc.bar::<true>(b)));
    }
    let mut v = core.serialize();
    dc.push_state(&mut v);
    Some(v)
}

/// Final state for `HT_SINE` — identical to [`ht_dcphase_state`] (sine/leadSine are
/// pure functions of the DC phase, carrying no extra state).
pub fn ht_sine_state(price: &[f64]) -> Option<Vec<f64>> {
    ht_dcphase_final_state(price)
}

/// Resume `HT_SINE` over `[from, n)`, emitting `sin(phase)` (`lead == false`) or
/// `sin(phase + 45°)` (`lead == true`).
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn ht_sine_resume(
    price: &[f64],
    lead: bool,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    let mut core = ht_core_resume_setup::<false>(state, from, price.len(), PHASE_START, DCPHASE_STATE_LEN)?;
    let mut off = CORE_STATE_LEN;
    let mut dc = DcPhase::from_state_in::<false>(state, &mut off)?;
    let n = price.len();
    out.reserve(n.saturating_sub(from));
    for today in from..n {
        let b = core.step(price, today);
        let phase = dc.bar::<true>(b);
        let v = if lead {
            ((phase + 45.0) * DEG2RAD).sin()
        } else {
            (phase * DEG2RAD).sin()
        };
        out.push(masked(today, LB_PHASE, v));
    }
    let mut v = core.serialize();
    dc.push_state(&mut v);
    Some(v)
}

/// Final state for `HT_TRENDLINE`: the core followed by the [`ITrend`] triple. The
/// price-window average reads raw `price[today-j]` (`j < dcPeriod <= SMOOTH_PRICE_SIZE`),
/// in range on a resume guarded by `from >= SMOOTH_PRICE_SIZE`. `None` under the warm-up.
fn ht_trendline_final_state(price: &[f64]) -> Option<Vec<f64>> {
    ht_pass!(price, ht_trendline_final_state_as())
}

fn ht_trendline_final_state_as<const CAREFUL: bool>(price: &[f64]) -> Option<Vec<f64>> {
    let n = price.len();
    if n <= PHASE_START {
        return None;
    }
    let mut core = HtCoreState::seed::<CAREFUL>(price, PHASE_START);
    let mut itrend = ITrend::default();
    for today in PHASE_START..n {
        let b = core.step_as::<CAREFUL>(price, today);
        let _ = itrend.push::<CAREFUL>(price, today, b);
    }
    Some(core.serialize_with_tail(&itrend.words()))
}

/// Final state for `HT_TRENDLINE` (alias used by the dispatch table).
pub fn ht_trendline_state(price: &[f64]) -> Option<Vec<f64>> {
    ht_trendline_final_state(price)
}

/// Resume `HT_TRENDLINE` over `[from, n)`: step the core and the carried [`ITrend`].
/// Guarded by `from >= SMOOTH_PRICE_SIZE` so the raw-price window is fully in range
/// (and the dominant-cycle window is complete) on a head-dropping slice.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn ht_trendline_resume(
    price: &[f64],
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from < SMOOTH_PRICE_SIZE {
        return None;
    }
    let mut core = ht_core_resume_setup::<false>(state, from, price.len(), PHASE_START, ITrend::STATE_LEN)?;
    let mut off = CORE_STATE_LEN;
    let mut itrend = ITrend::from_state_in::<false>(state, &mut off)?;
    let n = price.len();
    out.reserve(n.saturating_sub(from));
    for today in from..n {
        let b = core.step(price, today);
        out.push(masked(today, LB_PHASE, raise(itrend.push::<true>(price, today, b), b.lowered)));
    }
    Some(core.serialize_with_tail(&itrend.words()))
}

/// `HT_TRENDMODE`'s trend / cycle decision state: the days since the last SineWave
/// crossing, the previous bar's DC phase, and the previous bar's sine / lead sine —
/// carried as values, as TA-Lib carries them (both start at `0`, so the first
/// recurrence bar compares against `0 / 0`, not against `sin(0°) / sin(45°)`).
#[derive(Clone, Copy, Default)]
struct TrendMode {
    days_in_trend: i32,
    prev_phase: f64,
    sine: f64,
    lead: f64,
}

impl TrendMode {
    const STATE_LEN: usize = 4;

    /// One bar's decision from its DC phase, smoothed period, smoothed price and
    /// trendline (TA-Lib `HT_TRENDMODE`). Assume trend; demote to cycle on a fresh
    /// SineWave crossing, when too few days have elapsed since the last crossing, or
    /// when the phase advances at roughly the dominant-cycle rate; a strong
    /// price / trendline divergence forces trend mode.
    #[inline]
    fn decide(&mut self, phase: f64, smooth_period: f64, smoothed: f64, trend_line: f64) -> i32 {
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
struct TrendModeRun {
    core: HtCoreState,
    dc: DcPhase,
    itrend: ITrend,
    mode: TrendMode,
}

impl TrendModeRun {
    const STATE_LEN: usize = CORE_STATE_LEN + DCPHASE_STATE_LEN + ITrend::STATE_LEN + TrendMode::STATE_LEN;

    /// The recurrence positioned at bar [`PHASE_START`]; requires `price.len() > PHASE_START`.
    fn seed<const CAREFUL: bool>(price: &[f64]) -> Self {
        TrendModeRun {
            core: HtCoreState::seed::<CAREFUL>(price, PHASE_START),
            dc: DcPhase::new(),
            itrend: ITrend::default(),
            mode: TrendMode::default(),
        }
    }

    /// Bar `today`'s trend mode (`1.0` / `0.0`), advancing every part.
    #[inline]
    fn step_as<const CAREFUL: bool>(&mut self, price: &[f64], today: usize) -> f64 {
        let bar = self.core.step_as::<CAREFUL>(price, today);
        self.read::<CAREFUL>(price, today, bar)
    }

    fn step(&mut self, price: &[f64], today: usize) -> f64 {
        let bar = self.core.step(price, today);
        self.read::<true>(price, today, bar)
    }

    #[inline]
    fn read<const CAREFUL: bool>(&mut self, price: &[f64], today: usize, b: HtBar) -> f64 {
        let phase = self.dc.bar::<CAREFUL>(b);
        let trend_line = self.itrend.push::<CAREFUL>(price, today, b);
        self.mode.decide(phase, b.smooth_period, b.smoothed, trend_line) as f64
    }

    fn serialize(&self) -> Vec<f64> {
        let mut v = self.core.serialize();
        self.dc.push_state(&mut v);
        self.itrend.push_state(&mut v);
        let m = &self.mode;
        v.extend_from_slice(&[m.days_in_trend as f64, m.prev_phase, m.sine, m.lead]);
        v
    }

    /// Inverse of [`serialize`](Self::serialize) for a resume at `from`; `None` at or
    /// before the warm-up, or for a state of the wrong length, a forged cursor or a day
    /// count that is not one.
    fn deserialize_in<const COMPLETE: bool>(state: &[f64], from: usize, len: usize) -> Option<Self> {
        if state.len() != Self::STATE_LEN {
            return None;
        }
        let core = ht_core_resume_setup::<COMPLETE>(state, from, len, PHASE_START, Self::STATE_LEN - CORE_STATE_LEN)?;
        let mut off = CORE_STATE_LEN;
        let dc = DcPhase::from_state_in::<COMPLETE>(state, &mut off)?;
        let itrend = ITrend::from_state_in::<COMPLETE>(state, &mut off)?;
        let &[days, prev_phase, sine, lead] = &state[off..] else { return None };
        let days = crate::guard::decode_state_count(days).and_then(|days| i32::try_from(days).ok())?;
        let unit = |v: f64| (-1.0..=1.0).contains(&v) || (!COMPLETE && v.is_nan());
        if (COMPLETE && !prev_phase.is_finite()) || !unit(sine) || !unit(lead) {
            return None;
        }
        let mode = TrendMode { days_in_trend: days, prev_phase, sine, lead };
        Some(TrendModeRun { core, dc, itrend, mode })
    }
}

/// Final state for `HT_TRENDMODE` ([`TrendModeRun`]'s). `None` under the warm-up.
pub fn ht_trendmode_state(price: &[f64]) -> Option<Vec<f64>> {
    ht_pass!(price, ht_trendmode_state_as())
}

fn ht_trendmode_state_as<const CAREFUL: bool>(price: &[f64]) -> Option<Vec<f64>> {
    let n = price.len();
    if n <= PHASE_START {
        return None;
    }
    let mut run = TrendModeRun::seed::<CAREFUL>(price);
    for today in PHASE_START..n {
        let _ = run.step_as::<CAREFUL>(price, today);
    }
    Some(run.serialize())
}

/// Resume `HT_TRENDMODE` over `[from, n)` from the carried [`TrendModeRun`], emitting
/// `0.0` / `1.0`. Guarded by `from >= SMOOTH_PRICE_SIZE` (trendline window).
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn ht_trendmode_resume(
    price: &[f64],
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    if from < SMOOTH_PRICE_SIZE {
        return None;
    }
    let mut run = TrendModeRun::deserialize_in::<false>(state, from, price.len())?;
    let n = price.len();
    out.reserve(n.saturating_sub(from));
    out.extend((from..n).map(|today| masked(today, LB_PHASE, run.step(price, today))));
    Some(run.serialize())
}

/// Final state for `MAMA`/`FAMA`: core ‖ `[mama, fama, prev_phase, scale]`. The adaptive
/// `alpha` is a pure function of the (carried) core's `i1`/`q1`, so only the two
/// running averages and the previous phase are carried. `None` under the warm-up.
fn mama_final_state(price: &[f64], fast_limit: f64, slow_limit: f64) -> Option<Vec<f64>> {
    ht_pass!(price, mama_final_state_as(fast_limit, slow_limit))
}

fn mama_final_state_as<const CAREFUL: bool>(price: &[f64], fast_limit: f64, slow_limit: f64) -> Option<Vec<f64>> {
    let n = price.len();
    if n <= PERIOD_START {
        return None;
    }
    let mut core = HtCoreState::seed::<CAREFUL>(price, PERIOD_START);
    let mut average = MamaState::default();
    for today in PERIOD_START..n {
        let b = core.step_as::<CAREFUL>(price, today);
        mama_step::<CAREFUL, true>(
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
pub fn mama_state(price: &[f64], fast_limit: f64, slow_limit: f64) -> Option<Vec<f64>> {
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
fn mama_step<const CAREFUL: bool, const FOLLOW: bool>(
    b: &HtBar,
    price_today: f64,
    fast_limit: f64,
    slow_limit: f64,
    average: &mut MamaState,
) {
    let alpha = mama_alpha(b, fast_limit, slow_limit, &mut average.phase);
    if CAREFUL {
        average.rescale(price_today, b.lowered);
    }
    let price = if CAREFUL { volas_numeric::ieee::shift(price_today, -average.scale) } else { price_today };
    average.mama = Weighted::new(alpha).plain(average.mama, price);
    if FOLLOW {
        average.fama = Weighted::new(0.5 * alpha).plain(average.fama, average.mama);
    }
}

/// Advance `average.mama` under `scale` while keeping the Hilbert core in raw
/// price units and `fama` in plain units so their slower decays (`0.8^t` and
/// `0.75^t`) neither overflow nor hold back `mama`'s `DecayScale`.
fn mama_step_scaled(
    b: &HtBar,
    price_today: f64,
    fast_limit: f64,
    slow_limit: f64,
    average: &mut MamaState,
    scale: &mut DecayScale,
) -> f64 {
    let alpha = mama_alpha(b, fast_limit, slow_limit, &mut average.phase);
    let carried = if *scale == DecayScale::PLAIN {
        Magnitude::of(DecayScale::PLAIN.convert_shifted(average.mama, average.scale))
    } else {
        Magnitude::of(average.mama)
    };
    let desired = scale.for_step(carried, Magnitude::of(price_today));
    if desired == DecayScale::PLAIN {
        if *scale != DecayScale::PLAIN {
            average.mama = DecayScale::PLAIN.convert(average.mama, *scale);
            *scale = DecayScale::PLAIN;
        }
        average.rescale(price_today, b.lowered);
        let price = volas_numeric::ieee::shift(price_today, -average.scale);
        average.mama = Weighted::new(alpha).plain(average.mama, price);
        average.fama = Weighted::new(0.5 * alpha).plain(average.fama, average.mama);
        average.value(false)
    } else {
        if *scale != desired {
            if *scale == DecayScale::PLAIN {
                average.mama = desired.convert_shifted(average.mama, average.scale);
                average.fama = DecayScale::PLAIN.convert_shifted(average.fama, average.scale);
                average.scale = 0;
            } else {
                average.mama = desired.convert(average.mama, *scale);
            }
            *scale = desired;
        }
        let price = desired.input(price_today);
        average.mama = Weighted::new(alpha).plain(average.mama, price);
        average.fama = Weighted::new(0.5 * alpha).plain(average.fama, DecayScale::PLAIN.convert(average.mama, desired));
        average.mama
    }
}

#[derive(Default)]
struct MamaState {
    mama: f64,
    fama: f64,
    phase: f64,
    scale: i32,
}

impl MamaState {
    const WORDS: usize = 4;

    #[cold]
    fn rescale(&mut self, price: f64, core_scale: i32) {
        let magnitude = self.mama.abs().max(self.fama.abs());
        let top = volas_numeric::ieee::shift(magnitude, self.scale).max(price.abs());
        let scale = if top != 0.0 && top < PRICE_LOW { -64 }
            else if core_scale > 0 || top > PRICE_HIGH { 64 } else { 0 };
        if scale != self.scale {
            let change = self.scale - scale;
            self.mama = volas_numeric::ieee::shift(self.mama, change);
            self.fama = volas_numeric::ieee::shift(self.fama, change);
            self.scale = scale;
        }
    }

    #[inline]
    fn value(&self, following: bool) -> f64 {
        let value = if following { self.fama } else { self.mama };
        if self.scale == 0 { value } else { volas_numeric::ieee::shift(value, self.scale) }
    }

    fn words(&self) -> [f64; Self::WORDS] {
        [self.mama, self.fama, self.phase, f64::from(self.scale)]
    }

    fn read_in<const COMPLETE: bool>(tail: &[f64]) -> Option<Self> {
        let &[mama, fama, phase, scale] = tail else { return None; };
        let finite = !COMPLETE || (mama.is_finite() && fama.is_finite() && phase.is_finite());
        if !finite || !matches!(scale, -64.0 | 0.0 | 64.0) { return None; }
        Some(Self { mama, fama, phase, scale: scale as i32 })
    }
}

/// Resume `MAMA`/`FAMA` over `[from, n)`, emitting `mama` (`want_fama == false`) or
/// `fama` (`want_fama == true`), masked under `LB_PERIOD` like the full compute.
/// Appends rows `[from, n)` to `out` and returns the carried state.
pub fn mama_resume(
    price: &[f64],
    fast_limit: f64,
    slow_limit: f64,
    want_fama: bool,
    from: usize,
    state: &[f64],
    out: &mut Vec<f64>,
) -> Option<Vec<f64>> {
    out.reserve(price.len().saturating_sub(from));
    mama_continue::<false>(price, fast_limit, slow_limit, from, state, |today, average| {
        out.push(masked(today, LB_PERIOD, average.value(want_fama)));
    })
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
        mama_step::<true, true>(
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
pub fn mama_resume_one(price: &[f64], fast: f64, slow: f64, fama_line: bool, row: usize, state: &[f64], next: &mut [f64]) -> Option<f64> {
    if state.len() != MAMA_STATE_LEN || next.len() != MAMA_STATE_LEN || row >= price.len() { return None; }
    let mut core = ht_core_resume_setup::<false>(state, row, price.len(), PERIOD_START, MamaState::WORDS)?;
    let mut average = MamaState::read_in::<false>(&state[CORE_STATE_LEN..])?;
    let bar = core.step(price, row);
    mama_step::<true, true>(&bar, price[row], fast, slow, &mut average);
    core.write_state(&mut next[..CORE_STATE_LEN]);
    next[CORE_STATE_LEN..].copy_from_slice(&average.words());
    Some(masked(row, LB_PERIOD, average.value(fama_line)))
}

#[doc(hidden)]
pub fn ht_core_state_admits(state: &[f64]) -> bool {
    <&[f64; CORE_STATE_LEN]>::try_from(state).ok().and_then(HtCoreState::deserialize_in::<true>).is_some()
}
#[doc(hidden)]
pub fn ht_dcphase_state_admits(state: &[f64]) -> bool {
    state.len() == CORE_STATE_LEN + DCPHASE_STATE_LEN
        && ht_core_state_admits(&state[..CORE_STATE_LEN])
        && DcPhase::from_state_in::<true>(state, &mut { CORE_STATE_LEN }).is_some()
}
#[doc(hidden)]
pub fn ht_trendline_state_admits(state: &[f64]) -> bool {
    state.len() == CORE_STATE_LEN + ITrend::STATE_LEN
        && ht_core_state_admits(&state[..CORE_STATE_LEN])
        && ITrend::from_state_in::<true>(state, &mut { CORE_STATE_LEN }).is_some()
}
#[doc(hidden)]
pub fn ht_trendmode_state_admits(state: &[f64]) -> bool {
    TrendModeRun::deserialize_in::<true>(state, PHASE_START + 1, PHASE_START + 1).is_some()
}
#[doc(hidden)]
pub fn mama_state_admits(state: &[f64]) -> bool {
    state.len() == MAMA_STATE_LEN
        && ht_core_state_admits(&state[..CORE_STATE_LEN])
        && MamaState::read_in::<true>(&state[CORE_STATE_LEN..]).is_some()
}

/// A persisted scaled MAMA state must carry `MamaState.scale == 0` whenever
/// `DecayScale` owns the scaling, preventing conflicting dual scales.
pub(crate) fn mama_admits_scaled(state: &[f64], scale: DecayScale) -> bool {
    mama_state_admits(state) && (scale == DecayScale::PLAIN || state[MAMA_STATE_LEN - 1] == 0.0)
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
    let Some(core) = kernel.get(..CORE_STATE_LEN).and_then(|s| s.try_into().ok()).and_then(HtCoreState::deserialize_in::<true>) else { return false };
    let Some(average) = MamaState::read_in::<true>(&kernel[CORE_STATE_LEN..]) else { return false };
    core.within_magnitude(limit) && average.mama.abs() < limit && average.fama.abs() < limit
}

/// Seed MAMA over its 33-row window with `mama` carried under `DecayScale`.
#[cold]
#[inline(never)]
pub(crate) fn mama_seed_scaled(
    price: &[f64; MAMA_LOOKBACK + 1], fast_limit: f64, slow_limit: f64,
    kernel: &mut [f64; MAMA_STATE_LEN],
) -> (f64, DecayScale) {
    let mut core = HtCoreState::seed::<true>(price, PERIOD_START);
    let mut average = MamaState::default();
    let mut scale = DecayScale::PLAIN;
    let mut value = f64::NAN;
    for today in PERIOD_START..price.len() {
        let bar = core.step(price, today);
        value = mama_step_scaled(&bar, price[today], fast_limit, slow_limit, &mut average, &mut scale);
    }
    core.write_state(&mut kernel[..CORE_STATE_LEN]);
    kernel[CORE_STATE_LEN..].copy_from_slice(&average.words());
    (value, scale)
}

/// Step one MAMA row with `mama` carried under `DecayScale`, staging into `next`.
#[cold]
#[inline(never)]
pub(crate) fn mama_step_one_scaled(
    price: &[f64], fast_limit: f64, slow_limit: f64, row: usize,
    state: &[f64], mut scale: DecayScale, next: &mut [f64],
) -> Option<(f64, DecayScale)> {
    let mut core = ht_core_resume_setup::<true>(state, row, price.len(), PERIOD_START, MamaState::WORDS)?;
    let mut average = MamaState::read_in::<true>(&state[CORE_STATE_LEN..])?;
    if scale != DecayScale::PLAIN && average.scale != 0 {
        return None;
    }
    let bar = core.step(price, row);
    let value = mama_step_scaled(&bar, price[row], fast_limit, slow_limit, &mut average, &mut scale);
    core.write_state(&mut next[..CORE_STATE_LEN]);
    next[CORE_STATE_LEN..].copy_from_slice(&average.words());
    Some((value, scale))
}


#[cfg(test)]
#[path = "hilbert_tests.rs"]
mod hilbert_tests;
