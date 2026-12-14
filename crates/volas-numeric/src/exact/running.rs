//! Running-window schedules and the streamed sliding mean over exact sums.

use super::{Csum, ExactExpansion};
use crate::ieee::{two_diff, two_prod, two_sum};
use crate::partials::ordinary;
use crate::{SpillBudget, SpillExhausted};

/// Whether the row at absolute position `pos` re-anchors a running sum over a window
/// of `period` rows: its position is a multiple of the window length.
#[inline(always)]
pub fn anchors_at(pos: usize, period: usize) -> bool {
    period != 0 && pos.is_multiple_of(period)
}

/// The re-anchoring schedule of a running sum over `period`-row windows, row by row
/// from a given absolute position — [`anchors_at`] without a division per row.
#[derive(Clone, Copy, Debug)]
pub struct Anchors {
    period: usize,
    left: usize,
}

impl Anchors {
    /// The schedule for rows from absolute position `pos` on (`period > 0`).
    #[inline]
    pub fn from(pos: usize, period: usize) -> Self {
        let r = pos % period;
        Anchors { period, left: if r == 0 { 0 } else { period - r } }
    }

    /// Advance one row: whether it re-anchors ([`anchors_at`] of its position).
    #[inline(always)]
    pub fn step(&mut self) -> bool {
        let hit = self.left == 0;
        self.left = if hit { self.period - 1 } else { self.left - 1 };
        hit
    }
}

/// A compensated sliding mean over a series that arrives one value at a time from its
/// first finite value on — for fused kernels that smooth a line they produce
/// themselves. A `W`-row window: add the new value, drop the one `W` back, re-sum the
/// window where the sum went inexact, and read the mean once `W` values are in.
/// Bit-identical to `sma` over the same series.
#[derive(Clone, Copy, Debug)]
pub struct StreamMean<const W: usize> {
    ring: [f64; W],
    count: usize,
    sum: Csum,
    clean: bool,
}

impl<const W: usize> Default for StreamMean<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const W: usize> StreamMean<W> {
    /// No values yet.
    pub fn new() -> Self {
        StreamMean { ring: [0.0; W], count: 0, sum: Csum::default(), clean: true }
    }

    /// Take the next value under `budget`, re-summing the window with an exact
    /// expansion if the compensated sum goes inexact. On `Err(SpillExhausted)`,
    /// the window state is left unchanged. Read the current mean via [`mean`](Self::mean).
    #[inline(always)]
    pub fn try_push(&mut self, x: f64, budget: Option<&SpillBudget>) -> Result<(), SpillExhausted> {
        let slot = self.count % W;
        let mut next_sum = self.sum;
        next_sum.add(x);
        if self.count >= W {
            next_sum.sub(self.ring[slot]);
        }
        let next_count = self.count + 1;
        let mut next_clean = self.clean;
        if !next_sum.is_exact() {
            next_clean &= next_sum.value().is_finite();
            let m = next_count.min(W);
            let start = next_count - m;
            next_sum = Csum::try_of(
                (0..m).map(|k| {
                    let idx = (start + k) % W;
                    if idx == slot { x } else { self.ring[idx] }
                }),
                budget,
            )?;
        }
        self.ring[slot] = x;
        self.count = next_count;
        self.sum = next_sum;
        self.clean = next_clean;
        Ok(())
    }

    /// Test-only helper: push without a spill budget and return the current mean.
    #[cfg(test)]
    pub(crate) fn push(&mut self, x: f64) -> Option<f64> {
        self.try_push(x, None).expect("test StreamMean::push");
        self.mean()
    }

    /// The current mean once the window is full.
    #[inline(always)]
    pub fn mean(&self) -> Option<f64> {
        (self.count >= W).then(|| self.sum.mean(W as f64))
    }

    /// Whether the sum never went non-finite (the fast path's validity).
    pub fn finite(&self) -> bool {
        self.clean && self.sum.value().is_finite()
    }
}

/// Fast-path certified rounding of `n·Σab − Σa·Σb` from exact two-word sums `a = (ah, al)`,
/// `b = (bh, bl)` and exact product sums `sab` (`Σab`).
///
/// Returns `Some(est)` only when every intermediate error-free transform is exact and the
/// rigorous upper bound on the low-order tail rounding error proves the exact real comoment
/// lies strictly closer to `est` than to either adjacent `f64` rounding midpoint — guaranteeing
/// bit-for-bit agreement with exact `Wide` / rational evaluation. Returns `None` whenever the
/// inputs are non-exact, non-finite, near zero/subnormal, near a midpoint, or suffer heavy
/// cancellation, signaling the caller to fall back to exact `Wide` arithmetic.
#[inline(always)]
pub fn certified_comoment(
    n: f64,
    a: (f64, f64),
    b: (f64, f64),
    sab: &[Csum],
) -> Option<f64> {
    const MIN_SCALE: f64 = f64::from_bits((1023 - 850) << 52);
    const MIN_PROD: f64 = f64::from_bits((1023 - 900) << 52);
    const MIN_EST: f64 = f64::from_bits((1023 - 900) << 52);
    // 64 * 2^-53 = 2^-47: conservative margin over the low-order tail rounding bound.
    const ERR_FACTOR: f64 = f64::from_bits((1023 - 47) << 52);
    const MIN_ERR: f64 = f64::from_bits((1023 - 1000) << 52);

    if !n.is_finite() || n <= 0.0 || sab.is_empty() || sab.len() > 4 {
        return None;
    }
    let (ah, al) = a;
    let (bh, bl) = b;
    if !ah.is_finite() || !al.is_finite() || !bh.is_finite() || !bl.is_finite() {
        return None;
    }
    if !sab[0].is_exact() {
        return None;
    }
    let (p0_h, p0_l) = sab[0].words();
    if !p0_h.is_finite() || !p0_l.is_finite() {
        return None;
    }

    let (np_hi, np_lo) = two_prod(n, p0_h);
    let (ab_hi, ab_lo) = two_prod(ah, bh);
    if !np_hi.is_finite() || !ab_hi.is_finite() {
        return None;
    }
    if (p0_h != 0.0 && np_hi.abs() < MIN_PROD)
        || (ah != 0.0 && bh != 0.0 && ab_hi.abs() < MIN_PROD)
    {
        return None;
    }

    let scale = np_hi.abs().max(ab_hi.abs());
    if !scale.is_finite() || scale < MIN_SCALE {
        return None;
    }

    let (d_hi, d_lo) = two_diff(np_hi, ab_hi);
    if !d_hi.is_finite() {
        return None;
    }

    let mut q_lo = p0_l;
    let mut q_lo_abs = p0_l.abs();
    for s in &sab[1..] {
        if !s.is_exact() {
            return None;
        }
        let (sh, sl) = s.words();
        if !sh.is_finite() || !sl.is_finite() {
            return None;
        }
        q_lo = (q_lo + sh) + sl;
        q_lo_abs += sh.abs() + sl.abs();
    }

    let al_bh = al * bh;
    let ah_bl = ah * bl;
    let al_bl = al * bl;
    let p_ab_lo = ah.mul_add(bl, al_bh);
    let cross_lo = n.mul_add(q_lo, -p_ab_lo);
    let tail = (d_lo + (np_lo - ab_lo)) + (cross_lo - al_bl);
    if !tail.is_finite() {
        return None;
    }

    let (est, rem) = two_sum(d_hi, tail);
    let abs_est = est.abs();
    if !abs_est.is_finite() || abs_est < MIN_EST {
        return None;
    }

    let tail_mag = d_lo.abs()
        + np_lo.abs()
        + ab_lo.abs()
        + n * q_lo_abs
        + ah_bl.abs()
        + al_bh.abs()
        + al_bl.abs();
    let bound = tail_mag * ERR_FACTOR + MIN_ERR;
    let half_step = 0.5 * (abs_est - abs_est.next_down());
    if bound.is_finite() && bound < half_step && rem.abs() < (half_step - bound).next_down() {
        Some(est)
    } else {
        None
    }
}

/// `n·Σab − Σa·Σb` over a window of `n` rows — `n²` times its co-moment `Σ(a − ā)(b −
/// b̄)` (with `a = b`, `n²` times its sum of squared deviations) — from the window's
/// exact sums: `a` and `b` the canonical words of `Σa` and `Σb` ([`Csum::words`]; an
/// exact constant `c` is `(c, 0)`), and `Σab` as the total of `sab` (the products' sums
/// split as [`two_prod`] splits each product, or one exact sum).
///
/// Uses [`certified_comoment`] on the fast path and falls back to an [`ExactExpansion`]
/// sum of every partial product whenever the rounding midpoint cannot be certified.
#[inline(always)]
pub fn comoment(n: f64, a: (f64, f64), b: (f64, f64), sab: &[Csum]) -> f64 {
    ordinary(try_comoment(n, a, b, sab, None))
}

#[inline(always)]
pub fn try_comoment(
    n: f64,
    a: (f64, f64),
    b: (f64, f64),
    sab: &[Csum],
    budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    if let Some(est) = certified_comoment(n, a, b, sab) {
        return Ok(est);
    }
    try_comoment_exact(n, a, b, sab, budget)
}

#[cold]
fn try_comoment_exact(
    n: f64,
    (ah, al): (f64, f64),
    (bh, bl): (f64, f64),
    sab: &[Csum],
    budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let mut exact = ExactExpansion::with_budget(budget);
    for (h, l) in sab.iter().map(Csum::words) {
        for w in [h, l] {
            let (p, e) = two_prod(n, w);
            exact.try_add(p)?;
            exact.try_add(e)?;
        }
    }
    for x in [ah, al] {
        for y in [bh, bl] {
            let (p, e) = two_prod(-x, y);
            exact.try_add(p)?;
            exact.try_add(e)?;
        }
    }
    Ok(exact.try_csum_words()?.0)
}
