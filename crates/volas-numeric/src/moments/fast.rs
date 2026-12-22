//! Zero-allocation, 0.5-ULP-certified sliding dispersion accumulator.
//!
//! Maintains anchored double-double running sums `(S1, S2)` with rigorous
//! IEEE-754 running error bounds on the hot path and falls back to exact
//! stack-allocated [`FixedVariance`] arithmetic whenever any input leaves the
//! safe moment band or the certification margin cannot prove single-rounding
//! agreement with exact rational evaluation.

use crate::ieee::{two_diff, two_prod, two_sum, MOMENT_HIGH, MOMENT_LOW};

use super::dispersion::{CertifiedMoments, Dispersion};
use super::fixed::FixedVariance;

/// Windows up to this length use a stack-local temporary [`FixedVariance`] on
/// fallback so a single tie or transient out-of-band value does not permanently
/// degrade the accumulator. Larger windows upgrade to `Mode::Exact` so every
/// subsequent row remains O(1).
const SMALL_WINDOW_LIMIT: usize = 256;

/// Maximum running operations before forcing a re-anchor (`2^48 * 2^-53 = 2^-5`,
/// keeping the running error accumulator within a small constant factor of exact).
const MAX_OPS: u64 = 1u64 << 48;

/// Binary64 unit roundoff `2^-53`.
const U: f64 = f64::from_bits((1023 - 53) << 52);

/// Conservative factor `2^-50 = 8 * U` applied to running error accumulators
/// `s1_err` and `s2_err` to cover both Higham's accumulation factor (`<= 32/31`
/// for `ops < 2^48`) and rounding in the bound calculation itself.
const ERR_ACC_FACTOR: f64 = f64::from_bits((1023 - 50) << 52);

/// Conservative factor `2^-47 = 64 * U` over low-order tail rounding terms.
const TAIL_ERR_FACTOR: f64 = f64::from_bits((1023 - 47) << 52);

/// Lower normal threshold `2^-900` ensuring certified outputs and intermediate
/// FMA residuals stay well above subnormal underflow.
const MIN_VAL: f64 = f64::from_bits((1023 - 900) << 52);

/// Floor error term `2^-1000` absorbing any subnormal rounding (`<= 2^-1074`)
/// while remaining far below `0.5 * ulp(MIN_VAL) = 2^-954`.
const MIN_ERR: f64 = f64::from_bits((1023 - 1000) << 52);

/// Smallest positive subnormal `2^-1074`.
const MIN_SUB: f64 = f64::from_bits(1);

/// Safety multiplier `1 + 2^-4` absorbing rounding in error-bound expressions.
const BOUND_FUDGE: f64 = 1.0625;

/// Branchless check for `x == 0.0 || (MOMENT_LOW <= |x| && |x| <= MOMENT_HIGH)`.
/// Returns `false` for non-finite values, subnormals, and out-of-band normals.
#[inline(always)]
fn in_moment_band(x: f64) -> bool {
    const LOW: u64 = MOMENT_LOW.to_bits();
    const HIGH: u64 = MOMENT_HIGH.to_bits();
    let mag = x.abs().to_bits();
    (mag == 0) | (mag.wrapping_sub(LOW) <= HIGH - LOW)
}

/// Exact integer denominator for `M2 / D` when it fits exactly in binary64 (`<= 2^53`).
#[inline(always)]
pub(super) fn dispersion_denom(count: usize, ddof: usize, kind: Dispersion) -> Option<u64> {
    let dof = count.checked_sub(ddof)?;
    if dof == 0 {
        return None;
    }
    let denom = match kind {
        Dispersion::Variance | Dispersion::StandardDeviation => {
            (count as u128).checked_mul(dof as u128)?
        }
        Dispersion::StandardError => (count as u128)
            .checked_mul(count as u128)?
            .checked_mul(dof as u128)?,
    };
    (denom > 0 && denom <= (1u128 << 53)).then_some(denom as u64)
}

/// Compute double-double centered numerator `M2 = n * S2 - S1^2` and a rigorous
/// upper bound `eps_m2` on `|M2_exact - (m2_hi + m2_lo)|`.
///
/// Must execute inside an FMA-enabled context (`crate::fma_dispatch!` or baseline
/// hardware FMA) on hot paths.
#[inline(always)]
pub(super) fn centered_m2_with_bound(
    n: f64,
    s1_h: f64,
    s1_l: f64,
    eps1: f64,
    s2_h: f64,
    s2_l: f64,
    eps2: f64,
) -> Option<(f64, f64, f64)> {
    let (np_hi, np_lo) = two_prod(n, s2_h);
    let (sq_hi, sq_lo) = two_prod(s1_h, s1_h);
    if !np_hi.is_finite() || !sq_hi.is_finite() {
        return None;
    }
    let (d_hi, d_lo) = two_diff(np_hi, sq_hi);
    if !d_hi.is_finite() {
        return None;
    }
    let ns2_l = n * s2_l;
    let two_s1_hl = (2.0 * s1_h) * s1_l;
    let s1_l2 = s1_l * s1_l;
    let tail = (d_lo + (np_lo - sq_lo)) + ((ns2_l - two_s1_hl) - s1_l2);
    if !tail.is_finite() {
        return None;
    }
    let (m2_hi, m2_lo) = two_sum(d_hi, tail);
    if !m2_hi.is_finite() || m2_hi < MIN_VAL {
        return None;
    }
    let tail_mag = d_lo.abs()
        + np_lo.abs()
        + sq_lo.abs()
        + ns2_l.abs()
        + two_s1_hl.abs()
        + s1_l2.abs();
    let eps_acc = n * eps2 + (2.0 * (s1_h.abs() + s1_l.abs())) * eps1 + eps1 * eps1;
    let eps_m2 = (eps_acc + tail_mag * TAIL_ERR_FACTOR + MIN_ERR) * BOUND_FUDGE;
    eps_m2.is_finite().then_some((m2_hi, m2_lo, eps_m2))
}

/// Division-free 0.5-ULP certification of `Variance`, `StandardDeviation`, or
/// `StandardError` from a double-double centered numerator `(m2_hi, m2_lo)` with
/// rigorous error bound `eps_m2`, exact integer denominator `d`, and precomputed
/// reciprocal `inv_d = 1.0 / d`.
///
/// Returns `Some(val)` only when the exact real statistic is proven to lie
/// strictly closer to `val` than to either adjacent binary64 rounding midpoint.
#[inline(always)]
pub(super) fn certify_dispersion_from_m2(
    m2_hi: f64,
    m2_lo: f64,
    eps_m2: f64,
    d: f64,
    inv_d: f64,
    kind: Dispersion,
) -> Option<f64> {
    let v_hi = m2_hi * inv_d;
    if !v_hi.is_finite() || v_hi < MIN_VAL {
        return None;
    }
    let r1 = (-v_hi).mul_add(d, m2_hi);
    let rem = r1 + m2_lo;
    let v_lo = rem * inv_d;
    if !v_lo.is_finite() {
        return None;
    }
    let (v_est, v_rem) = two_sum(v_hi, v_lo);
    if !v_est.is_finite() || v_est < MIN_VAL {
        return None;
    }
    let eps_v = (eps_m2 * inv_d
        + (8.0 * U) * ((r1.abs() + rem.abs()) * inv_d + v_lo.abs())
        + MIN_ERR)
        * BOUND_FUDGE;
    if !eps_v.is_finite() {
        return None;
    }
    match kind {
        Dispersion::Variance => {
            let half_step = 0.5 * (v_est - v_est.next_down());
            (eps_v < half_step && v_rem.abs() < (half_step - eps_v).next_down()).then_some(v_est)
        }
        Dispersion::StandardDeviation | Dispersion::StandardError => {
            let s = v_est.sqrt();
            if !s.is_finite() || s <= 0.0 {
                return None;
            }
            let r0 = (-s).mul_add(s, v_est);
            let r_sq = r0 + v_rem;
            let eps_sq = (eps_v + (2.0 * U) * (r0.abs() + r_sq.abs())) * BOUND_FUDGE;
            let step = s - s.next_down();
            let half = 0.5 * step;
            let margin = (s * step - half * half).next_down();
            (eps_sq.is_finite() && eps_sq < margin && r_sq.abs() < (margin - eps_sq).next_down())
                .then_some(s)
        }
    }
}

/// Anchored double-double sliding accumulator with strict running error bounds.
#[derive(Clone, Copy, Debug)]
struct FastAcc {
    anchor: f64,
    s1_hi: f64,
    s1_lo: f64,
    s1_err: f64,
    s2_hi: f64,
    s2_lo: f64,
    s2_err: f64,
    ops: u64,
    cached_d: u64,
    cached_inv_d: f64,
    cached_n: u64,
    cached_inv_n: f64,
    anchored: bool,
    inexact: bool,
    cert_misses: u8,
}

impl FastAcc {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            anchor: 0.0,
            s1_hi: 0.0,
            s1_lo: 0.0,
            s1_err: 0.0,
            s2_hi: 0.0,
            s2_lo: 0.0,
            s2_err: 0.0,
            ops: 0,
            cached_d: 0,
            cached_inv_d: 0.0,
            cached_n: 0,
            cached_inv_n: 0.0,
            anchored: false,
            inexact: false,
            cert_misses: 0,
        }
    }

    #[inline(always)]
    fn enter(&mut self, x: f64) {
        if self.inexact {
            return;
        }
        if !in_moment_band(x) {
            self.inexact = true;
            return;
        }
        if !self.anchored {
            self.anchor = if x == 0.0 { 0.0 } else { x };
            self.anchored = true;
            return;
        }
        let (d, e) = two_diff(x, self.anchor);
        if e != 0.0 || !in_moment_band(d) {
            self.inexact = true;
            return;
        }
        if d != 0.0 {
            self.add_delta(d, true);
        }
    }

    #[inline(always)]
    fn leave(&mut self, x: f64) {
        if self.inexact {
            return;
        }
        if !self.anchored || !in_moment_band(x) {
            self.inexact = true;
            return;
        }
        let (d, e) = two_diff(x, self.anchor);
        if e != 0.0 || !in_moment_band(d) {
            self.inexact = true;
            return;
        }
        if d != 0.0 {
            self.add_delta(d, false);
        }
    }

    #[inline(always)]
    fn add_delta(&mut self, d: f64, entering: bool) {
        let (h, l) = two_prod(d, d);
        let (d1, h2, l2) = if entering { (d, h, l) } else { (-d, -h, -l) };

        let (s1, e1) = two_sum(self.s1_hi, d1);
        let c1 = self.s1_lo + e1;
        self.s1_hi = s1;
        self.s1_lo = c1;
        self.s1_err += c1.abs();

        let (s2, e2) = two_sum(self.s2_hi, h2);
        let c2a = self.s2_lo + e2;
        let c2b = c2a + l2;
        self.s2_hi = s2;
        self.s2_lo = c2b;
        self.s2_err += c2a.abs() + c2b.abs();

        self.ops += 1;
    }

    /// True iff all accumulated shifts were exact and both `S1` and `S2` are
    /// provably exact zeros (every observation in the window equals `anchor`).
    #[inline(always)]
    fn is_exact_zero(&self) -> bool {
        self.s2_hi == 0.0
            && self.s2_lo == 0.0
            && self.s2_err == 0.0
            && self.s1_hi == 0.0
            && self.s1_lo == 0.0
            && self.s1_err == 0.0
    }

    #[inline(always)]
    fn inv_denom(&mut self, denom_u64: u64, d: f64) -> f64 {
        if self.cached_d != denom_u64 {
            self.cached_d = denom_u64;
            self.cached_inv_d = 1.0 / d;
        }
        self.cached_inv_d
    }

    #[inline(always)]
    fn inv_count(&mut self, n_u64: u64, n: f64) -> f64 {
        if self.cached_n != n_u64 {
            self.cached_n = n_u64;
            self.cached_inv_n = 1.0 / n;
        }
        self.cached_inv_n
    }

    #[inline(always)]
    fn try_project_fast(&mut self, count: usize, ddof: usize, kind: Dispersion) -> Option<f64> {
        if self.inexact || !self.anchored || self.ops >= MAX_OPS {
            return None;
        }
        if self.is_exact_zero() {
            return Some(0.0);
        }
        self.try_project_nonzero(count, ddof, kind)
    }

    #[inline(always)]
    fn try_project_nonzero(&mut self, count: usize, ddof: usize, kind: Dispersion) -> Option<f64> {
        let denom_u64 = dispersion_denom(count, ddof, kind)?;
        let n = count as f64;
        let (s1_h, s1_l) = two_sum(self.s1_hi, self.s1_lo);
        let (s2_h, s2_l) = two_sum(self.s2_hi, self.s2_lo);
        let ops_f = self.ops as f64;
        let eps1 = ERR_ACC_FACTOR * self.s1_err + ops_f * MIN_SUB;
        let eps2 = ERR_ACC_FACTOR * self.s2_err + (2.0 * ops_f) * MIN_SUB;
        let (m2_hi, m2_lo, eps_m2) = centered_m2_with_bound(n, s1_h, s1_l, eps1, s2_h, s2_l, eps2)?;
        let d = denom_u64 as f64;
        let inv_d = self.inv_denom(denom_u64, d);
        certify_dispersion_from_m2(m2_hi, m2_lo, eps_m2, d, inv_d, kind)
    }

    #[inline(always)]
    fn try_mean_fast(&mut self, count: usize) -> Option<f64> {
        if count == 0 || (count as u128) > (1u128 << 53) {
            return None;
        }
        let n_u64 = count as u64;
        let n = n_u64 as f64;
        let inv_n = self.inv_count(n_u64, n);
        let (s1_h, s1_l) = two_sum(self.s1_hi, self.s1_lo);
        let eps1 = ERR_ACC_FACTOR * self.s1_err + (self.ops as f64) * MIN_SUB;

        let q_hi = s1_h * inv_n;
        if !q_hi.is_finite() {
            return None;
        }
        let r1 = (-q_hi).mul_add(n, s1_h);
        let rem = r1 + s1_l;
        let q_lo = rem * inv_n;
        if !q_lo.is_finite() {
            return None;
        }
        let eps_q = (eps1 * inv_n
            + (8.0 * U) * ((r1.abs() + rem.abs()) * inv_n + q_lo.abs())
            + MIN_ERR)
            * BOUND_FUDGE;
        let (a_hi, a_lo) = two_sum(self.anchor, q_hi);
        let tail_m = a_lo + q_lo;
        if !a_hi.is_finite() || !tail_m.is_finite() {
            return None;
        }
        let (m_est, m_rem) = two_sum(a_hi, tail_m);
        let abs_m = m_est.abs();
        if !abs_m.is_finite() || abs_m < MIN_VAL {
            return None;
        }
        let eps_m = (eps_q + (2.0 * U) * tail_m.abs()) * BOUND_FUDGE;
        let half_step = 0.5 * (abs_m - abs_m.next_down());
        (eps_m.is_finite() && eps_m < half_step && m_rem.abs() < (half_step - eps_m).next_down())
            .then_some(m_est)
    }

    #[inline(always)]
    fn try_mean_std_fast(&mut self, count: usize, ddof: usize) -> Option<(f64, f64)> {
        if self.inexact || !self.anchored || self.ops >= MAX_OPS {
            return None;
        }
        if self.is_exact_zero() {
            return Some((self.anchor, 0.0));
        }
        let std = self.try_project_nonzero(count, ddof, Dispersion::StandardDeviation)?;
        let mean = self.try_mean_fast(count)?;
        Some((mean, std))
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "inline exact fallback avoids all heap allocations on rolling windows"
)]
#[derive(Clone, Copy, Debug)]
enum Mode {
    Fast(FastAcc),
    Exact(FixedVariance),
}

/// Zero-heap-allocation sliding dispersion accumulator that delivers bit-exact
/// results matching [`FixedVariance`] on every row.
///
/// Hot-path updates and readouts run in anchored double-double arithmetic with
/// strict 0.5-ULP certification and cached reciprocals (zero divisions per row
/// on fixed-width windows). On any certification miss, it re-anchors once from
/// the current window and falls back to exact [`FixedVariance`] arithmetic
/// (keeping `Fast` mode for windows `<= 256` and upgrading to `Exact` for
/// windows `> 256` to preserve O(1) work per row).
#[derive(Clone, Copy, Debug)]
pub struct SlidingDispersion {
    mode: Mode,
}

impl Default for SlidingDispersion {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl SlidingDispersion {
    /// Create an empty accumulator in fast certified mode (zero heap allocation).
    #[inline(always)]
    pub const fn new() -> Self {
        Self { mode: Mode::Fast(FastAcc::new()) }
    }

    /// Reset to an empty accumulator in fast certified mode.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.mode = Mode::Fast(FastAcc::new());
    }

    /// Whether the accumulator has upgraded to permanent exact [`FixedVariance`] mode.
    #[inline(always)]
    pub fn is_exact_mode(&self) -> bool {
        matches!(self.mode, Mode::Exact(_))
    }

    /// Add one finite observation entering the window.
    #[inline(always)]
    pub fn enter(&mut self, x: f64) {
        debug_assert!(x.is_finite());
        match &mut self.mode {
            Mode::Fast(acc) => acc.enter(x),
            Mode::Exact(fv) => fv.update(x, true),
        }
    }

    /// Remove one finite observation leaving the window.
    #[inline(always)]
    pub fn leave(&mut self, x: f64) {
        debug_assert!(x.is_finite());
        match &mut self.mode {
            Mode::Fast(acc) => acc.leave(x),
            Mode::Exact(fv) => fv.update(x, false),
        }
    }

    /// Replace one leaving finite observation with one entering finite observation.
    #[inline(always)]
    pub fn replace(&mut self, leaving: f64, entering: f64) {
        debug_assert!(leaving.is_finite() && entering.is_finite());
        if leaving == entering {
            return;
        }
        match &mut self.mode {
            Mode::Fast(acc) => {
                acc.leave(leaving);
                acc.enter(entering);
            }
            Mode::Exact(fv) => {
                fv.update(leaving, false);
                fv.update(entering, true);
            }
        }
    }

    /// Apply optional leaving and entering finite observations in one step.
    #[inline(always)]
    pub fn update(&mut self, leaving: Option<f64>, entering: Option<f64>) {
        match (leaving, entering) {
            (Some(old), Some(new)) => self.replace(old, new),
            (Some(old), None) => self.leave(old),
            (None, Some(new)) => self.enter(new),
            (None, None) => {}
        }
    }

    /// Project the certified dispersion statistic (`Variance`, `StandardDeviation`,
    /// or `StandardError`) for a window of `count` finite observations.
    ///
    /// Returns `f64::NAN` when `count <= ddof`. Otherwise returns the bit-exact
    /// binary64 result matching [`FixedVariance`], invoking `visit_window` only
    /// on cold certification misses.
    #[inline(always)]
    pub fn project_certified(
        &mut self,
        count: usize,
        ddof: usize,
        kind: Dispersion,
        visit_window: impl FnMut(&mut dyn FnMut(f64)),
    ) -> f64 {
        if count <= ddof {
            return f64::NAN;
        }
        if count == 1 {
            return 0.0;
        }
        if let Mode::Fast(acc) = &mut self.mode {
            if let Some(value) = acc.try_project_fast(count, ddof, kind) {
                acc.cert_misses = 0;
                return value;
            }
        }
        self.project_fallback(count, ddof, kind, visit_window)
    }

    /// Fast 0.5-ULP-certified `(mean, std)` readout for Bollinger-style kernels.
    ///
    /// Returns `Some((mean, std))` when both the mean and standard deviation are
    /// proven bit-exact without constructing [`CertifiedMoments`]. On a miss,
    /// attempts one re-anchor via `visit_window` before returning `None`, in
    /// which case the caller should obtain exact moments via [`readout_exact`](Self::readout_exact).
    #[inline(always)]
    pub fn readout_mean_std_fast(
        &mut self,
        count: usize,
        ddof: usize,
        visit_window: impl FnMut(&mut dyn FnMut(f64)),
    ) -> Option<(f64, f64)> {
        if count <= ddof {
            return None;
        }
        let Mode::Fast(acc) = &mut self.mode else {
            return None;
        };
        if let Some(pair) = acc.try_mean_std_fast(count, ddof) {
            acc.cert_misses = 0;
            return Some(pair);
        }
        self.reanchor_mean_std_fast(count, ddof, visit_window)
    }

    /// Exact [`CertifiedMoments`] readout for cold paths (wide Bollinger recovery,
    /// ties, or out-of-band values).
    ///
    /// In `Exact` mode this reads directly in O(1) without calling `visit_window`.
    /// In `Fast` mode it populates a [`FixedVariance`] from `visit_window`,
    /// keeping `Fast` mode for `count <= 256` and upgrading to `Exact` for
    /// `count > 256`.
    #[inline(always)]
    pub fn readout_exact(
        &mut self,
        count: usize,
        visit_window: impl FnMut(&mut dyn FnMut(f64)),
    ) -> Option<CertifiedMoments> {
        if count == 0 {
            return None;
        }
        if let Mode::Exact(fv) = &self.mode {
            return fv.readout(count);
        }
        self.readout_exact_cold(count, visit_window)
    }

    #[cold]
    #[inline(never)]
    fn project_fallback(
        &mut self,
        count: usize,
        ddof: usize,
        kind: Dispersion,
        mut visit_window: impl FnMut(&mut dyn FnMut(f64)),
    ) -> f64 {
        match &mut self.mode {
            Mode::Exact(fv) => fv
                .readout(count)
                .and_then(|sample| sample.project(ddof, kind))
                .unwrap_or(f64::NAN),
            Mode::Fast(acc) => {
                let mut fresh = reanchor_fast(&mut visit_window);
                let prev_misses = acc.cert_misses;
                let still_inexact = fresh.inexact;
                if !still_inexact {
                    let certified = fresh.try_project_fast(count, ddof, kind);
                    fresh.cert_misses = 0;
                    *acc = fresh;
                    if let Some(value) = certified {
                        return value;
                    }
                    acc.cert_misses = prev_misses.saturating_add(1);
                }
                let upgrade = count > SMALL_WINDOW_LIMIT && (still_inexact || acc.cert_misses >= 4);
                let mut exact = FixedVariance::new();
                visit_window(&mut |x| exact.update(x, true));
                let out = exact
                    .readout(count)
                    .and_then(|sample| sample.project(ddof, kind))
                    .unwrap_or(f64::NAN);
                if upgrade {
                    self.mode = Mode::Exact(exact);
                }
                out
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn reanchor_mean_std_fast(
        &mut self,
        count: usize,
        ddof: usize,
        mut visit_window: impl FnMut(&mut dyn FnMut(f64)),
    ) -> Option<(f64, f64)> {
        let Mode::Fast(acc) = &mut self.mode else {
            return None;
        };
        let prev_misses = acc.cert_misses;
        let mut fresh = reanchor_fast(&mut visit_window);
        if !fresh.inexact {
            let pair = fresh.try_mean_std_fast(count, ddof);
            fresh.cert_misses = if pair.is_some() { 0 } else { prev_misses.saturating_add(1) };
            *acc = fresh;
            return pair;
        }
        acc.inexact = true;
        None
    }

    #[cold]
    #[inline(never)]
    fn readout_exact_cold(
        &mut self,
        count: usize,
        mut visit_window: impl FnMut(&mut dyn FnMut(f64)),
    ) -> Option<CertifiedMoments> {
        let upgrade = match &self.mode {
            Mode::Fast(acc) => count > SMALL_WINDOW_LIMIT && (acc.inexact || acc.cert_misses >= 4),
            Mode::Exact(_) => false,
        };
        let mut exact = FixedVariance::new();
        visit_window(&mut |x| exact.update(x, true));
        let moments = exact.readout(count);
        if upgrade {
            self.mode = Mode::Exact(exact);
        }
        moments
    }
}

fn reanchor_fast(visit_window: &mut impl FnMut(&mut dyn FnMut(f64))) -> FastAcc {
    crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn build(visit: &mut impl FnMut(&mut dyn FnMut(f64)), zero_anchor: bool) -> FastAcc {
            let mut fresh = FastAcc::new();
            if zero_anchor {
                fresh.anchor = 0.0;
                fresh.anchored = true;
            }
            visit(&mut |x| fresh.enter(x));
            fresh
        }
    }
    let fresh = build(visit_window, false);
    if fresh.inexact {
        build(visit_window, true)
    } else {
        fresh
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ieee::shift;
    use crate::moments::try_dispersion;
    use crate::SpillBudget;

    const ALL_KINDS: [Dispersion; 3] = [
        Dispersion::Variance,
        Dispersion::StandardDeviation,
        Dispersion::StandardError,
    ];

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            ((x >> 11) as f64) * f64::from_bits((1023 - 53) << 52)
        }
    }

    fn fixed_oracle(window: &[f64]) -> CertifiedMoments {
        let mut fv = FixedVariance::new();
        for &x in window {
            fv.update(x, true);
        }
        fv.readout(window.len()).unwrap()
    }

    fn check_sliding_series(data: &[f64], window: usize, ddof: usize, kind: Dispersion) -> bool {
        let mut acc = SlidingDispersion::new();
        for i in 0..data.len() {
            if i >= window { acc.replace(data[i - window], data[i]); } else { acc.enter(data[i]); }
            if i + 1 < window { continue; }
            let slice = &data[i + 1 - window..=i];
            let got = acc.project_certified(window, ddof, kind, |v| for &x in slice { v(x); });
            let expected = fixed_oracle(slice).project(ddof, kind).unwrap_or(f64::NAN);
            if expected.is_nan() {
                assert!(got.is_nan(), "row {i}: expected NaN, got {got}");
            } else {
                assert_eq!(got.to_bits(), expected.to_bits(), "row {i} w={window} ddof={ddof} {kind:?}");
            }
        }
        acc.is_exact_mode()
    }

    fn check_sliding_mean_std(data: &[f64], window: usize, ddof: usize) {
        let mut acc = SlidingDispersion::new();
        for i in 0..data.len() {
            if i >= window { acc.replace(data[i - window], data[i]); } else { acc.enter(data[i]); }
            if i + 1 < window { continue; }
            let slice = &data[i + 1 - window..=i];
            let mut visit = |f: &mut dyn FnMut(f64)| for &x in slice { f(x); };
            let (mean, std) = if let Some(pair) = acc.readout_mean_std_fast(window, ddof, &mut visit) {
                pair
            } else {
                let sample = acc.readout_exact(window, &mut visit).unwrap();
                (sample.mean_wide().value(), sample.project(ddof, Dispersion::StandardDeviation).unwrap())
            };
            let oracle = fixed_oracle(slice);
            assert_eq!(mean.to_bits(), oracle.mean_wide().value().to_bits(), "mean row {i}");
            assert_eq!(std.to_bits(), oracle.project(ddof, Dispersion::StandardDeviation).unwrap().to_bits(), "std row {i}");
        }
    }

    #[test]
    fn sliding_matches_fixed_variance_on_random_prices() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut price = 100.0_f64;
        let data: Vec<f64> = (0..600).map(|_| { price += (rng.unit() - 0.5) * 2.5; price }).collect();
        for window in [5, 20, 64, 300] {
            for ddof in [0, 1] {
                for kind in ALL_KINDS {
                    assert!(!check_sliding_series(&data, window, ddof, kind));
                }
                check_sliding_mean_std(&data, window, ddof);
            }
        }
    }

    #[test]
    fn sliding_matches_fixed_variance_on_low_variance_large_offset() {
        let data: Vec<f64> = (0..400).map(|i| 12345.67 + 1e-6 * (i as f64 * 0.37).sin()).collect();
        for window in [8, 20, 100] {
            for kind in ALL_KINDS {
                assert!(!check_sliding_series(&data, window, 1, kind));
            }
            check_sliding_mean_std(&data, window, 0);
        }
    }

    #[test]
    fn sliding_matches_fixed_variance_on_wide_span_and_reanchor() {
        let mut data = vec![100.0; 120];
        for (i, slot) in data.iter_mut().enumerate() {
            *slot = match i {
                15 => 1e100,
                16 => 1e-100,
                50 => -1e120,
                75 => shift(1.5, 230),
                76 => shift(1.25, -230),
                _ => 50.0 + (i as f64) * 0.125,
            };
        }
        for kind in ALL_KINDS {
            check_sliding_series(&data, 16, 1, kind);
            check_sliding_series(&data, 16, 0, kind);
        }
        check_sliding_mean_std(&data, 16, 0);
    }

    #[test]
    fn sliding_handles_near_midpoint_ties_bit_identically() {
        let ulp = f64::from_bits((1023 - 52) << 52);
        let cases: &[(&[f64], usize)] = &[
            (&[0.0, 1.0, 2.0, 0.0, 1.0, 2.0], 3),
            (&[0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0], 5),
            (&[1.0, 1.0 + ulp, 1.0 + 2.0 * ulp, 1.0, 1.0 + ulp, 1.0 + 3.0 * ulp], 4),
            (&[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0], 4),
        ];
        for &(data, window) in cases {
            for ddof in [0, 1] {
                for kind in ALL_KINDS {
                    check_sliding_series(data, window, ddof, kind);
                }
                check_sliding_mean_std(data, window, ddof);
            }
        }
    }

    #[test]
    fn sliding_overflowing_squares_respect_small_and_large_window_policy() {
        let high = shift(1.0, 600);
        let data: Vec<f64> = (0..360).map(|i| if i % 2 == 0 { high } else { 1.0 }).collect();
        // Small window (<= 256) keeps Fast mode; large window (> 256) upgrades to Exact.
        assert!(!check_sliding_series(&data, 32, 0, Dispersion::StandardDeviation));
        assert!(check_sliding_series(&data, 300, 0, Dispersion::StandardDeviation));
    }

    #[test]
    fn sliding_constant_reset_and_edge_counts() {
        let mut acc = SlidingDispersion::new();
        assert!(acc.project_certified(0, 0, Dispersion::Variance, |_| {}).is_nan());
        acc.update(None, Some(42.5));
        assert_eq!(acc.project_certified(1, 0, Dispersion::Variance, |v| v(42.5)).to_bits(), 0.0_f64.to_bits());
        assert!(acc.project_certified(1, 1, Dispersion::Variance, |v| v(42.5)).is_nan());
        acc.update(None, Some(42.5));
        assert_eq!(acc.readout_mean_std_fast(2, 1, |v| { v(42.5); v(42.5); }), Some((42.5, 0.0)));
        acc.reset();
        acc.update(None, Some(-0.0));
        acc.update(None, Some(0.0));
        assert_eq!(acc.readout_mean_std_fast(2, 0, |v| { v(-0.0); v(0.0); }), Some((0.0, 0.0)));
    }

    #[test]
    fn try_dispersion_fast_path_matches_fixed_variance_bit_for_bit() {
        let budget = SpillBudget::new(1 << 20);
        let mut rng = Rng(0xd1b5_4a32_d192_ed03);
        let random_prices: Vec<f64> = (0..1024).map(|_| 100.0 + (rng.unit() - 0.5) * 10.0).collect();
        let low_var: Vec<f64> = (0..512).map(|i| 12345.67 + 1e-6 * (i as f64 * 0.23).sin()).collect();
        let wide_in_band: Vec<f64> = (0..64).map(|i| match i % 4 {
            0 => shift(1.25, 380),
            1 => -shift(1.5, 380),
            2 => shift(1.75, -380),
            _ => 0.0,
        }).collect();
        let overflow_squares: Vec<f64> = (0..64).map(|i| if i % 2 == 0 { shift(1.0, 600) } else { 1.0 }).collect();
        let constant = vec![101.37_f64; 128];
        let zeros = vec![-0.0_f64; 32];
        let near_tie: Vec<f64> = (0..24).map(|i| (i % 3) as f64).collect();

        for sample in [
            &random_prices[..16],
            &random_prices[..17],
            &random_prices[..63],
            &random_prices[..1024],
            &low_var,
            &wide_in_band,
            &overflow_squares,
            &constant,
            &zeros,
            &near_tie,
        ] {
            for ddof in [0, 1] {
                for kind in ALL_KINDS {
                    let got = try_dispersion(sample, ddof, kind, &budget).unwrap();
                    let expected = fixed_oracle(sample).project(ddof, kind).unwrap();
                    assert_eq!(got.to_bits(), expected.to_bits(), "len={} ddof={ddof} {kind:?}", sample.len());
                }
            }
        }
    }
}
