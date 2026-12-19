//! Core rolling / moving-window kernels operating on `f64` arrays.
//!
//! `NaN` denotes a missing value, and a window holding one is missing (see
//! [`crate::missing`]): sum / std / min / max windows are valid only when fully
//! populated with present values. All kernels are O(n): sum / std slide a running
//! accumulator, min / max a van Herk block sweep — never the O(n·period) per-window
//! re-scan they were ported from.
//!
//! The kernels are deliberately scalar: the recursive smoothers ([`ema_seeded`],
//! [`wilder`]) are division-latency bound and the out-of-order core already extracts
//! the available ILP, so a measured `f64x2` SIMD variant came out 1.00x — explicit
//! SIMD buys nothing here.

use crate::raw::smoothing;
use std::num::NonZeroUsize;
use volas_numeric::wide::{Wide, WideExpansion};
use volas_numeric::{SpillBudget, SpillExhausted};

pub(crate) mod clock;
mod extrema;
mod sma;
pub(crate) use extrema::{
    canonical_zero, flat_run_length, rolling_max_in, rolling_max_min_in, rolling_min_in,
    SlidingExtrema,
};
pub(crate) use sma::{
    mean_from_sum, sma_internal_pair, sma_internal_pass, sma_row,
    sma_step, try_window_sum_careful, SMA_STATE,
};
pub use sma::sma_pass;
pub(crate) use sma::{sma_in_band, sma_value_kernel};

/// Rolling non-finite counters shared by careful sliding sum/mean/dispersion kernels.
#[derive(Default)]
pub(super) struct NonFiniteCounts {
    total: usize,
    nan: usize,
    pos_inf: usize,
    neg_inf: usize,
}

impl NonFiniteCounts {
    #[inline]
    pub(super) fn add(&mut self, x: f64) {
        self.total += 1;
        if x.is_nan() {
            self.nan += 1;
        } else if x.is_sign_positive() {
            self.pos_inf += 1;
        } else {
            self.neg_inf += 1;
        }
    }

    #[inline]
    pub(super) fn remove(&mut self, x: f64) {
        self.total -= 1;
        if x.is_nan() {
            self.nan -= 1;
        } else if x.is_sign_positive() {
            self.pos_inf -= 1;
        } else {
            self.neg_inf -= 1;
        }
    }

    #[inline]
    pub(super) fn has_any(&self) -> bool {
        self.total != 0
    }

    #[inline]
    pub(super) fn sum_value(&self) -> f64 {
        if self.nan > 0 || (self.pos_inf > 0 && self.neg_inf > 0) {
            f64::NAN
        } else if self.pos_inf > 0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    }
}

/// The seed of an SMA-seeded smoother over `data` (TA-Lib's EMA / Wilder shape): the row
/// of its `period`-th present (non-NaN) value and the mean of the first `period` present
/// values, summed in row order. `None` with fewer than `period` present values. The one
/// seed rule of [`sma_seeded`] and of every state captured from it ([`sma_seeded_last`]),
/// so a capture always describes the seed the full computation used — a missing value
/// inside the seed region moves both alike. ATR owns its fixed TR seed separately:
/// an arithmetic NaN from infinite prices is included, not skipped.
pub(crate) fn sma_seed(data: &[f64], period: usize) -> Option<(usize, f64)> {
    if period == 0 {
        return None;
    }
    let (mut sum, mut count) = (0.0, 0usize);
    for (i, &x) in data.iter().enumerate() {
        if !x.is_nan() {
            sum += x;
            count += 1;
            if count == period {
                return Some((i, seed_mean(sum, data, i, period)));
            }
        }
    }
    None
}

/// The seed `sum / period` of the first `period` present values of `data`, which end at
/// row `last`: where finite values carried the sum past the range, their mean from the
/// values summed with a separate exponent ([`volas_numeric::algebra::wide_ordered_mean`]).
#[inline]
fn seed_mean(sum: f64, data: &[f64], last: usize, period: usize) -> f64 {
    let mean = sum / period as f64;
    if mean.is_finite() {
        mean
    } else {
        seed_mean_wide(data, last, period)
    }
}

/// [`seed_mean`] of a sum that is not finite, out of line.
#[cold]
#[inline(never)]
fn seed_mean_wide(data: &[f64], last: usize, period: usize) -> f64 {
    volas_numeric::algebra::wide_ordered_mean(
        data[..=last].iter().copied().filter(|x| !x.is_nan()),
        period as f64,
    )
}

/// SMA-seeded EMA used inside the MACD kernel. The compact standalone
/// moving average carries its activity through the smoothing codec.
#[inline]
fn sma_seeded_in(
    data: &[f64],
    period: usize,
    step: Seeded, workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
) -> volas_core::Result<Vec<f64>> {
    let (mut out, _out_owner) = crate::buf::alloc_filled_vec(workspace, data.len(), f64::NAN)?;
    if period == 0 {
        return Ok(out);
    }
    if period == 1 {
        for (dst, &x) in out.iter_mut().zip(data) {
            *dst = smoothing::ema_identity(x);
        }
        return Ok(out);
    }
    let Some((seed_row, seed)) = sma_seed(data, period) else {
        return Ok(out);
    };
    out[seed_row] = seed;
    let mut prev = seed;
    for (price, slot) in data[seed_row + 1..]
        .iter()
        .copied()
        .zip(&mut out[seed_row + 1..])
    {
        prev = smoothing::ema_blend_plain(prev, price, step.0);
        *slot = prev;
    }
    if !prev.is_finite() {
        ema_tested(&data[seed_row + 1..], step, seed, &mut out[seed_row + 1..]);
    }
    Ok(out)
}

#[derive(Clone, Copy)]
pub(crate) struct Seeded(f64);

impl Seeded {
    #[inline(always)]
    pub(crate) fn step(self, prev: f64, x: f64) -> f64 {
        smoothing::ema_blend(prev, x, self.0)
    }
}

#[cold]
#[inline(never)]
fn ema_tested(data: &[f64], step: Seeded, mut prev: f64, out: &mut [f64]) {
    for (price, slot) in data.iter().copied().zip(out) {
        prev = step.step(prev, price);
        *slot = prev;
    }
}

/// The EMA step over `period` ([`smoothing::ema`]) for [`sma_seeded`].
#[inline]
pub(crate) fn ema_step(period: usize) -> Seeded {
    Seeded(smoothing::ema_k(period))
}

#[inline]
pub(crate) fn ema_diff_seeded_admitted(
    data: &[f64],
    fast: usize,
    slow: usize, workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
) -> volas_core::Result<volas_core::materialization::AdmittedVec<f64>> {
    let mut out = crate::buf::alloc_filled(workspace, data.len(), f64::NAN)?;
    ema_diff_into::<false>(data, fast, slow, out.as_mut_slice());
    // an overflow stays in an EMA for good: the last difference tells it
    if !out.as_slice().last().is_none_or(|v| v.is_finite()) {
        out.as_mut_slice().fill(f64::NAN);
        ema_diff_tested_into(data, fast, slow, out.as_mut_slice());
    }
    Ok(out)
}

#[cold]
#[inline(never)]
fn ema_diff_tested_into(data: &[f64], fast: usize, slow: usize, out: &mut [f64]) {
    ema_diff_into::<true>(data, fast, slow, out);
}

#[inline(always)]
fn ema_diff_into<const TESTED: bool>(data: &[f64], fast: usize, slow: usize, out: &mut [f64]) {
    let ema = |prev: f64, x: f64, k: f64| {
        if TESTED {
            smoothing::ema(prev, x, k)
        } else {
            smoothing::ema_plain(prev, x, k)
        }
    };
    let n = data.len();
    if fast == 0 || fast > slow || n == 0 {
        return;
    }
    let kf = smoothing::ema_k(fast);
    let ks = smoothing::ema_k(slow);
    // One scan finds both SMA seeds (the period-th finite value for each).
    let (mut sf_sum, mut sf_cnt, mut sf_idx) = (0.0, 0usize, None);
    let (mut ss_sum, mut ss_cnt, mut ss_idx) = (0.0, 0usize, None);
    for (i, &x) in data.iter().enumerate() {
        if !x.is_nan() {
            if sf_idx.is_none() {
                sf_sum += x;
                sf_cnt += 1;
                if sf_cnt == fast {
                    sf_idx = Some(i);
                }
            }
            if ss_idx.is_none() {
                ss_sum += x;
                ss_cnt += 1;
                if ss_cnt == slow {
                    ss_idx = Some(i);
                }
            }
        } // LCOV_EXCL_LINE
    }
    let (Some(sf), Some(ss)) = (sf_idx, ss_idx) else {
        return;
    };
    let src = data;
    let dst = out;
    let mut pf = seed_mean(sf_sum, data, sf, fast); // fast EMA at its seed `sf`
                                                    // Warm the fast EMA up to the slow seed (the slow EMA is not valid yet, so the
                                                    // difference stays NaN until `ss`).
    for &x in &src[sf + 1..=ss] {
        pf = ema(pf, x, kf);
    }
    let mut ps = seed_mean(ss_sum, data, ss, slow); // slow EMA at its seed `ss`
    dst[ss] = pf - ps;
    // Interleaved from here: two independent chains the OoO core overlaps.
    for i in (ss + 1)..n {
        let x = src[i];
        pf = ema(pf, x, kf);
        ps = ema(ps, x, ks);
        dst[i] = pf - ps;
    }
}

#[inline]
pub(crate) fn ema_seeded_in(
    data: &[f64],
    period: usize, workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
) -> volas_core::Result<Vec<f64>> {
    sma_seeded_in(data, period, ema_step(period), workspace)
}

/// Traverse the SMA-seeded stages once, passing each stage's current value to
/// the next one. The seed precision and the smoother's step are supplied by
/// the caller. A missing input delays an unseeded stage.
#[inline]
fn cascade_warmup<const S: usize, V: Copy, A: Default, E>(
    values: impl IntoIterator<Item = V>,
    periods: [usize; S],
    zero: V,
    missing: impl Fn(V) -> bool,
    seed: impl Fn(&mut A, V, usize, bool) -> Result<V, E>,
    step: impl Fn(usize, V, V) -> Result<V, E>,
) -> Result<Option<(usize, [V; S])>, E> {
    if S == 0 || periods.contains(&0) {
        return Ok(None);
    }
    let mut stages = [zero; S];
    let mut sums: [A; S] = std::array::from_fn(|_| A::default());
    let mut count = [0; S];
    for (row, mut x) in values.into_iter().enumerate() {
        for i in 0..S {
            let period = periods[i];
            if count[i] == period {
                stages[i] = step(i, stages[i], x)?;
            } else {
                if missing(x) {
                    break;
                }
                count[i] += 1;
                stages[i] = seed(&mut sums[i], x, period, count[i] == period)?;
                if count[i] != period {
                    break;
                }
            }
            x = stages[i];
        }
        if count[S - 1] == periods[S - 1] {
            return Ok(Some((row, stages)));
        }
    }
    Ok(None)
}

/// Warm up equal-period stages with the ordinary row-order floating-point
/// sum. An overflow switches that seed to wide arithmetic.
pub(crate) fn cascade_warmup_f64<const S: usize>(
    data: &[f64],
    period: usize,
    bounded: bool,
    step: impl Fn(f64, f64) -> f64,
) -> Option<(usize, [f64; S])> {
    let start = if bounded {
        0
    } else {
        data.iter().position(|x| !x.is_nan())?
    };
    let lookback = period.checked_sub(1)?.checked_mul(S)?.checked_add(start)?;
    if lookback >= data.len() {
        return None;
    }
    let (row, stages) = cascade_warmup(
        data[start..].iter().copied(),
        [period; S],
        0.0,
        f64::is_nan,
        |(sum, wide): &mut (f64, Option<Wide>), x, period, ready| {
            let next = *sum + x;
            if let Some(wide) = wide {
                *wide = *wide + Wide::of(x);
            } else if !bounded && !next.is_finite() {
                *wide = Some(Wide::of(*sum) + Wide::of(x));
            }
            *sum = next;
            Ok::<_, std::convert::Infallible>(if ready {
                let divisor = period as f64;
                wide.map_or(*sum / divisor, |sum| (sum / Wide::of(divisor)).value())
            } else {
                0.0
            })
        },
        |_, previous, x| Ok(step(previous, x)),
    ).expect("ordinary cascade callbacks are infallible")?;
    Some((start + row, stages))
}

/// Warm up stages without projecting the carried values into float64.
/// Retain an exact seed sum through cancellation.
#[cold]
pub(crate) fn cascade_warmup_wide<const S: usize>(
    values: impl IntoIterator<Item = Wide>,
    periods: [usize; S],
    weighted: bool,
    budget: &SpillBudget,
) -> Result<Option<(usize, [Wide; S])>, SpillExhausted> {
    let factors = periods.map(smoothing::ema_k);
    cascade_warmup(
        values,
        periods,
        Wide::of(0.0),
        Wide::is_nan,
        |(sum, exact): &mut (Wide, Option<WideExpansion<'_>>), x, period, ready| {
            *sum = *sum + x;
            if x.is_finite() {
                exact.get_or_insert_with(|| WideExpansion::with_budget(budget)).try_add_bounded(x)?;
            }
            if ready && sum.is_zero() {
                exact.as_ref().map_or(Ok(Wide::of(0.0)), |total| total.try_mean(period))
            } else if ready {
                Ok(*sum / period as f64)
            } else {
                Ok(Wide::of(0.0))
            }
        },
        |i, previous, x| {
            let k = factors[i];
            Ok(if k == 1.0 {
                x + Wide::of(0.0)
            } else if weighted {
                x * k + previous * (1.0 - k)
            } else {
                (x - previous) * k + previous
            })
        },
    )
}

/// Advance an `S`-deep cascade one bar from the carried stage vector `e`, each stage
/// consuming the previous stage's *current* output, with `step`. The one lattice step of
/// every cascade's full computation, capture and resumes.
#[inline(always)]
pub(crate) fn cascade_step<const S: usize>(
    e: &mut [f64; S],
    x: f64,
    step: impl Fn(f64, f64) -> f64,
) {
    let mut x = x;
    for stage in e.iter_mut() {
        *stage = step(*stage, x);
        x = *stage;
    }
}

/// The stage vector of a cascade ([`cascade_warmup`] + [`cascade_step`]) after consuming
/// all of `data`, or `None` if it never fully seeds.
pub(crate) fn cascade_final<const S: usize>(
    data: &[f64],
    period: usize,
    step: impl Fn(f64, f64) -> f64 + Copy,
) -> Option<[f64; S]> {
    let (lookback, mut e) = cascade_warmup_f64::<S>(data, period, false, step)?;
    for &x in &data[lookback + 1..] {
        cascade_step(&mut e, x, step);
    }
    Some(e)
}

/// `S` SMA-seeded EMAs applied in cascade (each stage's input is the previous stage's
/// output), fused into a single pass — a lattice where every bar advances all stages,
/// stage `j` consuming stage `j-1`'s *current* output. Returns the final stage.
///
/// The seeded stage vector `[e0..e_{S-1}]` of [`ema_cascade_in`] *after consuming all of
/// `data`* — the cascade state as of the last row, the seed a TRIX resume needs to
/// continue at row `n`. `None` if the cascade never fully seeds (the output is all-NaN →
/// keep the full-recompute fallback). Runs the exact warmup + per-bar lattice of
/// [`ema_cascade_in`], so the captured stages are bit-identical.
pub fn ema_cascade_final<const S: usize>(data: &[f64], period: usize) -> Option<[f64; S]> {
    let k = smoothing::ema_k(period);
    cascade_final(data, period, move |prev: f64, x: f64| {
        smoothing::ema(prev, x, k)
    })
}

/// Advance an `S`-deep EMA cascade one bar from the carried stage vector `e` (each stage
/// consumes the previous stage's *current* output), each an EMA over `period`. The exact
/// lattice step of [`ema_cascade_in`] / [`ema_cascade_final`], shared by the TRIX / DEMA /
/// TEMA resumes. The period is nonzero by its type: a zero period has no EMA weight.
///
/// ```compile_fail,E0308
/// // a plain count, zero included, is not a period
/// volas_compute::raw::kernels::ema_cascade_step(&mut [1.0], 3.0, 0);
/// ```
#[inline]
pub fn ema_cascade_step<const S: usize>(e: &mut [f64; S], x: f64, period: NonZeroUsize) {
    let k = smoothing::ema_k(period.get());
    cascade_step(e, x, |prev: f64, x: f64| smoothing::ema(prev, x, k));
}

/// Staggered warmup ([`cascade_warmup`]): the output is valid from `S·(period-1)` rows
/// after the first present input. Bit-identical to chaining [`ema_seeded`] `S` times
/// (same SMA seed, same step), but one traversal and one allocation instead of `S` of
/// each. `S` is a const generic so the per-bar `[f64; S]` cascade is scalarised into
/// registers and unrolled (no per-stage memory traffic). For cascaded-EMA indicators
/// (TRIX).
pub(crate) fn ema_cascade_in<const S: usize>(
    data: &[f64],
    period: usize, workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
    _resident: u128,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    let (mut out, _out_owner) = crate::buf::alloc_filled_vec(workspace, n, f64::NAN)?;
    let k = smoothing::ema_k(period);
    let step = |prev: f64, x: f64| smoothing::ema(prev, x, k);
    let Some((lookback, mut e)) = cascade_warmup_f64::<S>(data, period, false, step) else {
        return Ok(out);
    };
    out[lookback] = e[S - 1];
    for (i, slot) in out.iter_mut().enumerate().skip(lookback + 1) {
        cascade_step(&mut e, data[i], step);
        *slot = e[S - 1];
    }
    Ok(out)
}

/// EWMA seeded with an explicit initial value (used by KDJ), workspace-admitted.
pub(crate) fn ewma_with_init_in(
    data: &[f64],
    period: usize,
    init: f64, workspace: &mut volas_core::materialization::AllocSink<'_, '_>,
    _resident: u128,
) -> volas_core::Result<Vec<f64>> {
    let n = data.len();
    let (mut result, _result_owner) = crate::buf::alloc_filled_vec(workspace, n, f64::NAN)?;
    if data.is_empty() || period == 0 {
        return Ok(result); // a zero period has no weight
    }
    if period == 1 {
        for (&x, target) in data.iter().zip(&mut result) {
            *target = x + 0.0;
        }
        return Ok(result);
    }
    let weight = smoothing::Weighted::new(1.0 / period as f64);
    if smoothing::weighted_prices_in_range(std::iter::once(init).chain(data.iter().copied())) {
        let mut prev = init;
        for (&x, target) in data.iter().zip(&mut result) {
            prev = weight.plain(prev, x);
            *target = prev;
        }
    } else {
        let mut prev = init;
        for (&x, target) in data.iter().zip(&mut result) {
            prev = weight.underflow_checked(prev, x);
            *target = prev;
        }
    }
    Ok(result)
}

mod dispersion;
pub(crate) use dispersion::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indicators as prod;
    use crate::kernels as kprod;
    use crate::raw::indicators::test_support::{budget, col, prop_options, values};

    fn sma_prod(d: &[f64], p: usize, origin: usize) -> Vec<f64> {
        values(kprod::sma(&col(d), p, origin, prop_options(), &mut budget()).unwrap())
    }
    fn min_prod(d: &[f64], p: usize) -> Vec<f64> {
        values(kprod::rolling_min(&col(d), p, prop_options(), &mut budget()).unwrap())
    }
    fn max_prod(d: &[f64], p: usize) -> Vec<f64> {
        values(kprod::rolling_max(&col(d), p, prop_options(), &mut budget()).unwrap())
    }
    fn std_prod(d: &[f64], p: usize, ddof: usize, origin: usize) -> Vec<f64> {
        values(kprod::rolling_std(&col(d), p, ddof, origin, prop_options(), &mut budget()).unwrap())
    }

    #[test]
    fn ema_cascade_final_declines_on_degenerate_shape() {
        let data: Vec<f64> = (0..40).map(|i| 100.0 + i as f64).collect();
        let mut _ws_budget = volas_core::MemoryBudget::unbounded();
        let mut _ws_scope = _ws_budget.scope();
        let mut ws = _ws_scope.sink("indicator codec test");
        // S == 0 -> the cascade has no stages.
        assert!(ema_cascade_in::<0>(&data, 12, &mut ws, 0).unwrap().iter().all(|x| x.is_nan()));
        // period == 0 -> the smoothing factor is undefined.
        assert!(ema_cascade_in::<3>(&data, 0, &mut ws, 0).unwrap().iter().all(|x| x.is_nan()));
        // lookback = S*(period-1) = 3*29 = 87 >= n (3) -> never seeds.
        assert!(ema_cascade_in::<3>(&[1.0, 2.0, 3.0], 30, &mut ws, 0).unwrap().iter().all(|x| x.is_nan()));
    }

    #[test]
    fn test_sma() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = sma_prod(&data, 3, 0);
        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert!((result[2] - 2.0).abs() < 1e-10);
        assert!((result[3] - 3.0).abs() < 1e-10);
        assert!((result[4] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_sma_with_nan() {
        let data = vec![f64::NAN, f64::NAN, 1.0, 2.0, 3.0, 4.0, 5.0];
        let result = sma_prod(&data, 3, 0);
        assert!(result[3].is_nan());
        assert!((result[4] - 2.0).abs() < 1e-10);
        assert!((result[6] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_rolling_min_max() {
        let data = vec![3.0, 1.0, 4.0, 1.0, 5.0];
        let mn = min_prod(&data, 3);
        let mx = max_prod(&data, 3);
        assert!((mn[2] - 1.0).abs() < 1e-10);
        assert!((mx[2] - 4.0).abs() < 1e-10);
        assert!((mx[4] - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_diff() {
        let data = vec![1.0, 3.0, 6.0];
        let d = values(kprod::diff(&col(&data), prop_options(), &mut budget()).unwrap());
        assert!(d[0].is_nan());
        assert!((d[1] - 2.0).abs() < 1e-10);
        assert!((d[2] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn empty_input_and_invalid_periods_return_nan() {
        let opt = prop_options();
        let empty = Vec::<f64>::new();
        assert_eq!(sma_prod(&empty, 3, 0).len(), 0);
        let mut _ws_budget = volas_core::MemoryBudget::unbounded();
        let mut _ws_scope = _ws_budget.scope();
        let mut ws = _ws_scope.sink("indicator codec test");
        assert_eq!(ewma_with_init_in(&empty, 3, 0.0, &mut ws, 0).unwrap().len(), 0);

        let d = vec![1.0, 2.0];
        let dc = col(&d);
        assert!(min_prod(&d, 5).iter().all(|x| x.is_nan())); // period > n
        assert!(max_prod(&d, 5).iter().all(|x| x.is_nan()));
        assert!(std_prod(&d, 5, 1, 0).iter().all(|x| x.is_nan()));
        assert!(kprod::rolling_min(&dc, 0, opt, &mut budget()).is_err()); // period == 0
        assert!(std_prod(&d, 2, 2, 0).iter().all(|x| x.is_nan())); // ddof >= period
    }

    // --- O(n) rewrite safety net -------------------------------------------
    // Independent naive (re-scan-every-window) oracles. The fast sliding /
    // van Herk kernels MUST match these 1:1 (NaN-aware), including interior NaNs
    // that slide through a window — the case real OHLCV parity data never hits.

    fn naive_sma(d: &[f64], p: usize) -> Vec<f64> {
        let n = d.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || p > n {
            return out;
        }
        for i in (p - 1)..n {
            let w = &d[i + 1 - p..=i];
            if w.iter().all(|x| !x.is_nan()) {
                out[i] = w.iter().sum::<f64>() / p as f64;
            }
        }
        out
    }

    fn naive_std(d: &[f64], p: usize, ddof: usize) -> Vec<f64> {
        let n = d.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || p > n || p <= ddof {
            return out;
        }
        for i in (p - 1)..n {
            let w = &d[i + 1 - p..=i];
            if w.iter().all(|x| !x.is_nan()) {
                let m = w.iter().sum::<f64>() / p as f64;
                let v = w.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (p - ddof) as f64;
                out[i] = v.sqrt();
            }
        }
        out
    }

    fn naive_minmax(d: &[f64], p: usize, max: bool) -> Vec<f64> {
        let n = d.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || p > n {
            return out;
        }
        for i in (p - 1)..n {
            let mut acc = if max {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            let w = &d[i + 1 - p..=i];
            if w.iter().all(|x| !x.is_nan()) {
                for &x in w {
                    acc = if max { acc.max(x) } else { acc.min(x) };
                }
                out[i] = acc;
            }
        }
        out
    }

    fn approx_eq_nan(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len(), "length mismatch");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if x.is_nan() || y.is_nan() {
                assert!(x.is_nan() && y.is_nan(), "idx {i}: {x} vs {y}");
            } else {
                assert!((x - y).abs() <= tol + tol * y.abs(), "idx {i}: {x} vs {y}");
            }
        }
    }

    /// Deterministic Park–Miller series with stock-price-like magnitude.
    fn series(n: usize) -> Vec<f64> {
        let mut x: i64 = 1_234_567;
        let mut s = Vec::with_capacity(n);
        for _ in 0..n {
            x = (x * 16807) % 2_147_483_647;
            s.push(100.0 + (x as f64 / 2_147_483_647.0) * 50.0);
        }
        s
    }

    #[test]
    fn sma_matches_naive_including_interior_nan() {
        let mut d = series(500);
        d[7] = f64::NAN;
        d[123] = f64::NAN; // interior NaNs that slide through windows
        for p in [1usize, 2, 5, 20, 50] {
            approx_eq_nan(&sma_prod(&d, p, 0), &naive_sma(&d, p), 1e-9);
        }
    }

    #[test]
    fn rolling_std_matches_naive_within_tolerance() {
        let mut d = series(500);
        d[50] = f64::NAN;
        for p in [2usize, 5, 20] {
            for ddof in [0usize, 1] {
                approx_eq_nan(&std_prod(&d, p, ddof, 0), &naive_std(&d, p, ddof), 1e-7);
            }
        }
    }

    #[test]
    fn rolling_min_max_match_naive_with_interior_nan() {
        let mut d = series(500);
        d[10] = f64::NAN;
        d[11] = f64::NAN; // a fully-NaN sub-run
        for p in [1usize, 3, 10, 30] {
            approx_eq_nan(&min_prod(&d, p), &naive_minmax(&d, p, false), 0.0);
            approx_eq_nan(&max_prod(&d, p), &naive_minmax(&d, p, true), 0.0);
        }
    }

    #[test]
    fn rolling_min_resurfaces_after_min_leaves_window() {
        // when the running min leaves the window, the next-smallest must surface
        let z = [5.0, 1.0, 2.0, 3.0, 4.0, 6.0];
        let m = min_prod(&z, 3);
        assert!(m[0].is_nan() && m[1].is_nan());
        assert_eq!(&m[2..], &[1.0, 1.0, 2.0, 3.0]);
        let x = max_prod(&z, 3);
        assert_eq!(&x[2..], &[5.0, 3.0, 4.0, 6.0]);
    }

    /// A window holding a missing value is missing — the extremum never steps over it
    /// (`llv:3` on `[5, 4, NaN, 6, 7, 8]` is `[nan, nan, nan, nan, nan, 6]`) — and the
    /// windows after it are exactly the clean ones.
    #[test]
    fn a_window_holding_a_missing_value_is_missing_for_minmax() {
        let d = [5.0, 4.0, f64::NAN, 6.0, 7.0, 8.0];
        let m = min_prod(&d, 3);
        assert!(m[..5].iter().all(|x| x.is_nan()));
        assert_eq!(m[5], 6.0);
        let x = max_prod(&d, 3);
        assert!(x[..5].iter().all(|x| x.is_nan()));
        assert_eq!(x[5], 8.0);
        let d = [f64::NAN, f64::NAN, 1.0, f64::NAN, f64::NAN];
        assert!(min_prod(&d, 2).iter().all(|x| x.is_nan()));
        assert_eq!(max_prod(&d, 1)[2], 1.0);
    }

    /// Edge / dual-path branches the production callers never reach: a kernel's
    /// fast path when its only caller feeds NaN (or vice-versa), plus the
    /// empty / zero-period / no-seed / period-too-large guards.
    #[test]
    fn kernel_edge_and_dual_paths() {
        let opt = prop_options();
        // sma: a NaN *after* a finite prefix poisons the fast running sum, forcing
        // the precise slow path.
        let s = sma_prod(&[1.0, 2.0, f64::NAN, 4.0, 5.0], 2, 0);
        assert_eq!(s[1], 1.5);
        assert!(s[2].is_nan() && s[3].is_nan());
        assert_eq!(s[4], 4.5);

        // wilder / ema: empty, zero period, and fewer than `period` finite values (no seed found).
        assert_eq!(values(kprod::wilder(&col(&[]), 3, opt, &mut budget()).unwrap()).len(), 0);
        assert!(kprod::ema_seeded(&col(&[1.0, 2.0]), 0, opt, &mut budget()).is_err());
        assert!(values(kprod::wilder(&col(&[f64::NAN, 1.0]), 3, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));

        // macd: zero period, and data too short for the slow seed.
        assert!(prod::macd(&col(&[1.0, 2.0]), 0, 2, opt, &mut budget()).is_err());
        assert!(values(prod::macd(&col(&[1.0, 2.0]), 2, 5, opt, &mut budget()).unwrap()).iter().all(|x| x.is_nan()));

        // ema_cascade_in: zero period, and lookback exceeding the input length.
        let mut _ws_budget = volas_core::MemoryBudget::unbounded();
        let mut _ws_scope = _ws_budget.scope();
        let mut ws = _ws_scope.sink("indicator codec test");
        assert!(ema_cascade_in::<3>(&[1.0, 2.0], 0, &mut ws, 0).unwrap().iter().all(|x| x.is_nan()));
        assert!(ema_cascade_in::<3>(&[1.0, 2.0, 3.0], 5, &mut ws, 0)
            .unwrap()
            .iter()
            .all(|x| x.is_nan()));

        // rolling_max_min_in: invalid period, then an interior missing value, blanked in
        // the windows holding it only.
        let (hh, ll) = rolling_max_min_in(&[1.0, 2.0], &[1.0, 2.0], 0, &mut ws, 0).unwrap();
        assert!(hh.iter().all(|x| x.is_nan()) && ll.iter().all(|x| x.is_nan()));
        let (hh, ll) = rolling_max_min_in(&[1.0, f64::NAN, 3.0, 4.0], &[1.0, 2.0, 3.0, 4.0], 2, &mut ws, 0).unwrap();
        assert!(hh[1].is_nan() && hh[2].is_nan());
        assert_eq!(hh[3], 4.0);
        assert_eq!(ll[1..], [1.0, 2.0, 3.0]);

        // rolling_min / rolling_max: zero period and period > n.
        assert!(kprod::rolling_min(&col(&[1.0]), 0, opt, &mut budget()).is_err());
        assert!(max_prod(&[1.0], 5).iter().all(|x| x.is_nan()));

        // rolling_std: NaN-free fast path.
        let std = std_prod(&[1.0, 2.0, 3.0, 4.0, 5.0], 3, 1, 0);
        assert!(std[0].is_nan() && std[1].is_nan());
        assert!((std[2] - 1.0).abs() < 1e-12);

        // boll / stddev: interior-NaN slow path.
        let m = values(kprod::sma(&col(&[1.0, 2.0, f64::NAN, 4.0, 5.0]), 2, 0, opt, &mut budget()).unwrap());
        let sd = values(prod::stddev(&col(&[1.0, 2.0, f64::NAN, 4.0, 5.0]), 2, 1.0, 0, opt, &mut budget()).unwrap());
        assert_eq!(m[1], 1.5);
        assert!(m[2].is_nan() && sd[2].is_nan());

        // Interop callers gather non-contiguous arrays before entering compute.
        let arr = [1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0];
        let gathered: Vec<_> = arr.iter().step_by(2).copied().collect();
        assert_eq!(min_prod(&gathered, 2)[1..], [1.0, 2.0, 3.0]);
        assert_eq!(max_prod(&gathered, 2)[1..], [2.0, 3.0, 4.0]);

        // The naive reference helpers' own degenerate-period guards.
        assert!(naive_sma(&[1.0], 0).iter().all(|x| x.is_nan()));
        assert!(naive_std(&[1.0], 0, 1).iter().all(|x| x.is_nan()));
        assert!(naive_minmax(&[1.0], 5, true).iter().all(|x| x.is_nan()));
    }

    #[test]
    fn rolling_std_recovers_after_an_infinity_leaves() {
        // Finite but for one +inf: the fast path must not trust a NaN-free input.
        let mut d: Vec<f64> = (0..12).map(|i| (i as f64 * 0.7).sin()).collect();
        let clean = std_prod(&d, 3, 1, 0);
        d[4] = f64::INFINITY;
        let got = std_prod(&d, 3, 1, 0);
        assert!(got[4..7].iter().all(|v| v.is_nan()));
        for i in 7..12 {
            assert!(
                (got[i] - clean[i]).abs() < 1e-12,
                "row {i}: {} vs {}",
                got[i],
                clean[i]
            );
        }
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got[..4]), bits(&clean[..4]));
    }

    #[test]
    fn ema_diff_seeded_rejects_a_fast_period_longer_than_the_slow() {
        let out = values(prod::macd(&col(&[3.0, 1.5, 4.25, 2.0, 5.5]), 5, 2, prop_options(), &mut budget()).unwrap());
        assert_eq!(out.len(), 5);
        assert!(out[..4].iter().all(|x| x.is_nan()));
        assert!(out[4].is_finite());
    }
}
