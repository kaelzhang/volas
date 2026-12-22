//! Cascaded EMA trend MAs: DEMA / TEMA / TRIMA / T3, sharing the staggered
//! [`kernels::cascade_warmup`] and the cascade lattice resume.

use super::finite_linear::TrimaNumerator;
use volas_core::budget::{try_alloc_exact_vec, MemoryReservation};
use volas_core::Result as VolasResult;
use volas_numeric::exact::Csum;
use volas_numeric::wide::{Wide, WideExpansion};
mod trima_row;
use crate::raw::kernels;
use crate::raw::smoothing::{self, ema_k, Weighted};
pub(crate) use trima_row::trima_row;
pub(super) use trima_row::{trima_admits, trima_write_initial, TRIMA_STATE_WORDS};

/// DEMA batch pass admitted under `res`.
pub fn dema_pass(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    ema_cascade_pass::<2>(data, period, res, |[e0, e1]| dema_of(e0, e1))
}

/// Shared single-pass EMA cascade lattice for DEMA (`STAGES = 2`) and TEMA (`STAGES = 3`).
fn ema_cascade_pass<const STAGES: usize>(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
    combine: impl Copy + Fn([f64; STAGES]) -> f64,
) -> VolasResult<Vec<f64>> {
    if period == 1 {
        return ema_cascade_pass_with::<STAGES, false, true>(data, period, res, combine);
    }
    let out = ema_cascade_pass_with::<STAGES, false, false>(data, period, res, combine)?;
    // an overflow stays in the cascade for good: the last value tells it
    if out.last().is_none_or(|v| v.is_finite()) {
        return Ok(out);
    }
    crate::buf::drop_vec(out, res);
    ema_cascade_pass_with::<STAGES, true, false>(data, period, res, combine)
}

#[inline(always)]
fn ema_cascade_pass_with<
    const STAGES: usize,
    const TESTED: bool,
    const IDENTITY: bool,
>(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
    combine: impl Copy + Fn([f64; STAGES]) -> f64,
) -> VolasResult<Vec<f64>> {
    let n = data.len();
    let mut out = crate::buf::alloc_filled(res, n, f64::NAN, "ema cascade")?;
    let k = ema_k(period);
    let step = |prev: f64, x: f64| {
        if IDENTITY {
            smoothing::ema_identity(x)
        } else if TESTED {
            smoothing::ema_blend(prev, x, k)
        } else {
            smoothing::ema_blend_plain(prev, x, k)
        }
    };
    let Some((lookback, mut e)) = kernels::cascade_warmup_f64::<STAGES>(data, period, false, step)
    else {
        return Ok(out);
    };
    out[lookback] = combine(e);
    let advance = |e: &mut [f64; STAGES], input: f64| {
        let mut x = input;
        for stage in e.iter_mut() {
            *stage = step(*stage, x);
            x = *stage;
        }
        combine(*e)
    };
    for i in (lookback + 1)..n {
        out[i] = advance(&mut e, data[i]);
    }
    Ok(out)
}

/// DEMA's combine `2·e1 − e2` of its two stages, the one owner of it for the full
/// computation and the resumes; a combine of finite stages that overflows although the
/// result is a number is formed from the stages scaled into range
/// ([`volas_numeric::scale::widened`]).
#[inline(always)]
pub(super) fn dema_of(e1: f64, e2: f64) -> f64 {
    let value = 2.0 * e1 - e2;
    if value.is_finite() {
        value
    } else {
        dema_wide(e1, e2)
    }
}

#[cold]
#[inline(never)]
fn dema_wide(e1: f64, e2: f64) -> f64 {
    volas_numeric::scale::widened([e1, e2], 1, |[e1, e2]| 2.0 * e1 - e2)
}

/// TEMA's combine `3·e1 − 3·e2 + e3` of its three stages (see [`dema_of`]).
#[inline(always)]
pub(super) fn tema_of(e1: f64, e2: f64, e3: f64) -> f64 {
    let value = 3.0 * e1 - 3.0 * e2 + e3;
    if value.is_finite() {
        value
    } else {
        tema_wide(e1, e2, e3)
    }
}

#[cold]
#[inline(never)]
fn tema_wide(e1: f64, e2: f64, e3: f64) -> f64 {
    volas_numeric::scale::widened([e1, e2, e3], 1, |[e1, e2, e3]| 3.0 * e1 - 3.0 * e2 + e3)
}

#[cold]
#[inline(never)]
pub(super) fn dema_wide_value(e1: f64, e2: f64) -> volas_numeric::wide::Wide {
    volas_numeric::wide::Wide::new(2.0 * (e1 * 0.0625) - (e2 * 0.0625), 4)
}

#[cold]
#[inline(never)]
pub(super) fn tema_wide_value(e1: f64, e2: f64, e3: f64) -> volas_numeric::wide::Wide {
    volas_numeric::wide::Wide::new(3.0 * (e1 * 0.0625) - 3.0 * (e2 * 0.0625) + (e3 * 0.0625), 4)
}

/// TEMA batch pass admitted under `res`.
pub fn tema_pass(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    ema_cascade_pass::<3>(data, period, res, |[e0, e1, e2]| tema_of(e0, e1, e2))
}

/// Fused TRIMA batch pass admitted under `res`.
pub fn trima_pass(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    trima_pass_admitted(data, period, res)
}

volas_numeric::fma_dispatch! {
/// Fused TRIMA batch pass admitted under `res`, returning the admitted buffer directly.
pub(crate) fn trima_pass_admitted(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    let n = data.len();
    if period == 0 || period > n {
        return crate::buf::alloc_filled(res, n, f64::NAN, "trima");
    }
    if period == 1 {
        return kernels::sma_pass(data, 1, res);
    }
    // Skip a leading-NaN warm-up prefix (see `wma`).
    let start = data.iter().position(|x| !x.is_nan()).unwrap_or(n);
    if start > 0 {
        let sub = trima_pass_admitted(&data[start..], period, res)?;
        let mut out = match try_alloc_exact_vec::<f64>(n, res, "trima") {
            Ok(v) => v,
            Err(err) => {
                crate::buf::drop_vec(sub, res);
                return Err(err);
            }
        };
        out.resize(start, f64::NAN);
        out.extend_from_slice(sub.as_slice());
        crate::buf::drop_vec(sub, res);
        return Ok(out);
    }
    let mut out = crate::buf::alloc_filled(res, n, f64::NAN, "trima")?;
    let (a, b) = trima_windows(period);
    let mut ring_buf = match try_alloc_exact_vec::<f64>(b, res, "trima ring") {
        Ok(v) => v,
        Err(err) => {
            crate::buf::drop_vec(out, res);
            return Err(err);
        }
    };
    ring_buf.resize(b, 0.0);
    let step = (|| -> VolasResult<(bool, bool, bool)> {
        let dst = out.as_mut_slice();
        let af = a as f64;
        let bf = b as f64;
        let mut sum1 = Csum::default();
        let mut sum2 = Csum::default();
        let mut numerator = Csum::default();
        let mut reproject = false;
        let mut clean = true;
        let spill = std::cell::OnceCell::new();
        let ring = ring_buf.as_mut_slice();
        let mut slot = 0usize;
        let mut inner_cnt = 0usize;
        let mut ahead = Csum::default();
        let delayed = |j: usize| if j + 1 >= b { data[j + 1 - b] } else { f64::NAN };
        for i in 0..n {
            if i >= period {
                numerator.sub_sum(&ahead);
            }
            for (j, enter) in [(i, true), (i.wrapping_sub(a), false)] {
                if !enter && i < a {
                    continue;
                }
                let x = delayed(j);
                match (crate::missing::is_nan(x), enter) {
                    (false, true) => ahead.add(x),
                    (false, false) => ahead.sub(x),
                    _ => {}
                }
            }
            if clean && i + 1 >= a && !ahead.is_exact() {
                let budget = crate::buf::lazy_spill(&spill, res, "TRIMA recovery")?;
                ahead = Csum::try_of((i + 1 - a..=i).map(delayed).filter(|x| !crate::missing::is_nan(*x)), budget)
                    .map_err(|_| res.spill_refusal_error("TRIMA recovery"))?;
                clean &= ahead.is_exact();
            }
            sum1.add(data[i]);
            if i >= a {
                sum1.sub(data[i - a]);
            }
            if !sum1.is_exact() && i + 1 >= a {
                clean &= sum1.value().is_finite();
                if clean {
                    let budget = crate::buf::lazy_spill(&spill, res, "TRIMA recovery")?;
                    sum1 = Csum::try_of(data[i + 1 - a..=i].iter().copied(), budget)
                        .map_err(|_| res.spill_refusal_error("TRIMA recovery"))?;
                    clean &= sum1.is_exact();
                }
            }
            if !clean {
                break;
            }
            if i + 1 >= a {
                numerator.add_sum(&sum1);
                let inner = sum1.mean(af);
                sum2.add(inner);
                if inner_cnt >= b {
                    sum2.sub(ring[slot]); // the inner mean leaving the outer window
                }
                ring[slot] = inner;
                slot += 1;
                if slot == b {
                    slot = 0;
                }
                inner_cnt += 1;
                if !sum2.is_exact() && i + 1 >= b {
                    clean &= sum2.value().is_finite();
                    if clean {
                        // the window's inner means, oldest first (fewer than `b` at the start)
                        let m = inner_cnt.min(b);
                        let budget = crate::buf::lazy_spill(&spill, res, "TRIMA recovery")?;
                        sum2 = Csum::try_of((0..m).map(|k| ring[(slot + b - m + k) % b]), budget)
                            .map_err(|_| res.spill_refusal_error("TRIMA recovery"))?;
                        clean &= sum2.is_exact();
                    }
                }
                if !clean {
                    break;
                }
                if inner_cnt >= b {
                    let rounded = sum2.mean(bf);
                    dst[i] = rounded;
                    if rounded.abs() <= f64::MIN_POSITIVE {
                        if numerator.is_exact() {
                            dst[i] = TrimaNumerator::correct_narrow(numerator, rounded, a, b);
                        } else {
                            reproject = true;
                        }
                    }
                }
            }
        }
        Ok((clean, sum1.value().is_finite(), reproject))
    })();
    crate::buf::drop_vec(ring_buf, res);
    let (clean, sum1_finite, reproject) = match step {
        Ok(state) => state,
        Err(err) => {
            crate::buf::drop_vec(out, res);
            return Err(err);
        }
    };
    if clean && sum1_finite && crate::guard::finite_means(out.as_slice(), period - 1) {
        if reproject {
            TrimaNumerator::new().project_rows(data, period, 0..n, out.as_mut_slice());
        }
        return Ok(out);
    }
    crate::buf::drop_vec(out, res);
    trima_composed(data, period, res)
}
}

fn trima_composed(
    data: &[f64],
    period: usize,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    let (a, b) = trima_windows(period);
    let inner = kernels::sma_pass(data, a, res)?;
    let mut out = match kernels::sma_internal_pass(&inner, b, res) {
        Ok(v) => v,
        Err(err) => {
            crate::buf::drop_vec(inner, res);
            return Err(err);
        }
    };
    crate::buf::drop_vec(inner, res);
    TrimaNumerator::new().project_rows(data, period, 0..data.len(), &mut out);
    Ok(out)
}

/// Row `j` of the series `term` delayed by `b` rows — `term(j − b)`, missing before
/// row `b` — the input of TRIMA's lagging inner slide (see [`trima_row`]), delayed by
/// one row less than the outer window.
#[inline(always)]
fn trima_delayed(j: usize, b: usize, term: impl Fn(usize) -> f64) -> f64 {
    if j >= b {
        term(j - b)
    } else {
        f64::NAN
    }
}

/// T3's arithmetic (TA-Lib `ta_T3.c`): the weighted EMA form `(k·x) + ((1 − k)·e)` of
/// its six stages ([`Weighted`] — T3's own form, not `ta_EMA.c`'s) and the
/// `vfactor`-derived combine coefficients `c1=-v³`, `c2=3(v²−c1)`, `c3=-6v²−3(v−c1)`,
/// `c4=1+3v−c1+3v²`, computed in TA-Lib's float order. The one owner for the full
/// computation, its captured state and its resumes.
#[derive(Clone, Copy)]
struct T3 {
    stage: Weighted,
    c: [f64; 4],
    vfactor: f64,
}

impl T3 {
    fn new(period: usize, vfactor: f64) -> Self {
        let v2 = vfactor * vfactor;
        let c1 = -(v2 * vfactor);
        let c2 = 3.0 * (v2 - c1);
        let c3 = -6.0 * v2 - 3.0 * (vfactor - c1);
        let c4 = 1.0 + 3.0 * vfactor - c1 + 3.0 * v2;
        T3 {
            stage: t3_stage(period),
            c: [c1, c2, c3, c4],
            vfactor,
        }
    }

    /// `c1·e6 + c2·e5 + c3·e4 + c4·e3` over the stages `e = [e1..e6]`.
    #[inline(always)]
    fn combine(&self, e: &[f64; 6]) -> f64 {
        self.combine_in(e, &crate::buf::INLINE_SPILL)
    }

    #[inline(always)]
    fn combine_in(&self, e: &[f64; 6], spill: &volas_numeric::SpillBudget) -> f64 {
        let [c1, c2, c3, c4] = self.c;
        let value = c1 * e[5] + c2 * e[4] + c3 * e[3] + c4 * e[2];
        if value.is_finite() {
            self.settle_in(e, value, spill)
        } else {
            self.wide_in(e, value, spill)
        }
    }

    /// The combine of finite stages whose plain arithmetic left the range: the same
    /// rule on the stages scaled into it, so its rounding is the in-range read's.
    #[cold]
    #[inline(never)]
    fn wide_in(&self, e: &[f64; 6], value: f64, spill: &volas_numeric::SpillBudget) -> f64 {
        if !self.vfactor.is_finite() || !e[2..].iter().all(|word| word.is_finite()) {
            return value;
        }
        volas_numeric::scale::rescaled([e[2], e[3], e[4], e[5]], 1, |[e3, e4, e5, e6]| {
            let scaled = [0.0, 0.0, e3, e4, e5, e6];
            let [c1, c2, c3, c4] = self.c;
            self.settle_in(&scaled, c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3, spill)
        })
    }

    /// A finite combine, or the polynomial from the original factor where a tiny
    /// factor, a cancellation or a tiny result lost the rounded coefficients' bits.
    #[inline(always)]
    fn settle_in(&self, e: &[f64; 6], value: f64, spill: &volas_numeric::SpillBudget) -> f64 {
        let peak = e[2].abs().max(e[3].abs()).max(e[4].abs()).max(e[5].abs());
        let cancellation = peak != 0.0 && value.abs() <= peak * f64::from_bits((1023 - 44) << 52);
        if self.vfactor.is_finite()
            && (!t3_factor_in_range(self.vfactor)
                || !value.is_finite()
                || cancellation
                || (value != 0.0 && value.abs() < volas_numeric::algebra::WEIGHTED_FLOOR))
            && e[2..].iter().all(|word| word.is_finite())
        {
            self.polynomial(e, spill).value()
        } else {
            value
        }
    }

    /// The linear, quadratic and cubic terms are differences of EMA stages.
    /// Keep their exact expansions through multiplication by the original v.
    #[cold]
    #[inline(never)]
    fn polynomial(&self, e: &[f64; 6], spill: &volas_numeric::SpillBudget) -> Wide {
        let [_, _, e3, e4, e5, e6] = *e;
        let v = self.vfactor;
        let eval = || -> std::result::Result<Wide, volas_numeric::SpillExhausted> {
            let mut cubic = WideExpansion::of_in(e3, spill);
            cubic.try_add_float_product(Wide::of(e4), Wide::of(-3.0))?;
            cubic.try_add_float_product(Wide::of(e5), Wide::of(3.0))?;
            cubic.try_add_f64(-e6)?;
            cubic.compress();
            let mut quadratic = WideExpansion::with_budget(spill);
            quadratic.try_add_scaled(&cubic, v)?;
            quadratic.try_add_float_product(Wide::of(e3), Wide::of(3.0))?;
            quadratic.try_add_float_product(Wide::of(e4), Wide::of(-6.0))?;
            quadratic.try_add_float_product(Wide::of(e5), Wide::of(3.0))?;
            quadratic.compress();
            let mut linear = WideExpansion::with_budget(spill);
            linear.try_add_scaled(&quadratic, v)?;
            linear.try_add_float_product(Wide::of(e3), Wide::of(3.0))?;
            linear.try_add_float_product(Wide::of(e4), Wide::of(-3.0))?;
            linear.compress();
            let mut result = WideExpansion::with_budget(spill);
            result.try_add_scaled(&linear, v)?;
            result.try_add_f64(e3)?;
            result.try_mean(1)
        };
        eval().unwrap_or_else(|_| {
            let [c1, c2, c3, c4] = self.c;
            Wide::of(c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3)
        })
    }
}

#[cold]
#[inline(never)]
pub(super) fn t3_wide_value(period: usize, vfactor: f64, e: &[f64; 6]) -> Wide {
    // The combine's own rule on the stages lowered by `2⁶⁴` (an exact scaling), so a
    // read past the range rounds as the same stages read in range.
    Wide::new(
        T3::new(period, vfactor).combine(&e.map(volas_numeric::scale::lower)),
        64,
    )
}

pub(super) fn t3_seed_value(period: usize, e: &[f64; 6]) -> f64 {
    T3::new(period, 0.7).combine(e)
}

impl T3 {
    /// Advance the six stages by `x` and combine them.
    #[inline(always)]
    fn advance(&self, e: &mut [f64; 6], x: f64) -> f64 {
        self.advance_in(e, x, &crate::buf::INLINE_SPILL)
    }

    #[inline(always)]
    fn advance_in(&self, e: &mut [f64; 6], x: f64, spill: &volas_numeric::SpillBudget) -> f64 {
        let stage = self.stage;
        kernels::cascade_step(e, x, move |prev: f64, x: f64| stage.step(prev, x));
        self.combine_in(e, spill)
    }

    /// [`Self::advance`] with the stages' plain steps ([`Weighted::plain`]) for a
    /// proven input range.
    #[inline(always)]
    fn advance_plain_in(&self, e: &mut [f64; 6], x: f64, spill: &volas_numeric::SpillBudget) -> f64 {
        let stage = self.stage;
        kernels::cascade_step(e, x, move |prev: f64, x: f64| stage.plain(prev, x));
        self.combine_in(e, spill)
    }
}

/// The step of each T3 stage over `period`: `k = 2/(period + 1)` in the weighted form.
fn t3_stage(period: usize) -> Weighted {
    Weighted::new(ema_k(period))
}

fn t3_factor_in_range(vfactor: f64) -> bool {
    vfactor == 0.0 || (f64::from_bits((1023 - 128) << 52)..=1.0).contains(&vfactor)
}

pub(crate) fn t3_projection(period: usize, vfactor: f64, stages: &[f64; 6]) -> f64 {
    T3::new(period, vfactor).combine(stages)
}

/// Batch kernel publishing its terminal recurrence states.
pub fn t3_pass(
    data: &[f64],
    period: usize,
    vfactor: f64,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    t3_admitted_pass(data, period, vfactor, false, res)
}

/// T3 with prices known bounded when `bounded` is true.
pub fn t3_admitted_pass(
    data: &[f64],
    period: usize,
    vfactor: f64,
    bounded: bool,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    // With these coefficients all the nonzero terms of the combination
    // stay normal when the stages stay in the signed input band.
    if !t3_factor_in_range(vfactor) || !smoothing::weighted_prices_in_range(data.iter().copied()) {
        return t3_pass_with::<true, false>(data, period, vfactor, res);
    }
    if bounded && (0.0..=1.0).contains(&vfactor) {
        return t3_pass_with::<false, true>(data, period, vfactor, res);
    }
    // The same-sign input band bounds all six weighted stages. With vfactor
    // in [0, 1], the absolute coefficient sum is at most 27, so the combine
    // cannot overflow either.
    t3_pass_with::<false, false>(data, period, vfactor, res)
}

/// [`t3_pass`] with plain or checked stage steps and combines.
#[inline(always)]
fn t3_pass_with<const TESTED: bool, const BOUNDED: bool>(
    data: &[f64],
    period: usize,
    vfactor: f64,
    res: &mut MemoryReservation,
) -> VolasResult<Vec<f64>> {
    let n = data.len();
    let mut out = crate::buf::alloc_filled(res, n, f64::NAN, "t3")?;
    let t3 = T3::new(period, vfactor);
    let stage = t3.stage;
    // Single-pass lattice instead of six sequential passes: the six stages cascade
    // (stage j consumes stage j-1's *current* output) so they share one
    // staggered-warmup traversal ([`kernels::cascade_warmup`]); the steady state then
    // advances the six-deep chain per bar (TA-Lib's lattice) and emits the combine in
    // place.
    let Some((lookback, mut e)) =
        kernels::cascade_warmup_f64::<6>(data, period, BOUNDED, |p, x| {
            if BOUNDED {
                stage.plain(p, x)
            } else {
                stage.step(p, x)
            }
        })
    else {
        return Ok(out);
    };
    let spill = match crate::buf::dynamic_spill(res, "t3 recovery") {
        Ok(spill) => spill,
        Err(err) => {
            crate::buf::drop_vec(out, res);
            return Err(err);
        }
    };
    out[lookback] = t3.combine_in(&e, &spill);
    for i in (lookback + 1)..n {
        out[i] = if TESTED {
            t3.advance_in(&mut e, data[i], &spill)
        } else {
            t3.advance_plain_in(&mut e, data[i], &spill)
        };
    }
    Ok(out)
}

pub(super) fn t3_of(period: usize, vfactor: f64, e: &[f64; 6]) -> f64 {
    T3::new(period, vfactor).combine(e)
}

/// Final T3 state `[e0..e5]`, or `None` if unseeded.
/// Scalar single-row DEMA step: the value at `row` from `state = [e0, e1]`,
/// zero-alloc and bit-identical to one Vec-kernel iteration (same `ema_cascade_step`
/// lattice + `2·e0 − e1` combine). The carried `state` is as-of `row-1`; the cascade as
/// of `row` is written into `next`.
pub(crate) fn dema_resume_one(
    data: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    let period = std::num::NonZeroUsize::new(period)?;
    let (Ok(st), Ok(e)) = (<[f64; 2]>::try_from(state), <&mut [f64; 2]>::try_from(next)) else {
        return None;
    };
    let x = *data.get(row)?;
    *e = st;
    kernels::ema_cascade_step(e, x, period);
    Some(dema_of(e[0], e[1]))
}

/// Scalar single-row twin of [`tema_resume`]: the value at `row` from `state = [e0, e1, e2]`,
/// zero-alloc and bit-identical to one Vec-kernel iteration (same `ema_cascade_step`
/// lattice + `3·e0 − 3·e1 + e2` combine). The carried `state` is as-of `row-1`; the
/// cascade as of `row` is written into `next`.
pub(crate) fn tema_resume_one(
    data: &[f64],
    period: usize,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    let period = std::num::NonZeroUsize::new(period)?;
    let (Ok(st), Ok(e)) = (<[f64; 3]>::try_from(state), <&mut [f64; 3]>::try_from(next)) else {
        return None;
    };
    let x = *data.get(row)?;
    *e = st;
    kernels::ema_cascade_step(e, x, period);
    Some(tema_of(e[0], e[1], e[2]))
}

/// Scalar single-row twin of [`t3_resume`]: the value at `row` from `state = [e0..e5]`,
/// zero-alloc and bit-identical to one Vec-kernel iteration (the same [`T3`] lattice
/// step and combine). State is as-of `row-1`; the cascade as of `row` is written into
/// `next`.
pub(crate) fn t3_resume_one(
    data: &[f64],
    period: usize,
    vfactor: f64,
    row: usize,
    state: &[f64],
    next: &mut [f64],
) -> Option<f64> {
    if period == 0 {
        return None;
    }
    let (Ok(st), Ok(e)) = (<[f64; 6]>::try_from(state), <&mut [f64; 6]>::try_from(next)) else {
        return None;
    };
    let x = *data.get(row)?;
    *e = st;
    Some(T3::new(period, vfactor).advance(e, x))
}

/// TRIMA's two SMA windows `(a, b)` for `period` (see [`trima`]).
pub(super) fn trima_windows(period: usize) -> (usize, usize) {
    let [inner, outer] = crate::raw::exact_average::average_factors(
        crate::raw::indicators::FiniteKind::Trima, period,
    );
    (inner, outer)
}

/// How many input rows before the current one a [`trima`] step reads: the row leaving
/// its lagging inner slide, `a + b − 1 = period` rows back — the row an SMA over the
/// whole period drops (see [`trima_row`]).
pub(crate) fn trima_reach(period: usize) -> usize {
    period
}

pub fn dema_state_admits(state: &[f64]) -> bool {
    state.len() == 2 && state.iter().all(|w| w.is_finite())
}
pub fn tema_state_admits(state: &[f64]) -> bool {
    state.len() == 3 && state.iter().all(|w| w.is_finite())
}
pub fn t3_state_admits(state: &[f64]) -> bool {
    state.len() == 6 && state.iter().all(|w| w.is_finite())
}
