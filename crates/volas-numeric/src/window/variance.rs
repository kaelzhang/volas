//! Amortized sliding recovery for exact unshifted second moments.
//!
//! When a common power-of-two scale keeps products exact, carry three
//! compensated sums for `Σx` and the two words of `Σx²`. Wider windows carry
//! exact expansions. Both modes read the same rounded comoment.

use crate::exact::{square_terms, Csum, RecoveryBox};
use crate::ieee::shift;
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::{
    charge, decide_segment, fits_scale, pick_scale, segment_end, wide_mean_from_csum,
    win_start, ScaleChoice, SegmentAction, QUAD_SPAN,
};

enum VarMode<'a> {
    Scaled {
        exp: i32,
        sums: [Csum; 3],
    },
    Wide {
        sum: RecoveryBox<'a, WideExpansion<'a>>,
        sq: RecoveryBox<'a, WideExpansion<'a>>,
    },
}

/// Amortized O(n) sliding exact `(Σx, Σx²)` for variance, std, sem and mean+std.
pub struct UnanchoredVariance<'a> {
    budget: Option<&'a SpillBudget>,
    mode: VarMode<'a>,
    next_row: usize,
    seg_end: usize,
    count: usize,
    pos_inf: usize,
    neg_inf: usize,
}

impl<'a> UnanchoredVariance<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            mode: VarMode::Scaled {
                exp: 0,
                sums: [Csum::default(); 3],
            },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
            pos_inf: 0,
            neg_inf: 0,
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn try_advance(
        &mut self,
        i: usize,
        period: usize,
        len: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        if self.next_row <= i && i - self.next_row < period {
            for j in self.next_row..i {
                self.step(j, period, len, row)?;
            }
        }
        if self.next_row != i + 1 {
            self.step(i, period, len, row)?;
        }
        Ok(())
    }

    /// Ensure the sliding second-moment state covers `[win_start(i, window)..=i]`.
    fn step(
        &mut self,
        i: usize,
        window: usize,
        n: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let rolling = window != usize::MAX;
        let is_wide = matches!(self.mode, VarMode::Wide { .. });
        let exp = match self.mode {
            VarMode::Scaled { exp, .. } => exp,
            VarMode::Wide { .. } => 0,
        };
        if matches!(
            decide_segment(
                self.next_row,
                &mut self.seg_end,
                i,
                window,
                n,
                is_wide,
                |range| { fits_scale(exp, QUAD_SPAN, range, row) }
            ),
            SegmentAction::Slide
        ) {
            return self.slide_one(i, window, n, rolling, row);
        }
        self.rebuild(i, window, n, row)
    }

    #[cold]
    #[inline(never)]
    fn slide_one(
        &mut self,
        i: usize,
        window: usize,
        n: usize,
        rolling: bool,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_variance(this: &mut UnanchoredVariance<'_>, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
            let entering = row(i);
            let leaving = if rolling && i >= window { row(i - window) } else { f64::NAN };
            let has_in = entering.is_finite();
            let has_out = rolling && i >= window && leaving.is_finite();
            if rolling && i >= window && !leaving.is_nan() {
                this.count -= 1;
                if leaving.is_infinite() {
                    if leaving.is_sign_positive() { this.pos_inf -= 1; } else { this.neg_inf -= 1; }
                }
            }
            if !entering.is_nan() {
                this.count += 1;
                if entering.is_infinite() {
                    if entering.is_sign_positive() { this.pos_inf += 1; } else { this.neg_inf += 1; }
                }
            }
            match &mut this.mode {
                VarMode::Scaled { exp, sums } => {
                    charge(1);
                    let e = *exp;
                    if has_in {
                        for (s, t) in sums.iter_mut().zip(square_terms(shift(entering, -e))) {
                            s.add(t);
                        }
                    }
                    if has_out {
                        for (s, t) in sums.iter_mut().zip(square_terms(shift(leaving, -e))) {
                            s.sub(t);
                        }
                    }
                    if !sums.iter().all(Csum::is_exact) {
                        return this.promote_wide(i, window, n, row);
                    }
                }
                VarMode::Wide { sum, sq } => {
                    charge(1);
                    if has_in {
                        let w = Wide::of(entering);
                        sum.try_add_bounded(w)?;
                        sq.try_add_float_product_bounded(w, w)?;
                    }
                    if has_out {
                        let w = Wide::of(leaving);
                        let neg = Wide::of(-leaving);
                        sum.try_add_bounded(neg)?;
                        sq.try_add_float_product_bounded(neg, w)?;
                    }
                }
            }
            this.next_row = i + 1;
            Ok(())
        }
        }
        slide_variance(self, i, window, n, rolling, row)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(
        &mut self,
        i: usize,
        window: usize,
        n: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let start = win_start(i, window);
        let seg_end = segment_end(i, window, n);
        match pick_scale(start..seg_end, QUAD_SPAN, row) {
            ScaleChoice::Common(exp) => {
                let mut sums = [Csum::default(); 3];
                let mut count = 0usize;
                let (mut pos_inf, mut neg_inf) = (0usize, 0usize);
                charge(i + 1 - start);
                for j in start..=i {
                    let x = row(j);
                    if x.is_finite() {
                        count += 1;
                        for (s, t) in sums.iter_mut().zip(square_terms(shift(x, -exp))) {
                            s.add(t);
                        }
                    } else if x.is_infinite() {
                        count += 1;
                        if x.is_sign_positive() { pos_inf += 1; } else { neg_inf += 1; }
                    }
                }
                self.count = count;
                self.pos_inf = pos_inf;
                self.neg_inf = neg_inf;
                if sums.iter().all(Csum::is_exact) {
                    self.mode = VarMode::Scaled { exp, sums };
                    self.seg_end = seg_end;
                    self.next_row = i + 1;
                    Ok(())
                } else {
                    self.promote_wide(i, window, n, row)
                }
            }
            ScaleChoice::Wide => self.promote_wide(i, window, n, row),
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(
        &mut self,
        i: usize,
        window: usize,
        n: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let start = win_start(i, window);
        let (mut sum, mut sq) = (
            WideExpansion::with_budget(self.budget),
            WideExpansion::with_budget(self.budget),
        );
        let mut count = 0usize;
        let (mut pos_inf, mut neg_inf) = (0usize, 0usize);
        charge(i + 1 - start);
        for j in start..=i {
            let x = row(j);
            if x.is_finite() {
                count += 1;
                let w = Wide::of(x);
                sum.try_add_bounded(w)?;
                sq.try_add_float_product_bounded(w, w)?;
            } else if x.is_infinite() {
                count += 1;
                if x.is_sign_positive() { pos_inf += 1; } else { neg_inf += 1; }
            }
        }
        sum.compress();
        sq.compress();
        let mode = VarMode::Wide {
            sum: RecoveryBox::try_new(sum, self.budget)?,
            sq: RecoveryBox::try_new(sq, self.budget)?,
        };
        self.count = count;
        self.pos_inf = pos_inf;
        self.neg_inf = neg_inf;
        self.mode = mode;
        self.seg_end = if window == usize::MAX {
            n
        } else {
            segment_end(i, window, n)
        };
        self.next_row = i + 1;
        Ok(())
    }

    /// Comoment `count·Σx² − (Σx)²` in O(1), matching the exact rounded `Wide`
    /// comoment bit for bit across both `VarMode::Scaled` and `VarMode::Wide`.
    pub fn try_moment(&self) -> Result<Wide, SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn moment(this: &UnanchoredVariance<'_>) -> Result<Wide, SpillExhausted> {
            if this.pos_inf != 0 || this.neg_inf != 0 {
                return Ok(Wide::of(f64::NAN));
            }
            let n = this.count as f64;
            match &this.mode {
                VarMode::Scaled { exp, sums } => {
                    if let Some(certified) = certified_scaled_moment(n, *exp, sums) {
                        return Ok(certified);
                    }
                    scaled_moment_exact(n, *exp, sums, this.budget)
                }
                VarMode::Wide { sum, sq } => sq.try_comoment_wide_bounded(sum, sum, n),
            }
        }
        }
        moment(self)
    }

    /// Project reversible first and second sums carried by a caller's checkpoint.
    #[doc(hidden)]
    pub fn try_read_wide_sums(
        sum: &WideExpansion<'_>, squared: &WideExpansion<'_>, count: usize,
    ) -> Result<(Wide, Wide), SpillExhausted> {
        Ok((sum.try_mean(count)?, squared.try_comoment_wide_bounded(sum, sum, count as f64)?))
    }

    /// Mean and comoment without narrowing their exponents.
    pub fn try_mean_and_moment(&self) -> Result<(Wide, Wide), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn mean_and_moment(this: &UnanchoredVariance<'_>) -> Result<(Wide, Wide), SpillExhausted> {
            if this.pos_inf != 0 || this.neg_inf != 0 {
                let mean = match (this.pos_inf > 0, this.neg_inf > 0) {
                    (true, true) => f64::NAN,
                    (true, false) => f64::INFINITY,
                    (false, true) => f64::NEG_INFINITY,
                    (false, false) => unreachable!(),
                };
                return Ok((Wide::of(mean), Wide::of(f64::NAN)));
            }
            let mean = match &this.mode {
                VarMode::Scaled { exp, sums } => wide_mean_from_csum(sums[0], *exp, this.count as f64),
                VarMode::Wide { sum, .. } => sum.try_mean(this.count)?,
            };
            Ok((mean, this.try_moment()?))
        }
        }
        mean_and_moment(self)
    }

    /// Read the population standard deviation without narrowing its exponent.
    pub fn try_population_std_wide(&self) -> Result<Wide, SpillExhausted> {
        Ok(population_std_from_moment(self.try_moment()?, self.count))
    }

    /// Compare squared channel widths before rounding, with the common
    /// population divisor already cancelled from both sides. The two sums
    /// hold the original upper and lower endpoints of each true range.
    pub fn try_compare_population_width(
        &self,
        deviation_multiplier: f64,
        [upper, lower]: [&WideExpansion<'_>; 2],
        range_multiplier: f64,
    ) -> Result<std::cmp::Ordering, SpillExhausted> {
        let n = self.count as f64;
        let moment = match &self.mode {
            VarMode::Scaled { exp, sums } => {
                let (sum, sq) = scaled_moment_components(*exp, sums, self.budget)?;
                sq.try_comoment_numerator(&sum, &sum, n)?
            }
            VarMode::Wide { sum, sq } => sq.try_comoment_numerator(sum, sum, n)?,
        };
        let mut measured = moment.try_scaled(deviation_multiplier)?.try_scaled(deviation_multiplier)?;
        let mut range = WideExpansion::with_budget(self.budget);
        range.try_add_scaled(upper, range_multiplier)?;
        range.try_add_scaled(lower, -range_multiplier)?;
        range.compress();
        measured.try_add_product_bounded(&range, &range, -1.0)?;
        measured.compress();
        let order = measured.cmp_zero();
        Ok(if deviation_multiplier.is_sign_negative() { order.reverse() } else { order })
    }

}

/// Fast-path certified rounding of `n·Σx² − (Σx)²` from exact scaled `Csum`s,
/// delegating midpoint certification to [`crate::exact::certified_comoment`].
/// Returns `Some(exact_rounded_wide)` only when the error bound proves the result
/// is strictly closer to `est` than to any rounding midpoint, guaranteeing bit-for-bit
/// agreement with `VarMode::Wide::try_comoment_wide_bounded`.
#[inline(always)]
fn certified_scaled_moment(n: f64, exp: i32, sums: &[Csum; 3]) -> Option<Wide> {
    if !sums[0].is_exact() {
        return None;
    }
    let s = sums[0].words();
    let est = crate::exact::certified_comoment(n, s, s, &sums[1..])?;
    if est < 0.0 {
        return None;
    }
    Some(Wide::new(est, 2 * i64::from(exp)))
}

#[cold]
#[inline(never)]
fn scaled_moment_exact(
    n: f64,
    exp: i32,
    sums: &[Csum; 3],
    budget: Option<&SpillBudget>,
) -> Result<Wide, SpillExhausted> {
    let (sum, sq) = scaled_moment_components(exp, sums, budget)?;
    sq.try_comoment_wide_bounded(&sum, &sum, n)
}

fn scaled_moment_components<'a>(
    exp: i32,
    sums: &[Csum; 3],
    budget: Option<&'a SpillBudget>,
) -> Result<(WideExpansion<'a>, WideExpansion<'a>), SpillExhausted> {
    let sum = super::csum_to_wide(sums[0], exp, budget);
    let mut sq = super::csum_to_wide(sums[1], 2 * exp, budget);
    let (h2, l2) = sums[2].words();
    if h2 != 0.0 {
        sq.try_add_bounded(Wide::new(h2, 2 * i64::from(exp)))?;
    }
    if l2 != 0.0 {
        sq.try_add_bounded(Wide::new(l2, 2 * i64::from(exp)))?;
    }
    sq.compress();
    Ok((sum, sq))
}

#[inline]
fn population_std_from_moment(moment: Wide, count: usize) -> Wide {
    let (sig, exp) = moment.parts();
    let norm = if exp & 1 == 0 { sig } else { sig * 2.0 };
    let p = count as f64;
    Wide::new((norm / (p * p)).sqrt(), exp.div_euclid(2))
}
