//! Amortized sliding recovery for exact unshifted second moments.
//!
//! When a common power-of-two scale keeps products exact, carry three
//! compensated sums for `Σx` and the two words of `Σx²`. Wider windows carry
//! exact expansions. Both modes supply the same exact centered numerator.

use crate::exact::{certify_scaled_variance, square_terms, Csum, RecoveryBox};
use crate::ieee::shift;
use crate::moments::CertifiedMoments;
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::{
    charge, decide_segment, fits_scale, pick_scale, segment_end,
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
    budget: &'a SpillBudget,
    mode: VarMode<'a>,
    next_row: usize,
    seg_end: usize,
    count: usize,
    infinities: super::shifted::Infinities,
}

impl<'a> UnanchoredVariance<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        Self {
            budget,
            mode: VarMode::Scaled {
                exp: 0,
                sums: [Csum::default(); 3],
            },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
            infinities: Default::default(),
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
        if self.next_row == i + 1 {
            return Ok(());
        }
        if self.next_row < i && i - self.next_row < period {
            let mode = match &self.mode {
                VarMode::Scaled { exp, sums } => VarMode::Scaled { exp: *exp, sums: *sums },
                VarMode::Wide { sum, sq } => VarMode::Wide {
                    sum: RecoveryBox::try_new(sum.try_clone()?, self.budget)?,
                    sq: RecoveryBox::try_new(sq.try_clone()?, self.budget)?,
                },
            };
            let mut staged = Self { mode, ..*self };
            for j in self.next_row..=i {
                staged.step(j, period, len, row)?;
            }
            *self = staged;
            return Ok(());
        }
        self.step(i, period, len, row)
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
        let mut seg_end = self.seg_end;
        if matches!(
            decide_segment(
                self.next_row,
                &mut seg_end,
                i,
                window,
                n,
                is_wide,
                |range| { fits_scale(exp, QUAD_SPAN, range, row) }
            ),
            SegmentAction::Slide
        ) {
            return self.slide_one(i, window, n, rolling, seg_end, row);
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
        seg_end: usize,
        row: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_variance(this: &mut UnanchoredVariance<'_>, i: usize, window: usize, n: usize, rolling: bool, seg_end: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
            let entering = row(i);
            let leaving = if rolling && i >= window { row(i - window) } else { f64::NAN };
            let has_in = entering.is_finite();
            let has_out = rolling && i >= window && leaving.is_finite();
            match &mut this.mode {
                VarMode::Scaled { exp, sums } => {
                    charge(1);
                    let e = *exp;
                    let mut staged = *sums;
                    if has_in {
                        for (s, t) in staged.iter_mut().zip(square_terms(shift(entering, -e))) {
                            s.add(t);
                        }
                    }
                    if has_out {
                        for (s, t) in staged.iter_mut().zip(square_terms(shift(leaving, -e))) {
                            s.sub(t);
                        }
                    }
                    if !staged.iter().all(Csum::is_exact) {
                        return this.promote_wide(i, window, n, row);
                    }
                    *sums = staged;
                }
                VarMode::Wide { sum, sq } => {
                    charge(1);
                    let mut staged_sum = sum.try_clone()?;
                    let mut staged_sq = sq.try_clone()?;
                    if has_in {
                        let w = Wide::of(entering);
                        staged_sum.try_add_bounded(w)?;
                        staged_sq.try_add_float_product_bounded(w, w)?;
                    }
                    if has_out {
                        let w = Wide::of(leaving);
                        let neg = Wide::of(-leaving);
                        staged_sum.try_add_bounded(neg)?;
                        staged_sq.try_add_float_product_bounded(neg, w)?;
                    }
                    **sum = staged_sum;
                    **sq = staged_sq;
                }
            }
            for (value, adding) in [(leaving, false), (entering, true)] {
                if !value.is_nan() {
                    if adding { this.count += 1; } else { this.count -= 1; }
                    this.infinities.account(value, adding);
                }
            }
            this.seg_end = seg_end;
            this.next_row = i + 1;
            Ok(())
        }
        }
        slide_variance(self, i, window, n, rolling, seg_end, row)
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
                let mut sample = Observations::default();
                charge(i + 1 - start);
                let values = (start..=i).map(row).filter(|&x| sample.observe(x));
                if let Some(sums) = scaled_sums(values, exp) {
                    self.count = sample.count;
                    self.infinities = sample.infinities;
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
        let mut sample = Observations::default();
        charge(i + 1 - start);
        let values = (start..=i).map(row).filter(|&x| sample.observe(x));
        let (sum, sq) = try_wide_sums(values, self.budget)?;
        let mode = VarMode::Wide {
            sum: RecoveryBox::try_new(sum, self.budget)?,
            sq: RecoveryBox::try_new(sq, self.budget)?,
        };
        self.count = sample.count;
        self.infinities = sample.infinities;
        self.mode = mode;
        self.seg_end = if window == usize::MAX {
            n
        } else {
            segment_end(i, window, n)
        };
        self.next_row = i + 1;
        Ok(())
    }

    /// Read the mean and exact centered numerator of the current window.
    pub fn try_certified(&self) -> std::result::Result<Option<CertifiedMoments>, SpillExhausted> {
        if self.count == 0 { return Ok(None); }
        if let Some(mean) = self.infinities.value() {
            return Ok(Some(CertifiedMoments::undefined(Wide::of(mean), self.count)));
        }
        let readout = match &self.mode {
            VarMode::Scaled { exp, sums } => certify_scaled_variance(self.count, *exp, sums),
            VarMode::Wide { sum, sq } => try_certify_wide(sum, sq, self.count)?,
        };
        Ok(Some(readout))
    }

    /// Compare squared channel widths before rounding, with the common
    /// population divisor already cancelled from both sides. The two sums
    /// hold the original upper and lower endpoints of each true range.
    pub fn try_compare_population_width(
        &self,
        deviation_multiplier: f64,
        [upper, lower]: [&[Wide]; 2],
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

#[derive(Default)]
struct Observations {
    count: usize,
    infinities: super::shifted::Infinities,
}

impl Observations {
    fn observe(&mut self, value: f64) -> bool {
        if !value.is_nan() {
            self.count += 1;
            self.infinities.account(value, true);
        }
        value.is_finite()
    }
}

fn scaled_sums(values: impl Iterator<Item = f64>, exp: i32) -> Option<[Csum; 3]> {
    let mut sums = [Csum::default(); 3];
    for x in values {
        for (sum, term) in sums.iter_mut().zip(square_terms(shift(x, -exp))) {
            sum.add(term);
        }
    }
    sums.iter().all(Csum::is_exact).then_some(sums)
}

fn try_wide_sums(
    values: impl Iterator<Item = f64>, budget: &SpillBudget,
) -> Result<(WideExpansion<'_>, WideExpansion<'_>), SpillExhausted> {
    let mut sum = WideExpansion::with_budget(budget);
    let mut square = WideExpansion::with_budget(budget);
    for value in values {
        let value = Wide::of(value);
        sum.try_add_bounded(value)?;
        square.try_add_float_product_bounded(value, value)?;
    }
    sum.compress();
    square.compress();
    Ok((sum, square))
}

fn try_certify_wide(
    sum: &WideExpansion<'_>, square: &WideExpansion<'_>, count: usize,
) -> Result<CertifiedMoments, SpillExhausted> {
    if count as u128 <= (1 << f64::MANTISSA_DIGITS) {
        let centered = square.try_comoment_numerator(sum, sum, count as f64)?;
        Ok(CertifiedMoments::from_centered_terms(sum.as_ref(), centered.as_ref(), count))
    } else {
        Ok(CertifiedMoments::from_terms(sum.as_ref().iter().copied(), square.as_ref().iter().copied(), count))
    }
}

/// Read one selected sample using temporary, unboxed expansions when needed.
pub(crate) fn try_sample_moments(values: &[f64], budget: &SpillBudget) -> Result<CertifiedMoments, SpillExhausted> {
    let count = values.len();
    if let ScaleChoice::Common(exp) = pick_scale(0..count, QUAD_SPAN, &|i| values[i]) {
        charge(count);
        if let Some(sums) = scaled_sums(values.iter().copied(), exp) {
            return Ok(certify_scaled_variance(count, exp, &sums));
        }
    }
    charge(count);
    let (sum, square) = try_wide_sums(values.iter().copied(), budget)?;
    try_certify_wide(&sum, &square, count)
}

fn scaled_moment_components<'a>(
    exp: i32,
    sums: &[Csum; 3],
    budget: &'a SpillBudget,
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
