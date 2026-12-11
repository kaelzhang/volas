//! Amortized segment recovery for rolling regression slope (beta).

use crate::exact::{Csum, RecoveryBox};
use crate::ieee::{shift, two_prod};
use crate::quotient::{
    CenteredQuotientSums, Quotient, RollingLimbRationals, limb_comoment, limb_product, limb_ratio,
};
use crate::wide::Wide;
use crate::{SpillBudget, SpillExhausted};

use super::super::{
    QUAD_SPAN, ScaleChoice, SegmentAction, charge, csum_to_wide, decide_segment, fits_scale,
    pick_scale, segment_end,
};

enum BetaMode<'a> {
    Scaled { ex: i32, ey: i32, sums: [Csum; 6] },
    Wide(RecoveryBox<'a, CenteredQuotientSums<'a>>),
    Exact(RecoveryBox<'a, ExactPairMoments<'a>>),
}

/// A rounding ambiguity promotes the current window once; each later window
/// updates the four exact totals from the entering and leaving returns alone.
struct ExactPairMoments<'a> {
    sums: [RollingLimbRationals<'a, 1>; 4],
}

impl<'a> ExactPairMoments<'a> {
    fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            sums: std::array::from_fn(|_| RollingLimbRationals::with_budget(budget)),
        }
    }

    #[cold]
    #[inline(never)]
    fn try_update(
        &mut self,
        (x, y): (Quotient, Quotient),
        entering: bool,
        budget: &SpillBudget,
    ) -> Result<(), SpillExhausted> {
        let x = x.try_to_limb_ratio(budget)?;
        let y = y.try_to_limb_ratio(budget)?;
        let xx = limb_product(&x, &x, budget)?;
        let xy = limb_product(&x, &y, budget)?;
        for (sum, term) in self.sums.iter_mut().zip([x, y, xx, xy]) {
            if entering {
                sum.try_add(&term, [1], budget)?;
            } else {
                sum.try_remove(&term, [1], budget)?;
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn try_beta(&self, count: usize, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        let x = self.sums[0].try_value(0, budget)?;
        let y = self.sums[1].try_value(0, budget)?;
        let xx = self.sums[2].try_value(0, budget)?;
        let xy = self.sums[3].try_value(0, budget)?;
        let variance = limb_comoment(&xx, &x, &x, count, budget)?;
        if variance.is_zero() {
            return Ok(0.0);
        }
        let cross = limb_comoment(&xy, &x, &y, count, budget)?;
        limb_ratio(&cross, &variance, budget)
    }
}

#[inline(always)]
fn beta_scaled_terms(rx: f64, ry: f64) -> [f64; 6] {
    let (xx_h, xx_l) = two_prod(rx, rx);
    let (xy_h, xy_l) = two_prod(rx, ry);
    [rx, ry, xx_h, xx_l, xy_h, xy_l]
}

/// Rolling regression slope recovery with an optional request-owned expansion allowance.
pub struct SlidingBetaState<'a> {
    budget: Option<&'a SpillBudget>,
    mode: BetaMode<'a>,
    next_j: usize,
    seg_end: usize,
}

impl Default for SlidingBetaState<'_> {
    fn default() -> Self {
        Self::with_budget(None)
    }
}

impl<'a> SlidingBetaState<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            mode: BetaMode::Scaled {
                ex: 0,
                ey: 0,
                sums: [Csum::default(); 6],
            },
            next_j: usize::MAX,
            seg_end: 0,
        }
    }

    /// Advance to window `[j + 1 - period ..= j]` and read its slope as cross-deviation
    /// divided by the first series’ squared deviation, bounded by `self.budget`.
    pub fn try_step(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<f64, SpillExhausted> {
        if self.next_j < j && j - self.next_j < period {
            for row in self.next_j..j {
                self.try_advance(row, period, n_returns, plain_return, wide_return)?;
            }
        }
        if self.next_j != j + 1 {
            self.try_advance(j, period, n_returns, plain_return, wide_return)?;
        }
        self.try_read(j, period, wide_return)
    }

    /// Maintain a previously activated recovery through an ordinary clean row.
    pub fn try_advance_passthrough(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<(), SpillExhausted> {
        if self.next_j == j {
            self.try_advance(j, period, n_returns, plain_return, wide_return)?;
        }
        Ok(())
    }

    fn try_advance(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<(), SpillExhausted> {
        let is_wide = matches!(self.mode, BetaMode::Wide(_) | BetaMode::Exact(_));
        let (ex, ey) = match self.mode {
            BetaMode::Scaled { ex, ey, .. } => (ex, ey),
            _ => (0, 0),
        };
        match decide_segment(
            self.next_j,
            &mut self.seg_end,
            j,
            period,
            n_returns,
            is_wide,
            |range| Self::fits_returns(ex, ey, range, plain_return),
        ) {
            SegmentAction::Slide => self.slide_one(j, period, n_returns, plain_return, wide_return),
            SegmentAction::Rebuild => self.rebuild(j, period, n_returns, plain_return, wide_return),
        }
    }

    fn fits_returns(
        ex: i32,
        ey: i32,
        range: std::ops::Range<usize>,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
    ) -> bool {
        let rx = |t: usize| {
            let (a, _, ok) = plain_return(t);
            if ok {
                a
            } else {
                f64::NAN
            }
        };
        let ry = |t: usize| {
            let (_, b, ok) = plain_return(t);
            if ok {
                b
            } else {
                f64::NAN
            }
        };
        // Also ensure no overflowing return exists in `range`.
        for t in range.clone() {
            let (a, b, ok) = plain_return(t);
            if ok && (!a.is_finite() || !b.is_finite()) {
                return false;
            }
        }
        fits_scale(ex, QUAD_SPAN, range.clone(), &rx) && fits_scale(ey, QUAD_SPAN, range, &ry)
    }

    #[cold]
    #[inline(never)]
    fn slide_one(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_beta['a](
            this: &mut SlidingBetaState<'a>, j: usize, period: usize, n_returns: usize,
            plain_return: &impl Fn(usize) -> (f64, f64, bool),
            wide_return: &impl Fn(usize) -> (Quotient, Quotient),
        ) -> Result<(), SpillExhausted> {
            // Callers invoke `step` only on clean windows (`bad == 0`), so consecutive
            // calls guarantee both entering return `j` and leaving return `j - period` are complete.
            let (ax, ay, _) = plain_return(j);
            let (ox, oy, _) = plain_return(j - period);
            let unlimited = SpillBudget::new(u128::MAX);
            let budget = this.budget.unwrap_or(&unlimited);
            match &mut this.mode {
                BetaMode::Scaled { ex, ey, sums } => {
                    charge(1);
                    let (ex_v, ey_v) = (*ex, *ey);
                    for (s, t) in sums.iter_mut().zip(beta_scaled_terms(shift(ax, -ex_v), shift(ay, -ey_v))) {
                        s.add(t);
                    }
                    for (s, t) in sums.iter_mut().zip(beta_scaled_terms(shift(ox, -ex_v), shift(oy, -ey_v))) {
                        s.sub(t);
                    }
                    if !sums.iter().all(Csum::is_exact) {
                        return this.promote_wide(j, period, n_returns, plain_return, wide_return);
                    }
                }
                BetaMode::Wide(wb) => {
                    charge(1);
                    let (rx, ry) = wide_return(j);
                    wb.try_add(rx, ry)?;
                    let (rx, ry) = wide_return(j - period);
                    wb.try_sub(rx, ry)?;
                }
                BetaMode::Exact(exact) => {
                    charge(2);
                    exact.try_update(wide_return(j - period), false, budget)?;
                    exact.try_update(wide_return(j), true, budget)?;
                }
            }
            this.next_j = j + 1;
            Ok(())
        }
        }
        slide_beta(self, j, period, n_returns, plain_return, wide_return)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<(), SpillExhausted> {
        let start = j + 1 - period;
        let seg_end = segment_end(j, period, n_returns);
        let mut all_finite_returns = true;
        charge(seg_end - start);
        for t in start..seg_end {
            let (a, b, ok) = plain_return(t);
            if ok && (!a.is_finite() || !b.is_finite()) {
                all_finite_returns = false;
                break;
            }
        }
        if all_finite_returns {
            let rx = |t: usize| {
                let (a, _, ok) = plain_return(t);
                if ok {
                    a
                } else {
                    f64::NAN
                }
            };
            let ry = |t: usize| {
                let (_, b, ok) = plain_return(t);
                if ok {
                    b
                } else {
                    f64::NAN
                }
            };
            if let (ScaleChoice::Common(ex), ScaleChoice::Common(ey)) = (
                pick_scale(start..seg_end, QUAD_SPAN, &rx),
                pick_scale(start..seg_end, QUAD_SPAN, &ry),
            ) {
                let mut sums = [Csum::default(); 6];
                charge(period);
                for t in start..=j {
                    let (a, b, _) = plain_return(t);
                    for (s, term) in sums
                        .iter_mut()
                        .zip(beta_scaled_terms(shift(a, -ex), shift(b, -ey)))
                    {
                        s.add(term);
                    }
                }
                if sums.iter().all(Csum::is_exact) {
                    self.mode = BetaMode::Scaled { ex, ey, sums };
                    self.seg_end = seg_end;
                    self.next_j = j + 1;
                    return Ok(());
                }
            }
        }
        self.promote_wide(j, period, n_returns, plain_return, wide_return)
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<(), SpillExhausted> {
        let start = j + 1 - period;
        let mut wb =
            RecoveryBox::try_new(CenteredQuotientSums::with_budget(self.budget), self.budget)?;
        charge(period);
        for t in start..=j {
            if plain_return(t).2 {
                let (rx, ry) = wide_return(t);
                wb.try_add(rx, ry)?;
            }
        }
        wb.compress();
        self.mode = BetaMode::Wide(wb);
        self.seg_end = segment_end(j, period, n_returns);
        self.next_j = j + 1;
        Ok(())
    }

    fn try_read(
        &mut self,
        j: usize,
        period: usize,
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<f64, SpillExhausted> {
        let p = period as f64;
        let unlimited = SpillBudget::new(u128::MAX);
        let budget = self.budget.unwrap_or(&unlimited);
        match &mut self.mode {
            BetaMode::Scaled { ex, ey, sums } => {
                let sx = csum_to_wide(sums[0], *ex, self.budget);
                let sy = csum_to_wide(sums[1], *ey, self.budget);
                let mut sxx = csum_to_wide(sums[2], 2 * *ex, self.budget);
                let (l_hi, l_lo) = sums[3].words();
                if l_hi != 0.0 {
                    sxx.try_add(Wide::new(l_hi, 2 * i64::from(*ex)))?;
                }
                if l_lo != 0.0 {
                    sxx.try_add(Wide::new(l_lo, 2 * i64::from(*ex)))?;
                }
                let mut sxy = csum_to_wide(sums[4], *ex + *ey, self.budget);
                let (c_hi, c_lo) = sums[5].words();
                if c_hi != 0.0 {
                    sxy.try_add(Wide::new(c_hi, i64::from(*ex + *ey)))?;
                }
                if c_lo != 0.0 {
                    sxy.try_add(Wide::new(c_lo, i64::from(*ex + *ey)))?;
                }
                let variance = sxx.try_comoment_numerator(&sx, &sx, p)?;
                let cross = sxy.try_comoment_numerator(&sx, &sy, p)?;
                Ok(cross.try_divided_by_exact_ref(&variance)?.unwrap_or(0.0))
            }
            BetaMode::Wide(wb) => {
                if let Some(value) = wb.try_ratio(period)? {
                    return Ok(value);
                }
                self.promote_exact(j, period, wide_return)
            }
            BetaMode::Exact(exact) => exact.try_beta(period, budget),
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_exact(
        &mut self,
        row: usize,
        period: usize,
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<f64, SpillExhausted> {
        let unlimited = SpillBudget::new(u128::MAX);
        let budget = self.budget.unwrap_or(&unlimited);
        let mut exact =
            RecoveryBox::try_new(ExactPairMoments::with_budget(self.budget), self.budget)?;
        charge(period);
        for j in row + 1 - period..=row {
            exact.try_update(wide_return(j), true, budget)?;
        }
        let beta = exact.try_beta(period, budget)?;
        self.mode = BetaMode::Exact(exact);
        Ok(beta)
    }
}

#[cfg(test)]
mod tests {
    use super::SlidingBetaState;
    use crate::exact::work::measure_work;
    use crate::quotient::{CenteredQuotientSums, Quotient};
    use crate::wide::Wide;

    #[test]
    fn remainder_beta_equal_nondyadic_returns_keep_exact_fallback_bounded() {
        const N: usize = 192;
        const W: usize = 32;
        let mut beta = SlidingBetaState::default();
        // A constant, non-dyadic x has exactly zero variance, but its error
        // interval overlaps zero. The overflowing plain witness selects wide mode.
        let plain = |_| (f64::INFINITY, 1.0, true);
        let wide = |i| {
            (
                Quotient::ratio_offset(Wide::of(1.0), Wide::of(3.0), 0.0),
                Quotient::of((i % 2) as f64),
            )
        };
        let ((), used) = measure_work(8 * N, || {
            for i in W - 1..N {
                assert_eq!(
                    beta.try_step(i, W, N, &plain, &wide).unwrap().to_bits(),
                    0.0_f64.to_bits()
                );
            }
        });
        eprintln!("Beta: {used}");
    }

    #[test]
    fn exact_beta_updates_nondyadic_returns_after_initial_zero_variance() {
        let x = [
            (1.0, 3.0),
            (1.0, 3.0),
            (1.0, 3.0),
            (2.0, 7.0),
            (-3.0, 5.0),
            (1.0, 11.0),
        ];
        let y = [
            (3.0, 5.0),
            (1.0, 7.0),
            (-2.0, 3.0),
            (5.0, 9.0),
            (3.0, 5.0),
            (-2.0, 3.0),
        ];
        let ratio = |(num, den)| Quotient::ratio_offset(Wide::of(num), Wide::of(den), 0.0);
        let returns = |i: usize| (ratio(x[i]), ratio(y[i]));
        let mut beta = SlidingBetaState::default();
        for i in 2..x.len() {
            let got = beta.try_step(i, 3, x.len(), &|_| (f64::INFINITY, 1.0, true), &returns).unwrap();
            let expected =
                CenteredQuotientSums::exact_ratio((i - 2..=i).map(returns), None).unwrap();
            assert_eq!(got.to_bits(), expected.to_bits(), "row {i}");
        }
    }
}
