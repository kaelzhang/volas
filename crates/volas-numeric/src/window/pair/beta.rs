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
    fn with_budget(budget: &'a SpillBudget) -> Self {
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
                sum.try_add(&term, [1])?;
            } else {
                sum.try_remove(&term, [1])?;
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

/// Rolling regression slope recovery under a request-owned spill allowance.
pub struct SlidingBetaState<'a> {
    budget: &'a SpillBudget,
    mode: BetaMode<'a>,
    next_j: usize,
    seg_end: usize,
}

impl<'a> SlidingBetaState<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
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

    fn try_candidate(&self) -> Result<Self, SpillExhausted> {
        let mode = match &self.mode {
            BetaMode::Scaled { ex, ey, sums } => BetaMode::Scaled { ex: *ex, ey: *ey, sums: *sums },
            BetaMode::Wide(sums) => BetaMode::Wide(RecoveryBox::try_new(sums.try_clone()?, self.budget)?),
            BetaMode::Exact(exact) => {
                let [x, y, xx, xy] = &exact.sums;
                let sums = [x.try_clone()?, y.try_clone()?, xx.try_clone()?, xy.try_clone()?];
                BetaMode::Exact(RecoveryBox::try_new(ExactPairMoments { sums }, self.budget)?)
            }
        };
        Ok(Self { budget: self.budget, mode, next_j: self.next_j, seg_end: self.seg_end })
    }

    /// Advance to window `[j + 1 - period ..= j]` and read its slope as cross-deviation
    /// divided by the first series’ squared deviation, bounded by the caller's spill allowance.
    pub fn try_step(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> Result<f64, SpillExhausted> {
        let mut candidate = self.try_candidate()?;
        if candidate.next_j < j && j - candidate.next_j < period {
            for row in candidate.next_j..j {
                candidate.try_advance(row, period, n_returns, plain_return, wide_return)?;
            }
        }
        if candidate.next_j != j + 1 {
            candidate.try_advance(j, period, n_returns, plain_return, wide_return)?;
        }
        let value = candidate.try_read(j, period, wide_return)?;
        *self = candidate;
        Ok(value)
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
            let mut candidate = self.try_candidate()?;
            candidate.try_advance(j, period, n_returns, plain_return, wide_return)?;
            *self = candidate;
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
            let budget = this.budget;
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
                    wb.stage_terms(rx, ry, 1.0)?;
                    let (rx, ry) = wide_return(j - period);
                    wb.stage_terms(rx, ry, -1.0)?;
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
                wb.stage_terms(rx, ry, 1.0)?;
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
        let budget = self.budget;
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
        let budget = self.budget;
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
    use std::cell::Cell;

    use super::{BetaMode, SlidingBetaState, SpillBudget, SpillExhausted};
    use crate::exact::work::measure_work;
    use crate::quotient::Quotient;
    use crate::wide::Wide;

    #[test]
    fn beta_equal_nondyadic_returns_keep_exact_fallback_bounded() {
        const N: usize = 192;
        const W: usize = 32;
        let budget = SpillBudget::new(1 << 20);
        let mut beta = SlidingBetaState::with_budget(&budget);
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
        let budget = SpillBudget::new(1 << 20);
        let mut beta = SlidingBetaState::with_budget(&budget);
        // Exact covariance divided by variance for each rational window:
        // 0, -103/6, -42329/54834, and -902363/1733958.
        let expected = [0, 0xc031_2aaa_aaaa_aaab, 0xbfe8_b3cc_6bc0_8b3d, 0xbfe0_a72b_83f4_20ee];
        for (i, expected) in (2..x.len()).zip(expected) {
            let got = beta.try_step(i, 3, x.len(), &|_| (f64::INFINITY, 1.0, true), &returns).unwrap();
            assert_eq!(got.to_bits(), expected, "row {i}");
        }
    }

    #[derive(Clone, Copy)]
    enum RefusedPhase {
        Expiry,
        Addition,
        Readout,
    }

    fn check_refused_beta_phase(phase: RefusedPhase) {
        const CAP: u128 = 1 << 20;
        const PERIOD: usize = 3;
        const ROW: usize = PERIOD;
        const X: [(f64, f64); 5] = [(1., 3.), (1., 3.), (1., 3.), (2., 7.), (-3., 5.)];
        const Y: [(f64, f64); 5] = [(3., 5.), (1., 7.), (-2., 3.), (5., 9.), (3., 5.)];
        let plain = |_| (f64::INFINITY, 1.0, true);
        let ratio = |(n, d)| Quotient::ratio_offset(Wide::of(n), Wide::of(d), 0.0);
        let returns = |row: usize| (ratio(X[row]), ratio(Y[row]));
        let budget = SpillBudget::new(CAP);
        let mut beta = SlidingBetaState::with_budget(&budget);
        assert_eq!(beta.try_step(ROW - 1, PERIOD, X.len(), &plain, &returns), Ok(0.0));
        let resident = budget.live_bytes();
        assert!(resident > 0);

        let snapshot = |state: &SlidingBetaState<'_>| {
            let BetaMode::Exact(exact) = &state.mode else {
                panic!("constant nondyadic returns must enter exact recovery");
            };
            // This includes every channel's limbs, sign, exponent, factors, and debit.
            (state.next_j, state.seg_end, std::ptr::from_ref(&**exact).cast::<()>(), format!("{:?}", exact.sums))
        };
        budget.reset_peak();
        let before = snapshot(&beta);

        let readout_limit = if matches!(phase, RefusedPhase::Readout) {
            let mut candidate = beta.try_candidate().unwrap();
            candidate.try_advance(ROW, PERIOD, X.len(), &plain, &returns).unwrap();
            let before_read = budget.peak_bytes();
            assert_eq!(candidate.try_read(ROW, PERIOD, &returns), Ok(-103.0 / 6.0));
            assert!(budget.peak_bytes() > before_read);
            before_read
        } else {
            CAP
        };

        let visited = Cell::new(0);
        let restrict_at_operand = |row| {
            let seen = visited.get();
            assert_eq!(row, [ROW - PERIOD, ROW][seen]);
            visited.set(seen + 1);
            match (phase, row) {
                (RefusedPhase::Expiry, 0) | (RefusedPhase::Addition, ROW) => {
                    // The candidate and any preceding phase are already live.
                    assert!(budget.live_bytes() > resident);
                    budget.set_limit(budget.live_bytes()).unwrap();
                }
                (RefusedPhase::Readout, ROW) => budget.set_limit(readout_limit).unwrap(),
                _ => (),
            }
            returns(row)
        };
        assert_eq!(beta.try_step(ROW, PERIOD, X.len(), &plain, &restrict_at_operand), Err(SpillExhausted));
        assert_eq!(visited.get(), if matches!(phase, RefusedPhase::Expiry) { 1 } else { 2 });
        assert_eq!(budget.live_bytes(), resident);
        budget.set_limit(CAP).unwrap();
        budget.reset_peak();
        assert_eq!(snapshot(&beta), before);
        assert_eq!(beta.try_read(ROW - 1, PERIOD, &returns), Ok(0.0));
        assert_eq!(beta.try_step(ROW, PERIOD, X.len(), &plain, &returns), Ok(-103.0 / 6.0));
        assert_eq!(
            beta.try_step(ROW + 1, PERIOD, X.len(), &plain, &returns).unwrap().to_bits(),
            0xbfe8_b3cc_6bc0_8b3d,
        );
        drop(beta);
        assert_eq!(budget.live_bytes(), 0);
    }

    #[test]
    fn refused_beta_expiry_keeps_the_published_window() {
        check_refused_beta_phase(RefusedPhase::Expiry);
    }

    #[test]
    fn refused_beta_addition_keeps_the_published_window() {
        check_refused_beta_phase(RefusedPhase::Addition);
    }

    #[test]
    fn refused_beta_readout_keeps_the_published_window() {
        check_refused_beta_phase(RefusedPhase::Readout);
    }
}
