use crate::exact::{Center, Csum, RecoveryBox};
use crate::ieee::{shift, unbiased_exponent};
use crate::wide::{Wide, WideExpansion, WideSum};
use crate::partials::ordinary;
use crate::{SpillBudget, SpillExhausted};

use super::{SlidingWideSum,
    charge, csum_from_scaled, csum_from_wide, exact_mean_from_csum, fits_scale,
    pick_scale, segment_end, wide_mean_from_csum, win_start, ScaleChoice, LINEAR_SPAN,
};

enum SumMode<'a> {
    Scaled { exp: i32, sum: Csum },
    Wide { sum: RecoveryBox<'a, WideExpansion<'a>> },
}

/// Amortized O(n) sliding exact sum over rolling or expanding windows.
pub type SlidingSum = SlidingSumState<'static>;

/// Sliding sum with an optional request-owned expansion allowance.
pub struct SlidingSumState<'a> {
    budget: Option<&'a SpillBudget>,
    mode: SumMode<'a>,
    next_row: usize,
    seg_end: usize,
    count: usize,
}

impl Default for SlidingSumState<'_> {
    fn default() -> Self {
        Self::with_budget(None)
    }
}

impl<'a> SlidingSumState<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            mode: SumMode::Scaled { exp: 0, sum: Csum::default() },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
        }
    }

    /// Ensure the sliding sum covers `[win_start(i, window)..=i]` (skipping missing rows).
    pub fn try_step(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let rolling = window != usize::MAX;
        if self.next_row == i && i < self.seg_end {
            return self.slide_one(i, window, n, rolling, row);
        }
        if self.next_row == i && i >= self.seg_end {
            let next_end = segment_end(i, window, n);
            match &self.mode {
                SumMode::Scaled { exp, .. } if fits_scale(*exp, LINEAR_SPAN, i..next_end, row) => {
                    self.seg_end = next_end;
                    return self.slide_one(i, window, n, rolling, row);
                }
                SumMode::Wide { .. } => {
                    self.seg_end = if rolling { next_end } else { n };
                    return self.slide_one(i, window, n, rolling, row);
                }
                SumMode::Scaled { .. } => {}
            }
        }
        self.rebuild(i, window, n, row)
    }

    #[inline]
    fn slide_one(&mut self, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let entering = row(i);
        let leaving = if rolling && i >= window { row(i - window) } else { f64::NAN };
        let has_in = entering.is_finite();
        let has_out = rolling && i >= window && leaving.is_finite();
        if has_out {
            self.count -= 1;
        }
        if has_in {
            self.count += 1;
        }
        match &mut self.mode {
            SumMode::Scaled { exp, sum } => {
                charge(1);
                let e = *exp;
                if has_in {
                    sum.add(shift(entering, -e));
                }
                if has_out {
                    sum.sub(shift(leaving, -e));
                }
                if !sum.is_exact() {
                    return self.promote_wide(i, window, n, row);
                }
            }
            SumMode::Wide { sum } => {
                charge(1);
                if has_in {
                    sum.try_add_bounded(Wide::of(entering))?;
                }
                if has_out {
                    sum.try_add_bounded(Wide::of(-leaving))?;
                }
            }
        }
        self.next_row = i + 1;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let start = win_start(i, window);
        let seg_end = segment_end(i, window, n);
        match pick_scale(start..seg_end, LINEAR_SPAN, row) {
            ScaleChoice::Common(exp) => {
                let mut sum = Csum::default();
                let mut count = 0usize;
                charge(i + 1 - start);
                for j in start..=i {
                    let x = row(j);
                    if x.is_finite() {
                        count += 1;
                        sum.add(shift(x, -exp));
                    }
                }
                self.count = count;
                if sum.is_exact() {
                    self.mode = SumMode::Scaled { exp, sum };
                    self.seg_end = seg_end;
                    self.next_row = i + 1;
                    return Ok(());
                }
            }
            ScaleChoice::Wide => {}
        }
        self.promote_wide(i, window, n, row)
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let start = win_start(i, window);
        let mut sum = WideExpansion::with_budget(self.budget);
        let mut count = 0usize;
        charge(i + 1 - start);
        for j in start..=i {
            let x = row(j);
            if x.is_finite() {
                count += 1;
                sum.try_add_bounded(Wide::of(x))?;
            }
        }
        sum.compress();
        let sum = RecoveryBox::try_new(sum, self.budget)?;
        self.count = count;
        self.mode = SumMode::Wide { sum };
        self.seg_end = if window == usize::MAX { n } else { segment_end(i, window, n) };
        self.next_row = i + 1;
        Ok(())
    }

    /// Number of finite present rows currently in the window.
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Exact rounded sum of the current window.
    pub fn try_sum_value(&self) -> Result<f64, SpillExhausted> {
        Ok(match &self.mode {
            SumMode::Scaled { exp, sum } => csum_from_scaled(*sum, *exp).value(),
            SumMode::Wide { sum } => sum.try_csum_words()?.0,
        })
    }

    /// Exact correctly-rounded quotient by `denom`.
    pub fn try_mean_value(&self, denom: f64) -> Result<f64, SpillExhausted> {
        match &self.mode {
            // A compensated pair and its quotient residual fit inline.
            SumMode::Scaled { exp, sum } => Ok(exact_mean_from_csum(*sum, *exp, denom)),
            SumMode::Wide { sum } => sum.try_divided_by_wide(Wide::of(denom)),
        }
    }

    pub fn try_csum_state(&self) -> Result<Csum, SpillExhausted> {
        match &self.mode {
            SumMode::Scaled { exp, sum } => Ok(csum_from_scaled(*sum, *exp)),
            SumMode::Wide { sum } => {
                let (hi, lo, exact) = sum.try_csum_words()?;
                Ok(Csum::from_parts(hi, lo, exact))
            }
        }
    }
}

impl SlidingSum {
    /// Ensure the sliding sum covers `[win_start(i, window)..=i]` (skipping missing rows),
    /// sliding across gaps smaller than `window` so arbitrary sparse triggers stay amortized O(n).
    pub fn advance(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        if self.next_row < i && i - self.next_row < window {
            for k in self.next_row..i {
                self.step(k, window, n, row);
            }
        }
        self.step(i, window, n, row);
    }

    /// Ensure the sliding sum covers the current window.
    pub fn step(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        ordinary(self.try_step(i, window, n, row))
    }

    pub fn sum_value(&self) -> f64 {
        ordinary(self.try_sum_value())
    }

    pub fn mean_value(&self, denom: f64) -> f64 {
        ordinary(self.try_mean_value(denom))
    }

    /// Exact 53-bit `Wide` mean of the current window divided by `denom`.
    pub fn wide_mean(&self, denom: f64) -> Wide {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn wide_mean(this: &SlidingSum, denom: f64) -> Wide {
            match &this.mode {
                SumMode::Scaled { exp, sum } => wide_mean_from_csum(*sum, *exp, denom),
                SumMode::Wide { sum } => sum.mean_by(denom),
            }
        }
        }
        wide_mean(self, denom)
    }

    /// Materialize the unscaled `Csum` for continuation-state publication.
    pub fn csum_state(&self) -> Csum {
        match &self.mode {
            SumMode::Scaled { exp, sum } => csum_from_scaled(*sum, *exp),
            SumMode::Wide { sum } => csum_from_wide(sum),
        }
    }

    /// The unscaled continuation sum without the outgoing row.
    pub fn csum_state_without(&self, leaving: f64) -> Csum {
        ordinary(self.try_csum_state_without(leaving))
    }

    /// Express the current window's center in binary units `2^unit`.
    pub fn scaled_center_at(&self, unit: i32, period: f64) -> Center {
        ordinary(self.try_scaled_center_at(unit, period))
    }
}

impl SlidingSumState<'_> {
    pub fn try_csum_state_without(&self, leaving: f64) -> Result<Csum, SpillExhausted> {
        if !leaving.is_finite() {
            return self.try_csum_state();
        }
        let (hi, lo, exact) = match &self.mode {
            SumMode::Scaled { exp, sum } => {
                let mut wide = WideSum::default();
                let (h, l) = sum.words();
                if h != 0.0 {
                    wide.add_bounded(Wide::new(h, i64::from(*exp)));
                }
                if l != 0.0 {
                    wide.add_bounded(Wide::new(l, i64::from(*exp)));
                }
                wide.add_bounded(Wide::of(-leaving));
                wide.try_csum_words()?
            }
            SumMode::Wide { sum } => {
                let mut scratch = sum.try_clone()?;
                scratch.try_add_bounded(Wide::of(-leaving))?;
                scratch.try_csum_words()?
            }
        };
        Ok(Csum::from_parts(hi, lo, exact))
    }

    pub fn try_scaled_center_at(&self, unit: i32, period: f64) -> Result<Center, SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn scaled_center_at(this: &SlidingSumState<'_>, unit: i32, period: f64) -> Result<Center, SpillExhausted> {
            let words = match &this.mode {
                SumMode::Scaled { exp, sum } => {
                    let (h, l) = sum.words();
                    let d = *exp - unit;
                    (shift(h, d), shift(l, d))
                }
                SumMode::Wide { sum } => sum.try_shifted_csum_words(unit)?,
            };
            Ok(Center::from_sum(words, period))
        }
        }
        scaled_center_at(self, unit, period)
    }
}

/// Single-window companion to [`SlidingSum::scaled_center_at`] for step recovery.
#[cold]
#[inline(never)]
pub fn window_scaled_center(rows: impl Iterator<Item = f64> + Clone, period: f64) -> (i32, Center) {
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for x in rows.clone() {
        if let Some(e) = unbiased_exponent(x) {
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    if lo > hi {
        return (0, Center::from_sum((0.0, 0.0), period));
    }
    let words = if hi - lo <= LINEAR_SPAN {
        Csum::of(rows.map(|x| shift(x, -hi))).words()
    } else {
        let mut wide = WideSum::default();
        for x in rows {
            if x.is_finite() {
                wide.add_bounded(Wide::of(x));
            }
        }
        wide.compress();
        wide.shifted_csum_words(hi)
    };
    (hi, Center::from_sum(words, period))
}

// --- 2. SlidingVariance (window::var/std/sem, dispersion, statistic::var) ---

/// Repair only windows that could not be read by the ordinary internal SMA.
#[cold]
#[inline(never)]
pub fn repair_wide_means(out: &mut [f64], period: usize, term: impl Fn(usize) -> Wide) {
    if period == 0 {
        return;
    }
    let mut sum = SlidingWideSum::new(period);
    for (i, value) in out.iter_mut().enumerate().skip(period - 1) {
        if !value.is_finite() {
            sum.step(i, &term);
            *value = sum.ordered_mean().value();
        }
    }
}

