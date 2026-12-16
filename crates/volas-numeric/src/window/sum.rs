use crate::exact::{Center, Csum, RecoveryBox};
use crate::ieee::shift;
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::{
    LINEAR_SPAN, ScaleChoice, SegmentAction, SlidingWideSum, charge, csum_from_scaled,
    decide_segment, exact_mean_from_csum, fits_scale,
    pick_scale, segment_end, win_start,
};

enum SumMode<'a> {
    Scaled { exp: i32, sum: Csum },
    Wide { sum: RecoveryBox<'a, WideExpansion<'a>> },
}

/// Sliding sum with a request-owned expansion allowance.
pub struct SlidingSumState<'a> {
    budget: &'a SpillBudget,
    mode: SumMode<'a>,
    next_row: usize,
    seg_end: usize,
    count: usize,
    infinities: super::shifted::Infinities,
}

impl<'a> SlidingSumState<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        Self {
            budget,
            mode: SumMode::Scaled { exp: 0, sum: Csum::default() },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
            infinities: Default::default(),
        }
    }

    /// Ensure the sliding sum covers `[win_start(i, window)..=i]` (skipping missing rows).
    pub fn try_step(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let rolling = window != usize::MAX;
        let is_wide = matches!(self.mode, SumMode::Wide { .. });
        let exp = match self.mode {
            SumMode::Scaled { exp, .. } => exp,
            SumMode::Wide { .. } => 0,
        };
        let mut seg_end = self.seg_end;
        if matches!(
            decide_segment(self.next_row, &mut seg_end, i, window, n, is_wide, |range| {
                fits_scale(exp, LINEAR_SPAN, range, row)
            }),
            SegmentAction::Slide
        ) {
            return self.slide_one(i, window, n, rolling, seg_end, row);
        }
        self.rebuild(i, window, n, row)
    }

    #[inline]
    fn slide_one(&mut self, i: usize, window: usize, n: usize, rolling: bool, seg_end: usize, row: &impl Fn(usize) -> f64) -> Result<(), SpillExhausted> {
        let entering = row(i);
        let leaving = if rolling && i >= window { row(i - window) } else { f64::NAN };
        let has_in = entering.is_finite();
        let has_out = rolling && i >= window && leaving.is_finite();
        match &mut self.mode {
            SumMode::Scaled { exp, sum } => {
                charge(1);
                let e = *exp;
                let mut staged = *sum;
                if has_in {
                    staged.add(shift(entering, -e));
                }
                if has_out {
                    staged.sub(shift(leaving, -e));
                }
                if !staged.is_exact() {
                    return self.promote_wide(i, window, n, row);
                }
                *sum = staged;
            }
            SumMode::Wide { sum } => {
                charge(1);
                let mut staged = sum.try_clone()?;
                if has_in {
                    staged.try_add_bounded(Wide::of(entering))?;
                }
                if has_out {
                    staged.try_add_bounded(Wide::of(-leaving))?;
                }
                **sum = staged;
            }
        }
        for (value, adding) in [(leaving, false), (entering, true)] {
            if !value.is_nan() {
                if adding { self.count += 1; } else { self.count -= 1; }
                self.infinities.account(value, adding);
            }
        }
        self.seg_end = seg_end;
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
                let mut infinities = super::shifted::Infinities::default();
                charge(i + 1 - start);
                for j in start..=i {
                    let x = row(j);
                    if x.is_finite() {
                        count += 1;
                        sum.add(shift(x, -exp));
                    } else if x.is_infinite() {
                        count += 1;
                        infinities.account(x, true);
                    }
                }
                if sum.is_exact() {
                    self.count = count;
                    self.infinities = infinities;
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
        let mut infinities = super::shifted::Infinities::default();
        charge(i + 1 - start);
        for j in start..=i {
            let x = row(j);
            if x.is_finite() {
                count += 1;
                sum.try_add_bounded(Wide::of(x))?;
            } else if x.is_infinite() {
                count += 1;
                infinities.account(x, true);
            }
        }
        sum.compress();
        let sum = RecoveryBox::try_new(sum, self.budget)?;
        self.count = count;
        self.infinities = infinities;
        self.mode = SumMode::Wide { sum };
        self.seg_end = if window == usize::MAX { n } else { segment_end(i, window, n) };
        self.next_row = i + 1;
        Ok(())
    }

    /// Number of non-NaN present rows currently in the window.
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Exact rounded sum of the current window.
    pub fn try_sum_value(&self) -> Result<f64, SpillExhausted> {
        if let Some(s) = self.infinities.value() {
            return Ok(s);
        }
        Ok(match &self.mode {
            SumMode::Scaled { exp, sum } => csum_from_scaled(*sum, *exp).value(),
            SumMode::Wide { sum } => sum.try_csum_words()?.0,
        })
    }

    /// Exact correctly-rounded quotient by `denom`.
    pub fn try_mean_value(&self, denom: f64) -> Result<f64, SpillExhausted> {
        if let Some(s) = self.infinities.value() {
            return Ok(s / denom);
        }
        match &self.mode {
            // A compensated pair and its quotient residual fit inline.
            SumMode::Scaled { exp, sum } => Ok(exact_mean_from_csum(*sum, *exp, denom)),
            SumMode::Wide { sum } => sum.try_divided_by_wide(Wide::of(denom)),
        }
    }

    fn try_finite_csum_state(&self) -> Result<Csum, SpillExhausted> {
        match &self.mode {
            SumMode::Scaled { exp, sum } => Ok(csum_from_scaled(*sum, *exp)),
            SumMode::Wide { sum } => {
                let (hi, lo, exact) = sum.try_csum_words()?;
                Ok(Csum::from_parts(hi, lo, exact))
            }
        }
    }

    pub fn try_csum_state(&self) -> Result<Csum, SpillExhausted> {
        if let Some(s) = self.infinities.value() {
            return Ok(Csum::from_parts(s, 0.0, false));
        }
        self.try_finite_csum_state()
    }
}

impl SlidingSumState<'_> {
    pub fn try_scaled_center_at(&self, unit: i32, period: f64) -> Result<Center, SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn scaled_center_at(this: &SlidingSumState<'_>, unit: i32, period: f64) -> Result<Center, SpillExhausted> {
            if let Some(special) = this.infinities.value() {
                return Ok(Center::exact(special / period));
            }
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

// --- Scaled sum conversion for variance and regression --------------------

/// Repair only windows that could not be read by the ordinary internal SMA,
/// charging ring storage to `budget`.
#[cold]
#[inline(never)]
pub fn try_repair_wide_means(
    out: &mut [f64],
    period: usize,
    budget: &SpillBudget,
    term: impl Fn(usize) -> Wide,
) -> Result<(), SpillExhausted> {
    if period == 0 || period > out.len() {
        return Ok(());
    }
    if out[period - 1..].iter().all(|v| v.is_finite()) {
        return Ok(());
    }
    let compact = SlidingWideSum::compact_storage(period).ok_or(SpillExhausted)?;
    let max = SlidingWideSum::max_storage(period).unwrap_or(compact);
    let (storage, _charge) = match budget.hold(max as u128) {
        Ok(charge) => (max, charge),
        Err(_) => (compact, budget.hold(compact as u128)?),
    };
    let mut sum = SlidingWideSum::try_new(period, storage).map_err(|_| SpillExhausted)?;
    for (i, value) in out.iter_mut().enumerate().skip(period - 1) {
        if !value.is_finite() {
            sum.try_step(i, &term).map_err(|_| SpillExhausted)?;
            *value = sum.ordered_mean_f64(budget)?;
        }
    }
    Ok(())
}
