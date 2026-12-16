//! Amortized weighted sliding sums: [`SlidingWmaState`] and [`SlidingLinearState`].

use crate::exact::{Csum, RecoveryBox};
use crate::ieee::shift;
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::{
    LINEAR_SPAN, ScaleChoice, SegmentAction, charge, csum_from_scaled,
    decide_segment, exact_mean_from_csum, fits_scale,
    pick_scale, segment_end,
};

use super::shifted::NonFinite;

// --- Linear weights in observation order ---------------------------

enum WmaMode<'a> {
    Scaled { exp: i32, sum: Csum, wsum: Csum },
    Wide { sum: RecoveryBox<'a, WideExpansion<'a>>, wsum: RecoveryBox<'a, WideExpansion<'a>> },
}

/// Sliding WMA with a request-owned expansion allowance.
pub struct SlidingWmaState<'a> {
    budget: &'a SpillBudget,
    mode: WmaMode<'a>,
    nonfinite: NonFinite,
    next_row: usize,
    seg_end: usize,
}

impl<'a> SlidingWmaState<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        Self {
            budget,
            mode: WmaMode::Scaled { exp: 0, sum: Csum::default(), wsum: Csum::default() },
            nonfinite: NonFinite::default(),
            next_row: usize::MAX,
            seg_end: 0,
        }
    }

    /// Advance to row `i`, sliding across gaps smaller than `period` so arbitrary
    /// sparse triggers remain amortized O(n).
    pub fn try_advance(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        if self.next_row < i && i - self.next_row < period {
            let mode = match &self.mode {
                WmaMode::Scaled { exp, sum, wsum } => WmaMode::Scaled { exp: *exp, sum: *sum, wsum: *wsum },
                WmaMode::Wide { sum, wsum } => WmaMode::Wide {
                    sum: RecoveryBox::try_new(sum.try_clone()?, self.budget)?,
                    wsum: RecoveryBox::try_new(wsum.try_clone()?, self.budget)?,
                },
            };
            let mut staged = Self { mode, ..*self };
            for row in self.next_row..=i {
                staged.try_step(row, period, data)?;
            }
            *self = staged;
            return Ok(());
        }
        self.try_step(i, period, data)
    }

    /// Ensure the sliding WMA sums cover `[i + 1 - period ..= i]` (clean window).
    pub fn try_step(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        let row = |j: usize| data[j];
        let is_wide = matches!(self.mode, WmaMode::Wide { .. });
        let exp = match self.mode {
            WmaMode::Scaled { exp, .. } => exp,
            WmaMode::Wide { .. } => 0,
        };
        let mut seg_end = self.seg_end;
        match decide_segment(self.next_row, &mut seg_end, i, period, data.len(), is_wide, |range| {
            fits_scale(exp, LINEAR_SPAN, range, &row)
        }) {
            SegmentAction::Slide => self.slide_one(i, period, seg_end, data),
            SegmentAction::Rebuild => self.rebuild(i, period, data),
        }
    }

    fn slide_one(&mut self, i: usize, period: usize, seg_end: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_weighted['a](
            this: &mut SlidingWmaState<'a>, i: usize, period: usize, seg_end: usize, data: &[f64],
        ) -> Result<(), SpillExhausted> {
            let pf = period as f64;
            let entering = data[i];
            let leaving = data[i - period];
            let has_in = entering.is_finite();
            let has_out = leaving.is_finite();
            let mut nonfinite = this.nonfinite;
            if !has_out {
                nonfinite.sub(leaving);
            }
            if !has_in {
                nonfinite.add(entering);
            }
            match &mut this.mode {
                WmaMode::Scaled { exp, sum, wsum } => {
                    charge(1);
                    let e = *exp;
                    let mut staged_sum = *sum;
                    let mut staged_weighted = *wsum;
                    if has_in {
                        staged_weighted.add_prod(pf, shift(entering, -e));
                    }
                    staged_weighted.sub_sum(&staged_sum);
                    if has_in {
                        staged_sum.add(shift(entering, -e));
                    }
                    if has_out {
                        staged_sum.sub(shift(leaving, -e));
                    }
                    if !(staged_sum.is_exact() && staged_weighted.is_exact()) {
                        return this.promote_wide(i, period, data);
                    }
                    *sum = staged_sum;
                    *wsum = staged_weighted;
                }
                WmaMode::Wide { sum, wsum } => {
                    charge(1);
                    let mut staged_sum = sum.try_clone()?;
                    let mut staged_weighted = wsum.try_clone()?;
                    if has_in {
                        staged_weighted.try_add_float_product_bounded(Wide::of(pf), Wide::of(entering))?;
                    }
                    staged_weighted.try_add_signed_sum(sum, -1.0)?;
                    if has_in {
                        staged_sum.try_add_bounded(Wide::of(entering))?;
                    }
                    if has_out {
                        staged_sum.try_add_bounded(Wide::of(-leaving))?;
                    }
                    **sum = staged_sum;
                    **wsum = staged_weighted;
                }
            }
            this.seg_end = seg_end;
            this.nonfinite = nonfinite;
            this.next_row = i + 1;
            Ok(())
        }
        }
        slide_weighted(self, i, period, seg_end, data)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        let start = i + 1 - period;
        let seg_end = segment_end(i, period, data.len());
        let row = |j: usize| data[j];
        if let ScaleChoice::Common(exp) = pick_scale(start..seg_end, LINEAR_SPAN, &row) {
            let (mut sum, mut wsum) = (Csum::default(), Csum::default());
            let mut nonfinite = NonFinite::default();
            charge(period);
            for (offset, &x) in data[start..=i].iter().enumerate() {
                if x.is_finite() {
                    let s = shift(x, -exp);
                    sum.add(s);
                    wsum.add_prod(s, (offset + 1) as f64);
                } else {
                    nonfinite.add(x);
                }
            }
            if sum.is_exact() && wsum.is_exact() {
                self.mode = WmaMode::Scaled { exp, sum, wsum };
                self.nonfinite = nonfinite;
                self.seg_end = seg_end;
                self.next_row = i + 1;
                return Ok(());
            }
        }
        self.promote_wide(i, period, data)
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        let start = i + 1 - period;
        let mut sum = WideExpansion::with_budget(self.budget);
        let mut wsum = WideExpansion::with_budget(self.budget);
        let mut nonfinite = NonFinite::default();
        charge(period);
        for (offset, &x) in data[start..=i].iter().enumerate() {
            if x.is_finite() {
                let w = Wide::of(x);
                sum.try_add_bounded(w)?;
                wsum.try_add_float_product_bounded(w, Wide::of((offset + 1) as f64))?;
            } else {
                nonfinite.add(x);
            }
        }
        sum.compress();
        wsum.compress();
        let sum = RecoveryBox::try_new(sum, self.budget)?;
        let wsum = RecoveryBox::try_new(wsum, self.budget)?;
        self.mode = WmaMode::Wide { sum, wsum };
        self.nonfinite = nonfinite;
        self.seg_end = segment_end(i, period, data.len());
        self.next_row = i + 1;
        Ok(())
    }

    pub fn try_mean(&self, denom: f64) -> Result<f64, SpillExhausted> {
        if self.nonfinite.any() {
            return Ok(self.nonfinite.special() / denom);
        }
        match &self.mode {
            WmaMode::Scaled { exp, wsum, .. } => Ok(exact_mean_from_csum(*wsum, *exp, denom)),
            WmaMode::Wide { wsum, .. } => wsum.try_divided_by_wide(Wide::of(denom)),
        }
    }

    pub fn try_csum_states(&self) -> Result<(Csum, Csum), SpillExhausted> {
        if self.nonfinite.any() {
            let s = Csum::from_parts(self.nonfinite.special(), 0.0, false);
            return Ok((s, s));
        }
        match &self.mode {
            WmaMode::Scaled { exp, sum, wsum } => {
                Ok((csum_from_scaled(*sum, *exp), csum_from_scaled(*wsum, *exp)))
            }
            WmaMode::Wide { sum, wsum } => {
                let (h1, l1, e1) = sum.try_csum_words()?;
                let (h2, l2, e2) = wsum.try_csum_words()?;
                Ok((Csum::from_parts(h1, l1, e1), Csum::from_parts(h2, l2, e2)))
            }
        }
    }
}

// --- Linear regression ---------------------

enum LinregMode<'a> {
    Scaled { exp: i32, sum_y: Csum, sum_xy: Csum },
    Wide { sum_y: RecoveryBox<'a, WideExpansion<'a>>, sum_xy: RecoveryBox<'a, WideExpansion<'a>> },
}

/// Sliding linear regression sums with a request-owned expansion allowance.
pub struct SlidingLinearState<'a> {
    budget: &'a SpillBudget,
    mode: LinregMode<'a>,
    next_row: usize,
    seg_end: usize,
}

impl<'a> SlidingLinearState<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        Self {
            budget,
            mode: LinregMode::Scaled { exp: 0, sum_y: Csum::default(), sum_xy: Csum::default() },
            next_row: usize::MAX,
            seg_end: 0,
        }
    }

    pub fn try_step(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        let row = |j: usize| data[j];
        let is_wide = matches!(self.mode, LinregMode::Wide { .. });
        let exp = match self.mode {
            LinregMode::Scaled { exp, .. } => exp,
            LinregMode::Wide { .. } => 0,
        };
        let start = i + 1 - period;
        let mut seg_end = self.seg_end;
        match decide_segment(self.next_row, &mut seg_end, i, period, data.len(), is_wide, |range| {
            fits_scale(exp, LINEAR_SPAN, range, &row)
        }) {
            SegmentAction::Slide => self.slide_one_values(
                i, period, data[i], data[i - period], seg_end,
                &|j| data[start + j],
            ),
            SegmentAction::Rebuild => {
                let seg_end = segment_end(i, period, data.len());
                self.rebuild_values(i, period, seg_end, pick_scale(start..seg_end, LINEAR_SPAN, &row), &|j| data[start + j])
            }
        }
    }

    /// Advance a streaming window at sequential index `seq` (`window(0..period)` oldest-first).
    /// Amortized O(1) per step: slides in O(1) when consecutive and within scale or in wide mode;
    /// rebuilds at most once per `period` rows.
    pub fn try_step_stream(
        &mut self,
        seq: usize,
        period: usize,
        entering: f64,
        leaving: Option<f64>,
        window: impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        if self.next_row == seq {
            if let Some(leaving) = leaving {
                let can_slide = match self.mode {
                    LinregMode::Wide { .. } => true,
                    LinregMode::Scaled { exp, .. } => fits_scale(exp, LINEAR_SPAN, 0..1, &|_| entering),
                };
                if can_slide {
                    return self.slide_one_values(seq, period, entering, leaving, self.seg_end, &window);
                }
                if seq < self.seg_end {
                    return self.promote_wide_values(seq, period, seq.saturating_add(period), &window);
                }
            }
        }
        let seg_end = seq.saturating_add(period);
        let choice = pick_scale(0..period, LINEAR_SPAN, &window);
        self.rebuild_values(seq, period, seg_end, choice, &window)
    }

    fn slide_one_values(
        &mut self,
        i: usize,
        period: usize,
        entering: f64,
        leaving: f64,
        seg_end: usize,
        window: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_weighted['a](
            this: &mut SlidingLinearState<'a>, i: usize, period: usize, entering: f64, leaving: f64,
            seg_end: usize, window: &impl Fn(usize) -> f64,
        ) -> Result<(), SpillExhausted> {
            let p = period as f64;
            let has_in = entering.is_finite();
            let has_out = leaving.is_finite();
            match &mut this.mode {
                LinregMode::Scaled { exp, sum_y, sum_xy } => {
                    charge(1);
                    let e = *exp;
                    let mut staged_sum = *sum_y;
                    let mut staged_weighted = *sum_xy;
                    staged_weighted.add_sum(&staged_sum);
                    if has_out {
                        staged_weighted.sub_prod(p, shift(leaving, -e));
                    }
                    if has_in {
                        staged_sum.add(shift(entering, -e));
                    }
                    if has_out {
                        staged_sum.sub(shift(leaving, -e));
                    }
                    if !(staged_sum.is_exact() && staged_weighted.is_exact()) {
                        return this.promote_wide_values(i, period, seg_end, window);
                    }
                    *sum_y = staged_sum;
                    *sum_xy = staged_weighted;
                }
                LinregMode::Wide { sum_y, sum_xy } => {
                    charge(1);
                    let mut staged_sum = sum_y.try_clone()?;
                    let mut staged_weighted = sum_xy.try_clone()?;
                    staged_weighted.try_add_signed_sum(sum_y, 1.0)?;
                    if has_out {
                        staged_weighted.try_add_float_product_bounded(Wide::of(-p), Wide::of(leaving))?;
                    }
                    if has_in {
                        staged_sum.try_add_bounded(Wide::of(entering))?;
                    }
                    if has_out {
                        staged_sum.try_add_bounded(Wide::of(-leaving))?;
                    }
                    **sum_y = staged_sum;
                    **sum_xy = staged_weighted;
                }
            }
            this.seg_end = seg_end;
            this.next_row = i + 1;
            Ok(())
        }
        }
        slide_weighted(self, i, period, entering, leaving, seg_end, window)
    }

    #[cold]
    #[inline(never)]
    fn rebuild_values(
        &mut self,
        i: usize,
        period: usize,
        seg_end: usize,
        choice: ScaleChoice,
        window: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        if let ScaleChoice::Common(exp) = choice {
            let (mut sum_y, mut sum_xy) = (Csum::default(), Csum::default());
            charge(period);
            for j in 0..period {
                let y = window(j);
                if y.is_finite() {
                    let s = shift(y, -exp);
                    sum_y.add(s);
                    sum_xy.add_prod((period - 1 - j) as f64, s);
                }
            }
            if sum_y.is_exact() && sum_xy.is_exact() {
                self.mode = LinregMode::Scaled { exp, sum_y, sum_xy };
                self.seg_end = seg_end;
                self.next_row = i + 1;
                return Ok(());
            }
        }
        self.promote_wide_values(i, period, seg_end, window)
    }

    #[cold]
    #[inline(never)]
    fn promote_wide_values(
        &mut self,
        i: usize,
        period: usize,
        seg_end: usize,
        window: &impl Fn(usize) -> f64,
    ) -> Result<(), SpillExhausted> {
        let mut sum_y = WideExpansion::with_budget(self.budget);
        let mut sum_xy = WideExpansion::with_budget(self.budget);
        charge(period);
        for j in 0..period {
            let y = window(j);
            if y.is_finite() {
                let w = Wide::of(y);
                sum_y.try_add_bounded(w)?;
                sum_xy.try_add_float_product_bounded(Wide::of((period - 1 - j) as f64), w)?;
            }
        }
        sum_y.compress();
        sum_xy.compress();
        let sum_y = RecoveryBox::try_new(sum_y, self.budget)?;
        let sum_xy = RecoveryBox::try_new(sum_xy, self.budget)?;
        self.mode = LinregMode::Wide { sum_y, sum_xy };
        self.seg_end = seg_end;
        self.next_row = i + 1;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn rounded_wide_sums(&self) -> Result<[Wide; 2], SpillExhausted> {
        match &self.mode {
            LinregMode::Scaled { exp, sum_y, sum_xy } => {
                let round = |sum| super::csum_to_wide(sum, *exp, self.budget).try_rounded_wide();
                Ok([round(*sum_y)?, round(*sum_xy)?])
            }
            LinregMode::Wide { sum_y, sum_xy } => {
                Ok([sum_y.try_rounded_wide()?, sum_xy.try_rounded_wide()?])
            }
        }
    }

    pub fn try_csum_states(&self) -> Result<(Csum, Csum), SpillExhausted> {
        match &self.mode {
            LinregMode::Scaled { exp, sum_y, sum_xy } => {
                Ok((csum_from_scaled(*sum_y, *exp), csum_from_scaled(*sum_xy, *exp)))
            }
            LinregMode::Wide { sum_y, sum_xy } => {
                let (h1, l1, e1) = sum_y.try_csum_words()?;
                let (h2, l2, e2) = sum_xy.try_csum_words()?;
                Ok((Csum::from_parts(h1, l1, e1), Csum::from_parts(h2, l2, e2)))
            }
        }
    }
}
