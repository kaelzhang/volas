//! Amortized weighted sliding sums: [`SlidingWmaState`] and [`SlidingLinearState`].

use crate::exact::{Csum, RecoveryBox};
use crate::ieee::shift;
use crate::partials::ordinary;
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

use super::{
    ExpWindow, LINEAR_SPAN, ScaleChoice, SegmentAction, charge, csum_from_scaled, csum_from_wide,
    csum_to_wide, decide_segment, exact_mean_from_csum, fits_scale, lossless_scale_exp,
    pick_scale, segment_end, wide_mean_from_csum,
};

// --- Linear weights in observation order ---------------------------

enum WmaMode<'a> {
    Scaled { exp: i32, sum: Csum, wsum: Csum },
    Wide { sum: RecoveryBox<'a, WideExpansion<'a>>, wsum: RecoveryBox<'a, WideExpansion<'a>> },
}

/// Sliding WMA with an optional request-owned expansion allowance.
pub struct SlidingWmaState<'a> {
    budget: Option<&'a SpillBudget>,
    mode: WmaMode<'a>,
    next_row: usize,
    seg_end: usize,
}

impl Default for SlidingWmaState<'_> {
    fn default() -> Self {
        Self::with_budget(None)
    }
}

impl<'a> SlidingWmaState<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            mode: WmaMode::Scaled { exp: 0, sum: Csum::default(), wsum: Csum::default() },
            next_row: usize::MAX,
            seg_end: 0,
        }
    }

    /// Advance to row `i`, sliding across gaps smaller than `period` so arbitrary
    /// sparse triggers remain amortized O(n).
    pub fn try_advance(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        if self.next_row < i && i - self.next_row < period {
            for k in self.next_row..i {
                self.try_step(k, period, data)?;
            }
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
        match decide_segment(self.next_row, &mut self.seg_end, i, period, data.len(), is_wide, |range| {
            fits_scale(exp, LINEAR_SPAN, range, &row)
        }) {
            SegmentAction::Slide => self.slide_one(i, period, data),
            SegmentAction::Rebuild => self.rebuild(i, period, data),
        }
    }

    fn slide_one(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_weighted['a](
            this: &mut SlidingWmaState<'a>, i: usize, period: usize, data: &[f64],
        ) -> Result<(), SpillExhausted> {
            let pf = period as f64;
            let entering = data[i];
            let leaving = data[i - period];
            let has_in = entering.is_finite();
            let has_out = leaving.is_finite();
            match &mut this.mode {
                WmaMode::Scaled { exp, sum, wsum } => {
                    charge(1);
                    let e = *exp;
                    if has_in {
                        wsum.add_prod(pf, shift(entering, -e));
                    }
                    wsum.sub_sum(sum);
                    if has_in {
                        sum.add(shift(entering, -e));
                    }
                    if has_out {
                        sum.sub(shift(leaving, -e));
                    }
                    if !(sum.is_exact() && wsum.is_exact()) {
                        return this.promote_wide(i, period, data);
                    }
                }
                WmaMode::Wide { sum, wsum } => {
                    charge(1);
                    if has_in {
                        wsum.try_add_float_product_bounded(Wide::of(pf), Wide::of(entering))?;
                    }
                    wsum.try_add_signed_sum(sum, -1.0)?;
                    if has_in {
                        sum.try_add_bounded(Wide::of(entering))?;
                    }
                    if has_out {
                        sum.try_add_bounded(Wide::of(-leaving))?;
                    }
                }
            }
            this.next_row = i + 1;
            Ok(())
        }
        }
        slide_weighted(self, i, period, data)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        let start = i + 1 - period;
        let seg_end = segment_end(i, period, data.len());
        let row = |j: usize| data[j];
        if let ScaleChoice::Common(exp) = pick_scale(start..seg_end, LINEAR_SPAN, &row) {
            let (mut sum, mut wsum) = (Csum::default(), Csum::default());
            charge(period);
            for (offset, &x) in data[start..=i].iter().enumerate() {
                if x.is_finite() {
                    let s = shift(x, -exp);
                    sum.add(s);
                    wsum.add_prod(s, (offset + 1) as f64);
                }
            }
            if sum.is_exact() && wsum.is_exact() {
                self.mode = WmaMode::Scaled { exp, sum, wsum };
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
        charge(period);
        for (offset, &x) in data[start..=i].iter().enumerate() {
            if x.is_finite() {
                let w = Wide::of(x);
                sum.try_add_bounded(w)?;
                wsum.try_add_float_product_bounded(w, Wide::of((offset + 1) as f64))?;
            }
        }
        sum.compress();
        wsum.compress();
        let sum = RecoveryBox::try_new(sum, self.budget)?;
        let wsum = RecoveryBox::try_new(wsum, self.budget)?;
        self.mode = WmaMode::Wide { sum, wsum };
        self.seg_end = segment_end(i, period, data.len());
        self.next_row = i + 1;
        Ok(())
    }

    pub fn try_mean(&self, denom: f64) -> Result<f64, SpillExhausted> {
        match &self.mode {
            WmaMode::Scaled { exp, wsum, .. } => Ok(exact_mean_from_csum(*wsum, *exp, denom)),
            WmaMode::Wide { wsum, .. } => wsum.try_divided_by_wide(Wide::of(denom)),
        }
    }

    pub fn mean(&self, denom: f64) -> f64 {
        ordinary(self.try_mean(denom))
    }

    /// Exact 53-bit `Wide` weighted mean of the current window divided by `denom`.
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    pub fn wide_mean(&self, denom: f64) -> Wide {
        match &self.mode {
            WmaMode::Scaled { exp, wsum, .. } => wide_mean_from_csum(*wsum, *exp, denom),
            WmaMode::Wide { wsum, .. } => ordinary(wsum.try_mean_by(denom)),
        }
    }

    pub fn try_csum_states(&self) -> Result<(Csum, Csum), SpillExhausted> {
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

impl SlidingWmaState<'static> {
    /// Advance to row `i`, sliding across gaps smaller than `period` so arbitrary
    /// sparse triggers remain amortized O(n).
    pub fn advance(&mut self, i: usize, period: usize, data: &[f64]) {
        ordinary(self.try_advance(i, period, data));
    }

    /// Ensure the sliding WMA sums cover `[i + 1 - period ..= i]` (clean window).
    pub fn step(&mut self, i: usize, period: usize, data: &[f64]) {
        ordinary(self.try_step(i, period, data));
    }

    pub fn csum_states(&self) -> (Csum, Csum) {
        match &self.mode {
            WmaMode::Scaled { exp, sum, wsum } => {
                (csum_from_scaled(*sum, *exp), csum_from_scaled(*wsum, *exp))
            }
            WmaMode::Wide { sum, wsum } => (csum_from_wide(sum), csum_from_wide(wsum)),
        }
    }
}

// --- Linear regression ---------------------

enum LinregMode<'a> {
    Scaled { exp: i32, sum_y: Csum, sum_xy: Csum },
    Wide { sum_y: RecoveryBox<'a, WideExpansion<'a>>, sum_xy: RecoveryBox<'a, WideExpansion<'a>> },
}

/// Sliding linear regression sums with an optional request-owned expansion allowance.
pub struct SlidingLinearState<'a> {
    budget: Option<&'a SpillBudget>,
    mode: LinregMode<'a>,
    bounds: ExpWindow<'a, true>,
    next_row: usize,
    seg_end: usize,
}

impl Default for SlidingLinearState<'_> {
    fn default() -> Self {
        Self::with_budget(None)
    }
}

impl<'a> SlidingLinearState<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            mode: LinregMode::Scaled { exp: 0, sum_y: Csum::default(), sum_xy: Csum::default() },
            bounds: ExpWindow::with_budget(budget),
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
        match decide_segment(self.next_row, &mut self.seg_end, i, period, data.len(), is_wide, |range| {
            fits_scale(exp, LINEAR_SPAN, range, &row)
        }) {
            SegmentAction::Slide => self.slide_one(i, period, data),
            SegmentAction::Rebuild => self.rebuild(i, period, data),
        }
    }

    fn slide_one(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_weighted['a](
            this: &mut SlidingLinearState<'a>, i: usize, period: usize, data: &[f64],
        ) -> Result<(), SpillExhausted> {
            let p = period as f64;
            let entering = data[i];
            let leaving = data[i - period];
            let has_in = entering.is_finite();
            let has_out = leaving.is_finite();
            this.bounds.try_advance(i, period, if has_in { entering } else { 0.0 })?;
            match &mut this.mode {
                LinregMode::Scaled { exp, sum_y, sum_xy } => {
                    charge(1);
                    let e = *exp;
                    sum_xy.add_sum(sum_y);
                    if has_out {
                        sum_xy.sub_prod(p, shift(leaving, -e));
                    }
                    if has_in {
                        sum_y.add(shift(entering, -e));
                    }
                    if has_out {
                        sum_y.sub(shift(leaving, -e));
                    }
                    if !(sum_y.is_exact() && sum_xy.is_exact()) {
                        return this.promote_wide(i, period, data);
                    }
                }
                LinregMode::Wide { sum_y, sum_xy } => {
                    charge(1);
                    sum_xy.try_add_signed_sum(sum_y, 1.0)?;
                    if has_out {
                        sum_xy.try_add_float_product_bounded(Wide::of(-p), Wide::of(leaving))?;
                    }
                    if has_in {
                        sum_y.try_add_bounded(Wide::of(entering))?;
                    }
                    if has_out {
                        sum_y.try_add_bounded(Wide::of(-leaving))?;
                    }
                }
            }
            this.next_row = i + 1;
            Ok(())
        }
        }
        slide_weighted(self, i, period, data)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        let start = i + 1 - period;
        let seg_end = segment_end(i, period, data.len());
        let row = |j: usize| data[j];
        self.bounds.try_rebuild(start, i, &row)?;
        if let ScaleChoice::Common(exp) = pick_scale(start..seg_end, LINEAR_SPAN, &row) {
            let (mut sum_y, mut sum_xy) = (Csum::default(), Csum::default());
            charge(period);
            for (j, &y) in data[start..=i].iter().enumerate() {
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
        self.promote_wide(i, period, data)
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, period: usize, data: &[f64]) -> Result<(), SpillExhausted> {
        let start = i + 1 - period;
        let mut sum_y = WideExpansion::with_budget(self.budget);
        let mut sum_xy = WideExpansion::with_budget(self.budget);
        charge(period);
        for (j, &y) in data[start..=i].iter().enumerate() {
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
        self.seg_end = segment_end(i, period, data.len());
        self.next_row = i + 1;
        Ok(())
    }

    /// Current lossless units for an ordinary linear projection.
    pub fn scale_exponent(&self) -> Option<i32> {
        lossless_scale_exp(self.bounds.bounds())
    }

    /// Re-express `(sum_y, sum_xy)` as `Csum`s at `2^win_exp` in O(1).
    pub fn try_scaled_sums_at(&self, win_exp: i32) -> Result<(Csum, Csum), SpillExhausted> {
        match &self.mode {
            LinregMode::Scaled { exp, sum_y, sum_xy } => {
                let d = *exp - win_exp;
                if d == 0 {
                    return Ok((*sum_y, *sum_xy));
                }
                let shift_csum = |c: Csum| {
                    let (h, l) = c.words();
                    Csum::from_parts(shift(h, d), shift(l, d), c.is_exact())
                };
                Ok((shift_csum(*sum_y), shift_csum(*sum_xy)))
            }
            LinregMode::Wide { sum_y, sum_xy } => {
                let (h1, l1) = sum_y.try_shifted_csum_words(win_exp)?;
                let (h2, l2) = sum_xy.try_shifted_csum_words(win_exp)?;
                Ok((Csum::from_parts(h1, l1, true), Csum::from_parts(h2, l2, true)))
            }
        }
    }

    /// Read the exact sums in their original units, borrowing existing expansions.
    pub fn with_sums<T>(&self, read: impl FnOnce(&WideExpansion<'a>, &WideExpansion<'a>) -> T) -> T {
        match &self.mode {
            LinregMode::Scaled { exp, sum_y, sum_xy } => {
                let sy = csum_to_wide(*sum_y, *exp, self.budget);
                let sxy = csum_to_wide(*sum_xy, *exp, self.budget);
                read(&sy, &sxy)
            }
            LinregMode::Wide { sum_y, sum_xy } => read(sum_y, sum_xy),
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

