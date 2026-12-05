use crate::exact::{Center, Csum};
use crate::ieee::{shift, unbiased_exponent};
use crate::wide::{Wide, WideSum};

use super::{SlidingWideSum,
    charge, csum_from_scaled, csum_from_wide, exact_mean_from_csum, fits_scale,
    pick_scale, segment_end, wide_mean_from_csum, win_start, ScaleChoice, LINEAR_SPAN,
};

enum SumMode {
    Scaled { exp: i32, sum: Csum },
    Wide { sum: Box<WideSum> },
}

/// Amortized O(n) sliding exact sum over rolling or expanding windows.
pub struct SlidingSum {
    mode: SumMode,
    next_row: usize,
    seg_end: usize,
    count: usize,
}

impl Default for SlidingSum {
    fn default() -> Self {
        Self {
            mode: SumMode::Scaled { exp: 0, sum: Csum::default() },
            next_row: usize::MAX,
            seg_end: 0,
            count: 0,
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

    /// Ensure the sliding sum covers `[win_start(i, window)..=i]` (skipping missing rows).
    pub fn step(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        let rolling = window != usize::MAX;
        if self.next_row == i && i < self.seg_end {
            self.slide_one(i, window, n, rolling, row);
            return;
        }
        if self.next_row == i && i >= self.seg_end {
            let next_end = segment_end(i, window, n);
            match &self.mode {
                SumMode::Scaled { exp, .. } if fits_scale(*exp, LINEAR_SPAN, i..next_end, row) => {
                    self.seg_end = next_end;
                    self.slide_one(i, window, n, rolling, row);
                    return;
                }
                SumMode::Wide { .. } => {
                    self.seg_end = if rolling { next_end } else { n };
                    self.slide_one(i, window, n, rolling, row);
                    return;
                }
                SumMode::Scaled { .. } => {}
            }
        }
        self.rebuild(i, window, n, row);
    }

    #[inline]
    fn slide_one(&mut self, i: usize, window: usize, n: usize, rolling: bool, row: &impl Fn(usize) -> f64) {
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
                    self.promote_wide(i, window, n, row);
                    return;
                }
            }
            SumMode::Wide { sum } => {
                charge(1);
                if has_in {
                    sum.add_bounded(Wide::of(entering));
                }
                if has_out {
                    sum.add_bounded(Wide::of(-leaving));
                }
            }
        }
        self.next_row = i + 1;
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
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
                    return;
                }
            }
            ScaleChoice::Wide => {}
        }
        self.promote_wide(i, window, n, row);
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, window: usize, n: usize, row: &impl Fn(usize) -> f64) {
        let start = win_start(i, window);
        let mut sum = WideSum::default();
        let mut count = 0usize;
        charge(i + 1 - start);
        for j in start..=i {
            let x = row(j);
            if x.is_finite() {
                count += 1;
                sum.add_bounded(Wide::of(x));
            }
        }
        sum.compress();
        self.count = count;
        self.mode = SumMode::Wide { sum: Box::new(sum) };
        self.seg_end = if window == usize::MAX { n } else { segment_end(i, window, n) };
        self.next_row = i + 1;
    }

    /// Number of finite present rows currently in the window.
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Exact rounded sum of the current window (`±inf` if the sum itself overflows).
    pub fn sum_value(&self) -> f64 {
        match &self.mode {
            SumMode::Scaled { exp, sum } => csum_from_scaled(*sum, *exp).value(),
            SumMode::Wide { sum } => sum.rounded_value(),
        }
    }

    /// Exact correctly-rounded mean of the current window divided by `denom`.
    pub fn mean_value(&self, denom: f64) -> f64 {
        match &self.mode {
            SumMode::Scaled { exp, sum } => exact_mean_from_csum(*sum, *exp, denom),
            SumMode::Wide { sum } => sum.divided_by_wide(Wide::of(denom)),
        }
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

    /// Materialize the post-drop unscaled `Csum` (current window minus `leaving`)
    /// for `Order::AddReadDrop` continuation-state publication (`sum`, `cci`).
    pub fn csum_state_without(&self, leaving: f64) -> Csum {
        if !leaving.is_finite() {
            return self.csum_state();
        }
        match &self.mode {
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
                csum_from_wide(&wide)
            }
            SumMode::Wide { sum } => {
                let mut w = (**sum).clone();
                w.add_bounded(Wide::of(-leaving));
                csum_from_wide(&w)
            }
        }
    }

    /// Express the current window's center in binary units `2^unit` (where `unit`
    /// is chosen solely from the current window, never from future rows).
    pub fn scaled_center_at(&self, unit: i32, period: f64) -> Center {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn scaled_center_at(this: &SlidingSum, unit: i32, period: f64) -> Center {
            let words = match &this.mode {
                SumMode::Scaled { exp, sum } => {
                    let (h, l) = sum.words();
                    let d = *exp - unit;
                    (shift(h, d), shift(l, d))
                }
                SumMode::Wide { sum } => sum.shifted_csum_words(unit),
            };
            Center::from_sum(words, period)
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

