//! Amortized weighted sliding sums: [`SlidingWma`] and [`SlidingLinear`].

use crate::exact::Csum;
use crate::ieee::shift;
use crate::wide::{Wide, WideSum};

use super::{
    LINEAR_SPAN, LsbExpWindow, ScaleChoice, charge, csum_from_scaled, csum_from_wide,
    exact_mean_from_csum, fits_scale, lossless_scale_exp, pick_scale, segment_end,
    wide_mean_from_csum,
};

// --- SlidingWma (raw::indicators::trend::ma::wma) ---------------------------

enum WmaMode {
    Scaled { exp: i32, sum: Csum, wsum: Csum },
    Wide { sum: Box<WideSum>, wsum: Box<WideSum> },
}

/// Amortized O(n) sliding exact `(Σx, Σ(j+1)·x)` for WMA.
pub struct SlidingWma {
    mode: WmaMode,
    next_row: usize,
    seg_end: usize,
}

impl Default for SlidingWma {
    fn default() -> Self {
        Self {
            mode: WmaMode::Scaled { exp: 0, sum: Csum::default(), wsum: Csum::default() },
            next_row: usize::MAX,
            seg_end: 0,
        }
    }
}

impl SlidingWma {
    /// Advance to row `i`, sliding across gaps smaller than `period` so arbitrary
    /// sparse triggers remain amortized O(n).
    pub fn advance(&mut self, i: usize, period: usize, data: &[f64]) {
        if self.next_row < i && i - self.next_row < period {
            for k in self.next_row..i {
                self.step(k, period, data);
            }
        }
        self.step(i, period, data);
    }

    /// Ensure the sliding WMA sums cover `[i + 1 - period ..= i]` (clean window).
    pub fn step(&mut self, i: usize, period: usize, data: &[f64]) {
        let n = data.len();
        let row = |j: usize| data[j];
        if self.next_row == i && i < self.seg_end {
            self.slide_one(i, period, data);
            return;
        }
        if self.next_row == i && i >= self.seg_end {
            let next_end = segment_end(i, period, n);
            match &self.mode {
                WmaMode::Scaled { exp, .. } if fits_scale(*exp, LINEAR_SPAN, i..next_end, &row) => {
                    self.seg_end = next_end;
                    self.slide_one(i, period, data);
                    return;
                }
                WmaMode::Wide { .. } => {
                    self.seg_end = next_end;
                    self.slide_one(i, period, data);
                    return;
                }
                _ => {}
            }
        }
        self.rebuild(i, period, data);
    }

    fn slide_one(&mut self, i: usize, period: usize, data: &[f64]) {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_weighted(this: &mut SlidingWma, i: usize, period: usize, data: &[f64]) {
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
                        this.promote_wide(i, period, data);
                        return;
                    }
                }
                WmaMode::Wide { sum, wsum } => {
                    charge(1);
                    if has_in {
                        wsum.add_float_product_bounded(Wide::of(pf), Wide::of(entering));
                    }
                    wsum.add_signed_sum(sum, -1.0);
                    if has_in {
                        sum.add_bounded(Wide::of(entering));
                    }
                    if has_out {
                        sum.add_bounded(Wide::of(-leaving));
                    }
                }
            }
            this.next_row = i + 1;
        }
        }
        slide_weighted(self, i, period, data)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, period: usize, data: &[f64]) {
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
                return;
            }
        }
        self.promote_wide(i, period, data);
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, period: usize, data: &[f64]) {
        let start = i + 1 - period;
        let (mut sum, mut wsum) = (WideSum::default(), WideSum::default());
        charge(period);
        for (offset, &x) in data[start..=i].iter().enumerate() {
            if x.is_finite() {
                let w = Wide::of(x);
                sum.add_bounded(w);
                wsum.add_float_product_bounded(w, Wide::of((offset + 1) as f64));
            }
        }
        sum.compress();
        wsum.compress();
        self.mode = WmaMode::Wide { sum: Box::new(sum), wsum: Box::new(wsum) };
        self.seg_end = segment_end(i, period, data.len());
        self.next_row = i + 1;
    }

    pub fn mean(&self, denom: f64) -> f64 {
        match &self.mode {
            WmaMode::Scaled { exp, wsum, .. } => exact_mean_from_csum(*wsum, *exp, denom),
            WmaMode::Wide { wsum, .. } => wsum.divided_by_wide(Wide::of(denom)),
        }
    }

    /// Exact 53-bit `Wide` weighted mean of the current window divided by `denom`.
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    pub fn wide_mean(&self, denom: f64) -> Wide {
        match &self.mode {
            WmaMode::Scaled { exp, wsum, .. } => wide_mean_from_csum(*wsum, *exp, denom),
            WmaMode::Wide { wsum, .. } => wsum.mean_by(denom),
        }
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

// --- SlidingLinear (raw::indicators::statistic::linreg) ---------------------

enum LinregMode {
    Scaled { exp: i32, sum_y: Csum, sum_xy: Csum },
    Wide { sum_y: Box<WideSum>, sum_xy: Box<WideSum> },
}

/// Amortized O(n) sliding exact `(Σy, Σ age·y)` for the linear-regression family.
pub struct SlidingLinear {
    mode: LinregMode,
    bounds: LsbExpWindow,
    next_row: usize,
    seg_end: usize,
}

impl Default for SlidingLinear {
    fn default() -> Self {
        Self {
            mode: LinregMode::Scaled { exp: 0, sum_y: Csum::default(), sum_xy: Csum::default() },
            bounds: LsbExpWindow::default(),
            next_row: usize::MAX,
            seg_end: 0,
        }
    }
}

impl SlidingLinear {
    pub fn step(&mut self, i: usize, period: usize, data: &[f64]) {
        let n = data.len();
        let row = |j: usize| data[j];
        if self.next_row == i && i < self.seg_end {
            self.slide_one(i, period, data);
            return;
        }
        if self.next_row == i && i >= self.seg_end {
            let next_end = segment_end(i, period, n);
            match &self.mode {
                LinregMode::Scaled { exp, .. } if fits_scale(*exp, LINEAR_SPAN, i..next_end, &row) => {
                    self.seg_end = next_end;
                    self.slide_one(i, period, data);
                    return;
                }
                LinregMode::Wide { .. } => {
                    self.seg_end = next_end;
                    self.slide_one(i, period, data);
                    return;
                }
                _ => {}
            }
        }
        self.rebuild(i, period, data);
    }

    fn slide_one(&mut self, i: usize, period: usize, data: &[f64]) {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_weighted(this: &mut SlidingLinear, i: usize, period: usize, data: &[f64]) {
            let p = period as f64;
            let entering = data[i];
            let leaving = data[i - period];
            let has_in = entering.is_finite();
            let has_out = leaving.is_finite();
            this.bounds.advance(i, period, if has_in { entering } else { 0.0 });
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
                        this.promote_wide(i, period, data);
                        return;
                    }
                }
                LinregMode::Wide { sum_y, sum_xy } => {
                    charge(1);
                    sum_xy.add_signed_sum(sum_y, 1.0);
                    if has_out {
                        sum_xy.add_float_product_bounded(Wide::of(-p), Wide::of(leaving));
                    }
                    if has_in {
                        sum_y.add_bounded(Wide::of(entering));
                    }
                    if has_out {
                        sum_y.add_bounded(Wide::of(-leaving));
                    }
                }
            }
            this.next_row = i + 1;
        }
        }
        slide_weighted(self, i, period, data)
    }

    #[cold]
    #[inline(never)]
    fn rebuild(&mut self, i: usize, period: usize, data: &[f64]) {
        let start = i + 1 - period;
        let seg_end = segment_end(i, period, data.len());
        let row = |j: usize| data[j];
        self.bounds.rebuild(start, i, &row);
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
                return;
            }
        }
        self.promote_wide(i, period, data);
    }

    #[cold]
    #[inline(never)]
    fn promote_wide(&mut self, i: usize, period: usize, data: &[f64]) {
        let start = i + 1 - period;
        let (mut sum_y, mut sum_xy) = (WideSum::default(), WideSum::default());
        charge(period);
        for (j, &y) in data[start..=i].iter().enumerate() {
            if y.is_finite() {
                let w = Wide::of(y);
                sum_y.add_bounded(w);
                sum_xy.add_float_product_bounded(Wide::of((period - 1 - j) as f64), w);
            }
        }
        sum_y.compress();
        sum_xy.compress();
        self.mode = LinregMode::Wide { sum_y: Box::new(sum_y), sum_xy: Box::new(sum_xy) };
        self.seg_end = segment_end(i, period, data.len());
        self.next_row = i + 1;
    }

    /// Current lossless units for an ordinary linear projection.
    pub fn scale_exponent(&self) -> Option<i32> {
        lossless_scale_exp(self.bounds.bounds())
    }

    /// Re-express `(sum_y, sum_xy)` as `Csum`s at `2^win_exp` in O(1).
    pub fn scaled_sums_at(&self, win_exp: i32) -> (Csum, Csum) {
        match &self.mode {
            LinregMode::Scaled { exp, sum_y, sum_xy } => {
                let d = *exp - win_exp;
                if d == 0 {
                    return (*sum_y, *sum_xy);
                }
                let shift_csum = |c: Csum| {
                    let (h, l) = c.words();
                    Csum::from_parts(shift(h, d), shift(l, d), c.is_exact())
                };
                (shift_csum(*sum_y), shift_csum(*sum_xy))
            }
            LinregMode::Wide { sum_y, sum_xy } => {
                let norm = |ws: &WideSum| {
                    let (h, l) = ws.shifted_csum_words(win_exp);
                    Csum::from_parts(h, l, true)
                };
                (norm(sum_y), norm(sum_xy))
            }
        }
    }

    /// Read the exact sums in their original units, borrowing existing expansions.
    pub fn with_sums<T>(&self, read: impl FnOnce(&WideSum, &WideSum) -> T) -> T {
        match &self.mode {
            LinregMode::Scaled { exp, sum_y, sum_xy } => {
                let (mut sy, mut sxy) = (WideSum::default(), WideSum::default());
                let (yh, yl) = sum_y.words();
                sy.add(Wide::new(yh, i64::from(*exp)));
                if yl != 0.0 {
                    sy.add(Wide::new(yl, i64::from(*exp)));
                }
                let (xyh, xyl) = sum_xy.words();
                sxy.add(Wide::new(xyh, i64::from(*exp)));
                if xyl != 0.0 {
                    sxy.add(Wide::new(xyl, i64::from(*exp)));
                }
                read(&sy, &sxy)
            }
            LinregMode::Wide { sum_y, sum_xy } => {
                read(sum_y, sum_xy)
            }
        }
    }

    pub fn csum_states(&self) -> (Csum, Csum) {
        match &self.mode {
            LinregMode::Scaled { exp, sum_y, sum_xy } => {
                (csum_from_scaled(*sum_y, *exp), csum_from_scaled(*sum_xy, *exp))
            }
            LinregMode::Wide { sum_y, sum_xy } => (csum_from_wide(sum_y), csum_from_wide(sum_xy)),
        }
    }
}

