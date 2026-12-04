//! Amortized weighted sliding sums: [`AmortizedWma`] and [`AmortizedLinreg`].

use volas_numeric::exact::Csum;
use volas_numeric::ieee::shift;
use volas_numeric::wide::{Wide, WideSum};

use super::{
    LINEAR_SPAN, LsbExpWindow, ScaleChoice, charge, csum_from_scaled, csum_from_wide,
    exact_mean_from_csum, fits_scale, lossless_scale_exp, pick_scale, segment_end,
    wide_mean_from_csum,
};

// --- AmortizedWma (raw::indicators::trend::ma::wma) ---------------------------

enum WmaMode {
    Scaled { exp: i32, sum: Csum, wsum: Csum },
    Wide { sum: Box<WideSum>, wsum: Box<WideSum> },
}

/// Amortized O(n) sliding exact `(Σx, Σ(j+1)·x)` for WMA.
pub(crate) struct AmortizedWma {
    mode: WmaMode,
    next_row: usize,
    seg_end: usize,
}

impl Default for AmortizedWma {
    fn default() -> Self {
        Self {
            mode: WmaMode::Scaled { exp: 0, sum: Csum::default(), wsum: Csum::default() },
            next_row: usize::MAX,
            seg_end: 0,
        }
    }
}

impl AmortizedWma {
    /// Advance to row `i`, sliding across gaps smaller than `period` so arbitrary
    /// sparse triggers remain amortized O(n).
    pub(crate) fn advance(&mut self, i: usize, period: usize, data: &[f64]) {
        if self.next_row < i && i - self.next_row < period {
            for k in self.next_row..i {
                self.step(k, period, data);
            }
        }
        self.step(i, period, data);
    }

    /// Ensure the sliding WMA sums cover `[i + 1 - period ..= i]` (clean window).
    pub(crate) fn step(&mut self, i: usize, period: usize, data: &[f64]) {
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
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_weighted(this: &mut AmortizedWma, i: usize, period: usize, data: &[f64]) {
            let pf = period as f64;
            let entering = data[i];
            let leaving = data[i - period];
            let has_in = !crate::missing::is_missing(entering);
            let has_out = !crate::missing::is_missing(leaving);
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
                if !crate::missing::is_missing(x) {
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
            if !crate::missing::is_missing(x) {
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

    pub(crate) fn mean(&self, denom: f64) -> f64 {
        match &self.mode {
            WmaMode::Scaled { exp, wsum, .. } => exact_mean_from_csum(*wsum, *exp, denom),
            WmaMode::Wide { wsum, .. } => wsum.divided_by_wide(Wide::of(denom)),
        }
    }

    /// Exact 53-bit `Wide` weighted mean of the current window divided by `denom`.
    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    pub(crate) fn wide_mean(&self, denom: f64) -> Wide {
        match &self.mode {
            WmaMode::Scaled { exp, wsum, .. } => wide_mean_from_csum(*wsum, *exp, denom),
            WmaMode::Wide { wsum, .. } => wsum.mean_by(denom),
        }
    }

    pub(crate) fn csum_states(&self) -> (Csum, Csum) {
        match &self.mode {
            WmaMode::Scaled { exp, sum, wsum } => {
                (csum_from_scaled(*sum, *exp), csum_from_scaled(*wsum, *exp))
            }
            WmaMode::Wide { sum, wsum } => (csum_from_wide(sum), csum_from_wide(wsum)),
        }
    }
}

// --- AmortizedLinreg (raw::indicators::statistic::linreg) ---------------------

enum LinregMode {
    Scaled { exp: i32, sum_y: Csum, sum_xy: Csum },
    Wide { sum_y: Box<WideSum>, sum_xy: Box<WideSum> },
}

/// Amortized O(n) sliding exact `(Σy, Σ age·y)` for the linear-regression family.
pub(crate) struct AmortizedLinreg {
    mode: LinregMode,
    bounds: LsbExpWindow,
    next_row: usize,
    seg_end: usize,
}

impl Default for AmortizedLinreg {
    fn default() -> Self {
        Self {
            mode: LinregMode::Scaled { exp: 0, sum_y: Csum::default(), sum_xy: Csum::default() },
            bounds: LsbExpWindow::default(),
            next_row: usize::MAX,
            seg_end: 0,
        }
    }
}

impl AmortizedLinreg {
    pub(crate) fn step(&mut self, i: usize, period: usize, data: &[f64]) {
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
        volas_numeric::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_weighted(this: &mut AmortizedLinreg, i: usize, period: usize, data: &[f64]) {
            let p = period as f64;
            let entering = data[i];
            let leaving = data[i - period];
            let has_in = !crate::missing::is_missing(entering);
            let has_out = !crate::missing::is_missing(leaving);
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
                if !crate::missing::is_missing(y) {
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
            if !crate::missing::is_missing(y) {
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

    /// Read the recovered regression projection in O(1), sharing the single
    /// lossless-scaling recovery criterion [`linreg_recover_read`] with `linreg_step`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read(
        &self,
        period: usize,
        k: f64,
        is_angle: bool,
        fit: impl FnOnce(f64, &Csum, &Csum) -> (f64, f64),
        project: impl FnOnce(f64, f64) -> f64,
        exact_line: LinregExactLine,
    ) -> f64 {
        linreg_recover_read(
            lossless_scale_exp(self.bounds.bounds()),
            k,
            is_angle,
            |s| self.scaled_sums_at(s),
            fit,
            project,
            || self.exact_projection(period, exact_line),
        )
    }

    /// Re-express `(sum_y, sum_xy)` as `Csum`s at `2^win_exp` in O(1).
    fn scaled_sums_at(&self, win_exp: i32) -> (Csum, Csum) {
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

    /// Exact O(1) projection from `(Σy, Σ age·y)` via the algebraic identity
    /// `Σ (a + b·age)·y = a·Σy + b·Σ(age·y)`.
    fn exact_projection(&self, period: usize, line: LinregExactLine) -> f64 {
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
                linreg_exact_from_wide(&sy, &sxy, period, line)
            }
            LinregMode::Wide { sum_y, sum_xy } => {
                linreg_exact_from_wide(sum_y, sum_xy, period, line)
            }
        }
    }

    pub(crate) fn csum_states(&self) -> (Csum, Csum) {
        match &self.mode {
            LinregMode::Scaled { exp, sum_y, sum_xy } => {
                (csum_from_scaled(*sum_y, *exp), csum_from_scaled(*sum_xy, *exp))
            }
            LinregMode::Wide { sum_y, sum_xy } => (csum_from_wide(sum_y), csum_from_wide(sum_xy)),
        }
    }
}

/// Single recovery rule shared by batch [`AmortizedLinreg::read`] and single-window
/// `linreg_recovery::read`: reuse ordinary scaled fit rounding when dividing every
/// window row by `2^s` loses no input bits and the projection resolves above `EPSILON`;
/// otherwise read the exact linear projection.
pub(crate) fn linreg_recover_read(
    scale_exp: Option<i32>,
    k: f64,
    is_angle: bool,
    scaled_sums: impl FnOnce(i32) -> (Csum, Csum),
    fit: impl FnOnce(f64, &Csum, &Csum) -> (f64, f64),
    project: impl FnOnce(f64, f64) -> f64,
    exact: impl FnOnce() -> f64,
) -> f64 {
    if let Some(s) = scale_exp {
        let (sy, sxy) = scaled_sums(s);
        let (m, b) = fit(shift(k, -s), &sy, &sxy);
        if is_angle {
            if m.abs() > f64::EPSILON {
                return project(shift(m, s), shift(b, s));
            }
        } else {
            let value = project(m, b);
            if value.abs() > f64::EPSILON {
                return shift(value, s);
            }
        }
    }
    exact()
}

/// Which linear-regression projection [`linreg_exact_from_wide`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinregExactLine {
    Value,
    Slope,
    Intercept,
    Angle,
    Forecast,
}

/// Exact O(1) linear-regression projection from exact `(Σy, Σ age·y)` sums.
/// Uses `u128`/`i128` split into `(hi, lo)` `f64`s for exact integer weights at any period.
pub(crate) fn linreg_exact_from_wide(
    sum_y: &WideSum,
    sum_xy: &WideSum,
    period: usize,
    line: LinregExactLine,
) -> f64 {
    let n = period as f64;
    let span = n - 1.0;
    let square = span * (n + 1.0);
    let denom = n * square;
    let add_i128_scaled = |acc: &mut WideSum, src: &WideSum, coeff: i128| {
        let hi = coeff as f64;
        let lo = (coeff - hi as i128) as f64;
        if hi != 0.0 {
            acc.add_scaled_bounded(src, hi);
        }
        if lo != 0.0 {
            acc.add_scaled_bounded(src, lo);
        }
    };
    let q = period as i128;
    let sp = q - 1;
    let sq = sp * (q + 1);
    match line {
        LinregExactLine::Slope | LinregExactLine::Angle => {
            // Σ 6·(2j - span)·y_j = 6·span·Σy - 12·Σ(age·y)
            let mut num = WideSum::default();
            add_i128_scaled(&mut num, sum_y, 6 * sp);
            add_i128_scaled(&mut num, sum_xy, -12);
            let slope = num.divided_by_wide(Wide::of(denom));
            if line == LinregExactLine::Slope {
                return slope;
            }
            let degrees = 180.0 / std::f64::consts::PI;
            if slope.abs() < f64::MIN_POSITIVE {
                num.divided_by_wide(Wide::of(denom / degrees))
            } else {
                slope.atan() * degrees
            }
        }
        LinregExactLine::Value | LinregExactLine::Intercept | LinregExactLine::Forecast => {
            let two_pos_minus_span: i128 = if line == LinregExactLine::Value {
                sp
            } else if line == LinregExactLine::Intercept {
                -sp
            } else {
                q + 1
            };
            // weight(age) = square + 3·(2·pos - span)·(span - 2·age)
            //             = (square + 3·(2·pos - span)·span) - 6·(2·pos - span)·age
            let a = sq + 3 * two_pos_minus_span * sp;
            let b = -6 * two_pos_minus_span;
            let mut num = WideSum::default();
            add_i128_scaled(&mut num, sum_y, a);
            add_i128_scaled(&mut num, sum_xy, b);
            num.divided_by_wide(Wide::of(denom))
        }
    }
}
