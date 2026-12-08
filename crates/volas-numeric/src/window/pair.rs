//! Amortized segment recovery for rolling correlation and regression slopes.


use super::{
    ExpWindow, QUAD_SPAN, ScaleChoice, charge, charge_statistic, fits_scale, pick_scale,
    segment_end, unbiased_exponent,
};
use crate::exact::{Csum, centred, deviation};
use crate::moments;
use crate::ieee::two_prod;
use crate::ieee::shift;
use crate::quotient::{
    CenteredQuotientSums, Quotient, RollingRationals, rational_comoment, rational_product, rational_ratio,
};
use crate::wide::{Wide, WideExpansion, WideSum};
use crate::partials::ordinary;
use crate::{SpillBudget, SpillExhausted};

/// Use the anchored reader only where its scaled products remain well-conditioned.
const CORREL_WIN_SPAN: i32 = 300;
/// Keep the shifted sums through smaller excursions outside the read band.
const CORREL_RETAIN_SPAN: i32 = 400;

#[inline(always)]
fn correl_terms(x: f64, y: f64, (kx, ky): (f64, f64)) -> [f64; 5] {
    let (dx, dy) = (x - kx, y - ky);
    [x, y, dx * dx, dy * dy, dx * dy]
}

/// Read ordinary shifted sums only when both variances and the cross term are resolved.
#[inline(always)]
pub fn correl_read_shifted(s: &[Csum; 5], (kx, ky): (f64, f64), p: f64) -> Option<f64> {
    use crate::ieee::{level, trusted};
    let xx = centred(p, (&s[0], kx), (&s[0], kx), &s[2]);
    let yy = centred(p, (&s[1], ky), (&s[1], ky), &s[3]);
    if (xx == 0.0 && s[2].value() == 0.0 && level(kx))
        || (yy == 0.0 && s[3].value() == 0.0 && level(ky))
    {
        return Some(0.0);
    }
    if !trusted(xx) || !trusted(yy) || !s.iter().all(Csum::is_exact) {
        return None;
    }
    let product_sum = s[4].value();
    let correction = deviation(&s[0], p, kx) * deviation(&s[1], p, ky) / p;
    let cross = product_sum - correction;
    if super::cross_moment_is_doubtful(cross, product_sum, correction, xx, yy, p) {
        None
    } else {
        // The shared correlation read: one root of the product, formed as the wide
        // read forms it, at each moment's own even binary units (exact scalings),
        // so the value is the same at every scale and the product cannot overflow.
        use crate::ieee::{shift, unbiased_exponent};
        let half = |moment: f64| unbiased_exponent(moment).map_or(0, |e| e.div_euclid(2));
        let (hx, hy) = (half(xx), half(yy));
        let units = [shift(xx, -2 * hx), shift(yy, -2 * hy), shift(cross, -(hx + hy))];
        moments::read_correlation(units, false)
    }
}

#[derive(Clone, Copy)]
pub enum PairStatistic {
    Covariance(usize),
    Correlation,
}

impl PairStatistic {
    pub fn minimum(self, minimum: usize) -> usize {
        match self {
            Self::Covariance(ddof) => minimum.max(ddof.saturating_add(1)),
            Self::Correlation => minimum.max(2),
        }
    }
}

/// Removable, compressed sums and products for finite pairs.
pub type SlidingPairSums = SlidingPairState<'static>;

/// Pair sums with optional request-owned spill storage.
#[derive(Default)]
pub struct SlidingPairState<'a> {
    n: usize,
    sx: WideExpansion<'a>,
    sy: WideExpansion<'a>,
    sxx: WideExpansion<'a>,
    syy: WideExpansion<'a>,
    sxy: WideExpansion<'a>,
}

impl SlidingPairSums {
    fn from_window(x: &[f64], y: &[f64], start: usize, end_inclusive: usize) -> Self {
        let mut wc = Self::default();
        charge(end_inclusive + 1 - start);
        for j in start..=end_inclusive {
            wc.update((x[j], y[j]), true, true);
        }
        wc.compress();
        wc
    }

    #[inline]
    pub fn update(&mut self, row: (f64, f64), enter: bool, correlation: bool) {
        ordinary(self.try_update(row, enter, correlation))
    }

    pub fn read(&self, statistic: PairStatistic) -> f64 {
        ordinary(self.try_read(statistic))
    }

    fn compress(&mut self) {
        self.sx.compress();
        self.sy.compress();
        self.sxx.compress();
        self.syy.compress();
        self.sxy.compress();
    }

    fn directive_correlation(&self) -> f64 {
        let value = self.read(PairStatistic::Correlation);
        if value.is_nan() { 0.0 } else { value }
    }
}

impl<'a> SlidingPairState<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        let empty = || WideExpansion::with_budget(budget);
        Self { n: 0, sx: empty(), sy: empty(), sxx: empty(), syy: empty(), sxy: empty() }
    }

    #[inline]
    pub fn try_update(&mut self, row: (f64, f64), enter: bool, correlation: bool) -> Result<(), SpillExhausted> {
        charge_statistic(1);
        if !row.0.is_finite() || !row.1.is_finite() {
            return Ok(());
        }
        let (x, y) = row;
        self.n = if enter { self.n + 1 } else { self.n - 1 };
        let signed_x = Wide::of(if enter { x } else { -x });
        let signed_y = Wide::of(if enter { y } else { -y });
        self.sx.try_add_bounded(signed_x)?;
        self.sy.try_add_bounded(signed_y)?;
        self.sxy.try_add_float_product_bounded(signed_x, Wide::of(y))?;
        if correlation {
            self.sxx.try_add_float_product_bounded(signed_x, Wide::of(x))?;
            self.syy.try_add_float_product_bounded(signed_y, Wide::of(y))?;
        }
        Ok(())
    }

    pub fn try_read(&self, statistic: PairStatistic) -> Result<f64, SpillExhausted> {
        charge_statistic(
            self.sx.word_count() * self.sy.word_count() * self.sxy.word_count().max(1),
        );
        let xy = self.sxy.try_comoment(&self.sx, &self.sy, self.n)?;
        Ok(match statistic {
            PairStatistic::Covariance(ddof) => {
                let dof = self.n - ddof;
                moments::covariance_from(xy.value(), dof, xy.is_zero(), || {
                    (xy / Wide::of(dof as f64)).value()
                })
            }
            PairStatistic::Correlation => {
                charge_statistic(
                    self.sx.word_count() * self.sx.word_count() * self.sxx.word_count().max(1)
                        + self.sy.word_count() * self.sy.word_count() * self.syy.word_count().max(1),
                );
                let xx = self.sxx.try_comoment(&self.sx, &self.sx, self.n)?;
                let yy = self.syy.try_comoment(&self.sy, &self.sy, self.n)?;
                if xx.is_zero() || yy.is_zero() {
                    return Ok(f64::NAN);
                }
                // Use the same native formula at independent binary units
                // for x and y, before resorting to the retained exponents.
                let (x, x_exp) = xx.parts();
                let (y, y_exp) = yy.parts();
                let (x_scale, y_scale) = (x_exp.div_euclid(2), y_exp.div_euclid(2));
                let sums = [
                    if x_exp & 1 == 0 { x } else { x * 2.0 },
                    if y_exp & 1 == 0 { y } else { y * 2.0 },
                    xy.at(x_scale + y_scale),
                ];
                moments::correlation_from(sums, xy.is_zero(), || {
                    moments::correlation_wide([xx, yy, xy])
                })
            }
        })
    }

    #[inline(always)]
    pub fn can_slide(&self) -> bool {
        // Degree-2 centering forms x·y: with |x|, |y| <= 4, every product
        // expansion stays within 4·4 = 16 = INLINE_WORDS terms.
        const FIRST_WORD_LIMIT: usize = 4;
        self.sx.word_count().max(self.sy.word_count()) <= FIRST_WORD_LIMIT
            && self
                .sxy
                .word_count()
                .max(self.sxx.word_count())
                .max(self.syy.word_count())
                <= WideSum::INLINE_WORDS
    }

    /// Number of finite pairs in the current window.
    pub fn count(&self) -> usize { self.n }

}

/// Recover Pearson correlation over one window. The scale selection matches
/// [`SlidingCorrel`] so that streaming and window reads agree bit for bit.
#[cold]
#[inline(never)]
pub fn correl_window_recover(x: &[f64], y: &[f64], k: (f64, f64)) -> f64 {
    let n = x.len();
    let span = |rows: &[f64]| -> Option<(i32, i32)> {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for &v in rows {
            if let Some(e) = unbiased_exponent(v) {
                lo = lo.min(e);
                hi = hi.max(e);
            }
        }
        (lo <= hi).then_some((lo, hi))
    };
    charge(n);
    let (sx, sy) = (span(x), span(y));
    let (Some((xl, xh)), Some((yl, yh))) = (sx, sy) else {
        return 0.0;
    };
    let p = n as f64;
    if xh - xl <= CORREL_WIN_SPAN && yh - yl <= CORREL_WIN_SPAN {
        let ks = (shift(k.0, -xh), shift(k.1, -yh));
        let sums = Csum::of_rows(
            x.iter()
                .zip(y)
                .map(|(&a, &b)| correl_terms(shift(a, -xh), shift(b, -yh), ks)),
        );
        if sums.iter().all(Csum::is_exact) {
            if let Some(value) = correl_read_shifted(&sums, ks, p) {
                return value;
            }
        }
    }
    SlidingPairSums::from_window(x, y, 0, n - 1).directive_correlation()
}

/// Sliding recovery for rolling Pearson correlation. Unshifted products survive
/// any excursion in exponent span. The shifted sums preserve narrow-window
/// rounding and are re-anchored only when the kernel changes its anchor.
#[derive(Default)]
pub struct SlidingCorrel {
    totals: SlidingPairSums,
    shifted: Option<[WideSum; 3]>,
    anchor: (f64, f64),
    exps_x: ExpWindow,
    exps_y: ExpWindow,
    next: Option<usize>,
}

impl SlidingCorrel {
    #[cold]
    #[inline(never)]
    pub fn step(
        &mut self, i: usize, period: usize, x: &[f64], y: &[f64], k: (f64, f64),
    ) -> f64 {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn step_correlation(this: &mut SlidingCorrel, i: usize, period: usize, x: &[f64], y: &[f64], k: (f64, f64)) -> f64 {
            if this.next != Some(i + 1) {
                if let Some(next) = this.next.filter(|next| *next <= i && i - *next < period) {
                    for row in next..=i {
                        this.advance(row, period, x, y, k);
                    }
                } else {
                    let start = i + 1 - period;
                    this.totals = SlidingPairSums::from_window(x, y, start, i);
                    this.exps_x.rebuild(start, i, &|j| x[j]);
                    this.exps_y.rebuild(start, i, &|j| y[j]);
                    this.shifted = None;
                    this.anchor = k;
                    this.next = Some(i + 1);
                }
            }
            this.read_current(i, period, x, y)
        }
        }
        step_correlation(self, i, period, x, y, k)
    }

    /// Maintain a previously activated recovery through an ordinary clean row.
    pub fn advance_passthrough(&mut self, i: usize, period: usize, x: &[f64], y: &[f64], k: (f64, f64)) {
        if self.next == Some(i) {
            self.advance(i, period, x, y, k);
        }
    }

    fn advance(&mut self, i: usize, period: usize, x: &[f64], y: &[f64], k: (f64, f64)) {
        charge(2);
        let old = (x[i - period], y[i - period]);
        let new = (x[i], y[i]);
        self.exps_x.advance(i, period, new.0);
        self.exps_y.advance(i, period, new.1);
        self.totals.update(old, false, true);
        self.totals.update(new, true, true);
        if (self.anchor.0.to_bits(), self.anchor.1.to_bits()) != (k.0.to_bits(), k.1.to_bits()) {
            self.anchor = k;
            self.shifted = None;
        }
        if let Some(shifted) = &mut self.shifted {
            Self::update_shifted(shifted, old, k, -1.0);
            Self::update_shifted(shifted, new, k, 1.0);
        } else if self.units(CORREL_RETAIN_SPAN).is_some() {
            self.shifted = Some(Self::build_shifted(i + 1 - period, i, x, y, self.anchor));
        }
        self.next = Some(i + 1);
    }

    fn units(&self, span: i32) -> Option<(i32, i32)> {
        let (x0, x1) = self.exps_x.bounds().unwrap_or((0, 0));
        let (y0, y1) = self.exps_y.bounds().unwrap_or((0, 0));
        (x1 - x0 <= span && y1 - y0 <= span).then_some((x1, y1))
    }

    fn update_shifted(shifted: &mut [WideSum; 3], (x, y): (f64, f64), (kx, ky): (f64, f64), sign: f64) {
        if x.is_finite() && y.is_finite() && kx.is_finite() && ky.is_finite() {
            let dx = Wide::of(x) - Wide::of(kx);
            let dy = Wide::of(y) - Wide::of(ky);
            for (sum, value) in shifted.iter_mut().zip([dx * dx, dy * dy, dx * dy]) {
                sum.add_bounded(if sign > 0.0 { value } else { -value });
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn build_shifted(start: usize, i: usize, x: &[f64], y: &[f64], anchor: (f64, f64)) -> [WideSum; 3] {
        charge(i + 1 - start);
        let mut shifted = std::array::from_fn(|_| WideSum::default());
        for j in start..=i {
            Self::update_shifted(&mut shifted, (x[j], y[j]), anchor, 1.0);
        }
        shifted
    }

    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    fn read_current(&mut self, i: usize, period: usize, x: &[f64], y: &[f64]) -> f64 {
        let p = period as f64;
        if let Some((ex, ey)) = self.units(CORREL_WIN_SPAN) {
            let shifted = self.shifted.get_or_insert_with(|| {
                Self::build_shifted(i + 1 - period, i, x, y, self.anchor)
            });
            let sums = [
                shifted_csum(&self.totals.sx, ex),
                shifted_csum(&self.totals.sy, ey),
                shifted_csum(&shifted[0], 2 * ex),
                shifted_csum(&shifted[1], 2 * ey),
                shifted_csum(&shifted[2], ex + ey),
            ];
            if let [Some(sx), Some(sy), Some(xx), Some(yy), Some(xy)] = sums {
                let anchor = (shift(self.anchor.0, -ex), shift(self.anchor.1, -ey));
                if let Some(value) = correl_read_shifted(&[sx, sy, xx, yy, xy], anchor, p) {
                    return value;
                }
            }
        }
        self.totals.compress();
        self.totals.directive_correlation()
    }
}

fn shifted_csum(sum: &WideSum, exp: i32) -> Option<Csum> {
    let (hi, lo) = sum.shifted_csum_words(exp);
    if !hi.is_finite() || !lo.is_finite() {
        return None;
    }
    let mut residual = sum.clone();
    residual.add_bounded(Wide::new(-hi, i64::from(exp)));
    residual.add_bounded(Wide::new(-lo, i64::from(exp)));
    residual.is_empty().then(|| Csum::from_parts(hi, lo, true))
}

enum BetaMode {
    Scaled { ex: i32, ey: i32, sums: [Csum; 6] },
    Wide(Box<CenteredQuotientSums>),
    Exact(Box<ExactPairMoments>),
}

/// A rounding ambiguity promotes the current window once; each later window
/// updates the four exact totals from the entering and leaving returns alone.
#[derive(Default)]
struct ExactPairMoments {
    sums: [RollingRationals<1>; 4],
}

impl ExactPairMoments {
    #[cold]
    #[inline(never)]
    fn update(&mut self, (x, y): (Quotient, Quotient), entering: bool) {
        let x = x.to_rational();
        let y = y.to_rational();
        let xx = rational_product(&x, &x);
        let xy = rational_product(&x, &y);
        for (sum, term) in self.sums.iter_mut().zip([x, y, xx, xy]) {
            if entering {
                sum.add(&term, [1]);
            } else {
                sum.remove(&term, [1]);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn beta(&self, count: usize) -> f64 {
        let [x, y, xx, xy] = self.sums.each_ref().map(|sum| sum.value(0));
        let variance = rational_comoment(xx, &x, &x, count);
        if variance.0 == num_bigint::BigInt::ZERO {
            return 0.0;
        }
        rational_ratio(rational_comoment(xy, &x, &y, count), variance)
    }
}

#[inline(always)]
fn beta_scaled_terms(rx: f64, ry: f64) -> [f64; 6] {
    let (xx_h, xx_l) = two_prod(rx, rx);
    let (xy_h, xy_l) = two_prod(rx, ry);
    [rx, ry, xx_h, xx_l, xy_h, xy_l]
}

fn csum_pair_to_wide(s: Csum, exp: i32) -> WideSum {
    let mut w = WideSum::default();
    let (hi, lo) = s.words();
    if hi != 0.0 {
        w.add(Wide::new(hi, i64::from(exp)));
    }
    if lo != 0.0 {
        w.add(Wide::new(lo, i64::from(exp)));
    }
    w
}

/// Amortized O(n) recovery of the rolling regression slope of the second series on the first.
pub struct SlidingBeta {
    mode: BetaMode,
    next_j: usize,
    seg_end: usize,
}

impl Default for SlidingBeta {
    fn default() -> Self {
        Self {
            mode: BetaMode::Scaled { ex: 0, ey: 0, sums: [Csum::default(); 6] },
            next_j: usize::MAX,
            seg_end: 0,
        }
    }
}

impl SlidingBeta {
    /// Advance to window `[j + 1 - period ..= j]` and read its slope as cross-deviation
    /// divided by the first series’ squared deviation.
    pub fn step(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> f64 {
        if self.next_j < j && j - self.next_j < period {
            for row in self.next_j..j {
                self.advance(row, period, n_returns, plain_return, wide_return);
            }
        }
        if self.next_j != j + 1 {
            self.advance(j, period, n_returns, plain_return, wide_return);
        }
        self.read(j, period, wide_return)
    }

    /// Maintain a previously activated recovery through an ordinary clean row.
    pub fn advance_passthrough(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) {
        if self.next_j == j {
            self.advance(j, period, n_returns, plain_return, wide_return);
        }
    }

    fn advance(
        &mut self,
        j: usize,
        period: usize,
        n_returns: usize,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) {
        if self.next_j == j && j < self.seg_end {
            self.slide_one(j, period, n_returns, plain_return, wide_return);
        } else if self.next_j == j && j >= self.seg_end {
            let next_end = segment_end(j, period, n_returns);
            match &self.mode {
                BetaMode::Scaled { ex, ey, .. }
                    if self.fits_returns(*ex, *ey, j..next_end, plain_return) =>
                {
                    self.seg_end = next_end;
                    self.slide_one(j, period, n_returns, plain_return, wide_return);
                }
                BetaMode::Wide(_) | BetaMode::Exact(_) => {
                    self.seg_end = next_end;
                    self.slide_one(j, period, n_returns, plain_return, wide_return);
                }
                _ => self.rebuild(j, period, n_returns, plain_return, wide_return),
            }
        } else {
            self.rebuild(j, period, n_returns, plain_return, wide_return);
        }
    }

    fn fits_returns(
        &self,
        ex: i32,
        ey: i32,
        range: std::ops::Range<usize>,
        plain_return: &impl Fn(usize) -> (f64, f64, bool),
    ) -> bool {
        let rx = |t: usize| {
            let (a, _, ok) = plain_return(t);
            if ok { a } else { f64::NAN }
        };
        let ry = |t: usize| {
            let (_, b, ok) = plain_return(t);
            if ok { b } else { f64::NAN }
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
    ) {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn slide_beta(this: &mut SlidingBeta, j: usize, period: usize, n_returns: usize, plain_return: &impl Fn(usize) -> (f64, f64, bool), wide_return: &impl Fn(usize) -> (Quotient, Quotient)) {
            // Callers invoke `step` only on clean windows (`bad == 0`), so consecutive
            // calls guarantee both entering return `j` and leaving return `j - period` are complete.
            let (ax, ay, _) = plain_return(j);
            let (ox, oy, _) = plain_return(j - period);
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
                        this.promote_wide(j, period, n_returns, plain_return, wide_return);
                        return;
                    }
                }
                BetaMode::Wide(wb) => {
                    charge(1);
                    let (rx, ry) = wide_return(j);
                    wb.add(rx, ry);
                    let (rx, ry) = wide_return(j - period);
                    wb.sub(rx, ry);
                }
                BetaMode::Exact(exact) => {
                    charge(2);
                    exact.update(wide_return(j - period), false);
                    exact.update(wide_return(j), true);
                }
            }
            this.next_j = j + 1;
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
    ) {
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
                if ok { a } else { f64::NAN }
            };
            let ry = |t: usize| {
                let (_, b, ok) = plain_return(t);
                if ok { b } else { f64::NAN }
            };
            if let (ScaleChoice::Common(ex), ScaleChoice::Common(ey)) = (
                pick_scale(start..seg_end, QUAD_SPAN, &rx),
                pick_scale(start..seg_end, QUAD_SPAN, &ry),
            ) {
                let mut sums = [Csum::default(); 6];
                charge(period);
                for t in start..=j {
                    let (a, b, _) = plain_return(t);
                    for (s, term) in sums.iter_mut().zip(beta_scaled_terms(shift(a, -ex), shift(b, -ey))) {
                        s.add(term);
                    }
                }
                if sums.iter().all(Csum::is_exact) {
                    self.mode = BetaMode::Scaled { ex, ey, sums };
                    self.seg_end = seg_end;
                    self.next_j = j + 1;
                } else {
                    self.promote_wide(j, period, n_returns, plain_return, wide_return);
                }
            } else {
                self.promote_wide(j, period, n_returns, plain_return, wide_return);
            }
        } else {
            self.promote_wide(j, period, n_returns, plain_return, wide_return);
        }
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
    ) {
        let start = j + 1 - period;
        let mut wb = Box::<CenteredQuotientSums>::default();
        charge(period);
        for t in start..=j {
            if plain_return(t).2 {
                let (rx, ry) = wide_return(t);
                wb.add(rx, ry);
            }
        }
        wb.compress();
        self.mode = BetaMode::Wide(wb);
        self.seg_end = segment_end(j, period, n_returns);
        self.next_j = j + 1;
    }

    fn read(
        &mut self,
        j: usize,
        period: usize,
        wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> f64 {
        let p = period as f64;
        match &mut self.mode {
            BetaMode::Scaled { ex, ey, sums } => {
                let sx = csum_pair_to_wide(sums[0], *ex);
                let sy = csum_pair_to_wide(sums[1], *ey);
                let mut sxx = csum_pair_to_wide(sums[2], 2 * *ex);
                let (l_hi, l_lo) = sums[3].words();
                if l_hi != 0.0 {
                    sxx.add(Wide::new(l_hi, 2 * i64::from(*ex)));
                }
                if l_lo != 0.0 {
                    sxx.add(Wide::new(l_lo, 2 * i64::from(*ex)));
                }
                let mut sxy = csum_pair_to_wide(sums[4], *ex + *ey);
                let (c_hi, c_lo) = sums[5].words();
                if c_hi != 0.0 {
                    sxy.add(Wide::new(c_hi, i64::from(*ex + *ey)));
                }
                if c_lo != 0.0 {
                    sxy.add(Wide::new(c_lo, i64::from(*ex + *ey)));
                }
                let variance = sxx.comoment_numerator(&sx, &sx, p);
                let cross = sxy.comoment_numerator(&sx, &sy, p);
                cross.divided_by_exact_ref(&variance).unwrap_or(0.0)
            }
            BetaMode::Wide(wb) => {
                if let Some(value) = wb.try_ratio(period) {
                    return value;
                }
                self.promote_exact(j, period, wide_return)
            }
            BetaMode::Exact(exact) => exact.beta(period),
        }
    }

    #[cold]
    #[inline(never)]
    fn promote_exact(
        &mut self, row: usize, period: usize, wide_return: &impl Fn(usize) -> (Quotient, Quotient),
    ) -> f64 {
        let mut exact = Box::<ExactPairMoments>::default();
        charge(period);
        for j in row + 1 - period..=row {
            exact.update(wide_return(j), true);
        }
        let beta = exact.beta(period);
        self.mode = BetaMode::Exact(exact);
        beta
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::work::measure_work;

    #[test]
    fn remainder_beta_equal_nondyadic_returns_keep_exact_fallback_bounded() {
        const N: usize = 192;
        const W: usize = 32;
        let mut beta = SlidingBeta::default();
        // A constant, non-dyadic x has exactly zero variance, but its error
        // interval overlaps zero. The overflowing plain witness selects wide mode.
        let plain = |_| (f64::INFINITY, 1.0, true);
        let wide = |i| (
            Quotient::ratio_offset(Wide::of(1.0), Wide::of(3.0), 0.0),
            Quotient::of((i % 2) as f64),
        );
        let ((), used) = measure_work(8 * N, || {
            for i in W - 1..N {
                assert_eq!(beta.step(i, W, N, &plain, &wide).to_bits(), 0.0_f64.to_bits());
            }
        });
        eprintln!("Beta: {used}");
    }

    #[test]
    fn exact_beta_updates_nondyadic_returns_after_initial_zero_variance() {
        let x = [(1.0, 3.0), (1.0, 3.0), (1.0, 3.0), (2.0, 7.0), (-3.0, 5.0), (1.0, 11.0)];
        let y = [(3.0, 5.0), (1.0, 7.0), (-2.0, 3.0), (5.0, 9.0), (3.0, 5.0), (-2.0, 3.0)];
        let ratio = |(num, den)| Quotient::ratio_offset(Wide::of(num), Wide::of(den), 0.0);
        let returns = |i: usize| (ratio(x[i]), ratio(y[i]));
        let mut beta = SlidingBeta::default();
        for i in 2..x.len() {
            let got = beta.step(i, 3, x.len(), &|_| (f64::INFINITY, 1.0, true), &returns);
            let expected = CenteredQuotientSums::exact_ratio((i - 2..=i).map(returns));
            assert_eq!(got.to_bits(), expected.to_bits(), "row {i}");
        }
    }


    #[test]
    fn sliding_correlation_skips_nonfinite_rows_in_the_shifted_sums() {
        let rows = [1.0, f64::INFINITY, 2.0];
        let mut correl = SlidingCorrel::default();
        assert_eq!(correl.step(2, 3, &rows, &rows, (1.0, 1.0)), 1.0);
    }

    #[test]
    fn sliding_correlation_rejects_a_sum_that_needs_three_words() {
        // All three terms fit the scale span, but no pair of f64 words can
        // represent their sum. The exact wide covariance equals its variance.
        let rows = [1.0, shift(1.0, -120), shift(1.0, -240)];
        let mut correl = SlidingCorrel::default();
        assert_eq!(correl.step(2, 3, &rows, &rows, (0.0, 0.0)), 1.0);
        assert_eq!(correl_window_recover(&rows, &rows, (0.0, 0.0)), 1.0);
    }

    #[test]
    fn shifted_sum_declines_a_unit_that_overflows_its_words() {
        assert!(shifted_csum(&WideSum::of(1.0), -2048).is_none());
    }

    #[test]
    fn correlation_recovery_excludes_a_nonfinite_pair_from_shifted_products() {
        let x = [f64::NAN, 1.0, 2.0];
        let y = [f64::NAN, -1.0, -2.0];
        let recovered = SlidingCorrel::default().step(2, 3, &x, &y, (1.0, -1.0));
        assert_eq!(recovered, -1.0);
    }
}
