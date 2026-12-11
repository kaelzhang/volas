//! Amortized segment recovery for rolling correlation and regression slopes.

mod beta;
pub use beta::SlidingBetaState;

use super::{charge, charge_statistic, unbiased_exponent, ExpWindow};
use crate::exact::{centred, deviation, Csum};
use crate::ieee::shift;
use crate::moments;
use crate::partials::ordinary;
use crate::wide::{Wide, WideExpansion, WideSum};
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
        let units = [
            shift(xx, -2 * hx),
            shift(yy, -2 * hy),
            shift(cross, -(hx + hy)),
        ];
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

    fn directive_correlation(&self) -> f64 {
        let value = self.read(PairStatistic::Correlation);
        if value.is_nan() {
            0.0
        } else {
            value
        }
    }
}

impl<'a> SlidingPairState<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        let empty = || WideExpansion::with_budget(budget);
        Self {
            n: 0,
            sx: empty(),
            sy: empty(),
            sxx: empty(),
            syy: empty(),
            sxy: empty(),
        }
    }

    fn compress(&mut self) {
        self.sx.compress();
        self.sy.compress();
        self.sxx.compress();
        self.syy.compress();
        self.sxy.compress();
    }

    fn try_from_window(
        x: &[f64],
        y: &[f64],
        start: usize,
        end_inclusive: usize,
        budget: Option<&'a SpillBudget>,
    ) -> Result<Self, SpillExhausted> {
        let mut wc = Self::with_budget(budget);
        charge(end_inclusive + 1 - start);
        for j in start..=end_inclusive {
            wc.try_update((x[j], y[j]), true, true)?;
        }
        wc.compress();
        Ok(wc)
    }

    fn try_directive_correlation(&self) -> Result<f64, SpillExhausted> {
        let value = self.try_read(PairStatistic::Correlation)?;
        Ok(if value.is_nan() { 0.0 } else { value })
    }

    #[inline]
    pub fn try_update(
        &mut self,
        row: (f64, f64),
        enter: bool,
        correlation: bool,
    ) -> Result<(), SpillExhausted> {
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
        self.sxy
            .try_add_float_product_bounded(signed_x, Wide::of(y))?;
        if correlation {
            self.sxx
                .try_add_float_product_bounded(signed_x, Wide::of(x))?;
            self.syy
                .try_add_float_product_bounded(signed_y, Wide::of(y))?;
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
                        + self.sy.word_count()
                            * self.sy.word_count()
                            * self.syy.word_count().max(1),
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
    pub fn count(&self) -> usize {
        self.n
    }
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
pub struct SlidingCorrel<'a> {
    budget: Option<&'a SpillBudget>,
    totals: SlidingPairState<'a>,
    shifted: Option<[WideExpansion<'a>; 3]>,
    anchor: (f64, f64),
    exps_x: ExpWindow<'a>,
    exps_y: ExpWindow<'a>,
    next: Option<usize>,
}

impl Default for SlidingCorrel<'_> {
    fn default() -> Self {
        Self::with_budget(None)
    }
}

impl<'a> SlidingCorrel<'a> {
    pub fn with_budget(budget: Option<&'a SpillBudget>) -> Self {
        Self {
            budget,
            totals: SlidingPairState::with_budget(budget),
            shifted: None,
            anchor: (0.0, 0.0),
            exps_x: ExpWindow::with_budget(budget),
            exps_y: ExpWindow::with_budget(budget),
            next: None,
        }
    }

    #[cold]
    #[inline(never)]
    pub fn try_step(
        &mut self,
        i: usize,
        period: usize,
        x: &[f64],
        y: &[f64],
        k: (f64, f64),
    ) -> Result<f64, SpillExhausted> {
        crate::fma_dispatch! {
        #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), inline(always))]
        fn step_correlation['a](
            this: &mut SlidingCorrel<'a>,
            i: usize,
            period: usize,
            x: &[f64],
            y: &[f64],
            k: (f64, f64),
        ) -> Result<f64, SpillExhausted> {
            if this.next != Some(i + 1) {
                if let Some(next) = this.next.filter(|next| *next <= i && i - *next < period) {
                    for row in next..=i {
                        this.try_advance(row, period, x, y, k)?;
                    }
                } else {
                    let start = i + 1 - period;
                    let totals = SlidingPairState::try_from_window(x, y, start, i, this.budget)?;
                    this.exps_x.try_rebuild(start, i, &|j| x[j])?;
                    this.exps_y.try_rebuild(start, i, &|j| y[j])?;
                    this.totals = totals;
                    this.shifted = None;
                    this.anchor = k;
                    this.next = Some(i + 1);
                }
            }
            this.try_read_current(i, period, x, y)
        }
        }
        step_correlation(self, i, period, x, y, k)
    }

    /// Maintain a previously activated recovery through an ordinary clean row.
    pub fn try_advance_passthrough(
        &mut self,
        i: usize,
        period: usize,
        x: &[f64],
        y: &[f64],
        k: (f64, f64),
    ) -> Result<(), SpillExhausted> {
        if self.next == Some(i) {
            self.try_advance(i, period, x, y, k)?;
        }
        Ok(())
    }

    fn try_advance(
        &mut self,
        i: usize,
        period: usize,
        x: &[f64],
        y: &[f64],
        k: (f64, f64),
    ) -> Result<(), SpillExhausted> {
        charge(2);
        let old = (x[i - period], y[i - period]);
        let new = (x[i], y[i]);
        self.exps_x.try_advance(i, period, new.0)?;
        self.exps_y.try_advance(i, period, new.1)?;
        self.totals.try_update(old, false, true)?;
        self.totals.try_update(new, true, true)?;
        if (self.anchor.0.to_bits(), self.anchor.1.to_bits()) != (k.0.to_bits(), k.1.to_bits()) {
            self.anchor = k;
            self.shifted = None;
        }
        if let Some(shifted) = &mut self.shifted {
            Self::try_update_shifted(shifted, old, k, -1.0)?;
            Self::try_update_shifted(shifted, new, k, 1.0)?;
        } else if self.units(CORREL_RETAIN_SPAN).is_some() {
            self.shifted = Some(Self::try_build_shifted(
                i + 1 - period,
                i,
                x,
                y,
                self.anchor,
                self.budget,
            )?);
        }
        self.next = Some(i + 1);
        Ok(())
    }

    fn units(&self, span: i32) -> Option<(i32, i32)> {
        let (x0, x1) = self.exps_x.bounds().unwrap_or((0, 0));
        let (y0, y1) = self.exps_y.bounds().unwrap_or((0, 0));
        (x1 - x0 <= span && y1 - y0 <= span).then_some((x1, y1))
    }

    fn try_update_shifted(
        shifted: &mut [WideExpansion<'_>; 3],
        (x, y): (f64, f64),
        (kx, ky): (f64, f64),
        sign: f64,
    ) -> Result<(), SpillExhausted> {
        if x.is_finite() && y.is_finite() && kx.is_finite() && ky.is_finite() {
            let dx = Wide::of(x) - Wide::of(kx);
            let dy = Wide::of(y) - Wide::of(ky);
            for (sum, value) in shifted.iter_mut().zip([dx * dx, dy * dy, dx * dy]) {
                sum.try_add_bounded(if sign > 0.0 { value } else { -value })?;
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn try_build_shifted(
        start: usize,
        i: usize,
        x: &[f64],
        y: &[f64],
        anchor: (f64, f64),
        budget: Option<&'a SpillBudget>,
    ) -> Result<[WideExpansion<'a>; 3], SpillExhausted> {
        charge(i + 1 - start);
        let mut shifted = std::array::from_fn(|_| WideExpansion::with_budget(budget));
        for j in start..=i {
            Self::try_update_shifted(&mut shifted, (x[j], y[j]), anchor, 1.0)?;
        }
        Ok(shifted)
    }

    #[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(always))]
    fn try_read_current(
        &mut self,
        i: usize,
        period: usize,
        x: &[f64],
        y: &[f64],
    ) -> Result<f64, SpillExhausted> {
        let p = period as f64;
        if let Some((ex, ey)) = self.units(CORREL_WIN_SPAN) {
            let shifted = match &mut self.shifted {
                Some(shifted) => shifted,
                None => self.shifted.insert(Self::try_build_shifted(
                    i + 1 - period,
                    i,
                    x,
                    y,
                    self.anchor,
                    self.budget,
                )?),
            };
            let sums = [
                try_shifted_csum(&self.totals.sx, ex)?,
                try_shifted_csum(&self.totals.sy, ey)?,
                try_shifted_csum(&shifted[0], 2 * ex)?,
                try_shifted_csum(&shifted[1], 2 * ey)?,
                try_shifted_csum(&shifted[2], ex + ey)?,
            ];
            if let [Some(sx), Some(sy), Some(xx), Some(yy), Some(xy)] = sums {
                let anchor = (shift(self.anchor.0, -ex), shift(self.anchor.1, -ey));
                if let Some(value) = correl_read_shifted(&[sx, sy, xx, yy, xy], anchor, p) {
                    return Ok(value);
                }
            }
        }
        self.totals.compress();
        self.totals.try_directive_correlation()
    }
}

fn try_shifted_csum(sum: &WideExpansion<'_>, exp: i32) -> Result<Option<Csum>, SpillExhausted> {
    let (hi, lo) = sum.try_shifted_csum_words(exp)?;
    if !hi.is_finite() || !lo.is_finite() {
        return Ok(None);
    }
    let mut residual = sum.try_clone()?;
    residual.try_add_bounded(Wide::new(-hi, i64::from(exp)))?;
    residual.try_add_bounded(Wide::new(-lo, i64::from(exp)))?;
    Ok(residual.is_empty().then(|| Csum::from_parts(hi, lo, true)))
}

#[cfg(test)]
mod tests {
    use super::{correl_window_recover, try_shifted_csum, SlidingCorrel};
    use crate::ieee::shift;
    use crate::wide::WideSum;

    #[test]
    fn sliding_correlation_skips_nonfinite_rows_in_the_shifted_sums() {
        let rows = [1.0, f64::INFINITY, 2.0];
        let mut correl = SlidingCorrel::default();
        assert_eq!(correl.try_step(2, 3, &rows, &rows, (1.0, 1.0)).unwrap(), 1.0);
    }

    #[test]
    fn sliding_correlation_rejects_a_sum_that_needs_three_words() {
        // All three terms fit the scale span, but no pair of f64 words can
        // represent their sum. The exact wide covariance equals its variance.
        let rows = [1.0, shift(1.0, -120), shift(1.0, -240)];
        let mut correl = SlidingCorrel::default();
        assert_eq!(correl.try_step(2, 3, &rows, &rows, (0.0, 0.0)).unwrap(), 1.0);
        assert_eq!(correl_window_recover(&rows, &rows, (0.0, 0.0)), 1.0);
    }

    #[test]
    fn shifted_sum_declines_a_unit_that_overflows_its_words() {
        assert!(try_shifted_csum(&WideSum::of(1.0), -2048).unwrap().is_none());
    }

    #[test]
    fn correlation_recovery_excludes_a_nonfinite_pair_from_shifted_products() {
        let x = [f64::NAN, 1.0, 2.0];
        let y = [f64::NAN, -1.0, -2.0];
        let recovered = SlidingCorrel::default().try_step(2, 3, &x, &y, (1.0, -1.0)).unwrap();
        assert_eq!(recovered, -1.0);
    }
}
