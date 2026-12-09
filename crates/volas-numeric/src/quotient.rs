//! Exact sums and centred moments of quotients of finite binary values.
//!
//! Recovery paths first accumulate a three-word quotient expansion alongside a
//! rigorous upper bound on the remaining division error. Whenever both endpoints
//! of the resulting error interval round to the same `f64` bit pattern (under
//! monotone round-to-nearest-even), that value is proven exact and returned
//! without arbitrary-precision work. Whenever cancellation or a near-tie leaves
//! the rounding undetermined, the exact rational value is computed from the
//! original finite binary inputs and rounded once to `f64`.

pub(crate) mod limbs;
mod rational;
pub(crate) use limbs::{LimbRational, LimbTotals};
pub use rational::interpolate_linear_gap;
pub(crate) use rational::{Rational, RollingRationals, rational_comoment, rational_product, rational_ratio, wide_sum_to_dyadic};

use rational::{
    BigUint, Sign, centered_ratio_exact, combine_shifted, mul_int_uint,
    round_rational_to_f64, sum_rationals, wide_to_dyadic,
};
use crate::ieee::shift;
use crate::wide::{Wide, WideSum};
use crate::{SpillBudget, SpillExhausted};
use limbs::{Dyadic, LimbRatio};

/// An exact finite binary value or quotient `num / den + offset` of finite binary values.
#[derive(Clone, Copy, Debug)]
pub struct Quotient {
    num: Wide,
    den: Wide,
    offset: f64,
    is_ratio: bool,
}

impl Quotient {
    /// An exact finite binary float.
    pub fn of(value: f64) -> Self {
        Self { num: Wide::of(value), den: Wide::of(1.0), offset: 0.0, is_ratio: false }
    }

    /// An exact quotient `num / den + offset` of finite binary values (`den != 0`).
    pub fn ratio_offset(num: Wide, den: Wide, offset: f64) -> Self {
        Self { num, den, offset, is_ratio: true }
    }

    #[cold]
    fn expand(self) -> ([Wide; 4], Wide, Wide) {
        let zero = Wide::of(0.0);
        if !self.is_ratio {
            return ([self.num, zero, zero, zero], zero, self.num.abs());
        }
        let (words, bound) = div_words_bounded(self.num, self.den);
        let offset = Wide::of(self.offset);
        let mag = wide_add_up(
            wide_add_up(words[0].abs(), words[1].abs()),
            wide_add_up(words[2].abs(), offset.abs()),
        );
        ([words[0], words[1], words[2], offset], bound, mag)
    }

    pub(crate) fn to_rational(self) -> Rational {
        if !self.is_ratio {
            let (m, e) = wide_to_dyadic(self.num);
            return (m, BigUint::from(1u64), e);
        }
        let (mut mn, en) = wide_to_dyadic(self.num);
        let (md, ed) = wide_to_dyadic(self.den);
        let (den_sign, den_mag) = md.into_parts();
        if den_sign == Sign::Minus {
            mn = -mn;
        }
        let e1 = en - ed;
        if self.offset == 0.0 {
            return (mn, den_mag, e1);
        }
        let (mo, eo) = wide_to_dyadic(Wide::of(self.offset));
        let offset_num = mul_int_uint(&mo, &den_mag);
        let (num, exp) = combine_shifted(mn, e1, offset_num, eo);
        (num, den_mag, exp)
    }
}

#[derive(Clone, Debug)]
enum ExactTerm {
    Wide(Wide),
    Product(Wide, Wide),
    WeightedRatio { num: Wide, den: Wide, weight: Wide },
    WeightedSumRatio { parts: Box<(WideSum, WideSum)>, weight: Wide },
}

impl ExactTerm {
    fn try_limb_ratio<'a>(&self, budget: &'a SpillBudget) -> Result<LimbRatio<'a>, SpillExhausted> {
        let wide = |value| Dyadic::wide(budget, value);
        match self {
            Self::Wide(value) => LimbRatio::integer(wide(*value)?, budget),
            Self::Product(a, b) => LimbRatio::integer(wide(*a)?.mul(&wide(*b)?, budget)?, budget),
            Self::WeightedRatio { num, den, weight } => {
                Ok(LimbRatio::ratio(wide(*num)?.mul(&wide(*weight)?, budget)?, wide(*den)?))
            }
            Self::WeightedSumRatio { parts, weight } => Ok(LimbRatio::ratio(
                Dyadic::sum(budget, &parts.0)?.mul(&wide(*weight)?, budget)?,
                Dyadic::sum(budget, &parts.1)?,
            )),
        }
    }

    fn to_rational(&self) -> Rational {
        let one = BigUint::from(1u64);
        match self {
            Self::Wide(w) => {
                let (m, e) = wide_to_dyadic(*w);
                (m, one, e)
            }
            Self::Product(a, b) => {
                let (ma, ea) = wide_to_dyadic(*a);
                let (mb, eb) = wide_to_dyadic(*b);
                (ma * mb, one, ea + eb)
            }
            Self::WeightedRatio { num, den, weight } => {
                let (mn, en) = wide_to_dyadic(*num);
                let (mw, ew) = wide_to_dyadic(*weight);
                let (md, ed) = wide_to_dyadic(*den);
                let (den_sign, den_mag) = md.into_parts();
                let mut n = mn * mw;
                if den_sign == Sign::Minus {
                    n = -n;
                }
                (n, den_mag, en + ew - ed)
            }
            Self::WeightedSumRatio { parts, weight } => {
                let (mn, en) = wide_sum_to_dyadic(&parts.0);
                let (mw, ew) = wide_to_dyadic(*weight);
                let (md, ed) = wide_sum_to_dyadic(&parts.1);
                let (den_sign, den_mag) = md.into_parts();
                let mut n = mn * mw;
                if den_sign == Sign::Minus {
                    n = -n;
                }
                (n, den_mag, en + ew - ed)
            }
        }
    }
}

/// Exact accumulator for weighted sums of finite binary values and quotients.
#[derive(Clone, Debug, Default)]
pub struct QuotientSum {
    approx: WideSum,
    error: Wide,
    special: f64,
    needs_exact: bool,
    terms: Vec<ExactTerm>,
}

impl QuotientSum {
    pub(crate) fn special(&self) -> Option<f64> {
        (self.special != 0.0).then_some(self.special)
    }

    fn term_storage(&self) -> u128 {
        let boxes = self.terms.iter().filter(|term| matches!(term, ExactTerm::WeightedSumRatio { .. })).count();
        limbs::storage::<ExactTerm>(self.terms.capacity()) + limbs::storage::<(WideSum, WideSum)>(boxes)
    }

    pub(crate) fn try_into_limb_rational(self, budget: &SpillBudget) -> Result<LimbRational, SpillExhausted> {
        debug_assert_eq!(self.special, 0.0);
        let _terms = budget.hold(self.term_storage())?;
        let mut result = LimbRatio::integer(Dyadic::wide(budget, Wide::of(0.0))?, budget)?;
        for term in &self.terms {
            result = result.add(term.try_limb_ratio(budget)?, budget)?;
        }
        Ok(result.into_owned())
    }

    /// Round terms built by the fallible quotient path to a single float.
    #[doc(hidden)]
    pub fn try_total_in(self, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        if self.special != 0.0 || self.terms.is_empty() {
            return Ok(self.special);
        }
        self.try_into_limb_rational(budget)?.try_round(budget)
    }

    fn try_push_term(
        &mut self, budget: &SpillBudget, boxed_bytes: u128,
        term: impl FnOnce() -> Result<ExactTerm, SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        let _old = budget.hold(self.term_storage())?;
        let _box = budget.hold(boxed_bytes)?;
        if self.terms.len() == self.terms.capacity() {
            let target = self.terms.len().checked_add(1).ok_or(SpillExhausted)?;
            let mut replacement = limbs::Buffer::new(budget, target)?;
            let term = term()?;
            for old in self.terms.drain(..) {
                replacement.push(old);
            }
            replacement.push(term);
            self.terms = replacement.into_vec();
        } else {
            self.terms.push(term()?);
        }
        self.needs_exact = true;
        Ok(())
    }

    /// Add a ratio for fallible exact quotient recovery.
    #[doc(hidden)]
    pub fn try_add_weighted_ratio_in(
        &mut self, num: Wide, den: Wide, weight: Wide, budget: &SpillBudget,
    ) -> Result<(), SpillExhausted> {
        if !num.is_finite() || !den.is_finite() || !weight.is_finite() || den.is_zero() {
            self.special += (num.parts().0 / den.parts().0) * weight.parts().0;
        } else if !num.is_zero() && !weight.is_zero() {
            self.try_push_term(budget, 0, || Ok(ExactTerm::WeightedRatio { num, den, weight }))?;
        }
        Ok(())
    }

    /// Add a ratio of exact sums for fallible exact quotient recovery.
    #[doc(hidden)]
    pub fn try_add_weighted_sum_ratio_in(
        &mut self, num: WideSum, den: WideSum, weight: Wide, budget: &SpillBudget,
    ) -> Result<(), SpillExhausted> {
        if den.is_empty() {
            self.special += (num.sign_f64() / 0.0) * weight.parts().0;
        } else if !num.is_empty() && !weight.is_zero() {
            if let ([n], [d]) = (num.words_slice(), den.words_slice()) {
                return self.try_add_weighted_ratio_in(*n, *d, weight, budget);
            }
            self.try_push_term(budget, size_of::<(WideSum, WideSum)>() as u128, || {
                let parts = crate::partials::try_box((num, den))?;
                Ok(ExactTerm::WeightedSumRatio { parts, weight })
            })?;
        }
        Ok(())
    }

    /// Add a single `Wide` term (finite or IEEE non-finite).
    pub fn add_wide(&mut self, value: Wide) {
        if !value.is_finite() {
            self.special += value.parts().0;
            return;
        }
        if value.is_zero() {
            return;
        }
        self.approx.add(value);
        self.terms.push(ExactTerm::Wide(value));
    }

    /// Add `a * b` without rounding the product.
    #[cold]
    pub fn add_product(&mut self, a: Wide, b: Wide) {
        if !a.is_finite() || !b.is_finite() {
            self.special += a.parts().0 * b.parts().0;
            return;
        }
        if a.is_zero() || b.is_zero() {
            return;
        }
        self.approx.add_float_product(a, b);
        self.terms.push(ExactTerm::Product(a, b));
    }

    /// Add `weight * (num / den)` with exact remainder tracking.
    #[cold]
    pub fn add_weighted_ratio(&mut self, num: Wide, den: Wide, weight: Wide) {
        if !num.is_finite() || !den.is_finite() || !weight.is_finite() || den.is_zero() {
            self.special += (num.parts().0 / den.parts().0) * weight.parts().0;
            return;
        }
        if num.is_zero() || weight.is_zero() {
            return;
        }
        let (words, bound) = div_words_bounded(num, den);
        for word in words {
            self.approx.add_float_product(word, weight);
        }
        if !bound.is_zero() {
            self.error = wide_add_up(self.error, wide_mul_up(bound, weight.abs()));
        }
        self.terms.push(ExactTerm::WeightedRatio { num, den, weight });
    }

    /// Add `weight * (num / den)` where `num` and `den` are exact finite `WideSum`s.
    #[cold]
    pub fn add_weighted_sum_ratio(&mut self, num: WideSum, den: WideSum, weight: Wide) {
        if den.is_empty() {
            self.special += (num.sign_f64() / 0.0) * weight.parts().0;
            return;
        }
        if num.is_empty() || weight.is_zero() {
            return;
        }
        if let ([n], [d]) = (num.words_slice(), den.words_slice()) {
            self.add_weighted_ratio(*n, *d, weight);
            return;
        }
        self.needs_exact = true;
        self.terms.push(ExactTerm::WeightedSumRatio { parts: Box::new((num, den)), weight });
    }

    /// Exact ratio `num / den` of two finite `WideSum`s, preserving IEEE zero-denominator
    /// and signed-denominator semantics.
    #[cold]
    #[inline(never)]
    pub fn ratio_of_sums(num: WideSum, den: WideSum) -> f64 {
        if den.is_empty() {
            return num.sign_f64() / 0.0;
        }
        let neg = den.is_negative();
        let pos_den = if neg { den.negated() } else { den };
        let q = num.into_exact().divided_by_exact(pos_den.into_exact()).unwrap();
        if neg { -q } else { q }
    }

    /// Divide the accumulated sum by a finite `Wide` divisor and round once to `f64`.
    #[cold]
    #[inline(never)]
    pub fn divided_by(self, divisor: Wide) -> f64 {
        self.divided_by_sum(WideSum::from_wide(divisor))
    }

    /// Divide the accumulated sum by a finite `WideSum` divisor and round once to `f64`.
    #[cold]
    #[inline(never)]
    pub fn divided_by_sum(self, divisor: WideSum) -> f64 {
        if self.special != 0.0 {
            return if divisor.is_empty() {
                self.special / 0.0
            } else {
                self.special * divisor.sign_f64()
            };
        }
        if divisor.is_empty() {
            return self.exact_sign() / 0.0;
        }
        let neg_div = divisor.is_negative();
        let pos_div = if neg_div { divisor.negated() } else { divisor };
        if !self.needs_exact {
            if let Some(q) = self.try_tier1(&pos_div) {
                return if neg_div { -q } else { q };
            }
        }
        let rationals: Vec<Rational> = self.terms.iter().map(ExactTerm::to_rational).collect();
        let (num, den, exp) = sum_rationals(&rationals);
        let (div_num, div_exp) = wide_sum_to_dyadic(&pos_div);
        let total_den = den * div_num.magnitude();
        let q = round_rational_to_f64(&num, &total_den, exp - div_exp);
        if neg_div { -q } else { q }
    }

    fn try_tier1(&self, pos_div: &WideSum) -> Option<f64> {
        let div_exact = pos_div.clone().into_exact();
        if self.error.is_zero() {
            return self.approx.clone().into_exact().divided_by_exact(div_exact);
        }
        let mut low = self.approx.clone();
        low.add(-self.error);
        let mut high = self.approx.clone();
        high.add(self.error);
        let q_lo = low.into_exact().divided_by_exact(div_exact.clone())?;
        let q_hi = high.into_exact().divided_by_exact(div_exact)?;
        (q_lo.to_bits() == q_hi.to_bits()).then_some(q_lo)
    }

    fn exact_sign(&self) -> f64 {
        if !self.needs_exact {
            let mut low = self.approx.clone();
            low.add(-self.error);
            let mut high = self.approx.clone();
            high.add(self.error);
            if low.is_positive() {
                return 1.0;
            }
            if high.is_negative() {
                return -1.0;
            }
            if self.error.is_zero() {
                return 0.0;
            }
        }
        let rationals: Vec<Rational> = self.terms.iter().map(ExactTerm::to_rational).collect();
        let (num, _, _) = sum_rationals(&rationals);
        match num.sign() {
            Sign::NoSign => 0.0,
            Sign::Minus => -1.0,
            Sign::Plus => 1.0,
        }
    }
}

/// Sliding accumulator for the centred quotient ratio
/// `(p·Σ(x_i·y_i) − Σx_i·Σy_i) / (p·Σ(x_i²) − (Σx_i)²)`.
///
/// Tracks bounded-word exact `WideSum` expansions of each term's three-word
/// quotient approximation together with exact sliding sums of per-term
/// magnitudes and truncation error bounds. Adding and removing the same
/// `(Quotient, Quotient)` pair cancels identically, keeping sliding windows
/// amortized O(1) per step in O(1) space.
#[derive(Clone, Debug, Default)]
pub struct CenteredQuotientSums {
    sx: WideSum,
    sy: WideSum,
    sxx: WideSum,
    sxy: WideSum,
    mx: WideSum,
    my: WideSum,
    ex: WideSum,
    ey: WideSum,
}

impl CenteredQuotientSums {
    /// Add `(x, y)` to the window.
    #[cold]
    #[inline]
    pub fn add(&mut self, x: Quotient, y: Quotient) {
        self.update(x, y, 1.0);
    }

    /// Remove a previously added `(x, y)` from the window.
    #[cold]
    #[inline]
    pub fn sub(&mut self, x: Quotient, y: Quotient) {
        self.update(x, y, -1.0);
    }

    #[cold]
    fn update(&mut self, x: Quotient, y: Quotient, sign: f64) {
        let signed = |w: Wide| Wide::new(w.parts().0 * sign, w.parts().1);
        let (xw, xe, xa) = x.expand();
        let (yw, ye, ya) = y.expand();
        for w in xw {
            if !w.is_zero() {
                self.sx.add_bounded(signed(w));
            }
        }
        for w in yw {
            if !w.is_zero() {
                self.sy.add_bounded(signed(w));
            }
        }
        for l in xw {
            if l.is_zero() {
                continue;
            }
            let sl = signed(l);
            for r in xw {
                if !r.is_zero() {
                    self.sxx.add_float_product_bounded(sl, r);
                }
            }
            for r in yw {
                if !r.is_zero() {
                    self.sxy.add_float_product_bounded(sl, r);
                }
            }
        }
        if !xa.is_zero() {
            self.mx.add_bounded(signed(xa));
        }
        if !ya.is_zero() {
            self.my.add_bounded(signed(ya));
        }
        if !xe.is_zero() {
            self.ex.add_bounded(signed(xe));
        }
        if !ye.is_zero() {
            self.ey.add_bounded(signed(ye));
        }
    }

    /// Compress all internal expansions into strictly non-overlapping form.
    pub fn compress(&mut self) {
        self.sx.compress();
        self.sy.compress();
        self.sxx.compress();
        self.sxy.compress();
        self.mx.compress();
        self.my.compress();
        self.ex.compress();
        self.ey.compress();
    }

    /// Attempt to prove the exact IEEE-754 `f64` centred ratio over `count` pairs
    /// from the accumulated error-bounded expansions without rescanning the window.
    #[cold]
    #[inline(never)]
    pub fn try_ratio(&mut self, count: usize) -> Option<f64> {
        let ex = self.ex.upper_bound_wide();
        let ey = self.ey.upper_bound_wide();
        let pf = count as f64;
        self.sx.ensure_nonoverlapping();
        self.sy.ensure_nonoverlapping();
        self.sxx.ensure_nonoverlapping();
        self.sxy.ensure_nonoverlapping();
        let variance = self.sxx.comoment_numerator(&self.sx, &self.sx, pf);
        let cross = self.sxy.comoment_numerator(&self.sx, &self.sy, pf);
        if ex.is_zero() && ey.is_zero() {
            return Some(cross.divided_by_exact_ref(&variance).unwrap_or(0.0));
        }
        let mx = self.mx.upper_bound_wide();
        let my = self.my.upper_bound_wide();
        try_beta_tier1(&variance, &cross, count, mx, my, ex, ey)
    }

    /// Exact rational fallback for windows where [`Self::try_ratio`] returned `None`.
    #[cold]
    #[inline(never)]
    pub fn exact_ratio(pairs: impl Iterator<Item = (Quotient, Quotient)>) -> f64 {
        let (xs_exact, ys_exact): (Vec<Rational>, Vec<Rational>) =
            pairs.map(|(qx, qy)| (qx.to_rational(), qy.to_rational())).unzip();
        centered_ratio_exact(&xs_exact, &ys_exact)
    }
}

/// Exact slope `(p·Σ(x_i·y_i) − Σx_i·Σy_i) / (p·Σ(x_i²) − (Σx_i)²)` for finite binary
/// values or quotients, rounded once to `f64` (`0.0` when exact variance is zero).
#[cold]
#[inline(never)]
pub fn centered_quotient_ratio(pairs: impl Iterator<Item = (Quotient, Quotient)>) -> f64 {
    let pairs: Vec<(Quotient, Quotient)> = pairs.collect();
    let mut sums = CenteredQuotientSums::default();
    for &(qx, qy) in &pairs {
        sums.add(qx, qy);
    }
    sums.try_ratio(pairs.len())
        .unwrap_or_else(|| CenteredQuotientSums::exact_ratio(pairs.into_iter()))
}

#[cold]
fn try_beta_tier1(
    variance: &WideSum,
    cross: &WideSum,
    p: usize,
    mx: Wide,
    my: Wide,
    ex: Wide,
    ey: Wide,
) -> Option<f64> {
    let factor = Wide::of((p + 1) as f64);
    let ev = wide_mul_up(
        factor,
        wide_add_up(wide_mul_up(Wide::of(2.0), wide_mul_up(mx, ex)), wide_mul_up(ex, ex)),
    );
    let ec = wide_mul_up(
        factor,
        wide_add_up(
            wide_add_up(wide_mul_up(mx, ey), wide_mul_up(my, ex)),
            wide_mul_up(ex, ey),
        ),
    );
    let mut v_lo = variance.clone();
    v_lo.add(-ev);
    v_lo.ensure_nonoverlapping();
    if !v_lo.is_positive() {
        return None;
    }
    let mut v_hi = variance.clone();
    v_hi.add(ev);
    v_hi.ensure_nonoverlapping();
    let mut c_lo = cross.clone();
    c_lo.add(-ec);
    c_lo.ensure_nonoverlapping();
    let mut c_hi = cross.clone();
    c_hi.add(ec);
    c_hi.ensure_nonoverlapping();
    let (q_lo, q_hi) = if !c_lo.is_negative() {
        (
            c_lo.divided_by_exact_ref(&v_hi)?,
            c_hi.divided_by_exact_ref(&v_lo)?,
        )
    } else if !c_hi.is_positive() {
        (
            c_lo.divided_by_exact_ref(&v_lo)?,
            c_hi.divided_by_exact_ref(&v_hi)?,
        )
    } else {
        return None;
    };
    (q_lo.to_bits() == q_hi.to_bits()).then_some(q_lo)
}

/// Three quotient words plus a rigorous upper bound `|r3| · 2^power >= |num/den - sum(words)|`.
#[cold]
fn div_words_bounded(num: Wide, den: Wide) -> ([Wide; 3], Wide) {
    let (ns, np) = num.parts();
    let (ds, dp) = den.parts();
    let power = np - dp;
    let high = ns / ds;
    let r1 = (-high).mul_add(ds, ns);
    let mid = r1 / ds;
    let r2 = (-mid).mul_add(ds, r1);
    let low = r2 / ds;
    let r3 = (-low).mul_add(ds, r2);
    let bound = Wide::new(r3.abs(), power);
    (
        [
            Wide::new(high, power),
            Wide::new(mid, power),
            Wide::new(low, power),
        ],
        bound,
    )
}

/// Rigorous upper bound on `a + b` for non-negative finite `Wide` values.
fn wide_add_up(mut a: Wide, mut b: Wide) -> Wide {
    if a.is_zero() {
        return b;
    }
    if b.is_zero() {
        return a;
    }
    if a.parts().1 < b.parts().1 {
        std::mem::swap(&mut a, &mut b);
    }
    let (asig, apow) = a.parts();
    let (bsig, bpow) = b.parts();
    let diff = apow - bpow;
    let sum = if diff > 54 {
        asig.next_up()
    } else {
        (asig + shift(bsig, -(diff as i32))).next_up()
    };
    Wide::new(sum, apow)
}

/// Rigorous upper bound on `a * b` for non-negative finite `Wide` values.
fn wide_mul_up(a: Wide, b: Wide) -> Wide {
    if a.is_zero() || b.is_zero() {
        return Wide::of(0.0);
    }
    let (asig, apow) = a.parts();
    let (bsig, bpow) = b.parts();
    Wide::new((asig * bsig).next_up(), apow + bpow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_out_of_range_quotients_cancel_exactly_to_zero() {
        let big = 2.0_f64.powi(600);
        let tiny = 2.0_f64.powi(-600);
        let mut sum = QuotientSum::default();
        for k in [3.0, 6.0, -2.0] {
            sum.add_weighted_ratio(Wide::of(big), Wide::of(k * tiny), Wide::of(1.0));
        }
        assert_eq!(sum.divided_by(Wide::of(1.0)).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn quotient_sum_covers_tier1_tier2_specials_and_signed_or_zero_divisors() {
        let big = 2.0_f64.powi(600);
        let tiny = 2.0_f64.powi(-600);

        let mut exact = QuotientSum::default();
        exact.add_wide(Wide::of(0.0));
        exact.add_wide(Wide::of(6.0));
        exact.add_product(Wide::of(0.0), Wide::of(2.0));
        exact.add_product(Wide::of(3.0), Wide::of(2.0));
        assert_eq!(exact.clone().divided_by(Wide::of(3.0)), 4.0);
        assert_eq!(exact.divided_by(Wide::of(-3.0)), -4.0);

        let mut bounded = QuotientSum::default();
        bounded.add_weighted_ratio(Wide::of(0.0), Wide::of(3.0), Wide::of(1.0));
        bounded.add_weighted_ratio(Wide::of(1.0), Wide::of(3.0), Wide::of(0.0));
        bounded.add_weighted_sum_ratio(WideSum::of(1.0), WideSum::of(3.0), Wide::of(1.0));
        assert_eq!(bounded.divided_by(Wide::of(1.0)), 1.0 / 3.0);

        let mut multi = QuotientSum::default();
        multi.add_wide(Wide::of(5.0));
        multi.add_product(Wide::of(2.0), Wide::of(-2.5));
        multi.add_weighted_ratio(Wide::of(big), Wide::of(3.0 * tiny), Wide::of(1.0));
        multi.add_weighted_ratio(Wide::of(big), Wide::of(-6.0 * tiny), Wide::of(-1.0));
        let mut num_ws = WideSum::default();
        num_ws.add(Wide::of(big));
        num_ws.add(Wide::of(1.0));
        let mut den_ws = WideSum::default();
        den_ws.add(Wide::of(-2.0 * tiny));
        multi.add_weighted_sum_ratio(num_ws, den_ws, Wide::of(1.0));
        multi.add_weighted_sum_ratio(WideSum::default(), WideSum::of(1.0), Wide::of(1.0));
        assert_eq!(multi.divided_by(Wide::of(1.0)), -2.0_f64.powi(599));

        let mut pos_ws = WideSum::default();
        pos_ws.add(Wide::of(big));
        pos_ws.add(Wide::of(1.0));
        let mut neg_ws = WideSum::default();
        neg_ws.add(Wide::of(-big));
        neg_ws.add(Wide::of(-1.0));
        assert_eq!(QuotientSum::ratio_of_sums(pos_ws.clone(), neg_ws.clone()), -1.0);
        assert!(QuotientSum::ratio_of_sums(WideSum::default(), WideSum::default()).is_nan());
        assert_eq!(QuotientSum::ratio_of_sums(WideSum::of(1.0), WideSum::default()), f64::INFINITY);

        let mut t1_pos = QuotientSum::default();
        t1_pos.add_wide(Wide::of(1.0));
        assert_eq!(t1_pos.divided_by_sum(WideSum::default()), f64::INFINITY);
        let mut t1_neg = QuotientSum::default();
        t1_neg.add_wide(Wide::of(-1.0));
        assert_eq!(t1_neg.divided_by_sum(WideSum::default()), f64::NEG_INFINITY);
        assert!(QuotientSum::default().divided_by_sum(WideSum::default()).is_nan());

        let zero_cancel = |extra: f64| {
            let mut s = QuotientSum::default();
            for k in [3.0, 6.0, -2.0] {
                s.add_weighted_ratio(Wide::of(big), Wide::of(k * tiny), Wide::of(1.0));
            }
            s.add_wide(Wide::of(extra));
            s.divided_by_sum(WideSum::default())
        };
        assert!(zero_cancel(0.0).is_nan());
        assert_eq!(zero_cancel(1.0), f64::INFINITY);
        assert_eq!(zero_cancel(-1.0), f64::NEG_INFINITY);
        let mut exact_zero_div = QuotientSum::default();
        exact_zero_div.add_weighted_sum_ratio(pos_ws, WideSum::of(1.0), Wide::of(1.0));
        assert_eq!(exact_zero_div.divided_by_sum(WideSum::default()), f64::INFINITY);

        let mut s_inf = QuotientSum::default();
        s_inf.add_wide(Wide::of(f64::INFINITY));
        assert_eq!(s_inf.clone().divided_by(Wide::of(-2.0)), f64::NEG_INFINITY);
        assert_eq!(s_inf.divided_by_sum(WideSum::default()), f64::INFINITY);

        let mut s_prod = QuotientSum::default();
        s_prod.add_product(Wide::of(f64::INFINITY), Wide::of(-1.0));
        assert_eq!(s_prod.divided_by(Wide::of(1.0)), f64::NEG_INFINITY);

        let mut s_ratio = QuotientSum::default();
        s_ratio.add_weighted_ratio(Wide::of(1.0), Wide::of(0.0), Wide::of(1.0));
        assert_eq!(s_ratio.divided_by(Wide::of(1.0)), f64::INFINITY);

        let mut s_sum_ratio = QuotientSum::default();
        s_sum_ratio.add_weighted_sum_ratio(WideSum::of(1.0), WideSum::default(), Wide::of(1.0));
        assert_eq!(s_sum_ratio.divided_by(Wide::of(1.0)), f64::INFINITY);
    }

    #[test]
    fn centered_quotient_ratio_covers_tier1_and_tier2_paths() {
        let big = 2.0_f64.powi(600);
        let tiny = 2.0_f64.powi(-600);

        let pos = [
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0),
             Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0)),
        ];
        assert_eq!(centered_quotient_ratio(pos.into_iter()), 1.0);
        let neg = [
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0),
             Quotient::ratio_offset(Wide::of(-big), Wide::of(3.0 * tiny), 1.0)),
        ];
        assert_eq!(centered_quotient_ratio(neg.into_iter()), -1.0);

        let flat = [
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0), Quotient::of(1.0)),
            (Quotient::ratio_offset(Wide::of(2.0 * big), Wide::of(6.0 * tiny), -1.0), Quotient::of(2.0)),
        ];
        assert_eq!(centered_quotient_ratio(flat.into_iter()), 0.0);

        let zero_y = [
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), 0.0), Quotient::of(0.0)),
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), 1.0), Quotient::of(0.0)),
        ];
        assert_eq!(centered_quotient_ratio(zero_y.into_iter()), 0.0);

        let cancel = [
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(6.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(-2.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
        ];
        assert_eq!(centered_quotient_ratio(cancel.into_iter()), 0.0);

        let huge = Wide::new(1.0, 200);
        let small = Wide::new(1.0, 100);
        assert_eq!(wide_add_up(small, huge).parts(), (1.0_f64.next_up(), 200));

        let stream = [
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(6.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(-2.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::of(2.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::of(2.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::of(2.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
        ];
        let w = 6usize;
        let mut sliding = CenteredQuotientSums::default();
        for &(qx, qy) in &stream[..w] {
            sliding.add(qx, qy);
        }
        sliding.compress();
        assert_eq!(sliding.try_ratio(w), None);
        assert_eq!(CenteredQuotientSums::exact_ratio(stream[..w].iter().copied()).to_bits(), 0.0_f64.to_bits());
        for i in w..stream.len() {
            sliding.add(stream[i].0, stream[i].1);
            sliding.sub(stream[i - w].0, stream[i - w].1);
            let win = &stream[i + 1 - w..=i];
            let got = sliding.try_ratio(w).unwrap_or_else(|| CenteredQuotientSums::exact_ratio(win.iter().copied()));
            let want = centered_quotient_ratio(win.iter().copied());
            assert_eq!(got.to_bits(), want.to_bits(), "slide step {i}");
        }
        assert_eq!(sliding.try_ratio(w), Some(2.0));
    }
}
