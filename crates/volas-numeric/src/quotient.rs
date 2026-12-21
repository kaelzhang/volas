//! Exact sums and centred moments of quotients of finite binary values.
//!
//! Recovery paths first accumulate a three-word quotient expansion alongside a
//! rigorous upper bound on the remaining division error. Whenever both endpoints
//! of the resulting error interval round to the same `f64` bit pattern (under
//! monotone round-to-nearest-even), that value is proven exact and returned
//! without arbitrary-precision work. Whenever cancellation or a near-tie leaves
//! the rounding undetermined, the exact rational value is computed from the
//! original finite binary inputs and rounded once to `f64`.

pub mod fixed;
pub(crate) mod limbs;
pub use limbs::interpolate_linear_gap;
pub(crate) use limbs::{
    limb_comoment, limb_product, limb_ratio, LimbRational, LimbTotals, RollingLimbRationals,
};

use crate::ieee::shift;
use crate::wide::{FixedWide, Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted, SpillVec};
use limbs::{centered_ratio_limbs, sum_limb_ratios, Dyadic, LimbRatio};
use std::cmp::Ordering;

/// Exponent of a positive integer ratio with the binary scale applied.
fn binary_exponent(num: &[u64], den: &[u64], binary_units: i64) -> i64 {
    let diff = limbs::bits(num) as i64 - limbs::bits(den) as i64;
    let below = if diff >= 0 {
        limbs::cmp_shifted(num, den, diff as usize).is_lt()
    } else {
        limbs::cmp_shifted(den, num, (-diff) as usize).is_gt()
    };
    binary_units.saturating_add(diff - i64::from(below))
}

/// Increase an integer significand when its exact tail crosses the midpoint.
pub(crate) fn round_significand(value: u64, remainder_vs_half: Ordering) -> u64 {
    value + u64::from(remainder_vs_half.is_gt() || (remainder_vs_half.is_eq() && value & 1 != 0))
}

/// Pack a rounded significand, including a carry into the next binade.
pub(crate) fn pack_binary64(sign: u64, exponent: i64, significand: u64) -> f64 {
    let binade = (exponent + 1022).max(0) as u64;
    f64::from_bits(sign | ((binade << 52) + significand))
}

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

    pub(crate) fn try_to_limb_ratio<'a>(self, budget: &'a SpillBudget) -> Result<LimbRatio<'a>, SpillExhausted> {
        if !self.is_ratio {
            return LimbRatio::integer(Dyadic::wide(budget, self.num)?, budget);
        }
        let ratio = LimbRatio::ratio(Dyadic::wide(budget, self.num)?, Dyadic::wide(budget, self.den)?);
        if self.offset == 0.0 {
            return Ok(ratio);
        }
        let offset = LimbRatio::integer(Dyadic::wide(budget, Wide::of(self.offset))?, budget)?;
        ratio.add(offset, budget)
    }
}

#[derive(Debug)]
enum ExactTerm<'a> {
    Wide(Wide),
    Product(Wide, Wide),
    WeightedRatio { num: Wide, den: Wide, weight: Wide },
    WeightedSumRatio { parts: Box<(WideExpansion<'a>, WideExpansion<'a>)>, weight: Wide },
}

impl ExactTerm<'_> {
    fn try_limb_ratio<'a>(&self, budget: &'a SpillBudget) -> Result<LimbRatio<'a>, SpillExhausted> {
        let wide = |value| Dyadic::wide(budget, value);
        match self {
            Self::Wide(value) => LimbRatio::integer(wide(*value)?, budget),
            Self::Product(a, b) => LimbRatio::integer(wide(*a)?.mul(&wide(*b)?, budget)?, budget),
            Self::WeightedRatio { num, den, weight } => Ok(LimbRatio::ratio(wide(*num)?.mul(&wide(*weight)?, budget)?, wide(*den)?)),
            Self::WeightedSumRatio { parts, weight } => Ok(LimbRatio::ratio(
                Dyadic::sum(budget, &parts.0)?.mul(&wide(*weight)?, budget)?,
                Dyadic::sum(budget, &parts.1)?,
            )),
        }
    }
}

/// Exact accumulator for weighted sums of finite binary values and quotients.
#[derive(Debug, Default)]
pub struct QuotientSum<'a> {
    special: f64,
    terms: Option<SpillVec<'a, ExactTerm<'a>>>,
    boxes: Option<crate::partials::Charge<'a>>,
}

impl<'a> QuotientSum<'a> {
    /// Exact byte size of one stored term.
    pub fn term_bytes() -> usize {
        std::mem::size_of::<ExactTerm<'_>>()
    }

    pub(crate) fn special(&self) -> Option<f64> {
        (self.special != 0.0).then_some(self.special)
    }

    fn terms(&self) -> &[ExactTerm<'a>] {
        self.terms.as_deref().unwrap_or_default()
    }

    fn projection_charge<'b>(&self, budget: &'b SpillBudget) -> Result<crate::partials::Charge<'b>, SpillExhausted> {
        let bytes = self.terms.as_ref().filter(|terms| !terms.belongs_to(budget)).map_or(0, |terms| {
            limbs::storage::<ExactTerm<'_>>(terms.capacity())
                + terms.iter().map(|term| match term {
                    ExactTerm::WeightedSumRatio { parts, .. } => parts.0.charged_bytes() + parts.1.charged_bytes(),
                    _ => 0,
                }).sum::<u128>()
                + self.boxes.as_ref().map_or(0, crate::partials::Charge::bytes)
        });
        budget.hold(bytes)
    }

    pub(crate) fn try_into_limb_rational<'b>(
        self,
        budget: &'b SpillBudget,
    ) -> Result<crate::partials::Charged<'b, LimbRational>, SpillExhausted> {
        debug_assert_eq!(self.special, 0.0);
        let _terms = self.projection_charge(budget)?;
        let mut result = LimbRatio::integer(Dyadic::wide(budget, Wide::of(0.0))?, budget)?;
        for term in self.terms() {
            result = result.add(term.try_limb_ratio(budget)?, budget)?;
        }
        Ok(result.into_owned_charged(budget))
    }

    /// Round terms built by the fallible quotient path to a single float.
    #[doc(hidden)]
    pub fn try_total_in(self, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        if self.special != 0.0 || self.terms().is_empty() {
            return Ok(self.special);
        }
        match self.terms() {
            [ExactTerm::WeightedRatio { num, den, weight }] => {
                Self::try_project_weighted_ratio(
                    FixedWide::<1>::from_wide(*num).as_expansion(),
                    FixedWide::<1>::from_wide(*den).as_expansion(),
                    *weight,
                    budget,
                )
            }
            [ExactTerm::WeightedSumRatio { parts, weight }]
                if 2 * parts.0.word_count() + 4 * parts.1.word_count() <= WideExpansion::INLINE_WORDS =>
            {
                let _terms = self.projection_charge(budget)?;
                Self::try_project_weighted_ratio(&parts.0, &parts.1, *weight, budget)
            }
            _ => {
                let rational = self.try_into_limb_rational(budget)?;
                rational.as_ref().try_round(budget)
            }
        }
    }

    /// Round a single weighted exact ratio. Small input expansions need no spill.
    #[doc(hidden)]
    pub fn try_project_weighted_ratio(
        numerator: &WideExpansion<'_>, denominator: &WideExpansion<'_>,
        weight: Wide, budget: &SpillBudget,
    ) -> Result<f64, SpillExhausted> {
        if denominator.is_empty() || !numerator.is_finite() || !denominator.is_finite() || !weight.is_finite() {
            return Ok((numerator.sign_f64() / denominator.sign_f64()) * weight.parts().0);
        }
        if numerator.is_empty() || weight.is_zero() { return Ok(0.0); }
        let mut weighted = WideExpansion::with_budget(budget);
        let mut factor = WideExpansion::with_budget(budget);
        factor.try_add_bounded(weight)?;
        weighted.try_add_product(numerator, &factor, 1.0)?;
        weighted.compress();
        QuotientSum::try_ratio_of_expansions(&weighted, denominator.try_copy_in(budget)?)
    }

    fn try_push_term(
        &mut self, budget: &'a SpillBudget, boxed_bytes: u128,
        term: impl FnOnce() -> Result<ExactTerm<'a>, SpillExhausted>,
    ) -> Result<(), SpillExhausted> {
        if self.terms.as_ref().is_some_and(|terms| !terms.belongs_to(budget)) {
            return Err(SpillExhausted);
        }
        let new_box = (boxed_bytes != 0).then(|| budget.hold(boxed_bytes)).transpose()?;
        if let Some(terms) = self.terms.as_mut().filter(|terms| terms.len() < terms.capacity()) {
            terms.push_reserved(term()?);
        } else {
            let target = self.terms().len().checked_add(1).ok_or(SpillExhausted)?;
            let mut replacement = SpillVec::try_with_capacity(target, budget)?;
            let term = term()?;
            if let Some(old) = &mut self.terms {
                replacement.append_reserved(old);
            }
            replacement.push_reserved(term);
            self.terms = Some(replacement);
        }
        if let Some(new_box) = new_box {
            if let Some(boxes) = &mut self.boxes {
                boxes.absorb(new_box);
            } else {
                self.boxes = Some(new_box);
            }
        }
        Ok(())
    }

    /// Add a ratio for fallible exact quotient recovery.
    #[doc(hidden)]
    pub fn try_add_weighted_ratio_in(
        &mut self, num: Wide, den: Wide, weight: Wide, budget: &'a SpillBudget,
    ) -> Result<(), SpillExhausted> {
        if !num.is_finite() || !den.is_finite() || !weight.is_finite() || den.is_zero() {
            self.special += (num.parts().0 / den.parts().0) * weight.parts().0;
        } else if !num.is_zero() && !weight.is_zero() {
            self.try_push_term(budget, 0, || {
                Ok(ExactTerm::WeightedRatio { num, den, weight })
            })?;
        }
        Ok(())
    }

    /// Add a ratio of exact sums for fallible exact quotient recovery.
    pub fn try_add_weighted_expansion_ratio_in(
        &mut self,
        num: &crate::wide::WideExpansion<'_>,
        den: &crate::wide::WideExpansion<'_>,
        weight: Wide,
        budget: &'a SpillBudget,
    ) -> Result<(), SpillExhausted> {
        if den.is_empty() || !num.is_finite() || !den.is_finite() || !weight.is_finite() {
            self.special += (num.sign_f64() / den.sign_f64()) * weight.parts().0;
        } else if !num.is_empty() && !weight.is_zero() {
            if let ([n], [d]) = (num.words_slice(), den.words_slice()) {
                return self.try_add_weighted_ratio_in(*n, *d, weight, budget);
            }
            let extra = size_of::<(WideExpansion<'static>, WideExpansion<'static>)>() as u128;
            self.try_push_term(budget, extra, || {
                let num_sum = num.try_copy_in(budget)?;
                let den_sum = den.try_copy_in(budget)?;
                let parts = crate::partials::try_box((num_sum, den_sum))?;
                Ok(ExactTerm::WeightedSumRatio { parts, weight })
            })?;
        }
        Ok(())
    }

    /// Add a single `Wide` term (finite or IEEE non-finite) under `budget`.
    pub fn try_add_wide_in(&mut self, value: Wide, budget: &'a SpillBudget) -> Result<(), SpillExhausted> {
        if !value.is_finite() {
            self.special += value.parts().0;
        } else if !value.is_zero() {
            self.try_push_term(budget, 0, || Ok(ExactTerm::Wide(value)))?;
        }
        Ok(())
    }

    /// Add `a * b` without rounding the product under `budget`.
    #[cold]
    pub fn try_add_product_in(&mut self, a: Wide, b: Wide, budget: &'a SpillBudget) -> Result<(), SpillExhausted> {
        if !a.is_finite() || !b.is_finite() {
            self.special += a.parts().0 * b.parts().0;
        } else if !a.is_zero() && !b.is_zero() {
            self.try_push_term(budget, 0, || Ok(ExactTerm::Product(a, b)))?;
        }
        Ok(())
    }

    /// Exact ratio `num / den` of two finite `WideSum`s, preserving IEEE zero-denominator
    /// and signed-denominator semantics.
    #[cold]
    #[inline(never)]
    pub fn try_ratio_of_expansions(
        num: &crate::wide::WideExpansion<'a>,
        mut den: crate::wide::WideExpansion<'a>,
    ) -> Result<f64, SpillExhausted> {
        if den.is_empty() || !num.is_finite() || !den.is_finite() {
            return Ok(num.sign_f64() / den.sign_f64());
        }
        let neg = den.is_negative();
        if neg {
            den.negate_in_place();
        }
        let q = num.try_divided_by_exact_ref(&den)?.unwrap_or(f64::NAN);
        Ok(if neg { -q } else { q })
    }

    /// Divide the accumulated sum by a finite `Wide` divisor and round once to `f64`,
    /// bounded by `budget`.
    #[cold]
    #[inline(never)]
    pub fn divided_by(&self, divisor: Wide, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        self.divided_by_sum(WideExpansion::from_wide_in(divisor, budget), budget)
    }

    /// Divide the accumulated sum by a finite `WideExpansion` divisor and round once to `f64`.
    #[cold]
    #[inline(never)]
    pub(crate) fn divided_by_sum(
        &self, mut divisor: WideExpansion<'_>, budget: &SpillBudget,
    ) -> Result<f64, SpillExhausted> {
        if self.special != 0.0 {
            return Ok(self.special / divisor.sign_f64());
        }
        let _terms = self.projection_charge(budget)?;
        if divisor.is_empty() || !divisor.is_finite() {
            return Ok(self.try_exact_sign(budget)? / divisor.sign_f64());
        }
        let neg_div = divisor.is_negative();
        if neg_div {
            divisor.negate_in_place();
        }
        let mut ratios = SpillVec::try_with_capacity(self.terms().len(), budget)?;
        for term in self.terms() {
            ratios.push_reserved(term.try_limb_ratio(budget)?);
        }
        let total = sum_limb_ratios(&ratios, budget)?;
        drop(ratios);
        let q = total.try_divided_by_sum(&divisor, budget)?;
        Ok(if neg_div { -q } else { q })
    }

    fn try_exact_sign(&self, budget: &SpillBudget) -> Result<f64, SpillExhausted> {
        let mut ratios = SpillVec::try_with_capacity(self.terms().len(), budget)?;
        for term in self.terms() {
            ratios.push_reserved(term.try_limb_ratio(budget)?);
        }
        let total = sum_limb_ratios(&ratios, budget)?;
        Ok(total.sign_f64())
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
#[derive(Debug)]
pub(crate) struct CenteredQuotientSums<'a> {
    sx: WideExpansion<'a>,
    sy: WideExpansion<'a>,
    sxx: WideExpansion<'a>,
    sxy: WideExpansion<'a>,
    mx: WideExpansion<'a>,
    my: WideExpansion<'a>,
    ex: WideExpansion<'a>,
    ey: WideExpansion<'a>,
}

impl<'a> CenteredQuotientSums<'a> {
    pub fn with_budget(budget: &'a SpillBudget) -> Self {
        let empty = || WideExpansion::with_budget(budget);
        Self {
            sx: empty(),
            sy: empty(),
            sxx: empty(),
            sxy: empty(),
            mx: empty(),
            my: empty(),
            ex: empty(),
            ey: empty(),
        }
    }

    pub(crate) fn try_clone(&self) -> Result<Self, SpillExhausted> {
        Ok(Self {
            sx: self.sx.try_clone()?,
            sy: self.sy.try_clone()?,
            sxx: self.sxx.try_clone()?,
            sxy: self.sxy.try_clone()?,
            mx: self.mx.try_clone()?,
            my: self.my.try_clone()?,
            ex: self.ex.try_clone()?,
            ey: self.ey.try_clone()?,
        })
    }

    /// Add `(x, y)` to the window.
    pub fn try_add(&mut self, x: Quotient, y: Quotient) -> Result<(), SpillExhausted> {
        self.try_update(x, y, 1.0)
    }

    /// Remove a previously added `(x, y)` from the window.
    #[cfg(test)]
    pub fn try_sub(&mut self, x: Quotient, y: Quotient) -> Result<(), SpillExhausted> {
        self.try_update(x, y, -1.0)
    }

    fn try_update(&mut self, x: Quotient, y: Quotient, sign: f64) -> Result<(), SpillExhausted> {
        let mut candidate = self.try_clone()?;
        candidate.stage_terms(x, y, sign)?;
        *self = candidate;
        Ok(())
    }

    // Used only on a candidate whose owning transaction can discard it.
    #[cold]
    pub(crate) fn stage_terms(&mut self, x: Quotient, y: Quotient, sign: f64) -> Result<(), SpillExhausted> {
        let signed = |w: Wide| Wide::new(w.parts().0 * sign, w.parts().1);
        let (xw, xe, xa) = x.expand();
        let (yw, ye, ya) = y.expand();
        for w in xw {
            if !w.is_zero() {
                self.sx.try_add_bounded(signed(w))?;
            }
        }
        for w in yw {
            if !w.is_zero() {
                self.sy.try_add_bounded(signed(w))?;
            }
        }
        for l in xw {
            if l.is_zero() {
                continue;
            }
            let sl = signed(l);
            for r in xw {
                if !r.is_zero() {
                    self.sxx.try_add_float_product_bounded(sl, r)?;
                }
            }
            for r in yw {
                if !r.is_zero() {
                    self.sxy.try_add_float_product_bounded(sl, r)?;
                }
            }
        }
        if !xa.is_zero() {
            self.mx.try_add_bounded(signed(xa))?;
        }
        if !ya.is_zero() {
            self.my.try_add_bounded(signed(ya))?;
        }
        if !xe.is_zero() {
            self.ex.try_add_bounded(signed(xe))?;
        }
        if !ye.is_zero() {
            self.ey.try_add_bounded(signed(ye))?;
        }
        Ok(())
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
    pub fn try_ratio(&mut self, count: usize) -> Result<Option<f64>, SpillExhausted> {
        let ex = self.ex.upper_bound_wide();
        let ey = self.ey.upper_bound_wide();
        let pf = count as f64;
        self.sx.ensure_nonoverlapping();
        self.sy.ensure_nonoverlapping();
        self.sxx.ensure_nonoverlapping();
        self.sxy.ensure_nonoverlapping();
        let variance = self.sxx.try_comoment_numerator(&self.sx, &self.sx, pf)?;
        let cross = self.sxy.try_comoment_numerator(&self.sx, &self.sy, pf)?;
        if ex.is_zero() && ey.is_zero() {
            return Ok(Some(cross.try_divided_by_exact_ref(&variance)?.unwrap_or(0.0),
            ));
        }
        let mx = self.mx.upper_bound_wide();
        let my = self.my.upper_bound_wide();
        try_beta_tier1(&variance, &cross, count, mx, my, ex, ey)
    }

    /// Exact rational fallback for windows where [`Self::try_ratio`] returned `None`.
    #[cold]
    #[inline(never)]
    pub(crate) fn exact_ratio(
        pairs: impl Iterator<Item = (Quotient, Quotient)>,
        budget: &SpillBudget,
    ) -> Result<f64, SpillExhausted> {
        let hint = pairs.size_hint().0;
        let mut xs_exact = SpillVec::try_with_capacity(hint, budget)?;
        let mut ys_exact = SpillVec::try_with_capacity(hint, budget)?;
        for (qx, qy) in pairs {
            xs_exact.try_push(qx.try_to_limb_ratio(budget)?)?;
            ys_exact.try_push(qy.try_to_limb_ratio(budget)?)?;
        }
        centered_ratio_limbs(&xs_exact, &ys_exact, budget)
    }
}

/// Exact slope `(p·Σ(x_i·y_i) − Σx_i·Σy_i) / (p·Σ(x_i²) − (Σx_i)²)` for finite binary
/// values or quotients, rounded once to `f64` (`0.0` when exact variance is zero),
/// bounded by `budget`.
#[cold]
#[inline(never)]
pub fn centered_quotient_ratio(
    pairs: impl Iterator<Item = (Quotient, Quotient)>,
    budget: &SpillBudget,
) -> Result<f64, SpillExhausted> {
    let mut collected = SpillVec::try_with_capacity(pairs.size_hint().0, budget)?;
    for pair in pairs {
        collected.try_push(pair)?;
    }
    let mut sums = CenteredQuotientSums::with_budget(budget);
    for &(qx, qy) in &*collected {
        sums.try_add(qx, qy)?;
    }
    match sums.try_ratio(collected.len())? {
        Some(value) => Ok(value),
        None => {
            drop(sums);
            CenteredQuotientSums::exact_ratio(collected.iter().copied(), budget)
        }
    }
}

#[cold]
fn try_beta_tier1(
    variance: &WideExpansion<'_>,
    cross: &WideExpansion<'_>,
    p: usize,
    mx: Wide,
    my: Wide,
    ex: Wide,
    ey: Wide,
) -> Result<Option<f64>, SpillExhausted> {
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
    let mut v_lo = variance.try_clone()?;
    v_lo.try_add(-ev)?;
    v_lo.ensure_nonoverlapping();
    if !v_lo.is_positive() {
        return Ok(None);
    }
    let mut v_hi = variance.try_clone()?;
    v_hi.try_add(ev)?;
    v_hi.ensure_nonoverlapping();
    let mut c_lo = cross.try_clone()?;
    c_lo.try_add(-ec)?;
    c_lo.ensure_nonoverlapping();
    let mut c_hi = cross.try_clone()?;
    c_hi.try_add(ec)?;
    c_hi.ensure_nonoverlapping();
    let (q_lo, q_hi) = if !c_lo.is_negative() {
        let (Some(lo), Some(hi)) = (
            c_lo.try_divided_by_exact_ref(&v_hi)?,
            c_hi.try_divided_by_exact_ref(&v_lo)?,
        ) else {
            return Ok(None);
        };
        (lo, hi)
    } else if !c_hi.is_positive() {
        let (Some(lo), Some(hi)) = (
            c_lo.try_divided_by_exact_ref(&v_lo)?,
            c_hi.try_divided_by_exact_ref(&v_hi)?,
        ) else {
            return Ok(None);
        };
        (lo, hi)
    } else {
        return Ok(None);
    };
    Ok((q_lo.to_bits() == q_hi.to_bits()).then_some(q_lo))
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
        let budget = SpillBudget::new(1 << 20);
        let mut sum = QuotientSum::default();
        for k in [3.0, 6.0, -2.0] {
            sum.try_add_weighted_ratio_in(Wide::of(big), Wide::of(k * tiny), Wide::of(1.0), &budget).unwrap();
        }
        assert_eq!(sum.divided_by(Wide::of(1.0), &budget).unwrap().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn quotient_sum_preserves_signs_for_special_terms_and_zero_divisors() {
        let big = 2.0_f64.powi(600);
        let tiny = 2.0_f64.powi(-600);
        let budget = SpillBudget::new(1 << 20);

        let mut exact = QuotientSum::default();
        exact.try_add_wide_in(Wide::of(0.0), &budget).unwrap();
        exact.try_add_wide_in(Wide::of(6.0), &budget).unwrap();
        exact.try_add_product_in(Wide::of(0.0), Wide::of(2.0), &budget).unwrap();
        exact.try_add_product_in(Wide::of(3.0), Wide::of(2.0), &budget).unwrap();
        assert_eq!(exact.divided_by(Wide::of(3.0), &budget).unwrap(), 4.0);
        assert_eq!(exact.divided_by(Wide::of(-3.0), &budget).unwrap(), -4.0);

        let mut bounded = QuotientSum::default();
        bounded.try_add_weighted_ratio_in(Wide::of(0.0), Wide::of(3.0), Wide::of(1.0), &budget).unwrap();
        bounded.try_add_weighted_ratio_in(Wide::of(1.0), Wide::of(3.0), Wide::of(0.0), &budget).unwrap();
        bounded.try_add_weighted_expansion_ratio_in(FixedWide::<1>::of(1.0).as_expansion(), FixedWide::<1>::of(3.0).as_expansion(), Wide::of(1.0), &budget).unwrap();
        assert_eq!(bounded.divided_by(Wide::of(1.0), &budget).unwrap(), 1.0 / 3.0);

        let mut multi = QuotientSum::default();
        multi.try_add_wide_in(Wide::of(5.0), &budget).unwrap();
        multi.try_add_product_in(Wide::of(2.0), Wide::of(-2.5), &budget).unwrap();
        multi.try_add_weighted_ratio_in(Wide::of(big), Wide::of(3.0 * tiny), Wide::of(1.0), &budget).unwrap();
        multi.try_add_weighted_ratio_in(Wide::of(big), Wide::of(-6.0 * tiny), Wide::of(-1.0), &budget).unwrap();
        let num_ws = FixedWide::<2>::from_f64_terms([big, 1.0]);
        let den_ws = FixedWide::<1>::of(-2.0 * tiny);
        multi.try_add_weighted_expansion_ratio_in(num_ws.as_expansion(), den_ws.as_expansion(), Wide::of(1.0), &budget).unwrap();
        multi.try_add_weighted_expansion_ratio_in(FixedWide::<0>::default().as_expansion(), FixedWide::<1>::of(1.0).as_expansion(), Wide::of(1.0), &budget).unwrap();
        assert_eq!(multi.divided_by(Wide::of(1.0), &budget).unwrap(), -2.0_f64.powi(599));

        let pos_ws = FixedWide::<2>::from_f64_terms([big, 1.0]);
        let neg_ws = FixedWide::<2>::from_f64_terms([-big, -1.0]);
        assert_eq!(QuotientSum::try_ratio_of_expansions(pos_ws.as_expansion(), neg_ws.clone().into_expansion()).unwrap(), -1.0);
        assert!(QuotientSum::try_ratio_of_expansions(FixedWide::<0>::default().as_expansion(), FixedWide::<0>::default().into_expansion()).unwrap().is_nan());
        assert_eq!(QuotientSum::try_ratio_of_expansions(FixedWide::<1>::of(1.0).as_expansion(), FixedWide::<0>::default().into_expansion()).unwrap(), f64::INFINITY);

        let mut t1_pos = QuotientSum::default();
        t1_pos.try_add_wide_in(Wide::of(1.0), &budget).unwrap();
        assert_eq!(t1_pos.divided_by_sum(FixedWide::<0>::default().into_expansion(), &budget).unwrap(), f64::INFINITY);
        let mut t1_neg = QuotientSum::default();
        t1_neg.try_add_wide_in(Wide::of(-1.0), &budget).unwrap();
        assert_eq!(t1_neg.divided_by_sum(FixedWide::<0>::default().into_expansion(), &budget).unwrap(), f64::NEG_INFINITY);
        assert!(QuotientSum::default().divided_by_sum(FixedWide::<0>::default().into_expansion(), &budget).unwrap().is_nan());

        let zero_cancel = |extra: f64| {
            let mut s = QuotientSum::default();
            for k in [3.0, 6.0, -2.0] {
                s.try_add_weighted_ratio_in(Wide::of(big), Wide::of(k * tiny), Wide::of(1.0), &budget).unwrap();
            }
            s.try_add_wide_in(Wide::of(extra), &budget).unwrap();
            s.divided_by_sum(FixedWide::<0>::default().into_expansion(), &budget).unwrap()
        };
        assert!(zero_cancel(0.0).is_nan());
        assert_eq!(zero_cancel(1.0), f64::INFINITY);
        assert_eq!(zero_cancel(-1.0), f64::NEG_INFINITY);
        let mut exact_zero_div = QuotientSum::default();
        exact_zero_div.try_add_weighted_expansion_ratio_in(pos_ws.as_expansion(), FixedWide::<1>::of(1.0).as_expansion(), Wide::of(1.0), &budget).unwrap();
        assert_eq!(exact_zero_div.divided_by_sum(FixedWide::<0>::default().into_expansion(), &budget).unwrap(), f64::INFINITY);

        let mut s_inf = QuotientSum::default();
        s_inf.try_add_wide_in(Wide::of(f64::INFINITY), &budget).unwrap();
        assert_eq!(s_inf.divided_by(Wide::of(-2.0), &budget).unwrap(), f64::NEG_INFINITY);
        assert_eq!(s_inf.divided_by_sum(FixedWide::<0>::default().into_expansion(), &budget).unwrap(), f64::INFINITY);

        let mut s_prod = QuotientSum::default();
        s_prod.try_add_product_in(Wide::of(f64::INFINITY), Wide::of(-1.0), &budget).unwrap();
        assert_eq!(s_prod.divided_by(Wide::of(1.0), &budget).unwrap(), f64::NEG_INFINITY);

        let mut s_ratio = QuotientSum::default();
        s_ratio.try_add_weighted_ratio_in(Wide::of(1.0), Wide::of(0.0), Wide::of(1.0), &budget).unwrap();
        assert_eq!(s_ratio.divided_by(Wide::of(1.0), &budget).unwrap(), f64::INFINITY);

        let mut s_sum_ratio = QuotientSum::default();
        s_sum_ratio.try_add_weighted_expansion_ratio_in(FixedWide::<1>::of(1.0).as_expansion(), FixedWide::<0>::default().as_expansion(), Wide::of(1.0), &budget).unwrap();
        assert_eq!(s_sum_ratio.divided_by(Wide::of(1.0), &budget).unwrap(), f64::INFINITY);
    }

    #[test]
    fn centered_quotient_ratio_preserves_cancellation_and_extreme_terms() {
        let spill = SpillBudget::new(1 << 20);
        let big = 2.0_f64.powi(600);
        let tiny = 2.0_f64.powi(-600);

        let pos = [
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0),
             Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0)),
        ];
        assert_eq!(centered_quotient_ratio(pos.into_iter(), &spill).unwrap(), 1.0);
        let neg = [
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0),
             Quotient::ratio_offset(Wide::of(-big), Wide::of(3.0 * tiny), 1.0)),
        ];
        assert_eq!(centered_quotient_ratio(neg.into_iter(), &spill).unwrap(), -1.0);

        let flat = [
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), -1.0), Quotient::of(1.0)),
            (Quotient::ratio_offset(Wide::of(2.0 * big), Wide::of(6.0 * tiny), -1.0), Quotient::of(2.0)),
        ];
        assert_eq!(centered_quotient_ratio(flat.into_iter(), &spill).unwrap(), 0.0);

        let zero_y = [
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), 0.0), Quotient::of(0.0)),
            (Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), 1.0), Quotient::of(0.0)),
        ];
        assert_eq!(centered_quotient_ratio(zero_y.into_iter(), &spill).unwrap(), 0.0);

        let cancel = [
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(3.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(6.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
            (Quotient::of(1.0), Quotient::ratio_offset(Wide::of(big), Wide::of(-2.0 * tiny), 0.0)),
            (Quotient::of(0.0), Quotient::of(0.0)),
        ];
        assert_eq!(centered_quotient_ratio(cancel.into_iter(), &spill).unwrap(), 0.0);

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
        let mut sliding = CenteredQuotientSums::with_budget(&spill);
        for &(qx, qy) in &stream[..w] {
            sliding.try_add(qx, qy).unwrap();
        }
        sliding.compress();
        assert_eq!(sliding.try_ratio(w).unwrap(), None);
        assert_eq!(CenteredQuotientSums::exact_ratio(stream[..w].iter().copied(), &spill).unwrap().to_bits(), 0.0_f64.to_bits());
        for i in w..stream.len() {
            sliding.try_add(stream[i].0, stream[i].1).unwrap();
            sliding.try_sub(stream[i - w].0, stream[i - w].1).unwrap();
            let win = &stream[i + 1 - w..=i];
            let got = sliding.try_ratio(w).unwrap().unwrap_or_else(|| {
                CenteredQuotientSums::exact_ratio(win.iter().copied(), &spill).unwrap()
            });
            let want = centered_quotient_ratio(win.iter().copied(), &spill).unwrap();
            assert_eq!(got.to_bits(), want.to_bits(), "slide step {i}");
        }
        assert_eq!(sliding.try_ratio(w).unwrap(), Some(2.0));
    }

    #[test]
    fn quotient_sum_preserves_ieee_non_finite_semantics() {
        assert!(QuotientSum::try_ratio_of_expansions(FixedWide::<1>::of(f64::NAN).as_expansion(), FixedWide::<0>::default().into_expansion()).unwrap().is_nan());
        assert_eq!(QuotientSum::try_ratio_of_expansions(FixedWide::<1>::of(f64::INFINITY).as_expansion(), FixedWide::<0>::default().into_expansion()).unwrap(), f64::INFINITY);
        assert_eq!(QuotientSum::try_ratio_of_expansions(FixedWide::<1>::of(f64::NEG_INFINITY).as_expansion(), FixedWide::<0>::default().into_expansion()).unwrap(), f64::NEG_INFINITY);
        for num in [f64::INFINITY, f64::NEG_INFINITY] {
            for den in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(QuotientSum::try_ratio_of_expansions(FixedWide::<1>::of(num).as_expansion(), FixedWide::<1>::of(den).into_expansion()).unwrap().is_nan());
            }
        }
        assert!(QuotientSum::try_ratio_of_expansions(FixedWide::<1>::of(1.0).as_expansion(), FixedWide::<1>::of(f64::NAN).into_expansion()).unwrap().is_nan());
        assert_eq!(QuotientSum::try_ratio_of_expansions(FixedWide::<1>::of(1.0).as_expansion(), FixedWide::<1>::of(f64::INFINITY).into_expansion()).unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(QuotientSum::try_ratio_of_expansions(FixedWide::<1>::of(1.0).as_expansion(), FixedWide::<1>::of(f64::NEG_INFINITY).into_expansion()).unwrap().to_bits(), (-0.0_f64).to_bits());

        let budget = SpillBudget::new(1 << 20);
        let mut try_nan_over_zero = QuotientSum::default();
        try_nan_over_zero
            .try_add_weighted_expansion_ratio_in(FixedWide::<1>::of(f64::NAN).as_expansion(), FixedWide::<0>::default().as_expansion(), Wide::of(1.0), &budget)
            .unwrap();
        assert!(try_nan_over_zero.divided_by_sum(FixedWide::<1>::of(1.0).into_expansion(), &budget).unwrap().is_nan());

        for special in [f64::INFINITY, f64::NEG_INFINITY] {
            for divisor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut sum = QuotientSum::default();
                sum.try_add_wide_in(Wide::of(special), &budget).unwrap();
                assert!(sum.divided_by_sum(FixedWide::<1>::of(divisor).into_expansion(), &budget).unwrap().is_nan());
            }
            let mut neg_div = QuotientSum::default();
            neg_div.try_add_wide_in(Wide::of(special), &budget).unwrap();
            assert_eq!(neg_div.divided_by_sum(FixedWide::<1>::of(-2.0).into_expansion(), &budget).unwrap(), -special);
        }

        let mut finite = QuotientSum::default();
        finite.try_add_wide_in(Wide::of(3.0), &budget).unwrap();
        assert!(finite.divided_by_sum(FixedWide::<1>::of(f64::NAN).into_expansion(), &budget).unwrap().is_nan());
        assert_eq!(finite.divided_by_sum(FixedWide::<1>::of(f64::INFINITY).into_expansion(), &budget).unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(finite.divided_by_sum(FixedWide::<1>::of(f64::NEG_INFINITY).into_expansion(), &budget).unwrap().to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn centered_quotient_ratio_enforces_spill_budget() {
        let mut pairs = Vec::new();
        for i in 0..32 {
            let x = Quotient::of(2.0_f64.powi(-900 + 60 * i));
            let y = Quotient::of(1.0);
            pairs.push((x, y));
        }
        let tight = SpillBudget::new(1);
        assert_eq!(
            centered_quotient_ratio(pairs.into_iter(), &tight),
            Err(SpillExhausted),
            "centered_quotient_ratio must refuse expansion spill beyond SpillBudget"
        );
    }
}
