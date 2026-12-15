use crate::ieee::{shift_wide_exp, two_sum};
use crate::partials::{self, Partials, ordinary};
use crate::{SpillBudget, SpillExhausted};

use super::Wide;

#[cold]
pub(super) fn product_words(a: Wide, b: Wide) -> [Wide; 2] {
    let power = a.power.saturating_add(b.power);
    let hi = a.significand * b.significand;
    if !hi.is_finite() {
        return [Wide::of(hi), Wide::default()];
    }
    let lo = a.significand.mul_add(b.significand, -hi);
    [Wide::new(hi, power), Wide::new(lo, power)]
}

#[cold]
pub(crate) fn grow_product(
    terms: &mut Partials<'_, Wide>, a: Wide, b: Wide,
) -> Result<(), SpillExhausted> {
    match preview_product(terms, a, b) {
        ProductGrowth::Single(term) => grow_wide(terms, term),
        ProductGrowth::Inline(words, len) => terms.try_replace(&words[..len]),
        ProductGrowth::Two(hi, lo) => {
            terms.try_grow_to(terms.len() + 2)?;
            grow_wide(terms, hi)?;
            grow_wide(terms, lo)
        }
    }
}

#[expect(clippy::large_enum_variant, reason = "staging inline terms must not allocate before spill admission")]
enum ProductGrowth {
    Single(Wide),
    Inline([Wide; partials::INLINE + 2], usize),
    Two(Wide, Wide),
}

fn preview_product(terms: &Partials<'_, Wide>, a: Wide, b: Wide) -> ProductGrowth {
    let [hi, lo] = product_words(a, b);
    if terms.last().is_some_and(|word| !word.is_finite()) {
        return ProductGrowth::Single(hi);
    }
    if hi.is_zero() || lo.is_zero() {
        return ProductGrowth::Single(if hi.is_zero() { lo } else { hi });
    }
    let len = terms.len();
    if len + 2 > terms.capacity() && len <= partials::INLINE {
        let mut staged = [Wide::default(); partials::INLINE + 2];
        staged[..len].copy_from_slice(terms);
        let (len, tail) = grow_wide_prefix(&mut staged[..len], hi);
        staged[len] = tail;
        let len = len + usize::from(!tail.is_zero());
        let (len, tail) = grow_wide_prefix(&mut staged[..len], lo);
        staged[len] = tail;
        ProductGrowth::Inline(staged, len + usize::from(!tail.is_zero()))
    } else {
        ProductGrowth::Two(hi, lo)
    }
}

pub(super) fn product_capacity(terms: &mut Partials<'_, Wide>, a: Wide, b: Wide) -> usize {
    match preview_product(terms, a, b) {
        ProductGrowth::Single(term) => single_capacity(terms, term),
        ProductGrowth::Inline(_, len) => len,
        ProductGrowth::Two(..) => terms.len() + 2,
    }
}

pub(super) fn single_capacity(terms: &mut Partials<'_, Wide>, term: Wide) -> usize {
    if term.is_zero() || !term.is_finite() || terms.last().is_some_and(|word| !word.is_finite()) {
        return terms.len();
    }
    if terms.len() < terms.capacity() {
        return terms.len() + 1;
    }
    let (len, tail) = update_wide_prefix(terms, term, false);
    len + usize::from(!tail.is_zero())
}

pub(crate) fn grow_wide(partials: &mut Partials<'_, Wide>, term: Wide) -> Result<(), SpillExhausted> {
    if term.is_zero() {
        return Ok(());
    }
    // Error-free sums only apply to finite words. A special value absorbs the
    // finite expansion and combines with any prior special by IEEE addition.
    if let Some(&special) = partials.last().filter(|word| !word.is_finite()) {
        partials[0] = Wide::of(special.significand + term.significand);
        partials.truncate(1);
        return Ok(());
    }
    if !term.is_finite() {
        return partials.try_replace(&[term]);
    }
    if partials.len() == partials.capacity() {
        let capacity = single_capacity(partials, term);
        partials.try_grow_to(capacity)?;
    }
    let (len, tail) = grow_wide_prefix(partials, term);
    partials.truncate(len);
    if !tail.is_zero() {
        partials.push_reserved(tail);
    }
    Ok(())
}

#[inline(always)]
pub(super) fn grow_wide_prefix(partials: &mut [Wide], term: Wide) -> (usize, Wide) {
    update_wide_prefix(partials, term, true)
}

/// Return the retained prefix and tail. A full buffer previews the update
/// before reserving, so cancellation can stay inline and refusal leaves the sum intact.
#[inline(always)]
fn update_wide_prefix(partials: &mut [Wide], mut term: Wide, write: bool) -> (usize, Wide) {
    let mut len = 0;
    for i in 0..partials.len() {
        let mut below = partials[i];
        if (term.power, term.significand.abs()) < (below.power, below.significand.abs()) {
            std::mem::swap(&mut term, &mut below);
        }
        if term.power.saturating_sub(below.power) > 54 {
            if write { partials[len] = below; }
            len += 1;
            continue;
        }
        let (hi, lo) = two_sum(term.significand, below.at(term.power));
        if lo != 0.0 {
            if write { partials[len] = Wide::new(lo, term.power); }
            len += 1;
        }
        term = Wide::new(hi, term.power);
        if hi == 0.0 {
            // Leave the higher words in their order after exact cancellation.
            if write { partials.copy_within(i + 1.., len); }
            len += partials.len() - (i + 1);
            break;
        }
    }
    (len, term)
}

pub(crate) fn expansion_power(partials: &[Wide]) -> i64 {
    partials.last().map_or(0, |word| word.power)
}

pub(crate) fn try_rounded_wide_words(
    partials: &[Wide], budget: Option<&SpillBudget>,
) -> Result<Wide, SpillExhausted> {
    if partials.is_empty() {
        return Ok(Wide::of(0.0));
    }
    let power = expansion_power(partials);
    let (hi, _, _) = try_normalized_wide_words(partials, power, budget)?;
    Ok(Wide::new(hi, power))
}

fn shift_wide_exp_rounded(hi: f64, lo: f64, power: i64) -> f64 {
    if hi == 0.0 || !hi.is_finite() || lo == 0.0 {
        return shift_wide_exp(hi, power);
    }
    let biased = ((hi.to_bits() >> 52) & 0x7ff) as i64;
    if biased > 0 {
        let e = biased - 1023;
        let k = -1022 - (e + power);
        if k >= 1 {
            let is_odd = (hi.to_bits() & 1) != 0;
            if (k == 1 && is_odd) || (k >= 2 && !is_odd) {
                let adj = if lo > 0.0 { hi.next_up() } else { hi.next_down() };
                return shift_wide_exp(adj, power);
            }
        }
    }
    shift_wide_exp(hi, power)
}

pub(crate) fn try_wide_csum_words(
    partials: &[Wide], budget: Option<&SpillBudget>,
) -> Result<(f64, f64, bool), SpillExhausted> {
    if partials.is_empty() {
        return Ok((0.0, 0.0, true));
    }
    let power = expansion_power(partials);
    let (hi, lo, narrow_exact) = try_normalized_wide_words(partials, power, budget)?;
    let hi_val = shift_wide_exp_rounded(hi, lo, power);
    if !hi_val.is_finite() {
        return Ok((hi_val, 0.0, false));
    }
    let lo_val = shift_wide_exp(lo, power);
    let exact = narrow_exact
        && (hi == 0.0 || shift_wide_exp(hi_val, -power) == hi)
        && (lo == 0.0 || shift_wide_exp(lo_val, -power) == lo)
        && hi_val + lo_val == hi_val;
    Ok((hi_val, lo_val, exact))
}

pub(crate) fn normalized_wide_words(partials: &[Wide], power: i64) -> (f64, f64) {
    let (hi, lo, _) = ordinary(try_normalized_wide_words(partials, power, None));
    (hi, lo)
}

pub(crate) fn try_normalized_wide_words(
    partials: &[Wide], power: i64, budget: Option<&SpillBudget>,
) -> Result<(f64, f64, bool), SpillExhausted> {
    let split = partials.partition_point(|word| power.saturating_sub(word.power) > 1022);
    let (below, normal) = partials.split_at(split);
    // A tail below the normalized range can still break a tie. Its largest
    // word gives its sign.
    let tie = below.last().map(|word| f64::from_bits(1).copysign(word.significand));
    let terms = tie.into_iter().chain(normal.iter().map(|word| word.at(power)));
    let (hi, lo, exact) = try_normalized_words_exact(terms, budget)?;
    Ok((hi, lo, exact && below.is_empty()))
}

pub(super) fn try_normalized_words_exact(
    terms: impl Iterator<Item = f64>, budget: Option<&SpillBudget>,
) -> Result<(f64, f64, bool), SpillExhausted> {
    let mut partials = Partials::new(budget);
    let mut special = 0.0;
    for term in terms {
        if !term.is_finite() {
            special += term;
        } else {
            let grown = partials::try_add_native(&mut partials, term)?;
            debug_assert!(grown, "normalized wide words fit in f64");
        }
    }
    if special != 0.0 {
        return Ok((special, 0.0, false));
    }
    partials::try_narrow_words(&partials, budget)
}

pub(crate) fn divide_partials(
    terms: &[Wide], divisor: &[Wide], budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let Some(top) = terms.last() else { return Ok(0.0) };
    let estimate = try_quotient_estimate(terms, top.parts().1, divisor, budget)?;
    if !estimate.is_finite() {
        return Ok(estimate);
    }
    let mut residual = Partials::new(budget);
    let rounded = try_quotient_at_midpoint(terms, divisor, estimate, &mut residual)?;
    #[cfg(debug_assertions)]
    if rounded.is_finite() && rounded != estimate {
        debug_assert_eq!(try_quotient_at_midpoint(terms, divisor, rounded, &mut residual)?, rounded);
    }
    Ok(rounded)
}

#[cfg(test)]
pub(crate) fn quotient_estimate(terms: &[Wide], power: i64, divisor: &[Wide]) -> f64 {
    ordinary(try_quotient_estimate(terms, power, divisor, None))
}

#[cold]
pub(crate) fn try_quotient_estimate(
    terms: &[Wide], power: i64, divisor: &[Wide], budget: Option<&SpillBudget>,
) -> Result<f64, SpillExhausted> {
    let (hi, lo, _) = try_normalized_wide_words(terms, power, budget)?;
    let divisor_power = expansion_power(divisor);
    let (d, tail) = if let [word] = divisor {
        (word.significand, 0.0)
    } else {
        let (hi, lo, _) = try_normalized_wide_words(divisor, divisor_power, budget)?;
        (hi, lo)
    };
    let q = hi / d;
    if !hi.is_finite() || !d.is_finite() {
        return Ok(q);
    }
    // Correct the division before restoring the exponent. The compensated
    // quotient is within one neighboring float even after subnormal rounding.
    let remainder = (-q).mul_add(d, hi) + (-q).mul_add(tail, lo);
    Ok(shift_wide_exp(q + remainder / d, power.saturating_sub(divisor_power))
        .clamp(-f64::MAX, f64::MAX))
}

#[cfg(test)]
pub(crate) fn quotient_at_midpoint(
    terms: &[Wide], divisor: &[Wide], quotient: f64, residual: &mut impl QuotientResidual,
) -> f64 {
    ordinary(try_quotient_at_midpoint(terms, divisor, quotient, residual))
}

#[cold]
pub(crate) fn try_quotient_at_midpoint(
    terms: &[Wide],
    divisor: &[Wide],
    quotient: f64,
    residual: &mut impl QuotientResidual,
) -> Result<f64, SpillExhausted> {
    residual.reset(terms)?;
    grow_residual_product(residual, Wide::of(-quotient), divisor)?;
    let Some(&error) = residual.last() else { return Ok(quotient) };
    let up = !error.is_negative();
    let next = if up { quotient.next_up() } else { quotient.next_down() };

    // The sign of the exact remainder relative to the midpoint resolves
    // near-ties in the estimate, including the midpoint beyond MAX.
    let gap = if next.is_infinite() {
        Wide::new(1.0, 970)
    } else {
        Wide::new((next - quotient).abs(), -1)
    };
    let signed_gap = if up { -gap } else { gap };
    grow_residual_product(residual, signed_gap, divisor)?;
    let past_midpoint =
        residual.last().map_or(quotient.to_bits() & 1 != 0, |word| word.is_negative() != up);
    Ok(if past_midpoint { next } else { quotient })
}

#[cold]
fn grow_residual_product(
    residual: &mut impl QuotientResidual, a: Wide, divisor: &[Wide],
) -> Result<(), SpillExhausted> {
    for &b in divisor {
        for word in product_words(a, b) {
            residual.add_word(word)?;
        }
    }
    Ok(())
}

pub(crate) trait QuotientResidual: std::ops::DerefMut<Target = [Wide]> {
    fn reset(&mut self, terms: &[Wide]) -> Result<(), SpillExhausted>;
    fn add_word(&mut self, word: Wide) -> Result<(), SpillExhausted>;
}

impl QuotientResidual for Partials<'_, Wide> {
    fn reset(&mut self, terms: &[Wide]) -> Result<(), SpillExhausted> {
        self.try_replace(terms)
    }

    fn add_word(&mut self, word: Wide) -> Result<(), SpillExhausted> {
        grow_wide(self, word)
    }
}

#[cfg(test)]
impl QuotientResidual for Vec<Wide> {
    fn reset(&mut self, terms: &[Wide]) -> Result<(), SpillExhausted> {
        self.clear();
        self.extend_from_slice(terms);
        Ok(())
    }

    fn add_word(&mut self, word: Wide) -> Result<(), SpillExhausted> {
        if !word.is_zero() {
            let (len, tail) = grow_wide_prefix(self, word);
            self.truncate(len);
            if !tail.is_zero() {
                self.push(tail);
            }
        }
        Ok(())
    }
}
