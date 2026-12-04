//! Exact Shewchuk summation (`Exact`) and two-word compensated centers.

mod center;
pub use center::{Center, Compensated, ExactDeviation, StepWeights};

use crate::partials::Partials;
use crate::wide::{
    Wide, grow_product, grow_wide, quotient_at_midpoint, quotient_estimate,
    wide_csum_words,
};

/// An exact sum of any number of `f64` terms: a nonoverlapping expansion (Shewchuk's
/// partials, the algorithm of Python's `math.fsum`), grown by error-free additions so
/// it never rounds. Non-finite terms are summed apart, IEEE-style (`fsum`'s rule:
/// NaN, or ±inf, or NaN for both infinities). Where an add overflows (where `fsum`
/// raises) each word retains a separate exponent.
#[derive(Clone, Debug, Default)]
pub struct Exact {
    /// Nonoverlapping words, increasing in magnitude.
    partials: Partials,
    /// The sum of the non-finite terms (`0` when there are none).
    special: f64,
    /// Present after a product or an overflowing addition, even if it sums to zero.
    wide: Option<Box<Partials<Wide>>>,
}

impl Exact {
    pub(crate) fn from_wide_partials(partials: Partials<Wide>) -> Self {
        Self { wide: Some(Box::new(partials)), ..Self::default() }
    }

    #[cfg(test)]
    pub(crate) fn partials_spilled(&self) -> bool {
        self.partials.len() > crate::partials::INLINE
    }

    #[cfg(test)]
    pub(crate) fn partials_len(&self) -> usize {
        self.partials.len()
    }

    /// Add `x` exactly.
    pub fn add(&mut self, x: f64) {
        if !x.is_finite() {
            self.special += x;
            return;
        }
        if let Some(partials) = &mut self.wide {
            grow_wide(partials, Wide::of(x));
        } else if let Err(words) = self.grow(x) {
            let mut partials = Box::<Partials<Wide>>::default();
            for w in words {
                grow_wide(&mut partials, Wide::of(w));
            }
            self.wide = Some(partials);
        }
    }

    /// Add a product of finite floats without rounding its significand or
    /// restricting its exponent to the float64 range.
    #[cold]
    pub fn add_product(&mut self, a: f64, b: f64) {
        self.add_wide_product(Wide::of(a), Wide::of(b));
    }

    /// Add a product of significands with separate binary exponents.
    #[cold]
    pub fn add_wide_product(&mut self, a: Wide, b: Wide) {
        if a.is_finite() && b.is_finite() {
            grow_product(self.wide_terms(), a, b);
        } else {
            self.add(a.parts().0 * b.parts().0);
        }
    }

    fn wide_terms(&mut self) -> &mut Partials<Wide> {
        self.wide.get_or_insert_with(|| {
            let mut terms = Box::<Partials<Wide>>::default();
            for &word in self.partials.iter().filter(|&&word| word != 0.0) {
                terms.push(Wide::of(word));
            }
            terms
        })
    }

    /// Divide by a positive finite wide value and round the exact quotient to
    /// float64, including at the subnormal and overflow boundaries. An
    /// invalid divisor yields NaN.
    #[cold]
    #[inline(never)]
    pub fn divided_by(mut self, divisor: Wide) -> f64 {
        let sig = divisor.parts().0;
        if !sig.is_finite() || sig <= 0.0 {
            return f64::NAN;
        }
        self.divide_expansions(&[divisor])
    }

    /// Divide by an exact, positive expansion, or return None when the
    /// divisor is zero, negative or non-finite.
    #[cold]
    #[inline(never)]
    pub fn divided_by_exact(mut self, mut divisor: Self) -> Option<f64> {
        if divisor.special != 0.0 {
            return None;
        }
        let divisor = divisor.wide_terms();
        (divisor.last()?.parts().0 > 0.0).then(|| self.divide_expansions(divisor))
    }

    #[cold]
    #[inline(never)]
    fn divide_expansions(&mut self, divisor: &[Wide]) -> f64 {
        if self.special != 0.0 {
            return self.special;
        }
        let terms = self.wide_terms();
        let Some(top) = terms.last() else { return 0.0 };
        let estimate = quotient_estimate(terms, top.parts().1, divisor);
        let mut residual = Vec::new();
        let rounded = quotient_at_midpoint(terms, divisor, estimate, &mut residual);
        debug_assert!(
            rounded.is_infinite() || rounded == estimate
                || quotient_at_midpoint(terms, divisor, rounded, &mut residual) == rounded
        );
        rounded
    }

    /// Grow the expansion by `x` (Shewchuk's `GROW-EXPANSION`, as `fsum`). If an add
    /// overflows, the expansion is left empty and `Err` holds finite words whose exact
    /// sum is the old total plus `x`.
    fn grow(&mut self, mut x: f64) -> Result<(), Vec<f64>> {
        let mut i = 0;
        let partials: &mut [f64] = &mut self.partials;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            if !hi.is_finite() {
                return Err(self.take_overflowing_words(i, j, x, y));
            }
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        self.partials.truncate(i);
        self.partials.push(x);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn take_overflowing_words(&mut self, written: usize, current: usize, x: f64, y: f64) -> Vec<f64> {
        let mut words = self.partials[..written].to_vec();
        words.extend([x, y]);
        words.extend_from_slice(&self.partials[current + 1..]);
        self.partials.clear();
        words
    }

    /// `fsum`'s final rounding of the expansion `p` (round-half-even included):
    /// `(hi, n, lo)` with `sum(p) = hi + lo + sum(p[..n])` exactly and `hi` the
    /// correctly rounded sum.
    fn round(p: &[f64]) -> (f64, usize, f64) {
        let Some((&top, below)) = p.split_last() else { return (0.0, 0, 0.0) };
        let mut n = below.len();
        let mut hi = top;
        let mut lo = 0.0;
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = p[n];
            hi = x + y;
            lo = y - (hi - x);
            if lo != 0.0 {
                break;
            }
        }
        // Half-even fix-up: a tie in the last add that the lower words break.
        if n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
                lo -= y;
            }
        }
        (hi, n, lo)
    }

    /// The canonical words of the sum: `hi` the correctly rounded sum, `lo` the
    /// remainder rounded to nearest (nudged one ulp toward zero when that rounding
    /// would make `hi + lo` round away from `hi`), exact when `hi + lo` is the sum.
    pub fn words(&self) -> (f64, f64, bool) {
        if self.special != 0.0 {
            return (self.special, 0.0, false);
        }
        if let Some(partials) = &self.wide {
            return wide_csum_words(partials);
        }
        self.narrow_words()
    }

    pub(crate) fn narrow_words(&self) -> (f64, f64, bool) {
        let (hi, n, rest) = Exact::round(&self.partials);
        let mut r = Exact::default();
        for &w in self.partials[..n].iter().chain([&rest]) {
            r.add(w);
        }
        let (mut lo, ..) = Exact::round(&r.partials);
        r.add(-lo);
        let exact = r.partials.iter().all(|&w| w == 0.0);
        if hi + lo != hi {
            lo = f64::from_bits(lo.to_bits() - 1); // one ulp toward zero
        }
        (hi, lo, exact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wide::expansion_power;

    #[test]
    fn divides_an_exact_expansion_at_float64_rounding_boundaries() {
        let unit = f64::from_bits(1);
        let quotient = |rows: &[f64], divisor| {
            let mut sum = Exact::default();
            for &row in rows {
                sum.add(row);
            }
            sum.divided_by(Wide::of(divisor)).to_bits()
        };
        assert_eq!(quotient(&[1.0, 2.0f64.powi(-53)], 1.0), 1.0f64.to_bits());
        assert_eq!(quotient(&[1.0, 2.0f64.powi(-53), unit], 1.0), 1.0f64.next_up().to_bits());
        assert_eq!(quotient(&[-unit], 2.0), (-0.0f64).to_bits());
        assert_eq!(quotient(&[3.0 * unit], 2.0), (2.0 * unit).to_bits());
        assert_eq!(quotient(&[f64::MAX, 2.0f64.powi(969)], 1.0), f64::MAX.to_bits());
        assert_eq!(quotient(&[f64::MAX, 2.0f64.powi(970)], 1.0), f64::INFINITY.to_bits());
        assert_eq!(quotient(&[1.0, -1.0], 1.0), 0.0f64.to_bits());

        // Restoring the exponent rounds the estimate up at 1.5 subnormal
        // units. The exact negative tail puts the quotient below that midpoint.
        let mut sum = Exact::default();
        sum.add_product(3.0 * unit, 0.5);
        sum.add_product(-2.0f64.powi(-600), 2.0f64.powi(-600));
        assert_eq!(sum.divided_by(Wide::of(1.0)).to_bits(), unit.to_bits());
    }

    #[test]
    fn weighted_quotient_preserves_nonfinite_arithmetic() {
        let mut sum = Exact::default();
        sum.add_product(f64::INFINITY, -2.0);
        assert_eq!(sum.clone().divided_by(Wide::of(1.0)), f64::NEG_INFINITY);
        assert!(sum.divided_by(Wide::of(0.0)).is_nan());
    }

    #[test]
    fn exact_divisors_preserve_their_low_word_and_reject_invalid_values() {
        let make = |rows: &[f64]| {
            let mut sum = Exact::default();
            for &row in rows {
                sum.add(row);
            }
            sum
        };
        let n = make(&[1.0]);
        let u = f64::EPSILON * 0.5;
        assert_eq!(n.clone().divided_by_exact(make(&[1.0, u])), Some(1.0_f64.next_down()));
        for rows in [&[0.0][..], &[-1.0], &[f64::INFINITY]] {
            assert_eq!(n.clone().divided_by_exact(make(rows)), None);
        }
    }

    #[test]
    fn divides_overlapping_words_left_by_opposite_product_overflows() {
        for sign in [1.0, -1.0] {
            let big = sign * 2.0f64.powi(1023);
            let small = sign * 2.0f64.powi(969);
            let mut sum = Exact::default();
            sum.add_product(1.0, small);
            sum.add_product(2.0, -1.5 * big);
            sum.add_product(3.0, big + 8.0 * small);
            let terms = sum.wide_terms();
            let divisor = &[Wide::of(6.0)];
            let estimate = quotient_estimate(terms, expansion_power(terms), divisor);
            let mut residual = Vec::new();
            let rounded = quotient_at_midpoint(terms, divisor, estimate, &mut residual);
            assert_eq!(quotient_at_midpoint(terms, divisor, rounded, &mut residual), rounded);
            assert_eq!(sum.divided_by(Wide::of(6.0)), (25.0 * small) / 6.0);
        }
        let mut exact_cancel = Exact::default();
        exact_cancel.add(2.0_f64.powi(-54));
        exact_cancel.add(1.0);
        exact_cancel.add(-1.0);
        assert_eq!(exact_cancel.words(), (2.0_f64.powi(-54), 0.0, true));

        let mut exact_inf = Exact::default();
        exact_inf.add(f64::INFINITY);
        assert_eq!(exact_inf.words(), (f64::INFINITY, 0.0, false));
    }
}
