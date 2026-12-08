//! Integer-weighted compositions keep one numerator until final projection.
//!
//! The sparse polynomial is Q(z) = (1 - z)^d K(z), where z delays the
//! source by one row. We carry the contributions for the first d forward
//! differences of K on its original support. On each new row the lower
//! differences add the next old difference, while the highest reads only
//! the nonzero coefficients of Q. Incoming values update all d terms.

use std::cmp::Ordering;
use volas_core::Result;
use volas_numeric::{exact::Csum, wide::{Wide, WideSum}};
use super::{MaStage, cascade::trima_windows, generic::FiniteKind};

mod trima;
pub(super) use trima::TrimaNumerator;

pub(crate) fn add_terms(
    sum: &mut WideSum, terms: impl IntoIterator<Item = (f64, f64)>,
) -> Option<()> {
    for (value, weight) in terms {
        if !value.is_finite() {
            return None;
        }
        sum.add_float_product(Wide::of(value), Wide::of(weight));
    }
    Some(())
}

volas_numeric::fma_dispatch! {
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline(never))]
pub(crate) fn project_with(
    terms: impl Iterator<Item = (f64, f64)> + Clone, divisor: f64, complete: bool,
) -> f64 {
    let mut bounded = Csum::default();
    for (value, weight) in terms.clone() {
        if !complete && !value.is_finite() {
            return terms.fold(0.0, |sum, (value, weight)| sum + value * weight) / divisor;
        }
        bounded.add_prod(value, weight);
        if !bounded.is_exact() { break; }
    }
    if bounded.is_exact() {
        return bounded.mean(divisor);
    }
    let mut numerator = WideSum::default();
    match add_terms(&mut numerator, terms.clone()) {
        Some(()) => numerator.divided_by(Wide::of(divisor)),
        None => terms.fold(0.0, |sum, (value, weight)| sum + value * weight) / divisor,
    }
}
}

const ORDER: usize = 4;
// Two legs have at most eight taps after lifting to a common order.
// An outer histogram has at most seven, including the lifted identity.
const TAPS: usize = 64;
// At most three WMA denominators (degree six), 2^4 from differencing,
// and at most three additional powers of a lag during cold initialization.
const COEFFICIENT_BITS: usize = 9 * usize::BITS as usize + 16;
const COEFFICIENT_WORDS: usize = COEFFICIENT_BITS.div_ceil(64);
// Binary64 spans 2098 bits in units of the smallest subnormal. Allow a
// usize-sized source window, all four price terms, and temporary carries.
const SUM_BITS: usize = 2098 + COEFFICIENT_BITS + usize::BITS as usize + 8;
const SUM_WORDS: usize = (SUM_BITS + 64).div_ceil(64);
const PRODUCT_WORDS: usize = (COEFFICIENT_BITS + f64::MANTISSA_DIGITS as usize).div_ceil(64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Uint<const N: usize>([u64; N]);

impl<const N: usize> Uint<N> {
    const ZERO: Self = Self([0; N]);
    const ONE: Self = Self::from_word(1);

    const fn from_word(word: u64) -> Self {
        let mut n = Self::ZERO;
        n.0[0] = word;
        n
    }

    fn from_double_word(word: u128) -> Self {
        let mut n = Self::from_word(word as u64);
        n.0[1] = (word >> 64) as u64;
        n
    }

    fn double_word(&self) -> Option<u128> {
        self.0[2..].iter().all(|&word| word == 0)
            .then(|| (u128::from(self.0[1]) << 64) | u128::from(self.0[0]))
    }

    fn bits(&self) -> usize {
        self.0.iter().rposition(|&w| w != 0)
            .map_or(0, |i| 64 * (i + 1) - self.0[i].leading_zeros() as usize)
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    fn add(&mut self, other: &Self) {
        let mut carry = false;
        for (word, &rhs) in self.0.iter_mut().zip(&other.0) {
            let sum = u128::from(*word) + u128::from(rhs) + u128::from(carry);
            *word = sum as u64;
            carry = sum >> 64 != 0;
        }
        assert!(!carry, "finite numerator capacity");
    }

    fn sub(&mut self, other: &Self) {
        let mut borrow = false;
        for (word, &rhs) in self.0.iter_mut().zip(&other.0) {
            let (difference, first) = word.overflowing_sub(rhs);
            let (difference, second) = difference.overflowing_sub(u64::from(borrow));
            *word = difference;
            borrow = first || second;
        }
        debug_assert!(!borrow);
    }

    fn mul_word(&mut self, factor: u64) {
        let mut carry = 0;
        for word in &mut self.0 {
            let product = u128::from(*word) * u128::from(factor) + carry;
            *word = product as u64;
            carry = product >> 64;
        }
        assert_eq!(carry, 0, "finite product capacity");
    }

    fn div_word(&mut self, divisor: u64) {
        let mut remainder = 0;
        for word in self.0.iter_mut().rev() {
            let value = (remainder << 64) | u128::from(*word);
            *word = (value / u128::from(divisor)) as u64;
            remainder = value % u128::from(divisor);
        }
        debug_assert_eq!(remainder, 0);
    }

    fn shifted<const M: usize>(&self, shift: usize) -> Uint<M> {
        let mut value = Uint::ZERO;
        let (offset, bits) = (shift / 64, shift % 64);
        for (i, &word) in self.0.iter().enumerate().filter(|&(_, &word)| word != 0) {
            value.0[offset + i] |= word << bits;
            if bits != 0 && word >> (64 - bits) != 0 {
                value.0[offset + i + 1] |= word >> (64 - bits);
            }
        }
        value
    }

    fn mul(&self, other: &Self) -> Self {
        if let Some(product) = self.double_word().zip(other.double_word()).and_then(|(a, b)| a.checked_mul(b)) {
            return Self::from_double_word(product);
        }
        let mut result = Self::ZERO;
        for (i, &word) in other.0.iter().enumerate().filter(|&(_, &word)| word != 0) {
            let mut term = *self;
            term.mul_word(word);
            result.add(&term.shifted(64 * i));
        }
        result
    }

    fn div_rem(mut self, divisor: Self) -> (Self, Self) {
        let mut quotient = Self::ZERO;
        for shift in (0..=self.bits().saturating_sub(divisor.bits())).rev() {
            let term = divisor.shifted(shift);
            if self.cmp(&term).is_ge() {
                self.sub(&term);
                quotient.0[shift / 64] |= 1 << (shift % 64);
            }
        }
        (quotient, self)
    }

    fn gcd(mut self, mut other: Self) -> Self {
        if let Some((mut a, mut b)) = self.double_word().zip(other.double_word()) {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            return Self::from_double_word(a);
        }
        while other != Self::ZERO && other != Self::ONE {
            let rem = self.div_rem(other).1;
            self = other;
            other = rem;
        }
        if other == Self::ONE { other } else { self }
    }

    fn divided(self, divisor: Self) -> Self {
        if divisor == Self::ONE { return self; }
        if let Some((a, b)) = self.double_word().zip(divisor.double_word()) {
            debug_assert_eq!(a % b, 0);
            return Self::from_double_word(a / b);
        }
        let (quotient, remainder) = self.div_rem(divisor);
        debug_assert_eq!(remainder, Self::ZERO);
        quotient
    }

    fn narrow(&self) -> Option<f64> {
        const EXACT: u64 = 1 << f64::MANTISSA_DIGITS;
        (self.0[0] <= EXACT && self.0[1..].iter().all(|&word| word == 0)).then_some(self.0[0] as f64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Int<const N: usize> {
    magnitude: Uint<N>,
    negative: bool,
}

impl<const N: usize> Int<N> {
    const ZERO: Self = Self { magnitude: Uint::ZERO, negative: false };
    const ONE: Self = Self { magnitude: Uint::ONE, negative: false };

    fn new(magnitude: Uint<N>, negative: bool) -> Self {
        Self { magnitude, negative: negative && magnitude != Uint::ZERO }
    }

    fn add(&mut self, other: &Self) {
        if self.negative == other.negative {
            self.magnitude.add(&other.magnitude);
        } else if self.magnitude.cmp(&other.magnitude).is_ge() {
            self.magnitude.sub(&other.magnitude);
            self.negative &= self.magnitude != Uint::ZERO;
        } else {
            let mut magnitude = other.magnitude;
            magnitude.sub(&self.magnitude);
            *self = Self { magnitude, negative: other.negative };
        }
    }

    fn scaled(&self, magnitude: &Uint<N>, negative: bool) -> Self {
        Self::new(self.magnitude.mul(magnitude), self.negative ^ negative)
    }

    fn narrow(&self) -> Option<f64> {
        self.magnitude.narrow().map(|value| if self.negative { -value } else { value })
    }
}

type Coeff = Int<COEFFICIENT_WORDS>;
type Divisor = Uint<COEFFICIENT_WORDS>;
type Dyadic = Int<SUM_WORDS>;

impl Dyadic {
    fn add_product(&mut self, x: f64, coefficient: &Coeff) {
        if x == 0.0 || *coefficient == Coeff::ZERO { return; }
        let bits = x.to_bits();
        let exponent = (bits >> 52) as usize & 0x7ff;
        let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        let mut integer: Uint<PRODUCT_WORDS> = coefficient.magnitude.shifted(0);
        integer.mul_word(mantissa);
        let term = Self::new(integer.shifted(exponent.saturating_sub(1)), x.is_sign_negative() ^ coefficient.negative);
        self.add(&term);
    }

    fn from_sum(sum: Csum) -> Self {
        let (hi, lo) = sum.words();
        let mut wide = Self::ZERO;
        wide.add_product(hi, &Coeff::ONE);
        wide.add_product(lo, &Coeff::ONE);
        wide
    }

    fn try_csum(&self) -> Option<Csum> {
        // Split into the leading 53 bits and an exact remainder. Each
        // fragment must fit the binary64 exponent and significand lattice.
        fn leading(magnitude: &mut Uint<SUM_WORDS>) -> Option<(f64, usize)> {
            let shift = magnitude.bits().saturating_sub(53);
            if shift > 2045 { return None; }
            let (word, offset) = (shift / 64, shift % 64);
            let high = (magnitude.0[word] >> offset)
                | if offset == 0 { 0 } else { magnitude.0[word + 1] << (64 - offset) };
            magnitude.0[word] &= (1_u64 << offset) - 1;
            magnitude.0[word + 1..].fill(0);
            Some((f64::from_bits(((shift as u64) << 52) + high), shift))
        }
        let mut remaining = self.magnitude;
        let (mut high, shift) = leading(&mut remaining)?;
        let mut remainder = remaining;
        let (mut low, _) = leading(&mut remainder)?;
        if remainder != Uint::ZERO {
            // A value just below an exact power of two may need a negative
            // low word even though its positive remainder does not fit.
            high = high.next_up();
            if !high.is_finite() { return None; }
            let mut complement: Uint<SUM_WORDS> = Uint::<SUM_WORDS>::ONE.shifted(shift);
            complement.sub(&remaining);
            low = -leading(&mut complement)?.0;
            if complement != Uint::ZERO { return None; }
        }
        let sign = if self.negative { -1.0 } else { 1.0 };
        let sum = Csum::from_parts(sign * high, sign * low, true).canonical();
        sum.is_exact().then_some(sum)
    }

    #[cold]
    fn round(&self, divisor: &Divisor) -> f64 {
        if self.magnitude == Uint::ZERO { return 0.0; }
        let numerator = self.magnitude;
        let sign = u64::from(self.negative) << 63;
        let mut exponent = numerator.bits().saturating_sub(divisor.bits());
        let threshold: Uint<SUM_WORDS> = divisor.shifted(exponent);
        if numerator.cmp(&threshold).is_lt() { exponent = exponent.saturating_sub(1); }
        // The quotient is in subnormal units. For normal results retain 53
        // bits, and compare the exact remainder with half the last unit.
        let shift = exponent.saturating_sub(52);
        if shift > 2045 { return f64::from_bits(sign | f64::INFINITY.to_bits()); }
        let unit = divisor.shifted(shift);
        let (quotient, mut remainder) = numerator.div_rem(unit);
        remainder.mul_word(2);
        let q = quotient.0[0];
        let rounded = q + u64::from(remainder.cmp(&unit).is_gt() || (remainder == unit && q & 1 != 0));
        f64::from_bits(sign | (((shift as u64) << 52) + rounded))
    }

    fn round_wide(&self, divisor: &Divisor) -> Wide {
        let magnitude = wide_integer_ratio(self.magnitude, divisor.shifted(0), -1074);
        if self.negative { -magnitude } else { magnitude }
    }
}

pub(crate) fn mixed_average_difference(
    fast: (f64, Option<(crate::resume::exact_average::Numerator, [usize; 2])>),
    slow: (f64, Option<(crate::resume::exact_average::Numerator, [usize; 2])>),
) -> (f64, Wide) {
    let integer = |(rounded, exact): (f64, Option<(crate::resume::exact_average::Numerator, [usize; 2])>)| {
        if let Some((numerator, factors)) = exact {
            let (negative, magnitude) = numerator.magnitude();
            let mut divisor = Divisor::from_word(factors[0] as u64);
            divisor.mul_word(factors[1] as u64);
            Some((Dyadic::new(Uint(magnitude).shifted(0), negative), divisor))
        } else if rounded.is_finite() {
            let mut numerator = Dyadic::ZERO;
            numerator.add_product(rounded, &Coeff::ONE);
            Some((numerator, Divisor::ONE))
        } else {
            None
        }
    };
    let (Some((a, a_divisor)), Some((b, b_divisor))) = (integer(fast), integer(slow)) else {
        return (fast.0 - slow.0, Wide::of(0.0));
    };
    let mut numerator = a.scaled(&b_divisor.shifted(0), false);
    numerator.add(&b.scaled(&a_divisor.shifted(0), true));
    let divisor = a_divisor.mul(&b_divisor);
    let rounded = numerator.round(&divisor);
    let residual = if rounded.is_finite() {
        numerator.add_product(-rounded, &Coeff::new(divisor, false));
        numerator.round_wide(&divisor)
    } else {
        Wide::of(0.0)
    };
    (rounded, residual)
}

/// Recover an integer-weighted window's exact quotient without heap storage.
pub(crate) fn exact_linear_window(
    rows: impl Iterator<Item = (f64, usize)>, factors: [usize; 2],
) -> f64 {
    let mut sum = Dyadic::ZERO;
    let mut special = 0.0;
    for (value, weight) in rows {
        if value.is_finite() {
            sum.add_product(value, &Coeff::new(Uint::from_word(weight as u64), false));
        } else if weight != 0 {
            special += value;
        }
    }
    if !special.is_finite() { return special; }
    let mut divisor = Divisor::from_word(factors[0] as u64);
    divisor.mul_word(factors[1] as u64);
    sum.round(&divisor)
}


// A product of two prices occupies at most 4196 bits in squared subnormal
// units. The centered numerator multiplies by the count twice.
const MOMENT_WORDS: usize = (4196 + 2 * usize::BITS as usize + 64).div_ceil(64);
type Moment = Int<MOMENT_WORDS>;

fn accumulate_product(total: &mut Moment, x: f64, y: f64) {
    let parts = |value: f64| {
        debug_assert!(value.is_finite());
        let bits = value.to_bits();
        let exponent = (bits >> 52) as usize & 0x7ff;
        let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        (u128::from(mantissa), exponent.saturating_sub(1))
    };
    let (x_mantissa, x_shift) = parts(x);
    let (y_mantissa, y_shift) = parts(y);
    let product = Uint::<2>::from_double_word(x_mantissa * y_mantissa);
    total.add(&Moment::new(product.shifted(x_shift + y_shift), x.is_sign_negative() != y.is_sign_negative()));
}

fn center_product(mut total: Moment, x: Dyadic, y: Dyadic, count: usize) -> Wide {
    total.magnitude.mul_word(count as u64);
    let xm: Uint<MOMENT_WORDS> = x.magnitude.shifted(0);
    let ym: Uint<MOMENT_WORDS> = y.magnitude.shifted(0);
    total.add(&Moment::new(xm.mul(&ym), x.negative == y.negative));
    let value = wide_ratio(total.magnitude, 1, -2148);
    if total.negative { -value } else { value }
}

/// Recover the exact first and second moments of finite binary64 prices.
#[cold]
pub(crate) fn exact_window_moment(rows: impl Iterator<Item = f64>, count: usize) -> (Wide, Wide) {
    let mut sum = Dyadic::ZERO;
    let mut squared = Moment::ZERO;
    for value in rows {
        sum.add_product(value, &Coeff::ONE);
        accumulate_product(&mut squared, value, value);
    }
    let mean = wide_ratio(sum.magnitude, count as u64, -1074);
    (if sum.negative { -mean } else { mean }, center_product(squared, sum, sum, count))
}

#[cold]
pub(crate) fn exact_pair_moments<const CORRELATION: bool>(
    rows: impl Iterator<Item = (f64, f64)>, count: usize,
) -> [Wide; 3] {
    let [mut x, mut y] = [Dyadic::ZERO; 2];
    let [mut xx, mut yy, mut xy] = [Moment::ZERO; 3];
    for (a, b) in rows {
        x.add_product(a, &Coeff::ONE);
        y.add_product(b, &Coeff::ONE);
        accumulate_product(&mut xy, a, b);
        if CORRELATION {
            accumulate_product(&mut xx, a, a);
            accumulate_product(&mut yy, b, b);
        }
    }
    if CORRELATION {
        [center_product(xx, x, x, count), center_product(yy, y, y, count), center_product(xy, x, y, count)]
    } else {
        [Wide::of(0.0), Wide::of(0.0), center_product(xy, x, y, count)]
    }
}

// A fourth power needs fewer than 8392 bits in subnormal units. The
// centered polynomial can contain three further factors of the count.
const POWER_WORDS: usize = (8392 + 4 * usize::BITS as usize + 8).div_ceil(64);

#[derive(Default, PartialEq, Eq)]
pub(crate) struct PowerSums {
    first: Int<POWER_WORDS>,
    second: Int<POWER_WORDS>,
    third: Int<POWER_WORDS>,
    fourth: Int<POWER_WORDS>,
}

impl<const N: usize> Default for Int<N> {
    fn default() -> Self { Self::ZERO }
}

impl PowerSums {
    fn words_for(degree: usize) -> usize {
        (2098 * degree + usize::BITS as usize).div_ceil(64)
    }

    pub(crate) fn word_len(kurtosis: bool) -> usize {
        (1..=3 + usize::from(kurtosis)).map(|degree| 1 + 2 * Self::words_for(degree)).sum()
    }

    pub(crate) fn update(&mut self, value: f64, enter: bool, kurtosis: bool) {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        if mantissa == 0 { return; }
        let shift = exponent.saturating_sub(1);
        let mut power = Uint::<4>::ONE;
        for (i, total) in [&mut self.first, &mut self.second, &mut self.third, &mut self.fourth]
            .into_iter().take(3 + usize::from(kurtosis)).enumerate()
        {
            power.mul_word(mantissa);
            let degree = i + 1;
            let negative = (degree % 2 == 1 && value.is_sign_negative()) != !enter;
            total.add(&Int::new(power.shifted(shift * degree), negative));
        }
    }

    pub(crate) fn read(words: crate::resume::Words<'_>, kurtosis: bool) -> Option<Self> {
        let mut sums = Self::default();
        let mut offset = 0;
        for (i, total) in [&mut sums.first, &mut sums.second, &mut sums.third, &mut sums.fourth]
            .into_iter().take(3 + usize::from(kurtosis)).enumerate()
        {
            let sign = crate::resume::read_u32(words.get(offset))?;
            offset += 1;
            if sign > 1 { return None; }
            for word in &mut total.magnitude.0[..Self::words_for(i + 1)] {
                *word = u64::from(crate::resume::read_u32(words.get(offset))?)
                    | (u64::from(crate::resume::read_u32(words.get(offset + 1))?) << 32);
                offset += 2;
            }
            total.negative = sign != 0;
            if total.negative && total.magnitude == Uint::ZERO { return None; }
        }
        Some(sums)
    }

    pub(crate) fn write(&self, mut words: &mut [f64], kurtosis: bool) {
        for (i, total) in [&self.first, &self.second, &self.third, &self.fourth]
            .into_iter().take(3 + usize::from(kurtosis)).enumerate()
        {
            let (part, rest) = words.split_at_mut(1 + 2 * Self::words_for(i + 1));
            part[0] = f64::from(u8::from(total.negative));
            for (word, pair) in total.magnitude.0.iter().zip(part[1..].chunks_exact_mut(2)) {
                pair.copy_from_slice(&[f64::from(*word as u32), f64::from((*word >> 32) as u32)]);
            }
            words = rest;
        }
    }

    pub(crate) fn project(&self, count: usize, kurtosis: bool) -> f64 {
        let n = Uint::from_word(count as u64);
        let second = self.second.scaled(&n, false);
        let first_squared = self.first.magnitude.mul(&self.first.magnitude);
        let mut centered = second;
        centered.add(&Int::new(first_squared, true));
        if centered.magnitude == Uint::ZERO { return if kurtosis { -3.0 } else { 0.0 }; }
        let nf = count as f64;
        let variance = wide_ratio(centered.magnitude, count as u64, -2148) / Wide::of(nf);

        if !kurtosis {
            let mut third = self.third.scaled(&n.mul(&n), false);
            let mut inner = second.scaled(&Uint::from_word(3), false);
            inner.add(&Int::new(first_squared, true).scaled(&Uint::from_word(2), false));
            third.add(&self.first.scaled(&inner.magnitude, !inner.negative));
            // Keep the integer cube exact until the statistic applies its bias
            // correction and divides by the variance in the same scale.
            let mut cube = volas_numeric::wide::WideSum::default();
            for (i, &word) in third.magnitude.0.iter().enumerate() {
                let sign = if third.negative { -1.0 } else { 1.0 };
                let units = -3222 + 64 * i as i64;
                cube.add_bounded(Wide::new(sign * f64::from(word as u32), units));
                cube.add_bounded(Wide::new(sign * f64::from((word >> 32) as u32), units + 32));
            }
            return volas_numeric::moments::read_wide_skew(variance, cube, count);
        }

        let n2 = n.mul(&n);
        let mut inner = second.scaled(&Uint::from_word(6), false);
        inner.add(&Int::new(first_squared, true).scaled(&Uint::from_word(3), false));
        let mut middle = self.third.scaled(&n2, false).scaled(&Uint::from_word(4), false);
        middle.add(&self.first.scaled(&inner.magnitude, !inner.negative));
        let mut fourth = self.fourth.scaled(&n2.mul(&n), false);
        fourth.add(&self.first.scaled(&middle.magnitude, !middle.negative));
        let nw = Wide::of(nf);
        let higher = wide_ratio(fourth.magnitude, count as u64, -4296) / nw / nw / nw;
        let (v, exponent) = variance.parts();
        let m2 = if exponent & 1 == 0 { v } else { v * 2.0 };
        volas_numeric::window::read_kurt(nf, m2, higher.at(exponent.div_euclid(2) * 4))
    }
}

/// Round an integer quotient to one normalized significand before applying
/// its binary exponent, even when its projected float is out of range.
fn wide_ratio<const N: usize>(numerator: Uint<N>, divisor: u64, units: i64) -> Wide {
    wide_integer_ratio(numerator, Uint::from_word(divisor), units)
}

fn wide_integer_ratio<const N: usize>(numerator: Uint<N>, denominator: Uint<N>, units: i64) -> Wide {
    if numerator == Uint::ZERO { return Wide::of(0.0); }
    let mut power = numerator.bits() as i64 - denominator.bits() as i64;
    let above = if power >= 0 {
        numerator.cmp(&denominator.shifted(power as usize)).is_ge()
    } else {
        numerator.shifted::<N>((-power) as usize).cmp(&denominator).is_ge()
    };
    if !above { power -= 1; }
    let shift = 52 - power;
    let (scaled, unit) = if shift >= 0 {
        (numerator.shifted(shift as usize), denominator)
    } else {
        (numerator, denominator.shifted((-shift) as usize))
    };
    let (quotient, mut remainder) = scaled.div_rem(unit);
    remainder.mul_word(2);
    let value = quotient.0[0];
    let rounded = value + u64::from(remainder.cmp(&unit).is_gt() || (remainder == unit && value & 1 != 0));
    Wide::new(rounded as f64, units - shift)
}


#[derive(Clone, Copy)]
struct Tap {
    lag: usize,
    weight: Coeff,
}

impl Tap {
    const ZERO: Self = Self { lag: 0, weight: Coeff::ZERO };
}

#[derive(Clone)]
struct Polynomial {
    taps: [Tap; TAPS],
    len: usize,
}

impl Polynomial {
    fn empty() -> Self { Self { taps: [Tap::ZERO; TAPS], len: 0 } }

    fn taps(&self) -> &[Tap] { &self.taps[..self.len] }

    fn add(&mut self, lag: usize, weight: Coeff) {
        if weight == Coeff::ZERO { return; }
        match self.taps().binary_search_by_key(&lag, |tap| tap.lag) {
            Ok(i) => {
                self.taps[i].weight.add(&weight);
                if self.taps[i].weight == Coeff::ZERO {
                    self.taps.copy_within(i + 1..self.len, i);
                    self.len -= 1;
                }
            }
            Err(i) => {
                self.taps.copy_within(i..self.len, i + 1);
                self.taps[i] = Tap { lag, weight };
                self.len += 1;
            }
        }
    }

    fn accumulate(&mut self, other: &Self, factor: Coeff) {
        for tap in other.taps() {
            self.add(tap.lag, tap.weight.scaled(&factor.magnitude, factor.negative));
        }
    }

    fn times(&self, other: &Self) -> Option<Self> {
        let mut result = Self::empty();
        for a in self.taps() {
            for b in other.taps() {
                result.add(a.lag.checked_add(b.lag)?, a.weight.scaled(&b.weight.magnitude, b.weight.negative));
            }
        }
        Some(result)
    }

    fn difference(lag: usize) -> Self {
        let mut polynomial = Self::empty();
        polynomial.add(0, Coeff::ONE);
        polynomial.add(lag, Coeff::new(Uint::ONE, true));
        polynomial
    }

    // Divide by (1-z) only when the antiderivative is also sparse. In
    // particular, equal-normalization legs can cancel a pole of a signal.
    fn sparse_integral(&self) -> Option<Self> {
        let mut total = Coeff::ZERO;
        let mut result = Self::empty();
        for pair in self.taps().windows(2) {
            total.add(&pair[0].weight);
            if total != Coeff::ZERO {
                if result.len + (pair[1].lag - pair[0].lag).min(TAPS) > self.len { return None; }
                for lag in pair[0].lag..pair[1].lag {
                    result.add(lag, total);
                }
            }
        }
        if let Some(tap) = self.taps().last() { total.add(&tap.weight); }
        (total == Coeff::ZERO).then_some(result)
    }

    // The coefficient at lag l of Q(z)/(1-z)^order. For cold capture we
    // also evaluate its successive forward differences (lower orders).
    fn coefficient(&self, lag: usize, order: usize) -> Coeff {
        let mut result = Coeff::ZERO;
        for tap in self.taps().iter().take_while(|tap| tap.lag <= lag) {
            let distance = (lag - tap.lag) as u64;
            let mut binomial = Divisor::ONE;
            for j in 1..order as u64 {
                // Each factor is <= usize::MAX because lag is at most
                // lookback + derivative and lookback + order was checked.
                binomial.mul_word(distance + j);
                binomial.div_word(j);
            }
            result.add(&tap.weight.scaled(&binomial, false));
        }
        result
    }
}

struct Kernel {
    numerator: Polynomial,
    divisor: Divisor,
    order: usize,
    lookback: usize,
}

impl Kernel {
    fn identity() -> Self {
        let mut numerator = Polynomial::empty();
        numerator.add(0, Coeff::ONE);
        Self { numerator, divisor: Divisor::ONE, order: 0, lookback: 0 }
    }

    fn average(kind: FiniteKind, period: usize) -> Option<Self> {
        let lookback = period.checked_sub(1)?;
        let n = Divisor::from_word(period as u64);
        match kind {
            FiniteKind::Sma => Some(Self { numerator: Polynomial::difference(period), divisor: n, order: 1, lookback }),
            FiniteKind::Wma => {
                let n1 = Divisor::from_word(period.checked_add(1)? as u64);
                let mut numerator = Polynomial::empty();
                numerator.add(0, Coeff::new(n, false));
                numerator.add(1, Coeff::new(n1, true));
                numerator.add(period + 1, Coeff::ONE);
                let mut divisor = n.mul(&n1);
                divisor.div_word(2);
                Some(Self { numerator, divisor, order: 2, lookback })
            }
            FiniteKind::Trima => {
                let (a, b) = trima_windows(period);
                Self::average(FiniteKind::Sma, a)?.convolve(Self::average(FiniteKind::Sma, b)?)
            }
        }
    }

    fn lift(&mut self, order: usize) -> Option<()> {
        let diff = Polynomial::difference(1);
        for _ in self.order..order {
            self.numerator = self.numerator.times(&diff)?;
        }
        self.order = order;
        Some(())
    }

    fn combine(mut self, mut other: Self, subtract: bool) -> Option<Self> {
        let order = self.order.max(other.order);
        self.lift(order)?;
        other.lift(order)?;
        let gcd = self.divisor.gcd(other.divisor);
        let lhs = other.divisor.divided(gcd);
        let rhs = self.divisor.divided(gcd);
        let mut numerator = Polynomial::empty();
        numerator.accumulate(&self.numerator, Coeff::new(lhs, false));
        numerator.accumulate(&other.numerator, Coeff::new(rhs, subtract));
        Some(Self {
            numerator, order,
            divisor: self.divisor.mul(&lhs),
            lookback: self.lookback.max(other.lookback),
        })
    }

    fn convolve(self, other: Self) -> Option<Self> {
        Some(Self {
            numerator: self.numerator.times(&other.numerator)?,
            divisor: self.divisor.mul(&other.divisor),
            order: self.order + other.order,
            lookback: self.lookback.checked_add(other.lookback)?,
        })
    }

    fn reduce(&mut self) {
        let mut common = self.divisor;
        for tap in self.numerator.taps() {
            if common == Uint::ONE { break; }
            common = common.gcd(tap.weight.magnitude);
        }
        self.divisor = self.divisor.divided(common);
        for tap in &mut self.numerator.taps[..self.numerator.len] {
            tap.weight.magnitude = tap.weight.magnitude.divided(common);
        }
        while self.order > 1 {
            let Some(integral) = self.numerator.sparse_integral() else { break; };
            self.numerator = integral;
            self.order -= 1;
        }
    }
}

const HEADER: usize = 5;
const WIDE_WORDS: usize = 1 + 2 * SUM_WORDS;
pub(super) const BBI_WORDS: usize = HEADER + WIDE_WORDS;

fn write_count(target: &mut [f64], count: u64) {
    target[0] = count as u32 as f64;
    target[1] = (count >> 32) as u32 as f64;
}

fn read_count(source: &[f64]) -> Option<u64> {
    let limb = |x: f64| ((0.0..=u32::MAX as f64).contains(&x) && x.fract() == 0.0).then_some(x as u64);
    Some(limb(source[0])? | (limb(source[1])? << 32))
}

fn clear_padding(words: &[f64]) -> bool {
    words.iter().fold(0, |bits, word| bits | word.to_bits()) & (u64::MAX >> 1) == 0
}

// The fixed wide bound is kept on the stack even on promotion.
#[allow(clippy::large_enum_variant)]
enum Sums {
    Narrow([Csum; ORDER]),
    Wide([Dyadic; ORDER]),
}

struct Checkpoint {
    sums: Sums,
    bad: usize,
    end: usize,
}

impl Checkpoint {
    fn empty() -> Self {
        Self { sums: Sums::Narrow([Csum::default(); ORDER]), bad: 0, end: 0 }
    }

    #[cold]
    fn promote(&mut self, narrow: [Csum; ORDER]) {
        count_work(0, 1, 0);
        self.sums = Sums::Wide(narrow.map(Dyadic::from_sum));
    }

    #[inline(always)]
    fn accumulate(&mut self, index: usize, value: f64, weight: &Coeff) {
        if value == 0.0 || *weight == Coeff::ZERO { return; }
        if let Sums::Narrow(sums) = &mut self.sums {
            if let Some(weight) = weight.narrow() {
                let mut next = sums[index];
                if weight == 1.0 {
                    next.add(value);
                } else if weight == -1.0 {
                    next.sub(value);
                } else {
                    next.add_prod(value, weight);
                }
                if next.is_exact() && next.is_finite() { sums[index] = next; return; }
            }
            let exact = *sums;
            self.promote(exact);
        }
        if let Sums::Wide(sums) = &mut self.sums {
            sums[index].add_product(value, weight);
        }
    }

    fn shift(&mut self, order: usize) {
        // Each future difference uses the old value at the next order.
        for i in 0..order - 1 {
            if let Sums::Narrow(sums) = &mut self.sums {
                let mut next = sums[i];
                next.add_sum(&sums[i + 1]);
                if next.is_exact() && next.is_finite() { sums[i] = next; continue; }
                let exact = *sums;
                self.promote(exact);
            }
            if let Sums::Wide(sums) = &mut self.sums {
                let higher = sums[i + 1];
                sums[i].add(&higher);
            }
        }
    }

    #[cold]
    fn demote(&mut self, order: usize) {
        if let Sums::Wide(sums) = &self.sums {
            let mut narrow = [Csum::default(); ORDER];
            for (target, sum) in narrow[..order].iter_mut().zip(sums) {
                let Some(sum) = sum.try_csum() else { return; };
                // The next difference shift adds two retained sums before
                // applying the boundary terms.
                if sum.words().0.abs() > f64::MAX / 2.0 { return; }
                *target = sum;
            }
            self.sums = Sums::Narrow(narrow);
        }
    }

    #[inline(always)]
    fn project(&self, composition: &LinearComposition, row: usize) -> f64 {
        if self.bad != 0 || row < composition.lookback { return f64::NAN; }
        match &self.sums {
            Sums::Narrow(sums) => {
                let sum = sums[0];
                if let Some(divisor) = composition.narrow_divisor {
                    let (hi, lo) = sum.words();
                    if lo == 0.0 { return if hi == 0.0 { 0.0 } else { hi / divisor }; }
                    if let Some(value) = certify_quotient(hi, lo, divisor) { return value; }
                }
                Dyadic::from_sum(sum).round(&composition.divisor)
            }
            Sums::Wide(sums) => sums[0].round(&composition.divisor),
        }
    }

    fn wide_mean(&self, composition: &LinearComposition) -> Wide {
        let exact = match &self.sums {
            Sums::Narrow(sums) => Dyadic::from_sum(sums[0]),
            Sums::Wide(sums) => sums[0],
        };
        exact.round_wide(&composition.divisor)
    }

    fn write(&self, next: &mut [f64], order: usize) {
        let active = match &self.sums {
            Sums::Narrow(_) => HEADER + order * Csum::STATE,
            Sums::Wide(_) => next.len(),
        };
        count_work(0, 0, active);
        let (header, words) = next.split_at_mut(HEADER);
        write_count(&mut header[1..3], self.end as u64);
        write_count(&mut header[3..], self.bad as u64);
        match &self.sums {
            Sums::Narrow(sums) => {
                header[0] = 1.0;
                let (active, padding) = words.split_at_mut(order * Csum::STATE);
                for (out, sum) in active.chunks_exact_mut(Csum::STATE).zip(sums) {
                    out.copy_from_slice(&sum.state());
                }
                padding.fill(0.0);
            }
            Sums::Wide(sums) => {
                header[0] = 2.0;
                for (out, sum) in words.chunks_exact_mut(WIDE_WORDS).zip(sums) {
                    out[0] = f64::from(u8::from(sum.negative));
                    for (limbs, &word) in out[1..].chunks_exact_mut(2).zip(&sum.magnitude.0) {
                        write_count(limbs, word);
                    }
                }
            }
        }
    }

    fn read(state: &[f64], order: usize, lookback: usize) -> Option<Self> {
        if state.len() != HEADER + order * WIDE_WORDS { return None; }
        let (header, words) = state.split_at(HEADER);
        let end = usize::try_from(read_count(&header[1..3])?).ok()?;
        let bad = usize::try_from(read_count(&header[3..])?).ok()?;
        if bad > (lookback + 1).min(end) { return None; }
        let sums = match header[0] {
            0.0 if end == 0 && state.iter().all(|&word| word == 0.0) => return Some(Self::empty()),
            1.0 if end != 0 => {
                let (active, padding) = words.split_at(order * Csum::STATE);
                if !clear_padding(padding) { return None; }
                let mut sums = [Csum::default(); ORDER];
                for (sum, words) in sums[..order].iter_mut().zip(active.chunks_exact(Csum::STATE)) {
                    let decoded = Csum::from_state(words)?.canonical();
                    if !decoded.is_exact() { return None; }
                    *sum = decoded;
                }
                Sums::Narrow(sums)
            }
            2.0 if end != 0 => {
                let mut sums = [Dyadic::ZERO; ORDER];
                for (sum, words) in sums.iter_mut().zip(words.chunks_exact(WIDE_WORDS)) {
                    if words[0] != 0.0 && words[0] != 1.0 { return None; }
                    let mut magnitude = Uint::ZERO;
                    for (word, limbs) in magnitude.0.iter_mut().zip(words[1..].chunks_exact(2)) {
                        *word = read_count(limbs)?;
                    }
                    if magnitude.bits() > SUM_BITS { return None; }
                    *sum = Dyadic::new(magnitude, words[0] == 1.0);
                }
                Sums::Wide(sums)
            }
            _ => return None,
        };
        Some(Self { sums, bad, end })
    }
}

// Certify both rounding midpoints of a candidate using exact products and
// additions. A midpoint tie chooses the even significand.
#[inline(always)]
fn certify_quotient(hi: f64, lo: f64, divisor: f64) -> Option<f64> {
    let candidate = volas_numeric::ieee::mean_of_ordinary_words((hi, lo), divisor);
    if !candidate.is_normal() || candidate.abs() == f64::MAX { return None; }
    let mut remainder = Csum::from_parts(hi, lo, true);
    remainder.sub_prod(candidate, divisor);
    if !remainder.is_exact() { return None; }
    let residual = remainder.value();
    if residual == 0.0 { return Some(candidate); }
    let (neighbor, sign) = if residual > 0.0 { (candidate.next_up(), 1.0) } else { (candidate.next_down(), -1.0) };
    let half = (neighbor - candidate).abs() * 0.5;
    if half == 0.0 { return None; }
    remainder.sub_prod(sign * half, divisor);
    let distance = sign * remainder.value();
    (remainder.is_exact() && (distance < 0.0 || (distance == 0.0 && candidate.to_bits() & 1 == 0)))
        .then_some(candidate)
}

/// Exact finite convolution and the checkpoint layout used to continue it.
/// The raw source callback uses slots in source order and absolute row positions.
#[doc(hidden)]
#[derive(Clone)]
pub struct FiniteComposition {
    parameters: [usize; 9],
    first: LinearComposition,
    base: Option<LinearComposition>,
}

#[derive(Clone)]
struct LinearComposition {
    numerator: Polynomial,
    divisor: Divisor,
    narrow_divisor: Option<f64>,
    incoming: [Coeff; ORDER],
    order: usize,
    lookback: usize,
    sources: usize,
}

impl FiniteComposition {
    fn new(kernel: Kernel, sources: usize, parameters: [usize; 9]) -> Option<Self> {
        Some(Self {
            parameters,
            first: LinearComposition::new(kernel, sources)?,
            base: None,
        })
    }

    /// Two finite averages and their percentage difference. A one-row fast
    /// average supplies the original value for BIAS.
    pub fn percentage(fast: MaStage, slow: MaStage) -> Option<Self> {
        let (fast_kind, fast_period) = fast.finite_parts()?;
        let (slow_kind, slow_period) = slow.finite_parts()?;
        let mut composition = Self::new(Kernel::average(fast_kind, fast_period)?, 1, [
            6, fast_period, fast.parameters().1, slow_period, slow.parameters().1, 0, 0, 0, 0,
        ])?;
        composition.base = Some(LinearComposition::new(Kernel::average(slow_kind, slow_period)?, 1)?);
        Some(composition)
    }

    /// Compose the two averages and, when supplied, a signal or histogram.
    pub fn difference(fast: MaStage, slow: MaStage, smooth: Option<MaStage>, histogram: bool) -> Option<Self> {
        let stage = |stage: MaStage| {
            let (kind, period) = stage.finite_parts()?;
            Kernel::average(kind, period)
        };
        let legs = stage(fast)?.combine(stage(slow)?, true)?;
        let outer = match smooth {
            Some(smooth) => stage(smooth)?,
            None => Kernel::identity(),
        };
        let outer = if histogram { Kernel::identity().combine(outer, true)? } else { outer };
        let (fp, fm) = fast.parameters();
        let (sp, sm) = slow.parameters();
        let (op, om) = smooth.map_or((0, 0), MaStage::parameters);
        Self::new(legs.convolve(outer)?, 1, [1, fp, fm, sp, sm, op, om, usize::from(histogram), 0])
    }

    /// The exact finite Hull moving average.
    pub fn hma(period: usize) -> Option<Self> {
        if period == 1 {
            return Self::new(Kernel::identity(), 1, [2, 1, 1, 1, 0, 0, 0, 0, 0]);
        }
        let (half, full, outer) = (period / 2, period, (period as f64).sqrt().round() as usize);
        let wma = |period| Kernel::average(FiniteKind::Wma, period);
        let mut fast = wma(half)?;
        for tap in &mut fast.numerator.taps[..fast.numerator.len] {
            tap.weight.magnitude.mul_word(2);
        }
        Self::new(fast.combine(wma(full)?, true)?.convolve(wma(outer)?)?, 1, [2, half, full, outer, 0, 0, 0, 0, 0])
    }

    /// Average of four finite simple moving averages.
    pub fn bbi([a, b, c, d]: [usize; 4]) -> Option<Self> {
        let sma = |period| Kernel::average(FiniteKind::Sma, period);
        let mut combined = sma(a)?.combine(sma(b)?, false)?.combine(sma(c)?, false)?.combine(sma(d)?, false)?;
        combined.divisor.mul_word(4);
        Self::new(combined, 1, [3, a, b, c, d, 0, 0, 0, 0])
    }

    /// DKX over the close, low, open and high slots in that order.
    pub fn dkx(outer: Option<usize>) -> Option<Self> {
        let mut kernel = Kernel::average(FiniteKind::Wma, 20)?;
        if let Some(outer) = outer {
            kernel = kernel.convolve(Kernel::average(FiniteKind::Sma, outer)?)?;
        }
        kernel.divisor.mul_word(6);
        Self::new(kernel, 4, [4, outer.unwrap_or(0), 0, 0, 0, 0, 0, 0, 0])
    }

    pub(crate) fn parameters(&self) -> [usize; 9] { self.parameters }
    pub(crate) fn inputs(&self) -> usize { self.first.sources }
    pub(crate) const MAX_WORDS: usize = 2 * (HEADER + ORDER * WIDE_WORDS);

    /// Number of rows before the first full window.
    pub fn lookback(&self) -> usize {
        self.first.lookback.max(self.base.as_ref().map_or(0, |base| base.lookback))
    }

    /// Fixed checkpoint width in f64 words, including space for promotion.
    pub fn state_words(&self) -> usize {
        self.first.state_words() + self.base.as_ref().map_or(0, LinearComposition::state_words)
    }
}

impl LinearComposition {
    fn new(mut kernel: Kernel, sources: usize) -> Option<Self> {
        kernel.reduce();
        kernel.lookback.checked_add(kernel.order)?;
        let incoming = std::array::from_fn(|i| {
            if i < kernel.order { kernel.numerator.coefficient(i, kernel.order - i) } else { Coeff::ZERO }
        });
        Some(Self {
            numerator: kernel.numerator, divisor: kernel.divisor, narrow_divisor: kernel.divisor.narrow(),
            incoming, order: kernel.order, lookback: kernel.lookback, sources,
        })
    }

    fn state_words(&self) -> usize { HEADER + self.order * WIDE_WORDS }

    fn read(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>) -> Option<[f64; 4]> {
        count_work(self.sources, 0, 0);
        let mut values = [0.0; 4];
        for (slot, value) in values[..self.sources].iter_mut().enumerate() {
            *value = at(slot, row)?;
        }
        Some(values)
    }

    #[inline(always)]
    fn add(&self, state: &mut Checkpoint, j: usize, values: [f64; 4], weight: &Coeff) {
        state.accumulate(j, values[0], weight);
        if self.sources == 4 {
            // Read the four original dyadics in DKX's source order: C, L, O, H.
            state.accumulate(j, values[0], weight);
            state.accumulate(j, values[0], weight);
            for value in &values[1..] {
                state.accumulate(j, *value, weight);
            }
        }
    }

    #[cold]
    fn demote(&self, state: &mut Checkpoint, incoming: [f64; 4]) {
        // Cancellation can make an endpoint fit even while the incoming
        // term forces its next update to promote. Require room for the
        // incoming contribution as well as the retained differences.
        let magnitude = if self.sources == 1 {
            incoming[0].abs()
        } else {
            3.0 * incoming[0].abs() + incoming[1..].iter().map(|x| x.abs()).sum::<f64>()
        };
        if self.incoming[..self.order].iter().all(|weight| {
            weight.narrow().is_some_and(|weight| magnitude * weight.abs() <= f64::MAX / 2.0)
        }) {
            state.demote(self.order);
        }
    }

    #[cold]
    #[inline(never)]
    fn cold(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>) -> Option<(Checkpoint, f64)> {
        let mut state = Checkpoint::empty();
        state.end = row.checked_add(1)?;
        let first = row.saturating_sub(self.lookback);
        let mut incoming = [0.0; 4];
        for source_row in first..=row {
            let values = self.read(source_row, at)?;
            incoming = values;
            if values.iter().all(|x| x.is_finite()) {
                let lag = row - source_row;
                for j in 0..self.order {
                    let weight = self.numerator.coefficient(lag + j, self.order - j);
                    self.add(&mut state, j, values, &weight);
                }
            } else {
                state.bad += 1;
            }
        }
        if row >= self.lookback && matches!(state.sums, Sums::Wide(_)) {
            self.demote(&mut state, incoming);
        }
        let value = state.project(self, row);
        Some((state, value))
    }

    fn advance(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>, state: &mut Checkpoint) -> Option<f64> {
        volas_numeric::fma_dispatch! {
            fn advance_projection[A: Fn(usize, usize) -> Option<f64>]::[A](
                composition: &LinearComposition, row: usize, at: &A, state: &mut Checkpoint,
            ) -> Option<f64> {
                state.end = row.checked_add(1)?;
                state.shift(composition.order);
                let incoming = composition.read(row, at)?;
                if incoming.iter().all(|x| x.is_finite()) {
                    for (j, weight) in composition.incoming[..composition.order].iter().enumerate() {
                        composition.add(state, j, incoming, weight);
                    }
                } else {
                    state.bad += 1;
                }
                let leaving_lag = composition.lookback + 1;
                let mut counted_leaving = false;
                for tap in composition.numerator.taps().iter().skip_while(|tap| tap.lag < composition.order) {
                    let lag = tap.lag - composition.order + 1;
                    let Some(source_row) = row.checked_sub(lag) else { break; };
                    let values = composition.read(source_row, at)?;
                    let finite = values.iter().all(|x| x.is_finite());
                    if finite {
                        composition.add(state, composition.order - 1, values, &tap.weight);
                    }
                    if lag == leaving_lag {
                        state.bad = state.bad.checked_sub(usize::from(!finite))?;
                        counted_leaving = true;
                    }
                }
                if let Some(leaving) = row.checked_sub(leaving_lag).filter(|_| !counted_leaving) {
                    let finite = composition.read(leaving, at)?.iter().all(|x| x.is_finite());
                    state.bad = state.bad.checked_sub(usize::from(!finite))?;
                }
                if row >= composition.lookback && matches!(state.sums, Sums::Wide(_)) {
                    composition.demote(state, incoming);
                }
                (state.bad <= (composition.lookback + 1).min(state.end)).then(|| state.project(composition, row))
            }
        }
        advance_projection(self, row, at, state)
    }

    /// Project IEEE infinities using the nonzero coefficients of this window.
    /// Finite contributions do not alter an infinite result.
    fn project_infinities(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>) -> Option<f64> {
        let first = row.checked_sub(self.lookback)?;
        let mut signs = 0;
        for i in first..=row {
            let coefficient = self.numerator.coefficient(row - i, self.order);
            if coefficient == Coeff::ZERO { continue; }
            for slot in 0..self.sources {
                let value = at(slot, i)?;
                if value.is_nan() { return Some(f64::NAN); }
                if value.is_infinite() {
                    signs |= if value.is_sign_negative() != coefficient.negative { 2 } else { 1 };
                }
            }
        }
        match signs {
            0 => self.cold(row, at).map(|(_, value)| value),
            1 => Some(f64::INFINITY),
            2 => Some(f64::NEG_INFINITY),
            _ => Some(f64::NAN),
        }
    }
}

impl FiniteComposition {
    pub(crate) fn project_infinities(&self, row: usize, at: impl Fn(usize, usize) -> Option<f64>) -> Option<f64> {
        let fast = self.first.project_infinities(row, &at)?;
        match &self.base {
            Some(base) => Some(super::percent_oscillator::<false>(fast, base.project_infinities(row, &at)?)),
            None => Some(fast),
        }
    }

    fn cold(&self, row: usize, at: &impl Fn(usize, usize) -> Option<f64>) -> Option<(Checkpoint, Option<Checkpoint>, f64)> {
        let (first, fast) = self.first.cold(row, at)?;
        if let Some(base) = &self.base {
            let (second, slow) = base.cold(row, at)?;
            let value = self.percentage_value(base, &first, &second, fast, slow);
            Some((first, Some(second), value))
        } else {
            Some((first, None, fast))
        }
    }

    fn percentage_value(
        &self, base: &LinearComposition, first: &Checkpoint, second: &Checkpoint, fast: f64, slow: f64,
    ) -> f64 {
        let threshold = volas_numeric::ieee::MOMENT_LOWEST;
        if !fast.is_nan() && !slow.is_nan()
            && (fast.is_infinite() || slow.is_infinite() || fast.abs() < threshold || slow.abs() < threshold)
        {
            let fast = first.wide_mean(&self.first);
            let slow = second.wide_mean(base);
            if slow.is_zero() { return 0.0; }
            return ((fast.combine(slow, |a, b| a - b) / slow) * Wide::of(100.0)).value();
        }
        super::percent_oscillator::<false>(fast, slow)
    }

    fn write(&self, first: &Checkpoint, second: Option<&Checkpoint>, words: &mut [f64]) {
        let (first_words, base_words) = words.split_at_mut(self.first.state_words());
        first.write(first_words, self.first.order);
        if let Some(base) = &self.base {
            second.expect("percentage has both activities").write(base_words, base.order);
        }
    }

    /// Rebuild the state through `row` from the original support.
    pub fn seed(
        &self, row: usize, at: impl Fn(usize, usize) -> Option<f64>, next: &mut [f64],
    ) -> Result<Option<f64>> {
        if next.len() != self.state_words() { return Ok(None); }
        let Some((first, base, value)) = self.cold(row, &at) else { return Ok(None); };
        self.write(&first, base.as_ref(), next);
        Ok(Some(value))
    }

    /// Advance a state ending at the preceding row. A refusal leaves `next` untouched.
    pub fn step(
        &self, row: usize, at: impl Fn(usize, usize) -> Option<f64>, previous: &[f64], next: &mut [f64],
    ) -> Result<Option<f64>> {
        Ok(self.step_at(row, at, previous, next, false))
    }

    fn step_at(
        &self, row: usize, at: impl Fn(usize, usize) -> Option<f64>, previous: &[f64], next: &mut [f64], rebased: bool,
    ) -> Option<f64> {
        if next.len() != self.state_words() || previous.len() != next.len() { return None; }
        let (first_words, base_words) = previous.split_at(self.first.state_words());
        let mut state = Checkpoint::read(first_words, self.first.order, self.first.lookback)?;
        let end = state.end;
        let offset = end.checked_sub(row)?;
        if offset != 0 && (!rebased || row <= self.lookback()) { return None; }
        let read = |slot, source: usize| at(slot, source.checked_sub(offset)?);
        let fast = self.first.advance(end, &read, &mut state)?;
        let (value, second) = if let Some(base) = &self.base {
            let mut second = Checkpoint::read(base_words, base.order, base.lookback)?;
            if second.end != end { return None; }
            let slow = base.advance(end, &read, &mut second)?;
            (self.percentage_value(base, &state, &second, fast, slow), Some(second))
        } else {
            (fast, None)
        };
        self.write(&state, second.as_ref(), next);
        Some(value)
    }

    pub(crate) fn series<S: crate::pass::StateSink>(
        &self, rows: usize, at: impl Fn(usize, usize) -> Option<f64>, states: &mut S,
    ) -> Vec<f64> {
        states.fused(rows, |states| {
            let Some(mut values) = states.output(rows, f64::NAN) else { return Vec::new(); };
            let mut state = Checkpoint::empty();
            let mut second = self.base.as_ref().map(|_| Checkpoint::empty());
            let mut capture = if S::CAPTURE { states.next_end(1.min(rows), rows) } else { 0 };
            for (row, out) in values.iter_mut().enumerate() {
                let Some(fast) = self.first.advance(row, &at, &mut state) else {
                    states.allocation_failed(volas_core::VolasError::Value("finite composition source is incomplete".into()));
                    return Vec::new();
                };
                *out = match (&self.base, &mut second) {
                    (Some(base), Some(second)) => {
                        let Some(slow) = base.advance(row, &at, second) else {
                            states.allocation_failed(volas_core::VolasError::Value("finite composition source is incomplete".into()));
                            return Vec::new();
                        };
                        self.percentage_value(base, &state, second, fast, slow)
                    }
                    _ => fast,
                };
                if S::CAPTURE && row + 1 == capture {
                    let width = self.state_words();
                    states.record_sized(row, rows, width, |words| {
                        let start = words.len();
                        words.resize(start + width, 0.0);
                        self.write(&state, second.as_ref(), &mut words[start..]);
                    });
                    if capture < rows { capture = states.next_end(capture + 1, rows); }
                }
            }
            values
        })
    }

    pub(in crate::raw::indicators) fn capture(&self, rows: usize, at: impl Fn(usize, usize) -> Option<f64>) -> Option<Vec<f64>> {
        let mut state = vec![0.0; self.state_words()];
        if let Some(last) = rows.checked_sub(1) {
            self.seed(last, at, &mut state).ok()??;
        }
        Some(state)
    }

    pub(in crate::raw::indicators) fn slice_step(
        &self, row: usize, at: impl Fn(usize, usize) -> Option<f64>, previous: &[f64], next: &mut [f64],
    ) -> Option<f64> {
        self.step_at(row, at, previous, next, true)
    }

    /// Validate the payload of a finite projection checkpoint.
    #[doc(hidden)]
    pub fn admits(&self, state: &[f64]) -> bool {
        if state.len() != self.state_words() { return false; }
        let (first_words, base_words) = state.split_at(self.first.state_words());
        let Some(first) = Checkpoint::read(first_words, self.first.order, self.first.lookback) else { return false; };
        self.base.as_ref().is_none_or(|base| {
            Checkpoint::read(base_words, base.order, base.lookback).is_some_and(|base| base.end == first.end)
        })
    }
}

#[cfg(any(debug_assertions, feature = "test-work"))]
thread_local! {
    static WORK: std::cell::Cell<Option<[usize; 3]>> = const { std::cell::Cell::new(None) };
}

#[inline]
fn count_work(reads: usize, rebuilds: usize, copies: usize) {
    #[cfg(any(debug_assertions, feature = "test-work"))]
    WORK.with(|work| {
        if let Some([r, b, c]) = work.get() {
            work.set(Some([r + reads, b + rebuilds, c + copies]));
        }
    });
    #[cfg(not(any(debug_assertions, feature = "test-work")))]
    let _ = (reads, rebuilds, copies);
}

/// Measure scalar reads, exact-state promotions, and checkpoint words copied.
#[cfg(any(debug_assertions, feature = "test-work"))]
#[doc(hidden)]
pub fn measure_finite_composition_work<T>(f: impl FnOnce() -> T) -> (T, [usize; 3]) {
    struct Restore(Option<[usize; 3]>);
    impl Drop for Restore {
        fn drop(&mut self) { WORK.set(self.0); }
    }
    let _restore = Restore(WORK.replace(Some([0; 3])));
    let result = f();
    (result, WORK.get().unwrap())
}
