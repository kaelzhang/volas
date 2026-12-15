//! Exact moments, co-moments, and rolling power sums.

use volas_numeric::ieee::finite_parts;
use volas_numeric::wide::Wide;
use super::integer::{Coeff, Dyadic, Int, Uint, wide_ratio};

const MOMENT_WORDS: usize = (4196 + 2 * usize::BITS as usize + 64).div_ceil(64);
type Moment = Int<MOMENT_WORDS>;

fn accumulate_product(total: &mut Moment, x: f64, y: f64) {
    let parts = |value: f64| {
        debug_assert!(value.is_finite());
        let (mantissa, exponent) = finite_parts(value);
        (u128::from(mantissa), (exponent + 1074) as usize)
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

fn signed_words<const N: usize, const M: usize>(words: &[u64; N]) -> Int<M> {
    let negative = words[N - 1] >> 63 != 0;
    let mut carry = negative;
    let mut magnitude = Uint::ZERO;
    for (word, &source) in magnitude.0.iter_mut().zip(words) {
        if negative {
            (*word, carry) = (!source).overflowing_add(u64::from(carry));
        } else {
            *word = source;
        }
    }
    Int::new(magnitude, negative)
}

impl crate::raw::exact_average::DispersionMoments {
    pub(crate) fn fixed_comoment(&self, count: usize) -> Wide {
        let (sum, square) = self.limbs();
        let sum = signed_words(sum);
        center_product(signed_words(square), sum, sum, count)
    }
}

impl crate::raw::exact_average::PairMoments {
    pub(crate) fn fixed_comoments(&self, count: usize, correlation: bool) -> [Wide; 3] {
        let ([x, y], [xx, yy, xy]) = self.limbs();
        let (x, y) = (signed_words(x), signed_words(y));
        let cross = center_product(signed_words(xy), x, y, count);
        if correlation {
            [center_product(signed_words(xx), x, x, count), center_product(signed_words(yy), y, y, count), cross]
        } else {
            [Wide::of(0.0), Wide::of(0.0), cross]
        }
    }
}

/// Recover the exact first and second moments of finite binary64 prices.
#[cold]
pub(crate) fn exact_window_moment(rows: impl Iterator<Item = f64>, count: usize) -> (Wide, Wide) {
    let mut sum = Dyadic::ZERO;
    let mut squared = Moment::ZERO;
    for value in rows {
        #[cfg(volas_test_work)]
        volas_numeric::exact::work::count_work(1);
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
        #[cfg(volas_test_work)]
        volas_numeric::exact::work::count_work(1);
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

impl PowerSums {
    fn words_for(degree: usize) -> usize {
        (2098 * degree + usize::BITS as usize).div_ceil(64)
    }

    pub(crate) fn word_len(kurtosis: bool) -> usize {
        (1..=3 + usize::from(kurtosis)).map(|degree| 1 + 2 * Self::words_for(degree)).sum()
    }

    pub(crate) fn update(&mut self, value: f64, enter: bool, kurtosis: bool) {
        debug_assert!(value.is_finite());
        let (mantissa, exponent) = finite_parts(value);
        if mantissa == 0 { return; }
        let shift = (exponent + 1074) as usize;
        let mut power = Uint::<4>::ONE;
        for (i, total) in [&mut self.first, &mut self.second, &mut self.third, &mut self.fourth]
            .into_iter().take(3 + usize::from(kurtosis)).enumerate()
        {
            power.mul_word(mantissa);
            let degree = i + 1;
            let negative = (degree % 2 == 1 && value.is_sign_negative()) == enter;
            total.add(&Int::new(power.shifted(shift * degree), negative));
        }
    }

    pub(crate) fn read(words: crate::state_words::Words<'_>, kurtosis: bool) -> Option<Self> {
        let mut sums = Self::default();
        let mut offset = 0;
        for (i, total) in [&mut sums.first, &mut sums.second, &mut sums.third, &mut sums.fourth]
            .into_iter().take(3 + usize::from(kurtosis)).enumerate()
        {
            let sign = crate::state_words::read_u32(words.get(offset))?;
            offset += 1;
            if sign > 1 { return None; }
            for word in &mut total.magnitude.0[..Self::words_for(i + 1)] {
                *word = u64::from(crate::state_words::read_u32(words.get(offset))?)
                    | (u64::from(crate::state_words::read_u32(words.get(offset + 1))?) << 32);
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

    pub(crate) fn project(&self, count: usize, kurtosis: bool, budget: &volas_numeric::SpillBudget) -> Result<f64, volas_numeric::SpillExhausted> {
        let n = Uint::from_word(count as u64);
        let second = self.second.scaled(&n, false);
        let first_squared = self.first.magnitude.mul(&self.first.magnitude);
        let mut centered = second;
        centered.add(&Int::new(first_squared, true));
        if centered.magnitude == Uint::ZERO { return Ok(if kurtosis { -3.0 } else { 0.0 }); }
        let nf = count as f64;
        let variance = wide_ratio(centered.magnitude, count as u64, -2148) / Wide::of(nf);

        if !kurtosis {
            let mut third = self.third.scaled(&n.mul(&n), false);
            let mut inner = second.scaled(&Uint::from_word(3), false);
            inner.add(&Int::new(first_squared, true).scaled(&Uint::from_word(2), false));
            third.add(&self.first.scaled(&inner.magnitude, !inner.negative));
            // Keep the integer cube exact until the statistic applies its bias
            // correction and divides by the variance in the same scale.
            let mut cube = volas_numeric::wide::WideExpansion::with_budget(budget);
            for (i, &word) in third.magnitude.0.iter().enumerate() {
                let sign = if third.negative { -1.0 } else { 1.0 };
                let units = -3222 + 64 * i as i64;
                cube.try_add_bounded(Wide::new(sign * f64::from(word as u32), units))?;
                cube.try_add_bounded(Wide::new(sign * f64::from((word >> 32) as u32), units + 32))?;
            }
            return volas_numeric::moments::try_read_wide_skew(variance, cube, count);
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
        Ok(volas_numeric::window::read_kurt(nf, m2, higher.at(exponent.div_euclid(2) * 4)))
    }
}
