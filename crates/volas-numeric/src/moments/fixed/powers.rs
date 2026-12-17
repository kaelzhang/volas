//! Reversible exact power sums for skew and kurtosis.

use crate::ieee::finite_parts;
use crate::quotient::fixed::{round_ratio_wide, FixedInt, FixedUint};
use crate::wide::{Wide, WideExpansion};
use crate::{SpillBudget, SpillExhausted};

// A fourth power needs fewer than 8392 bits in subnormal units. The
// centered polynomial can contain three further factors of the count.
const POWER_WORDS: usize = (8392 + 4 * usize::BITS as usize + 8).div_ceil(64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedPowerSums {
    sums: [FixedInt<POWER_WORDS>; 4],
    kurtosis: bool,
}

impl FixedPowerSums {
    pub fn new(kurtosis: bool) -> Self {
        Self { sums: [FixedInt::ZERO; 4], kurtosis }
    }

    fn bits_for(degree: usize) -> usize {
        2098 * degree + usize::BITS as usize
    }

    pub fn encoded_len(kurtosis: bool) -> usize {
        (1..=3 + usize::from(kurtosis)).map(|degree| 1 + 8 * Self::bits_for(degree).div_ceil(64)).sum()
    }

    pub fn update(&mut self, value: f64, entering: bool) {
        debug_assert!(value.is_finite());
        let (mantissa, exponent) = finite_parts(value);
        if mantissa == 0 { return; }
        let shift = (exponent + 1074) as usize;
        let mut power = FixedUint::<4>::ONE;
        let terms = 3 + usize::from(self.kurtosis);
        for (i, total) in self.sums[..terms].iter_mut().enumerate() {
            power.mul_word(mantissa);
            let degree = i + 1;
            let negative = (degree % 2 == 1 && value.is_sign_negative()) == entering;
            total.add(&FixedInt::new(power.shifted(shift * degree), negative));
        }
    }

    pub fn encode(&self, out: &mut [u8]) -> bool {
        if out.len() != Self::encoded_len(self.kurtosis) { return false; }
        let mut out = out;
        for (i, sum) in self.sums.iter().take(3 + usize::from(self.kurtosis)).enumerate() {
            let limbs = Self::bits_for(i + 1).div_ceil(64);
            let (part, rest) = out.split_at_mut(1 + 8 * limbs);
            part[0] = u8::from(sum.negative);
            super::encode_limbs(sum.magnitude.0[..limbs].iter(), &mut part[1..], 8 * limbs);
            out = rest;
        }
        true
    }

    pub fn decode(bytes: &[u8], kurtosis: bool) -> Option<Self> {
        if bytes.len() != Self::encoded_len(kurtosis) { return None; }
        let mut sums = Self::new(kurtosis);
        let mut bytes = bytes;
        for (i, sum) in sums.sums.iter_mut().take(3 + usize::from(kurtosis)).enumerate() {
            let bits = Self::bits_for(i + 1);
            let limbs = bits.div_ceil(64);
            let (part, rest) = bytes.split_at(1 + 8 * limbs);
            sum.negative = match part[0] {
                0 => false,
                1 if i % 2 == 0 => true,
                _ => return None,
            };
            super::decode_limbs(sum.magnitude.0[..limbs].iter_mut(), &part[1..], 8 * limbs)?;
            let used = sum.magnitude.bits();
            if used > bits || (used == 0 && sum.negative) { return None; }
            bytes = rest;
        }
        Some(sums)
    }

    pub fn project(
        &self, count: usize, budget: &SpillBudget,
    ) -> std::result::Result<f64, SpillExhausted> {
        let kurtosis = self.kurtosis;
        if count < 3 + usize::from(kurtosis) { return Ok(f64::NAN); }
        let [first, second, third, fourth] = self.sums;
        let n = FixedUint::from_word(count as u64);
        let second = second.scaled(&n, false);
        let first_squared = first.magnitude.mul(&first.magnitude);
        let mut centered = second;
        centered.add(&FixedInt::new(first_squared, true));
        if centered.magnitude == FixedUint::ZERO { return Ok(if kurtosis { -3.0 } else { 0.0 }); }
        let nf = count as f64;
        let variance = round_ratio_wide(&centered, &n, -2148) / Wide::of(nf);

        if !kurtosis {
            let mut third = third.scaled(&n.mul(&n), false);
            let mut inner = second.scaled(&FixedUint::from_word(3), false);
            inner.add(&FixedInt::new(first_squared, true).scaled(&FixedUint::from_word(2), false));
            third.add(&first.scaled(&inner.magnitude, !inner.negative));
            // Keep the integer cube exact until the statistic applies its bias
            // correction and divides by the variance in the same scale.
            let mut cube = WideExpansion::with_budget(budget);
            for (i, &word) in third.magnitude.0.iter().enumerate() {
                let sign = if third.negative { -1.0 } else { 1.0 };
                let units = -3222 + 64 * i as i64;
                cube.try_add_bounded(Wide::new(sign * f64::from(word as u32), units))?;
                cube.try_add_bounded(Wide::new(sign * f64::from((word >> 32) as u32), units + 32))?;
            }
            return super::super::try_read_wide_skew(variance, cube, count);
        }

        let n2 = n.mul(&n);
        let mut inner = second.scaled(&FixedUint::from_word(6), false);
        inner.add(&FixedInt::new(first_squared, true).scaled(&FixedUint::from_word(3), false));
        let mut middle = third.scaled(&n2, false).scaled(&FixedUint::from_word(4), false);
        middle.add(&first.scaled(&inner.magnitude, !inner.negative));
        let mut fourth = fourth.scaled(&n2.mul(&n), false);
        fourth.add(&first.scaled(&middle.magnitude, !middle.negative));
        let nw = Wide::of(nf);
        let higher = round_ratio_wide(&fourth, &n, -4296) / nw / nw / nw;
        Ok(super::super::read_wide_kurt(variance, higher, count))
    }
}
